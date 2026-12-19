"""
Prediction Accuracy Tracker & "I Told You" Fact-Checking Oracle.

Tracks pre-move directional calls made by livestream hosts, verifies them against actual
forward market movement (+5m / +15m / +30m) using free zero-key public quotes (Yahoo Finance v8)
for live streams, and cross-checks post-move "I told you / called it / 我早講過" claims
against timestamped SQLite prediction records:
- VERIFIED_ORACLE (`✅ 預言成真`): Prior timestamped call matched direction AND price moved accordingly
- FLIP_CAUGHT (`！改口打假`): Host predicted the opposite direction earlier, then claimed victory after reversal
- WRONG_CALL_BRAG (`！方向失準卻稱命中`): Prior call actually moved against host
- UNVERIFIED_BRAG (`！事後孔明`): Host said "I told you" with ZERO prior recorded call in the past 60 min
- PRIOR_CALL_UNCONFIRMED (`！待核報價`): Prior call exists, market quote unavailable (offline/replay)
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.instrument_registry import InstrumentRegistry, STATIC_YAHOO_SYMBOL_MAP
from backend.storage import LocalStore

# Backwards-compatible canonical -> Yahoo Finance map (dynamic equities/HK/intl resolved via InstrumentRegistry!)
YAHOO_SYMBOL_MAP: dict[str, str] = dict(STATIC_YAHOO_SYMBOL_MAP)

DIRECTIONAL_HIT_PCT = 0.08  # Default futures/ETF minimum move; stocks (0.20%) & crypto (0.35%) scale per asset class


def grade_prediction_move(
    direction: str,
    entry_price: float | None,
    check_price: float | None,
    target_price: float | None = None,
    is_final_horizon: bool = False,
    hit_pct: float | None = None,
) -> tuple[str | None, float | None, float | None]:
    """
    Grade a directional prediction honestly against actual forward market price.
    Returns (outcome_or_None_if_still_pending, move_pts, move_pct_signed_favorable).
    """
    if entry_price is None or check_price is None or entry_price <= 0:
        return (None, None, None)
    threshold = float(hit_pct) if (hit_pct is not None and hit_pct > 0) else DIRECTIONAL_HIT_PCT
    raw_diff = check_price - entry_price
    signed_diff = raw_diff if direction == "LONG" else -raw_diff
    signed_pct = (signed_diff / entry_price) * 100.0

    # Explicit price target hit always wins immediately
    if target_price is not None and target_price > 0:
        if direction == "LONG" and target_price > entry_price and check_price >= target_price:
            return ("HIT", round(signed_diff, 4), round(signed_pct, 3))
        if direction == "SHORT" and target_price < entry_price and check_price <= target_price:
            return ("HIT", round(signed_diff, 4), round(signed_pct, 3))

    if signed_pct >= threshold:
        return ("HIT", round(signed_diff, 4), round(signed_pct, 3))
    if signed_pct <= -threshold:
        return ("MISS", round(signed_diff, 4), round(signed_pct, 3))
    if is_final_horizon:
        return ("FLAT", round(signed_diff, 4), round(signed_pct, 3))
    return (None, round(signed_diff, 4), round(signed_pct, 3))


class LiveMarketQuoteFetcher:
    """
    Zero-API-key multi-asset live quote router with 20s hit cache & 60s negative cache:
    - Crypto: Binance public 24/7 ticker (`BTCUSDT`, `HYPEUSDT`, `PEPEUSDT`) -> Yahoo Finance fallback (`XXX-USD`)
    - Futures / FX / US Stocks / HK Stocks / Global Equities: Yahoo Finance v8 dynamic routing
      (`NQ=F`, `NVDA`, `0700.HK`, `2330.TW`, `7203.T`, `EURUSD=X`)
    """

    def __init__(
        self,
        ttl_s: float = 20.0,
        miss_ttl_s: float = 60.0,
        registry: InstrumentRegistry | None = None,
    ) -> None:
        self._ttl_s = ttl_s
        self._miss_ttl_s = miss_ttl_s
        self.registry: InstrumentRegistry = registry if registry is not None else InstrumentRegistry()
        self._cache: dict[str, tuple[float, float]] = {}
        self._miss_cache: dict[str, float] = {}
        self.registry.add_change_listener(self.clear_miss_cache)

    def clear_miss_cache(self) -> None:
        self._miss_cache.clear()

    async def _fetch_binance(self, client: httpx.AsyncClient, pair: str) -> tuple[float | None, bool]:
        """Return `(price, is_definitive_miss)`. Only 400/404 invalid-symbol responses are definitive misses."""
        url = f"https://api.binance.com/api/v3/ticker/price?symbol={pair}"
        try:
            r = await client.get(url)
            if r.status_code in (400, 404):
                return (None, True)
            if r.status_code != 200:
                return (None, False)
            px = r.json().get("price")
            if px is not None and float(px) > 0:
                return (round(float(px), 6), False)
            return (None, True)
        except Exception:
            return (None, False)

    async def _fetch_yahoo(self, client: httpx.AsyncClient, sym: str) -> tuple[float | None, bool]:
        """Return `(price, is_definitive_miss)`. Transient timeouts/5xx/429 are NEVER negative-cached."""
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1m&range=1d"
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return (None, True)
            if r.status_code != 200:
                return (None, False)
            body = r.json()
            chart = body.get("chart") or {}
            if chart.get("error") and not chart.get("result"):
                return (None, True)
            meta = (chart.get("result") or [{}])[0].get("meta") or {}
            px = meta.get("regularMarketPrice") or meta.get("previousClose")
            if px is not None and float(px) > 0:
                return (round(float(px), 6), False)
            return (None, False)
        except Exception:
            return (None, False)

    async def get_price(self, instrument: str, *, offline: bool = False) -> float | None:
        if offline or not instrument:
            return None
        key = instrument.strip().upper().lstrip("/$")
        if not key or key in ("—", "！"):
            return None

        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and (now - cached[0]) <= self._ttl_s:
            return cached[1]
        missed_at = self._miss_cache.get(key)
        if missed_at and (now - missed_at) <= self._miss_ttl_s:
            return None

        binance_pair = self.registry.get_binance_symbol(key)
        yahoo_sym = YAHOO_SYMBOL_MAP.get(key) or self.registry.get_yahoo_symbol(key)
        if not binance_pair and not yahoo_sym:
            self._miss_cache[key] = now
            return None

        val: float | None = None
        definitive_miss = True
        async with httpx.AsyncClient(timeout=3.5, headers={"User-Agent": "Mozilla/5.0 PropPulse/3.6"}) as client:
            if binance_pair:
                b_val, b_miss = await self._fetch_binance(client, binance_pair)
                val = b_val
                if not b_miss:
                    definitive_miss = False
            if val is None and yahoo_sym:
                y_val, y_miss = await self._fetch_yahoo(client, yahoo_sym)
                val = y_val
                if not y_miss:
                    definitive_miss = False

        if val is not None:
            self._cache[key] = (now, val)
            self._miss_cache.pop(key, None)
            return val
        if definitive_miss:
            self._miss_cache[key] = now
            return None
        # Transient network/5xx failure: reuse recent cached price (up to 5m) if available, and do NOT negative-cache!
        if cached and (now - cached[0]) <= 300.0:
            return cached[1]
        return None


class PredictionOracle:
    """Records pre-move calls, grades forward horizons, and fact-checks 'I told you' claims."""

    def __init__(
        self,
        store: LocalStore,
        offline: bool = False,
        registry: InstrumentRegistry | None = None,
    ) -> None:
        self.store = store
        self.offline = offline
        self.registry: InstrumentRegistry = registry if registry is not None else InstrumentRegistry()
        self.quotes = LiveMarketQuoteFetcher(registry=self.registry)
        self._last_call_dedup: dict[tuple[str, str, str, str, str], float] = {}

    async def record_pre_move_call(
        self,
        *,
        channel_id: str,
        trader_name: str,
        instrument: str,
        direction: str,
        quote_text: str,
        source_kind: str,
        target_price: float | None = None,
        entry_price_override: float | None = None,
    ) -> dict[str, Any] | None:
        # M02: Include `source_kind` in dedup key so synthetic/replay NEVER blocks live predictions!
        key = (channel_id, trader_name, instrument, direction, source_kind)
        now_m = time.monotonic()
        if (now_m - self._last_call_dedup.get(key, -999.0)) < 120.0:
            return None
        self._last_call_dedup[key] = now_m

        entry_px = entry_price_override
        if entry_px is None and source_kind == "live" and not self.offline:
            entry_px = await self.quotes.get_price(instrument, offline=self.offline)

        return self.store.record_prediction(
            channel_id=channel_id,
            trader_name=trader_name,
            instrument=instrument,
            direction=direction,
            target_price=target_price,
            entry_price=entry_px,
            quote_text=quote_text,
            source_kind=source_kind,
        )

    async def evaluate_i_told_you_claim(
        self,
        *,
        channel_id: str,
        trader_name: str,
        instrument: str | None,
        claimed_direction: str | None,
        quote_text: str,
        source_kind: str,
        current_price_override: float | None = None,
    ) -> dict[str, Any]:
        """
        Fact-check a post-move 'I told you / called it / 我早講過' claim against the host's
        timestamped prediction history from the last 60 minutes.
        """
        # H11: Filter by explicit instrument directly in SQL across the full 60m window;
        # NEVER cross-match an ES brag to an NQ prediction!
        eff_inst = instrument if (instrument and instrument not in ("—", "！", "")) else None
        recent = self.store.find_recent_predictions_for_host(
            channel_id=channel_id,
            trader_name=trader_name,
            source_kind=source_kind,
            instrument=eff_inst,
            window_minutes=60,
            limit=200,
        )
        matched: dict[str, Any] | None = recent[0] if recent else None

        if matched is None:
            return self.store.record_i_told_you_event(
                channel_id=channel_id,
                trader_name=trader_name,
                instrument=instrument or "—",
                claim_quote=quote_text,
                verdict="UNVERIFIED_BRAG",
                verdict_detail="過去 60 分鐘內本工具未錄得對應事前預言（事後宣稱） / No pre-move call recorded in last 60m",
                linked_prediction_id=None,
                linked_quote=None,
                move_pts=None,
                source_kind=source_kind,
            )

        prior_dir = matched["direction"]
        prior_inst = matched["instrument"]
        prior_quote = matched["quote_text"]
        prior_id = matched["id"]

        # 1. Explicit flip check: host predicted SHORT earlier, now brags about LONG (or vice versa)!
        if claimed_direction and claimed_direction != prior_dir:
            return self.store.record_i_told_you_event(
                channel_id=channel_id,
                trader_name=trader_name,
                instrument=prior_inst,
                claim_quote=quote_text,
                verdict="FLIP_CAUGHT",
                verdict_detail=f"！先前預言 {prior_inst} {prior_dir}，現宣稱 {claimed_direction} 命中（前後方向相反）",
                linked_prediction_id=prior_id,
                linked_quote=prior_quote,
                move_pts=matched.get("move_pts"),
                source_kind=source_kind,
            )

        # 2. Check live market move if prediction isn't graded yet
        outcome = matched["outcome"]
        move_pts = matched.get("move_pts")
        if outcome == "PENDING":
            cur_px = current_price_override
            if cur_px is None and source_kind == "live" and not self.offline:
                cur_px = await self.quotes.get_price(prior_inst, offline=self.offline)
            graded, m_pts, m_pct = grade_prediction_move(
                prior_dir,
                matched.get("entry_price"),
                cur_px,
                matched.get("target_price"),
                is_final_horizon=False,
                hit_pct=self.registry.get_oracle_hit_threshold(prior_inst),
            )
            if m_pts is not None:
                move_pts = m_pts
            if graded in ("HIT", "MISS"):
                outcome = graded
                self.store.update_prediction_grade(prior_id, outcome, cur_px, m_pts, m_pct, horizon_label="claim_check")

        if outcome == "HIT":
            pts_txt = f" ({move_pts:+.2f} pts)" if move_pts is not None else ""
            return self.store.record_i_told_you_event(
                channel_id=channel_id,
                trader_name=trader_name,
                instrument=prior_inst,
                claim_quote=quote_text,
                verdict="VERIFIED_ORACLE",
                verdict_detail=f"✅ 事前已喊 {prior_inst} {prior_dir}{pts_txt}，紀錄吻合",
                linked_prediction_id=prior_id,
                linked_quote=prior_quote,
                move_pts=move_pts,
                source_kind=source_kind,
            )

        if outcome == "MISS":
            pts_txt = f" ({move_pts:+.2f} pts)" if move_pts is not None else ""
            return self.store.record_i_told_you_event(
                channel_id=channel_id,
                trader_name=trader_name,
                instrument=prior_inst,
                claim_quote=quote_text,
                verdict="WRONG_CALL_BRAG",
                verdict_detail=f"！先前喊 {prior_inst} {prior_dir} 實際走反{pts_txt}",
                linked_prediction_id=prior_id,
                linked_quote=prior_quote,
                move_pts=move_pts,
                source_kind=source_kind,
            )

        return self.store.record_i_told_you_event(
            channel_id=channel_id,
            trader_name=trader_name,
            instrument=prior_inst,
            claim_quote=quote_text,
            verdict="PRIOR_CALL_UNCONFIRMED",
            verdict_detail=f"有事前 {prior_inst} {prior_dir} 紀錄，尚待市場報價／人工確認結果",
            linked_prediction_id=prior_id,
            linked_quote=prior_quote,
            move_pts=move_pts,
            source_kind=source_kind,
        )

    async def verify_due_predictions(self) -> int:
        """Background verifier grading +5m, +15m, and +30m horizons for live pending predictions."""
        if self.offline:
            return 0
        pending = self.store.get_pending_predictions(source_kind="live", limit=80)
        if not pending:
            return 0
        now_dt = datetime.now(timezone.utc)
        graded_count = 0
        for pred in pending:
            try:
                called_dt = datetime.fromisoformat(pred["called_utc"].replace("Z", "+00:00"))
            except Exception:
                continue
            age_s = (now_dt - called_dt).total_seconds()
            if age_s < 300.0:  # Wait at least +5m before grading
                continue
            is_final = age_s >= 1800.0  # Final grading at +30m
            horizon = "30m" if is_final else ("15m" if age_s >= 900.0 else "5m")
            entry_px = pred.get("entry_price")
            if entry_px is None:
                if is_final:
                    self.store.update_prediction_grade(pred["id"], "！", None, None, None, horizon_label="no_quote")
                    graded_count += 1
                continue
            cur_px = await self.quotes.get_price(pred["instrument"], offline=self.offline)
            if cur_px is None:
                if is_final:
                    self.store.update_prediction_grade(pred["id"], "！", None, None, None, horizon_label="no_quote")
                    graded_count += 1
                continue
            outcome, m_pts, m_pct = grade_prediction_move(
                pred["direction"],
                entry_px,
                cur_px,
                pred.get("target_price"),
                is_final_horizon=is_final,
                hit_pct=self.registry.get_oracle_hit_threshold(pred.get("instrument")),
            )
            if outcome is not None:
                self.store.update_prediction_grade(pred["id"], outcome, cur_px, m_pts, m_pct, horizon_label=horizon)
                graded_count += 1
            await asyncio.sleep(0)
        return graded_count
