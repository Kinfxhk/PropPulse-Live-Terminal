"""
Cross-platform local persistence (SQLite + JSON user settings) — Phase-1 Hardened.
Critical fixes from 500-bug audit:
- Single persistent managed SQLite connection (`check_same_thread=False`) guarded by `RLock`
  — eliminates 10+ leaked connections/sec & per-query `PRAGMA journal_mode=WAL` lock storms!
- `PRAGMA quick_check` corruption guard on boot + periodic passive WAL checkpoint + `close()`
- Composite indexes on `(session_id, timestamp_utc DESC)` and `(session_id, channel_id, outcome)`
- CME 18:00 ET trading day (`trading_day_et`) tagging on trades & sessions
- Persists `pnl_scope` and NEVER sums cumulative day PnL across individual trades!
- `unresolved_ratio_pct` reported on leaderboard + ranks by verified trades (not ghost `open_trades`)
- Atomic read-modify-write inside lock for `upsert_channel_override`, supporting independent ROI clears
- Corrupt-settings backup (`.bak`) + `fsync()` atomic writes
- Scoped `reset_current_session_stats(source_filter=...)` so clearing synthetic NEVER wipes live trades!
- Explicit `clear_pnl` support in `resolve_trade_manually`
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from backend.models_schema import UserSettings

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PROPPULSE_DATA_DIR") or ROOT / "data").expanduser().resolve()
DB_PATH = DATA_DIR / "proppulse.db"
SETTINGS_PATH = DATA_DIR / "user_settings.json"
CATALOG_PATH = ROOT / "data" / "traders_catalog.json"
NY_TZ = ZoneInfo("America/New_York")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_cme_trading_day(now_utc: datetime | None = None) -> str:
    """CME futures trading day rolls over at 18:00 America/New_York."""
    dt_ny = (now_utc or datetime.now(timezone.utc)).astimezone(NY_TZ)
    if dt_ny.hour >= 18:
        dt_ny = dt_ny + timedelta(days=1)
    return dt_ny.strftime("%Y-%m-%d")


class LocalStore:
    def __init__(self, db_path: Path = DB_PATH, settings_path: Path = SETTINGS_PATH):
        self.db_path = Path(db_path).expanduser().resolve()
        self.settings_path = Path(settings_path).expanduser().resolve()
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self._db: sqlite3.Connection = self._open_persistent_conn()
        self._write_ops: int = 0
        self._init_db()
        self.trading_day_et = current_cme_trading_day()
        self.session_id = self._start_session_run()

    @staticmethod
    def _is_verified_corruption(exc: BaseException) -> bool:
        """
        Strictly distinguish verified SQLite file corruption from transient locks,
        permissions, or I/O errors (B02). NEVER classify SQLITE_BUSY/LOCKED as corruption!
        """
        code = getattr(exc, "sqlite_errorcode", None)
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_PERM, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_IOERR):
            return False
        if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            return True
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            return False
        return any(tok in msg for tok in ("quick_check failed", "malformed", "not a database"))

    def _open_persistent_conn(self) -> sqlite3.Connection:
        def _connect() -> sqlite3.Connection:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            # Set busy_timeout FIRST so journal_mode switch respects lock wait cleanly
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn

        last_exc: Exception | None = None
        for attempt in range(2):
            conn: sqlite3.Connection | None = None
            try:
                conn = _connect()
                chk = conn.execute("PRAGMA quick_check;").fetchone()
                if chk and str(chk[0]).lower() != "ok":
                    conn.close()
                    conn = None
                    raise sqlite3.DatabaseError(f"quick_check failed: {chk[0]}")
                return conn
            except sqlite3.DatabaseError as exc:
                last_exc = exc
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if self._is_verified_corruption(exc):
                    # ONLY quarantine & recreate when SQLite explicitly confirms corruption!
                    if self.db_path.exists():
                        ts_tag = int(time.time())
                        bak = self.db_path.with_suffix(f".corrupt.{ts_tag}.db")
                        try:
                            shutil.move(str(self.db_path), str(bak))
                        except Exception:
                            pass
                        for suffix in ("-wal", "-shm"):
                            sidecar = Path(f"{self.db_path}{suffix}")
                            if sidecar.exists():
                                try:
                                    shutil.move(str(sidecar), f"{bak}{suffix}")
                                except Exception:
                                    pass
                    return _connect()
                # Transient lock/busy/permission/IO error: NEVER rename healthy DB!
                if attempt == 0:
                    time.sleep(0.15)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _maybe_checkpoint(self) -> None:
        self._write_ops += 1
        if self._write_ops % 400 == 0:
            try:
                self._db.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._db.execute("UPDATE session_runs SET ended_utc = ? WHERE session_id = ?", (utc_now_iso(), self.session_id))
                self._db.commit()
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            try:
                self._db.close()
            except Exception:
                pass

    def _init_db(self) -> None:
        with self._lock:
            conn = self._db
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_runs (
                    session_id TEXT PRIMARY KEY,
                    started_utc TEXT NOT NULL,
                    ended_utc TEXT,
                    trading_day_et TEXT
                );

                CREATE TABLE IF NOT EXISTS channel_overrides (
                    channel_id TEXT PRIMARY KEY,
                    pinned INTEGER DEFAULT 0,
                    enabled INTEGER DEFAULT 1,
                    subscribers_override INTEGER,
                    webcam_roi_json TEXT,
                    dom_roi_json TEXT,
                    asr_enabled INTEGER,
                    ocr_enabled INTEGER,
                    language_override TEXT,
                    updated_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS custom_channels (
                    channel_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS utterances (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    stream_pts_ms INTEGER DEFAULT 0,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    language TEXT DEFAULT 'en',
                    text TEXT NOT NULL,
                    instrument TEXT DEFAULT '—',
                    direction TEXT DEFAULT 'FLAT',
                    status_light TEXT DEFAULT 'yellow',
                    congruence_score INTEGER,
                    congruence_level TEXT DEFAULT '！',
                    is_trade_related INTEGER DEFAULT 0,
                    conflict_reason TEXT,
                    source_kind TEXT NOT NULL DEFAULT 'unknown',
                    speaker_source TEXT,
                    speaker_confidence REAL
                );
                CREATE INDEX IF NOT EXISTS idx_utt_ts ON utterances(timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_utt_sess_ts ON utterances(session_id, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_utt_ch ON utterances(channel_id, timestamp_utc DESC);

                CREATE TABLE IF NOT EXISTS observed_trades (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    position_size TEXT,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    opened_utc TEXT NOT NULL,
                    closed_utc TEXT,
                    outcome TEXT NOT NULL DEFAULT 'OPEN',
                    pnl_usd REAL,
                    pnl_scope TEXT DEFAULT 'trade',
                    congruence_at_entry INTEGER,
                    evidence TEXT,
                    manual_override INTEGER DEFAULT 0,
                    source_kind TEXT NOT NULL DEFAULT 'unknown',
                    trading_day_et TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_trades_sess ON observed_trades(session_id, opened_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_trades_open_pair ON observed_trades(session_id, channel_id, outcome);
                CREATE INDEX IF NOT EXISTS idx_trades_src ON observed_trades(source_kind, opened_utc DESC);

                CREATE TABLE IF NOT EXISTS tracking_judgments (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    stream_wall_utc TEXT,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    instrument TEXT DEFAULT '—',
                    status_light TEXT DEFAULT 'yellow',
                    face_detected INTEGER DEFAULT 0,
                    action_state TEXT DEFAULT '！',
                    congruence_score INTEGER,
                    congruence_level TEXT DEFAULT '！',
                    headline TEXT NOT NULL,
                    commentary TEXT NOT NULL,
                    metrics_json TEXT DEFAULT '[]',
                    is_alert INTEGER DEFAULT 0,
                    source_kind TEXT NOT NULL DEFAULT 'unknown'
                );
                CREATE INDEX IF NOT EXISTS idx_judg_ts ON tracking_judgments(timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_judg_sess_ts ON tracking_judgments(session_id, timestamp_utc DESC);

                CREATE TABLE IF NOT EXISTS trader_host_metrics (
                    session_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'unknown',
                    observed_seconds REAL DEFAULT 0,
                    congruence_sum REAL DEFAULT 0,
                    congruence_samples REAL DEFAULT 0,
                    order_clicks INTEGER DEFAULT 0,
                    contradiction_count INTEGER DEFAULT 0,
                    red_day_flagged INTEGER DEFAULT 0,
                    last_updated_utc TEXT NOT NULL,
                    PRIMARY KEY (session_id, channel_id, trader_name, source_kind)
                );

                CREATE TABLE IF NOT EXISTS observed_predictions (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    target_price REAL,
                    entry_price REAL,
                    checked_price REAL,
                    move_pts REAL,
                    move_pct REAL,
                    horizon_label TEXT,
                    quote_text TEXT NOT NULL,
                    called_utc TEXT NOT NULL,
                    checked_utc TEXT,
                    outcome TEXT NOT NULL DEFAULT 'PENDING',
                    manual_override INTEGER DEFAULT 0,
                    source_kind TEXT NOT NULL DEFAULT 'unknown',
                    trading_day_et TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_pred_sess_ts ON observed_predictions(session_id, called_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_pred_host ON observed_predictions(channel_id, trader_name, called_utc DESC);

                CREATE TABLE IF NOT EXISTS i_told_you_events (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    trader_name TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    claim_quote TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    verdict_detail TEXT NOT NULL,
                    linked_prediction_id TEXT,
                    linked_quote TEXT,
                    move_pts REAL,
                    timestamp_utc TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'unknown',
                    trading_day_et TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ity_sess_ts ON i_told_you_events(session_id, timestamp_utc DESC);
                """
            )
            # Safe additive schema migration for pre-existing DBs
            for tbl in ("utterances", "observed_trades", "tracking_judgments"):
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "source_kind" not in cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'unknown'")
                if tbl == "utterances":
                    if "speaker_source" not in cols:
                        conn.execute("ALTER TABLE utterances ADD COLUMN speaker_source TEXT")
                    if "speaker_confidence" not in cols:
                        conn.execute("ALTER TABLE utterances ADD COLUMN speaker_confidence REAL")
                if tbl == "observed_trades":
                    if "pnl_scope" not in cols:
                        conn.execute("ALTER TABLE observed_trades ADD COLUMN pnl_scope TEXT DEFAULT 'trade'")
                    if "trading_day_et" not in cols:
                        conn.execute("ALTER TABLE observed_trades ADD COLUMN trading_day_et TEXT")
                    if "entry_price" not in cols:
                        conn.execute("ALTER TABLE observed_trades ADD COLUMN entry_price REAL")
                    if "stop_loss" not in cols:
                        conn.execute("ALTER TABLE observed_trades ADD COLUMN stop_loss REAL")
                    if "take_profit" not in cols:
                        conn.execute("ALTER TABLE observed_trades ADD COLUMN take_profit REAL")
            sr_cols = {r[1] for r in conn.execute("PRAGMA table_info(session_runs)").fetchall()}
            if "trading_day_et" not in sr_cols:
                conn.execute("ALTER TABLE session_runs ADD COLUMN trading_day_et TEXT")
            ov_cols = {r[1] for r in conn.execute("PRAGMA table_info(channel_overrides)").fetchall()}
            if "asr_enabled" not in ov_cols:
                conn.execute("ALTER TABLE channel_overrides ADD COLUMN asr_enabled INTEGER")
            if "ocr_enabled" not in ov_cols:
                conn.execute("ALTER TABLE channel_overrides ADD COLUMN ocr_enabled INTEGER")
            if "language_override" not in ov_cols:
                conn.execute("ALTER TABLE channel_overrides ADD COLUMN language_override TEXT")
            conn.commit()

    def _start_session_run(self) -> str:
        sid = f"sess_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._lock:
            self._db.execute(
                "INSERT INTO session_runs (session_id, started_utc, trading_day_et) VALUES (?, ?, ?)",
                (sid, utc_now_iso(), current_cme_trading_day()),
            )
            self._db.commit()
        return sid

    def check_trading_day_rollover(self) -> bool:
        """Returns True if CME 18:00 ET trading day rolled over since last check."""
        now_day = current_cme_trading_day()
        if now_day != self.trading_day_et:
            self.trading_day_et = now_day
            return True
        return False

    # ---- Settings ----
    def load_settings(self) -> UserSettings:
        if self.settings_path.exists():
            try:
                data = json.loads(self.settings_path.read_text(encoding="utf-8"))
                # Preserve existing users' saved UI language & timezone without re-triggering first-visit locale sync!
                if isinstance(data, dict) and "locale_initialized" not in data:
                    data["locale_initialized"] = True
                # Smoothly include newly added `x` platform when user still had the exact legacy 4-platform default!
                if isinstance(data, dict) and isinstance(data.get("filter_platforms"), list):
                    fp = data["filter_platforms"]
                    if set(fp) == {"youtube", "kick", "twitch", "custom"} and "x" not in fp:
                        data["filter_platforms"] = [*fp, "x"]
                return UserSettings(**data)
            except Exception:
                # Back up corrupt settings file before falling back to defaults!
                try:
                    bak = self.settings_path.with_suffix(f".bak.{int(time.time())}.json")
                    shutil.copy2(str(self.settings_path), str(bak))
                except Exception:
                    pass
        default = UserSettings(locale_initialized=False)
        self.save_settings(default)
        return default

    def save_settings(self, settings: UserSettings) -> UserSettings:
        with self._lock:
            tmp = self.settings_path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            payload = settings.model_dump_json(indent=2)
            with tmp.open("w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            if os.name == "posix":
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    pass
            os.replace(tmp, self.settings_path)
        return settings

    # ---- Channels & Overrides ----
    def get_channel_overrides(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM channel_overrides").fetchall()
        out = {}
        for r in rows:
            keys = set(r.keys())
            raw_asr = r["asr_enabled"] if "asr_enabled" in keys else None
            raw_ocr = r["ocr_enabled"] if "ocr_enabled" in keys else None
            raw_lang = r["language_override"] if "language_override" in keys else None
            out[r["channel_id"]] = {
                "pinned": bool(r["pinned"]),
                "enabled": bool(r["enabled"]),
                "subscribers_override": r["subscribers_override"],
                "webcam_roi": json.loads(r["webcam_roi_json"]) if r["webcam_roi_json"] else None,
                "dom_roi": json.loads(r["dom_roi_json"]) if r["dom_roi_json"] else None,
                "asr_enabled": None if raw_asr is None else bool(raw_asr),
                "ocr_enabled": None if raw_ocr is None else bool(raw_ocr),
                "language_override": str(raw_lang) if raw_lang else None,
            }
        return out

    def upsert_channel_override(
        self,
        channel_id: str,
        *,
        pinned: bool | None = None,
        enabled: bool | None = None,
        subscribers_override: int | None = None,
        webcam_roi: list[float] | None = None,
        dom_roi: list[float] | None = None,
        clear_roi: bool = False,
        clear_webcam_roi: bool = False,
        clear_dom_roi: bool = False,
        asr_enabled: bool | None = None,
        ocr_enabled: bool | None = None,
        clear_asr_override: bool = False,
        clear_ocr_override: bool = False,
        language_override: str | None = None,
        clear_language_override: bool = False,
    ) -> dict[str, Any]:
        # Atomic read-modify-write strictly inside lock (no concurrent lost update!)
        with self._lock:
            row = self._db.execute("SELECT * FROM channel_overrides WHERE channel_id = ?", (channel_id,)).fetchone()
            if row:
                keys = set(row.keys())
                raw_asr = row["asr_enabled"] if "asr_enabled" in keys else None
                raw_ocr = row["ocr_enabled"] if "ocr_enabled" in keys else None
                raw_lang = row["language_override"] if "language_override" in keys else None
                existing = {
                    "pinned": bool(row["pinned"]),
                    "enabled": bool(row["enabled"]),
                    "subscribers_override": row["subscribers_override"],
                    "webcam_roi": json.loads(row["webcam_roi_json"]) if row["webcam_roi_json"] else None,
                    "dom_roi": json.loads(row["dom_roi_json"]) if row["dom_roi_json"] else None,
                    "asr_enabled": None if raw_asr is None else bool(raw_asr),
                    "ocr_enabled": None if raw_ocr is None else bool(raw_ocr),
                    "language_override": str(raw_lang) if raw_lang else None,
                }
            else:
                existing = {
                    "pinned": False,
                    "enabled": True,
                    "subscribers_override": None,
                    "webcam_roi": None,
                    "dom_roi": None,
                    "asr_enabled": None,
                    "ocr_enabled": None,
                    "language_override": None,
                }
            if pinned is not None:
                existing["pinned"] = pinned
            if enabled is not None:
                existing["enabled"] = enabled
            if subscribers_override is not None:
                existing["subscribers_override"] = subscribers_override
            if clear_roi or clear_webcam_roi:
                existing["webcam_roi"] = None
            elif webcam_roi is not None:
                existing["webcam_roi"] = webcam_roi
            if clear_roi or clear_dom_roi:
                existing["dom_roi"] = None
            elif dom_roi is not None:
                existing["dom_roi"] = dom_roi
            if clear_asr_override:
                existing["asr_enabled"] = None
            elif asr_enabled is not None:
                existing["asr_enabled"] = bool(asr_enabled)
            if clear_ocr_override:
                existing["ocr_enabled"] = None
            elif ocr_enabled is not None:
                existing["ocr_enabled"] = bool(ocr_enabled)
            if clear_language_override:
                existing["language_override"] = None
            elif language_override is not None:
                existing["language_override"] = str(language_override)

            self._db.execute(
                """
                INSERT INTO channel_overrides
                    (channel_id, pinned, enabled, subscribers_override, webcam_roi_json, dom_roi_json, asr_enabled, ocr_enabled, language_override, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    pinned=excluded.pinned,
                    enabled=excluded.enabled,
                    subscribers_override=excluded.subscribers_override,
                    webcam_roi_json=excluded.webcam_roi_json,
                    dom_roi_json=excluded.dom_roi_json,
                    asr_enabled=excluded.asr_enabled,
                    ocr_enabled=excluded.ocr_enabled,
                    language_override=excluded.language_override,
                    updated_utc=excluded.updated_utc
                """,
                (
                    channel_id,
                    int(existing["pinned"]),
                    int(existing["enabled"]),
                    existing["subscribers_override"],
                    json.dumps(existing["webcam_roi"]) if existing["webcam_roi"] else None,
                    json.dumps(existing["dom_roi"]) if existing["dom_roi"] else None,
                    None if existing["asr_enabled"] is None else int(existing["asr_enabled"]),
                    None if existing["ocr_enabled"] is None else int(existing["ocr_enabled"]),
                    existing["language_override"],
                    utc_now_iso(),
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return existing

    def list_custom_channels(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT payload_json FROM custom_channels ORDER BY created_utc DESC").fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def add_custom_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO custom_channels (channel_id, payload_json, created_utc) VALUES (?, ?, ?)",
                (channel["id"], json.dumps(channel, ensure_ascii=False), utc_now_iso()),
            )
            self._db.commit()
        return channel

    def delete_custom_channel(self, channel_id: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM custom_channels WHERE channel_id = ?", (channel_id,))
            self._db.execute("DELETE FROM channel_overrides WHERE channel_id = ?", (channel_id,))
            self._db.commit()
            return cur.rowcount > 0

    # ---- Unified Speech Feed ----
    def add_utterance(self, item: dict[str, Any]) -> dict[str, Any]:
        uid = item.get("id") or f"utt_{uuid.uuid4().hex[:10]}"
        ts = item.get("timestamp_utc") or utc_now_iso()
        rec = {
            "id": uid,
            "session_id": self.session_id,
            "timestamp_utc": ts,
            "stream_pts_ms": int(item.get("stream_pts_ms", 0)),
            "channel_id": item["channel_id"],
            "trader_name": item["trader_name"],
            "language": item.get("language", "en"),
            "text": item["text"],
            "instrument": item.get("instrument", "—"),
            "direction": item.get("direction", "FLAT"),
            "status_light": item.get("status_light", "yellow"),
            "congruence_score": item.get("congruence_score"),
            "congruence_level": item.get("congruence_level", "！"),
            "is_trade_related": bool(item.get("is_trade_related", False)),
            "conflict_reason": item.get("conflict_reason"),
            "source_kind": item.get("source_kind", "unknown"),
            "speaker_source": item.get("speaker_source"),
            "speaker_confidence": item.get("speaker_confidence"),
        }
        with self._lock:
            self._db.execute(
                """
                INSERT INTO utterances
                    (id, session_id, timestamp_utc, stream_pts_ms, channel_id, trader_name, language,
                     text, instrument, direction, status_light, congruence_score, congruence_level,
                     is_trade_related, conflict_reason, source_kind, speaker_source, speaker_confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["id"], rec["session_id"], rec["timestamp_utc"], rec["stream_pts_ms"],
                    rec["channel_id"], rec["trader_name"], rec["language"], rec["text"],
                    rec["instrument"], rec["direction"], rec["status_light"], rec["congruence_score"],
                    rec["congruence_level"], int(rec["is_trade_related"]), rec["conflict_reason"],
                    rec["source_kind"], rec["speaker_source"], rec["speaker_confidence"],
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return rec

    def get_utterances(
        self,
        *,
        limit: int = 150,
        channel_id: str | None = None,
        instrument: str | None = None,
        trade_only: bool = False,
        conflicts_only: bool = False,
        current_session_only: bool = True,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        clauses = []
        params: list[Any] = []
        if current_session_only:
            clauses.append("session_id = ?")
            params.append(self.session_id)
        if channel_id:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        if instrument:
            clauses.append("instrument = ?")
            params.append(instrument)
        if trade_only:
            clauses.append("is_trade_related = 1")
        if conflicts_only:
            clauses.append("(conflict_reason IS NOT NULL OR congruence_level = '！' OR congruence_level = 'LOW')")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM utterances {where} ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [{**dict(r), "is_trade_related": bool(r["is_trade_related"])} for r in rows]

    # ---- Live AI Tracking Judgment Commentary Log ----
    def add_judgment(self, item: dict[str, Any]) -> dict[str, Any]:
        jid = item.get("id") or f"jdg_{uuid.uuid4().hex[:10]}"
        ts = item.get("timestamp_utc") or utc_now_iso()
        rec = {
            "id": jid,
            "session_id": self.session_id,
            "timestamp_utc": ts,
            "stream_wall_utc": item.get("stream_wall_utc") or ts,
            "channel_id": item["channel_id"],
            "trader_name": item["trader_name"],
            "instrument": item.get("instrument", "—"),
            "status_light": item.get("status_light", "yellow"),
            "face_detected": bool(item.get("face_detected", False)),
            "action_state": item.get("action_state", "！"),
            "congruence_score": item.get("congruence_score"),
            "congruence_level": item.get("congruence_level", "！"),
            "headline": item["headline"],
            "commentary": item["commentary"],
            "metrics": item.get("metrics") or [],
            "is_alert": bool(item.get("is_alert", False)),
            "source_kind": item.get("source_kind", "unknown"),
        }
        with self._lock:
            self._db.execute(
                """
                INSERT INTO tracking_judgments
                    (id, session_id, timestamp_utc, stream_wall_utc, channel_id, trader_name, instrument,
                     status_light, face_detected, action_state, congruence_score, congruence_level,
                     headline, commentary, metrics_json, is_alert, source_kind)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["id"], rec["session_id"], rec["timestamp_utc"], rec["stream_wall_utc"],
                    rec["channel_id"], rec["trader_name"], rec["instrument"], rec["status_light"],
                    int(rec["face_detected"]), rec["action_state"], rec["congruence_score"],
                    rec["congruence_level"], rec["headline"], rec["commentary"],
                    json.dumps(rec["metrics"], ensure_ascii=False), int(rec["is_alert"]),
                    rec["source_kind"],
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return rec

    def get_judgments(
        self,
        *,
        limit: int = 120,
        channel_id: str | None = None,
        alerts_only: bool = False,
        current_session_only: bool = True,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        clauses = []
        params: list[Any] = []
        if current_session_only:
            clauses.append("session_id = ?")
            params.append(self.session_id)
        if channel_id:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        if alerts_only:
            clauses.append("is_alert = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM tracking_judgments {where} ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["face_detected"] = bool(d["face_detected"])
            d["is_alert"] = bool(d["is_alert"])
            d["metrics"] = json.loads(d.pop("metrics_json") or "[]")
            out.append(d)
        return out

    # ---- Session-Only Observed Performance Scorecard (strict source_kind & per-host isolation) ----
    def record_observed_tick(
        self,
        channel_id: str,
        trader_name: str,
        delta_s: float,
        congruence_score: int | None = None,
        order_click_inc: int = 0,
        contradiction_inc: int = 0,
        red_day: bool = False,
        source_kind: str = "unknown",
    ) -> None:
        now_iso = utc_now_iso()
        eff_dt = max(0.0, float(delta_s))
        # Time-weighted congruence accumulation (avoids 0.2s ticks skewing equal with 14s ticks!)
        w_sample = max(0.5, eff_dt) if congruence_score is not None and eff_dt > 0 else (1.0 if congruence_score is not None else 0.0)
        with self._lock:
            self._db.execute(
                """
                INSERT INTO trader_host_metrics
                    (session_id, channel_id, trader_name, source_kind, observed_seconds, congruence_sum,
                     congruence_samples, order_clicks, contradiction_count, red_day_flagged, last_updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, channel_id, trader_name, source_kind) DO UPDATE SET
                    observed_seconds=observed_seconds + excluded.observed_seconds,
                    congruence_sum=congruence_sum + excluded.congruence_sum,
                    congruence_samples=congruence_samples + excluded.congruence_samples,
                    order_clicks=order_clicks + excluded.order_clicks,
                    contradiction_count=contradiction_count + excluded.contradiction_count,
                    red_day_flagged=MAX(red_day_flagged, excluded.red_day_flagged),
                    last_updated_utc=excluded.last_updated_utc
                """,
                (
                    self.session_id,
                    channel_id,
                    trader_name,
                    source_kind,
                    eff_dt,
                    float(congruence_score) * w_sample if congruence_score is not None else 0.0,
                    w_sample,
                    order_click_inc,
                    contradiction_inc,
                    1 if red_day else 0,
                    now_iso,
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()

    def open_observed_trade(
        self,
        channel_id: str,
        trader_name: str,
        instrument: str,
        direction: str,
        position_size: str | None = None,
        congruence_at_entry: int | None = None,
        evidence: str = "",
        source_kind: str = "unknown",
        entry_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> dict[str, Any]:
        tid = f"trd_{uuid.uuid4().hex[:10]}"
        opened = utc_now_iso()
        tday = current_cme_trading_day()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO observed_trades
                    (id, session_id, channel_id, trader_name, instrument, direction,
                     position_size, entry_price, stop_loss, take_profit,
                     opened_utc, outcome, pnl_scope, congruence_at_entry, evidence, source_kind, trading_day_et)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 'trade', ?, ?, ?, ?)
                """,
                (
                    tid, self.session_id, channel_id, trader_name, instrument, direction,
                    position_size, entry_price, stop_loss, take_profit,
                    opened, congruence_at_entry, evidence, source_kind, tday,
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return {
            "id": tid, "channel_id": channel_id, "trader_name": trader_name,
            "instrument": instrument, "direction": direction, "position_size": position_size,
            "entry_price": entry_price, "stop_loss": stop_loss, "take_profit": take_profit,
            "opened_utc": opened, "outcome": "OPEN", "source_kind": source_kind, "trading_day_et": tday,
        }

    def update_open_trade_levels(
        self,
        trade_id: str,
        *,
        entry_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        position_size: str | None = None,
    ) -> None:
        if not trade_id:
            return
        with self._lock:
            self._db.execute(
                """
                UPDATE observed_trades
                SET entry_price = COALESCE(?, entry_price),
                    stop_loss = COALESCE(?, stop_loss),
                    take_profit = COALESCE(?, take_profit),
                    position_size = COALESCE(?, position_size)
                WHERE id = ? AND outcome = 'OPEN'
                """,
                (entry_price, stop_loss, take_profit, position_size, trade_id),
            )
            self._db.commit()
            self._maybe_checkpoint()

    def get_open_trades_for_channel(
        self,
        channel_id: str,
        *,
        trader_name: str | None = None,
        instrument: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["session_id = ?", "channel_id = ?", "outcome = 'OPEN'"]
        params: list[Any] = [self.session_id, channel_id]
        if trader_name:
            clauses.append("trader_name = ?")
            params.append(trader_name)
        if instrument and instrument not in ("—", "！", ""):
            clauses.append("instrument = ?")
            params.append(instrument)
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM observed_trades WHERE {' AND '.join(clauses)} ORDER BY opened_utc DESC",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def close_open_trade_for_channel(
        self,
        channel_id: str,
        outcome: str,
        pnl_usd: float | None = None,
        evidence_append: str = "",
        instrument: str | None = None,
        trader_name: str | None = None,
        trade_id: str | None = None,
        pnl_scope: str = "trade",
    ) -> dict[str, Any] | None:
        """
        Safely pair a close event to its exact open trade by trade_id or (channel_id, trader_name, instrument).
        - NEVER closes a different instrument's open trade!
        - Flags ambiguous multi-open trades without guessing AND without unbounded note duplication.
        """
        with self._lock:
            if trade_id:
                rows = self._db.execute(
                    "SELECT * FROM observed_trades WHERE id = ? AND outcome = 'OPEN'",
                    (trade_id,),
                ).fetchall()
            else:
                clauses = ["session_id = ?", "channel_id = ?", "outcome = 'OPEN'"]
                params: list[Any] = [self.session_id, channel_id]
                if trader_name:
                    clauses.append("trader_name = ?")
                    params.append(trader_name)
                if instrument and instrument not in ("—", "！", ""):
                    clauses.append("instrument = ?")
                    params.append(instrument)
                rows = self._db.execute(
                    f"SELECT * FROM observed_trades WHERE {' AND '.join(clauses)} ORDER BY opened_utc DESC",
                    params,
                ).fetchall()

            if not rows:
                return None

            if len(rows) > 1:
                ids = [r["id"] for r in rows]
                note = f"！多筆未平倉({','.join(r['instrument'] for r in rows)})無法唯一配對: {evidence_append[:80]}"
                for r in rows:
                    ev_existing = r["evidence"] or ""
                    if "無法唯一配對" not in ev_existing:
                        new_ev = f"{ev_existing} | {note}".strip(" |")[:500]
                        self._db.execute("UPDATE observed_trades SET evidence = ? WHERE id = ?", (new_ev, r["id"]))
                self._db.commit()
                return {"ambiguous": True, "candidate_ids": ids, "outcome": "！", "reason": note}

            row = rows[0]
            new_ev = f"{row['evidence'] or ''} | {evidence_append}".strip(" |")[:500]
            closed = utc_now_iso()
            self._db.execute(
                "UPDATE observed_trades SET outcome = ?, pnl_usd = COALESCE(?, pnl_usd), pnl_scope = ?, closed_utc = ?, evidence = ? WHERE id = ?",
                (outcome, pnl_usd, pnl_scope, closed, new_ev, row["id"]),
            )
            self._db.commit()
            self._maybe_checkpoint()
            return {**dict(row), "outcome": outcome, "pnl_usd": pnl_usd, "pnl_scope": pnl_scope, "closed_utc": closed, "evidence": new_ev}

    def close_all_open_for_host_handoff(self, channel_id: str, prev_trader_name: str) -> int:
        """Close outgoing host's open trades cleanly as `！ (主持交接)` so they never become permanent orphans."""
        with self._lock:
            cur = self._db.execute(
                """
                UPDATE observed_trades
                SET outcome = '！', closed_utc = ?,
                    evidence = TRIM(COALESCE(evidence, '') || ' | 主持交接自動結算待核', ' |')
                WHERE session_id = ? AND channel_id = ? AND trader_name = ? AND outcome = 'OPEN'
                """,
                (utc_now_iso(), self.session_id, channel_id, prev_trader_name),
            )
            self._db.commit()
            return cur.rowcount

    def resolve_trade_manually(
        self,
        trade_id: str,
        outcome: str,
        pnl_usd: float | None = None,
        note: str | None = None,
        clear_pnl: bool = False,
    ) -> bool:
        with self._lock:
            row = self._db.execute("SELECT evidence FROM observed_trades WHERE id = ?", (trade_id,)).fetchone()
            if not row:
                return False
            ev = row["evidence"] or ""
            if note:
                ev = f"{ev} | [手動] {note}".strip(" |")[:500]
            if clear_pnl:
                self._db.execute(
                    "UPDATE observed_trades SET outcome = ?, pnl_usd = NULL, pnl_scope = 'trade', closed_utc = COALESCE(closed_utc, ?), evidence = ?, manual_override = 1 WHERE id = ?",
                    (outcome, utc_now_iso(), ev, trade_id),
                )
            else:
                self._db.execute(
                    "UPDATE observed_trades SET outcome = ?, pnl_usd = COALESCE(?, pnl_usd), pnl_scope = 'trade', closed_utc = COALESCE(closed_utc, ?), evidence = ?, manual_override = 1 WHERE id = ?",
                    (outcome, pnl_usd, utc_now_iso(), ev, trade_id),
                )
            self._db.commit()
            return True

    def get_scorecard(
        self,
        scope: str = "session",
        source_filter: str = "live",
        trades_limit: int = 100,
        trades_offset: int = 0,
    ) -> dict[str, Any]:
        """
        Return observed performance stats strictly from tool-active sessions.
        - Full SQL aggregation with ZERO 200-row truncation!
        - Only sums `pnl_usd` where `COALESCE(pnl_scope, 'trade') = 'trade'` (prevents double-summing cumulative day PnL!)
        - Reports `unresolved_ratio_pct` to prevent survivorship bias (1 WIN + 10 `！` != trustworthy 100% WR!)
        - Ranks by verified decided trades & observed time (never rewards leaked ghost `open_trades`!)
        """
        trades_limit = max(10, min(200, int(trades_limit)))
        trades_offset = max(0, int(trades_offset))
        clauses: list[str] = []
        params: list[Any] = []
        if scope == "session":
            clauses.append("session_id = ?")
            params.append(self.session_id)
        if source_filter and source_filter != "all":
            clauses.append("source_kind = ?")
            params.append(source_filter)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            metrics_rows = self._db.execute(
                f"""
                SELECT channel_id, trader_name, source_kind,
                       SUM(observed_seconds) AS observed_seconds,
                       SUM(congruence_sum) AS congruence_sum,
                       SUM(congruence_samples) AS congruence_samples,
                       SUM(order_clicks) AS order_clicks,
                       SUM(contradiction_count) AS contradiction_count,
                       MAX(red_day_flagged) AS red_day_flagged
                FROM trader_host_metrics {where}
                GROUP BY channel_id, trader_name, source_kind
                """,
                params,
            ).fetchall()

            agg_trade_rows = self._db.execute(
                f"""
                SELECT channel_id, trader_name, source_kind,
                       SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) AS wins,
                       SUM(CASE WHEN outcome = 'LOSS' THEN 1 ELSE 0 END) AS losses,
                       SUM(CASE WHEN outcome = 'BREAKEVEN' THEN 1 ELSE 0 END) AS breakeven,
                       SUM(CASE WHEN outcome = 'OPEN' THEN 1 ELSE 0 END) AS open_trades,
                       SUM(CASE WHEN outcome NOT IN ('WIN', 'LOSS', 'BREAKEVEN', 'OPEN') THEN 1 ELSE 0 END) AS unresolved,
                       SUM(CASE WHEN pnl_usd IS NOT NULL AND COALESCE(pnl_scope, 'trade') = 'trade' THEN pnl_usd ELSE 0.0 END) AS observed_pnl_usd,
                       SUM(CASE WHEN pnl_usd IS NOT NULL AND COALESCE(pnl_scope, 'trade') = 'trade' THEN 1 ELSE 0 END) AS pnl_known_count,
                       COUNT(*) AS total_trades
                FROM observed_trades {where}
                GROUP BY channel_id, trader_name, source_kind
                """,
                params,
            ).fetchall()

            recent_rows = self._db.execute(
                f"SELECT * FROM observed_trades {where} ORDER BY opened_utc DESC LIMIT ? OFFSET ?",
                [*params, trades_limit, trades_offset],
            ).fetchall()

            total_matching_trades = self._db.execute(
                f"SELECT COUNT(*) FROM observed_trades {where}",
                params,
            ).fetchone()[0]

        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in metrics_rows:
            k = (r["channel_id"], r["trader_name"], r["source_kind"])
            samples = float(r["congruence_samples"] or 0.0)
            avg_cong = round(float(r["congruence_sum"]) / samples, 1) if samples > 0 else None
            by_key[k] = {
                "channel_id": r["channel_id"],
                "trader_name": r["trader_name"],
                "source_kind": r["source_kind"],
                "observed_minutes": round(float(r["observed_seconds"]) / 60.0, 1),
                "observed_seconds": round(float(r["observed_seconds"]), 1),
                "avg_congruence": avg_cong,
                "order_clicks": int(r["order_clicks"]),
                "contradictions": int(r["contradiction_count"]),
                "red_day_flagged": bool(r["red_day_flagged"]),
                "wins": 0,
                "losses": 0,
                "breakeven": 0,
                "unresolved": 0,
                "open_trades": 0,
                "total_trades": 0,
                "observed_pnl_usd": 0.0,
                "pnl_known_count": 0,
                "win_rate_pct": None,
                "unresolved_ratio_pct": 0.0,
            }

        for r in agg_trade_rows:
            k = (r["channel_id"], r["trader_name"], r["source_kind"])
            if k not in by_key:
                by_key[k] = {
                    "channel_id": r["channel_id"],
                    "trader_name": r["trader_name"],
                    "source_kind": r["source_kind"],
                    "observed_minutes": 0.0,
                    "observed_seconds": 0.0,
                    "avg_congruence": None,
                    "order_clicks": 0,
                    "contradictions": 0,
                    "red_day_flagged": False,
                    "wins": 0,
                    "losses": 0,
                    "breakeven": 0,
                    "unresolved": 0,
                    "open_trades": 0,
                    "total_trades": 0,
                    "observed_pnl_usd": 0.0,
                    "pnl_known_count": 0,
                    "win_rate_pct": None,
                    "unresolved_ratio_pct": 0.0,
                }
            st = by_key[k]
            st["wins"] = int(r["wins"] or 0)
            st["losses"] = int(r["losses"] or 0)
            st["breakeven"] = int(r["breakeven"] or 0)
            st["open_trades"] = int(r["open_trades"] or 0)
            st["unresolved"] = int(r["unresolved"] or 0)
            st["total_trades"] = int(r["total_trades"] or 0)
            st["observed_pnl_usd"] = round(float(r["observed_pnl_usd"] or 0.0), 2)
            st["pnl_known_count"] = int(r["pnl_known_count"] or 0)

        leaderboard = []
        for st in by_key.values():
            decided = st["wins"] + st["losses"]
            st["win_rate_pct"] = round(st["wins"] / decided * 100.0, 1) if decided > 0 else None
            closed_total = decided + st["breakeven"] + st["unresolved"]
            st["unresolved_ratio_pct"] = round(st["unresolved"] / closed_total * 100.0, 1) if closed_total > 0 else 0.0
            leaderboard.append(st)

        # Rank by verified decided trades & observed duration (never let leaked ghost `open_trades` dominate #1!)
        leaderboard.sort(key=lambda x: (-(x["wins"] + x["losses"]), -x["observed_seconds"]))
        return {
            "session_id": self.session_id,
            "trading_day_et": self.trading_day_et,
            "scope": scope,
            "source_filter": source_filter,
            "total_trades_count": int(total_matching_trades),
            "trades_offset": trades_offset,
            "trades_limit": trades_limit,
            "disclaimer": "本次觀察紀錄僅反映本工具開啟期間依畫面/語音標記之事件，不等於經核實戶口真實績效；來源已嚴格隔離（live / replay / synthetic），累計日盈虧不重複加總，盈虧未明標記「！」不計入勝率並獨立揭示未知率。",
            "leaderboard": leaderboard,
            "recent_trades": [dict(t) for t in recent_rows],
        }

    def record_prediction(
        self,
        *,
        channel_id: str,
        trader_name: str,
        instrument: str,
        direction: str,
        target_price: float | None,
        entry_price: float | None,
        quote_text: str,
        source_kind: str = "unknown",
    ) -> dict[str, Any]:
        pid = f"pr_{uuid.uuid4().hex[:12]}"
        ts = utc_now_iso()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO observed_predictions
                (id, session_id, channel_id, trader_name, instrument, direction, target_price,
                 entry_price, quote_text, called_utc, outcome, source_kind, trading_day_et)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    pid, self.session_id, channel_id, trader_name, instrument, direction,
                    target_price, entry_price, quote_text[:300], ts, source_kind, self.trading_day_et,
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return {
            "id": pid,
            "channel_id": channel_id,
            "trader_name": trader_name,
            "instrument": instrument,
            "direction": direction,
            "target_price": target_price,
            "entry_price": entry_price,
            "quote_text": quote_text[:300],
            "called_utc": ts,
            "outcome": "PENDING",
            "source_kind": source_kind,
        }

    def update_prediction_grade(
        self,
        pred_id: str,
        outcome: str,
        checked_price: float | None,
        move_pts: float | None,
        move_pct: float | None,
        horizon_label: str = "15m",
        manual_override: bool = False,
    ) -> None:
        ts = utc_now_iso()
        with self._lock:
            self._db.execute(
                """
                UPDATE observed_predictions
                SET outcome = ?, checked_price = COALESCE(?, checked_price),
                    move_pts = COALESCE(?, move_pts), move_pct = COALESCE(?, move_pct),
                    horizon_label = ?, checked_utc = ?,
                    manual_override = CASE WHEN ? THEN 1 ELSE manual_override END
                WHERE id = ?
                """,
                (outcome, checked_price, move_pts, move_pct, horizon_label, ts, 1 if manual_override else 0, pred_id),
            )
            self._db.commit()
            self._maybe_checkpoint()

    def get_pending_predictions(self, source_kind: str = "live", limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT * FROM observed_predictions
                WHERE outcome = 'PENDING' AND source_kind = ?
                ORDER BY called_utc ASC LIMIT ?
                """,
                (source_kind, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_recent_predictions_for_host(
        self,
        *,
        channel_id: str,
        trader_name: str,
        source_kind: str,
        instrument: str | None = None,
        window_minutes: int = 60,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=window_minutes)).isoformat()
        clauses = ["channel_id = ?", "trader_name = ?", "source_kind = ?", "called_utc >= ?"]
        params: list[Any] = [channel_id, trader_name, source_kind, cutoff]
        if instrument and instrument not in ("—", "！", ""):
            clauses.append("instrument = ?")
            params.append(instrument)
        with self._lock:
            rows = self._db.execute(
                f"""
                SELECT * FROM observed_predictions
                WHERE {' AND '.join(clauses)}
                ORDER BY called_utc DESC LIMIT ?
                """,
                [*params, max(1, int(limit))],
            ).fetchall()
        return [dict(r) for r in rows]

    def _query_scoped_rows(
        self,
        table: str,
        ts_col: str,
        allowed_pairs: list[tuple[str, str]],
        since_utc: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        Strict SQL-level filtering by exact (channel_id, source_kind) pairs & timestamp BEFORE LIMIT (H12 + M08).
        Never mixes stopped Demo/replay into live queries, and other channels can never evict target channel rows!
        """
        if not allowed_pairs:
            return []
        pair_sql = " OR ".join("(channel_id = ? AND source_kind = ?)" for _ in allowed_pairs)
        params: list[Any] = [self.session_id, since_utc]
        for cid, sk in allowed_pairs:
            params.extend([cid, sk])
        params.append(max(1, min(500, int(limit))))
        sql = (
            f"SELECT * FROM {table} "
            f"WHERE session_id = ? AND {ts_col} >= ? AND ({pair_sql}) "
            f"ORDER BY {ts_col} DESC LIMIT ?"
        )
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_utterances_for_scope(
        self,
        allowed_pairs: list[tuple[str, str]],
        since_utc: str,
        limit: int = 160,
    ) -> list[dict[str, Any]]:
        rows = self._query_scoped_rows("utterances", "timestamp_utc", allowed_pairs, since_utc, limit)
        for r in rows:
            r["is_trade_related"] = bool(r.get("is_trade_related"))
        return rows

    def get_judgments_for_scope(
        self,
        allowed_pairs: list[tuple[str, str]],
        since_utc: str,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        rows = self._query_scoped_rows("tracking_judgments", "timestamp_utc", allowed_pairs, since_utc, limit)
        for r in rows:
            r["face_detected"] = bool(r.get("face_detected"))
            r["is_alert"] = bool(r.get("is_alert"))
            r["metrics"] = json.loads(r.pop("metrics_json", None) or "[]")
        return rows

    def get_predictions_for_scope(
        self,
        allowed_pairs: list[tuple[str, str]],
        since_utc: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        return self._query_scoped_rows("observed_predictions", "called_utc", allowed_pairs, since_utc, limit)

    def get_i_told_you_for_scope(
        self,
        allowed_pairs: list[tuple[str, str]],
        since_utc: str,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        return self._query_scoped_rows("i_told_you_events", "timestamp_utc", allowed_pairs, since_utc, limit)

    def record_i_told_you_event(
        self,
        *,
        channel_id: str,
        trader_name: str,
        instrument: str,
        claim_quote: str,
        verdict: str,
        verdict_detail: str,
        linked_prediction_id: str | None,
        linked_quote: str | None,
        move_pts: float | None,
        source_kind: str = "unknown",
    ) -> dict[str, Any]:
        eid = f"ity_{uuid.uuid4().hex[:12]}"
        ts = utc_now_iso()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO i_told_you_events
                (id, session_id, channel_id, trader_name, instrument, claim_quote, verdict,
                 verdict_detail, linked_prediction_id, linked_quote, move_pts, timestamp_utc,
                 source_kind, trading_day_et)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid, self.session_id, channel_id, trader_name, instrument, claim_quote[:300],
                    verdict, verdict_detail[:300], linked_prediction_id,
                    (linked_quote[:240] if linked_quote else None), move_pts, ts,
                    source_kind, self.trading_day_et,
                ),
            )
            self._db.commit()
            self._maybe_checkpoint()
        return {
            "id": eid,
            "channel_id": channel_id,
            "trader_name": trader_name,
            "instrument": instrument,
            "claim_quote": claim_quote[:300],
            "verdict": verdict,
            "verdict_detail": verdict_detail[:300],
            "linked_prediction_id": linked_prediction_id,
            "linked_quote": linked_quote[:240] if linked_quote else None,
            "move_pts": move_pts,
            "timestamp_utc": ts,
            "source_kind": source_kind,
        }

    def get_oracle_leaderboard(
        self,
        scope: str = "session",
        source_filter: str = "live",
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Full-scope SQL aggregation of pre-move prediction accuracy & 'I Told You' fact-check verdicts."""
        clauses: list[str] = []
        params: list[Any] = []
        if scope == "session":
            clauses.append("session_id = ?")
            params.append(self.session_id)
        if source_filter and source_filter != "all":
            clauses.append("source_kind = ?")
            params.append(source_filter)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            pred_agg = self._db.execute(
                f"""
                SELECT channel_id, trader_name, source_kind,
                       SUM(CASE WHEN outcome = 'HIT' THEN 1 ELSE 0 END) AS hits,
                       SUM(CASE WHEN outcome = 'MISS' THEN 1 ELSE 0 END) AS misses,
                       SUM(CASE WHEN outcome = 'FLAT' THEN 1 ELSE 0 END) AS flats,
                       SUM(CASE WHEN outcome = 'PENDING' THEN 1 ELSE 0 END) AS pending,
                       SUM(CASE WHEN outcome = '！' THEN 1 ELSE 0 END) AS uncertain,
                       COUNT(*) AS total_calls,
                       AVG(CASE WHEN move_pct IS NOT NULL THEN move_pct END) AS avg_move_pct
                FROM observed_predictions {where}
                GROUP BY channel_id, trader_name, source_kind
                """,
                params,
            ).fetchall()

            ity_agg = self._db.execute(
                f"""
                SELECT channel_id, trader_name, source_kind,
                       SUM(CASE WHEN verdict = 'VERIFIED_ORACLE' THEN 1 ELSE 0 END) AS verified_ity,
                       SUM(CASE WHEN verdict = 'UNVERIFIED_BRAG' THEN 1 ELSE 0 END) AS hindsight_brags,
                       SUM(CASE WHEN verdict IN ('FLIP_CAUGHT', 'WRONG_CALL_BRAG') THEN 1 ELSE 0 END) AS flip_caught,
                       COUNT(*) AS total_ity
                FROM i_told_you_events {where}
                GROUP BY channel_id, trader_name, source_kind
                """,
                params,
            ).fetchall()

            recent_preds = self._db.execute(
                f"SELECT * FROM observed_predictions {where} ORDER BY called_utc DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

            recent_ity = self._db.execute(
                f"SELECT * FROM i_told_you_events {where} ORDER BY timestamp_utc DESC LIMIT 60",
                params,
            ).fetchall()

        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        def _blank(cid: str, name: str, sk: str) -> dict[str, Any]:
            return {
                "channel_id": cid,
                "trader_name": name,
                "source_kind": sk,
                "hits": 0,
                "misses": 0,
                "flats": 0,
                "pending": 0,
                "uncertain": 0,
                "total_calls": 0,
                "hit_rate_pct": None,
                "avg_move_pct": None,
                "verified_i_told_you": 0,
                "hindsight_brags": 0,
                "flip_caught": 0,
                "total_i_told_you": 0,
            }

        for r in pred_agg:
            k = (r["channel_id"], r["trader_name"], r["source_kind"])
            st = by_key.setdefault(k, _blank(*k))
            st["hits"] = int(r["hits"] or 0)
            st["misses"] = int(r["misses"] or 0)
            st["flats"] = int(r["flats"] or 0)
            st["pending"] = int(r["pending"] or 0)
            st["uncertain"] = int(r["uncertain"] or 0)
            st["total_calls"] = int(r["total_calls"] or 0)
            decided = st["hits"] + st["misses"]
            st["hit_rate_pct"] = round(st["hits"] / decided * 100.0, 1) if decided > 0 else None
            st["avg_move_pct"] = round(float(r["avg_move_pct"]), 3) if r["avg_move_pct"] is not None else None

        for r in ity_agg:
            k = (r["channel_id"], r["trader_name"], r["source_kind"])
            st = by_key.setdefault(k, _blank(*k))
            st["verified_i_told_you"] = int(r["verified_ity"] or 0)
            st["hindsight_brags"] = int(r["hindsight_brags"] or 0)
            st["flip_caught"] = int(r["flip_caught"] or 0)
            st["total_i_told_you"] = int(r["total_ity"] or 0)

        board = list(by_key.values())
        board.sort(key=lambda x: (-(x["hits"] + x["misses"]), -(x["hit_rate_pct"] or -1.0), -x["verified_i_told_you"]))
        return {
            "session_id": self.session_id,
            "trading_day_et": self.trading_day_et,
            "scope": scope,
            "source_filter": source_filter,
            "leaderboard": board,
            "recent_predictions": [dict(r) for r in recent_preds],
            "recent_i_told_you": [dict(r) for r in recent_ity],
        }

    def reset_current_session_stats(self, source_filter: str = "all") -> None:
        with self._lock:
            for tbl in (
                "observed_trades",
                "trader_host_metrics",
                "utterances",
                "tracking_judgments",
                "observed_predictions",
                "i_told_you_events",
            ):
                if source_filter and source_filter != "all":
                    self._db.execute(
                        f"DELETE FROM {tbl} WHERE session_id = ? AND source_kind = ?",
                        (self.session_id, source_filter),
                    )
                else:
                    self._db.execute(f"DELETE FROM {tbl} WHERE session_id = ?", (self.session_id,))
            self._db.commit()
            try:
                self._db.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
