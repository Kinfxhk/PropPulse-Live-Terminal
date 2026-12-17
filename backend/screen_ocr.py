r"""
Cross-platform Screen Chart / DOM / PnL OCR & Visual Trade-Badge Detector.
Hardened Phase-1 implementation:
- Thread-safe shared RapidOCR / Tesseract / macOS Vision invocation
- Windows-safe TemporaryDirectory (no NamedTemporaryFile file-lock PermissionError)
- Dynamic uppercase TICKER_PATTERN synced from `data/instruments_dict.json` (4-digit years, full CFD/FX/Futures)
- Scans top strip, DOM ROI, AND bottom position bar (TopstepX / TradingView / MT5)
- Anti-watchlist / anti-marquee guard on BOTH top strip and DOM ROI
- Strict PNL_PATTERN with `(?!\d)` boundary, `$-450.00`, bare `Day P&L: -450`, `( $450 )`,
  multi-currency (`$`, `€`, `£`, `R$`), explicit Balance/Equity/Threshold/$50K exclusion,
  and simultaneous `day_realized_pnl` + `unrealized_pnl` extraction
- Position parser excluding order-ticket `QTY`/`SIZE` presets, supporting NinjaTrader/MT5/TopstepX,
  handling `POS: 0` -> `FLAT`, red/green pill HSV color disambiguation, and `SIM101`/`PRACTICE`/`REPLAY` detection
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.chart_vision_engine import analyze_chart_geometry, parse_chart_trade_fields

ROOT = Path(__file__).resolve().parent.parent
INSTRUMENTS_JSON = ROOT / "data" / "instruments_dict.json"


def _build_ticker_pattern() -> re.Pattern[str]:
    """Dynamically build an UPPERCASE-only ticker regex from `instruments_dict.json`."""
    tokens: list[str] = []
    if INSTRUMENTS_JSON.exists():
        try:
            data = json.loads(INSTRUMENTS_JSON.read_text(encoding="utf-8"))
            for item in data.get("instruments", []):
                for v in item.get("variants", []):
                    v_clean = str(v).strip().upper()
                    if not v_clean or v_clean in ("GOLD", "IND", "DOL", "DX", "MET"):
                        continue
                    if "/" in v_clean:
                        a, b = v_clean.split("/", 1)
                        tokens.append(f"{re.escape(a)}/?{re.escape(b)}")
                    elif v_clean in ("NQ", "MNQ", "ES", "MES", "YM", "MYM", "RTY", "M2K",
                                     "GC", "MGC", "SI", "SIL", "HG", "MHG", "CL", "MCL",
                                     "NG", "QG", "6E", "M6E", "6B", "M6B", "6J", "M6J",
                                     "6A", "M6A", "6C", "M6C", "ZB", "UB", "ZN", "ZF", "ZT",
                                     "NKD", "NIY", "HSI", "MHI", "MBT", "BTC", "ZC", "ZS", "ZW",
                                     "FDAX", "FDXM", "WIN", "WDO"):
                        tokens.append(f"{re.escape(v_clean)}(?:[FGHJKMNQUVXZ]\\d{{1,4}}|1!)?")
                    else:
                        tokens.append(re.escape(v_clean))
        except Exception:
            pass
    if not tokens:
        tokens = [
            r"M?NQ(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?",
            r"M?ES(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?",
            r"M?YM(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?",
            r"M?GC(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?",
            r"M?CL(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?",
            r"XAU/?USD", r"US100", r"US500", r"US30", r"GER40", r"EUR/?USD", r"GBP/?USD", r"USD/?JPY", r"BTCUSD",
        ]
    # Sort longest-first so MNQ/XAUUSD match before NQ/XAU
    uniq = sorted(set(tokens), key=len, reverse=True)
    # Strictly case-sensitive UPPERCASE on OCR so Spanish "es" or UI "cl" never false-match!
    return re.compile(r"(?<![A-Za-z0-9])/?(" + "|".join(uniq) + r")(?![A-Za-z0-9])")


TICKER_PATTERN = _build_ticker_pattern()

# Position patterns: explicitly excludes order-ticket presets (`QTY:`, `SIZE:`, `CONTRACTS:`)
# and bare action buttons (`FLATTEN`) while supporting TopstepX, NinjaTrader, Tradovate, MT4/5!
POS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("side_qty_sym", re.compile(
        r"\b(LONG|SHORT|BUY|SELL)\s+(\d{1,4}(?:\.\d{1,2})?)\s*(?:LOTS?\s+)?/?([A-Z0-9]{2,8}(?:/[A-Z]{3})?)\b",
        re.IGNORECASE,
    )),
    ("signed_sym", re.compile(
        r"(?<![A-Za-z0-9])([+-]\d{1,4})\s*/?(M?NQ|M?ES|M?YM|RTY|M2K|M?GC|M?CL|M?6[EBJAC]|ZB|ZN|CTS?)\b",
        re.IGNORECASE,
    )),
    ("nt_at_price", re.compile(
        r"\b([LS])\s*(\d{1,4})\s*@\s*\d{2,6}(?:\.\d{1,4})?\b",
        re.IGNORECASE,
    )),
    ("nt_qty_side_at_price", re.compile(
        r"\b(\d{1,4})\s*([LS])\s*@\s*\d{2,6}(?:\.\d{1,4})?\b",
        re.IGNORECASE,
    )),
    ("pos_label", re.compile(
        r"\b(?:POS(?:ITION)?|NET\s*POS(?:ITION)?|OPEN\s*POS)\s*[:=]?\s*([+-]?\d{1,4}|FLAT)\b",
        re.IGNORECASE,
    )),
    ("flat_status", re.compile(
        r"\b(?:POS(?:ITION)?\s*[:=]?\s*FLAT|NO\s+OPEN\s+POSITIONS?|NO\s+POSITION|STATUS\s*[:=]?\s*FLAT)\b",
        re.IGNORECASE,
    )),
    ("bare_flat", re.compile(
        r"(?<!\w)(FLAT)(?!TEN|T)(?!\w)",
        re.IGNORECASE,
    )),
]

# Account mode / replay / sim watermark detection
RE_SIM_WATERMARK = re.compile(
    r"\b(?:SIM\d{2,4}|PRACTICE(?:\s+ACCT|\s+ACCOUNT)?|PAPER\s+TRADING|DEMO\s+ACCOUNT|DEMO\s+\d+|PLAYBACK\s+101)\b",
    re.IGNORECASE,
)
RE_REPLAY_WATERMARK = re.compile(
    r"\b(?:BAR\s+REPLAY|MARKET\s+REPLAY|REPLAY\s+MODE|PLAYBACK\s+CONNECTION)\b",
    re.IGNORECASE,
)
RE_EVAL_WATERMARK = re.compile(
    r"\b(?:50KTC|100KTC|150KTC|COMBINE|EVAL(?:UATION)?|CHALLENGE)\b",
    re.IGNORECASE,
)
RE_FUNDED_WATERMARK = re.compile(
    r"\b(?:XFA|PA-APEX|LIVE\s+FUNDED|EXPRESS\s+FUNDED)\b",
    re.IGNORECASE,
)
RE_NON_TRADING_PAGE = re.compile(
    r"\b(?:PAYOUT\s+CERTIFICATE|WITHDRAWAL\s+HISTORY|MONTHLY\s+PERFORMANCE|ACCOUNT\s+DASHBOARD)\b",
    re.IGNORECASE,
)

# PnL extraction: requires explicit PnL label OR skips Balance/Equity/Threshold/Account/$50K!
# Supports: `+$1,250.00`, `-$450`, `$-450.00`, `($1,200.00)`, `( $450 )`, `Day P&L: -450.00`, `€340.50`, `£-250`, `R$ 1.250,50`
_AMT = r"(?:\(\s*[€£$]?\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?\s*\)|[+-]?\s*(?:R\$|[€£$])\s*[+-]?\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?(?![0-9KkMm]))"
_BARE_NUM = r"[+-]\s*\d+(?:,\d{3})*(?:\.\d{2})?(?![0-9KkMm])"

PNL_LABELED_PATTERN = re.compile(
    r"\b(U?P[&/]?L|UPL|UNREAL(?:IZED)?(?:\s*P[&/]?L)?|OPEN\s*P[&/]?L|RP[&/]?L|RPL|REALIZED(?:\s*P[&/]?L)?|"
    r"DAY\s*P[&/]?L|DAILY\s*P[&/]?L|NET\s*P[&/]?L|CLOSED\s*P[&/]?L|TOTAL\s*P[&/]?L|PROFIT|P[&/]L)\s*[:=]?\s*"
    rf"({_AMT}|{_BARE_NUM})",
    re.IGNORECASE,
)
PNL_EXCLUDE_PREFIX = re.compile(
    r"\b(?:BALANCE|BAL|EQUITY|THRESHOLD|TRAILING|MAX\s*LOSS|DLL|MLL|ACCOUNT|COMBINE|EVAL|FUNDED|BUYING\s*POWER|MARGIN|CASH|PRICE|COST|ONLY|WIN|FREE)\s*[:=]?\s*$",
    re.IGNORECASE,
)
PNL_UNLABELED_PATTERN = re.compile(rf"({_AMT})", re.IGNORECASE)
# Kept for backwards-compatibility with tests that import PNL_PATTERN directly
PNL_PATTERN = PNL_LABELED_PATTERN


def _parse_money_str(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    neg = ("(" in s and ")" in s) or ("-" in s)
    # Strip currency symbols and signs
    cleaned = re.sub(r"[R$€£()+\-\s]", "", s)
    # Handle European/Brazilian `1.250,50` vs US `1,250.50`
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts[-1]) == 2 and len(parts) == 2:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    try:
        val = float(cleaned)
        return -abs(val) if neg else val
    except Exception:
        return None


def _preprocess_for_ocr(bgr_crop: np.ndarray) -> np.ndarray:
    """Upscale tiny crops and boost contrast on dark trading UI themes."""
    if bgr_crop is None or bgr_crop.size == 0:
        return bgr_crop
    h, w = bgr_crop.shape[:2]
    out = bgr_crop
    if h < 120 or w < 240:
        scale = 2.0
        out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    # If very dark trading chart theme (mean luminance < 70), enhance contrast gently
    gray_mean = float(np.mean(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)))
    if gray_mean < 72.0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return out


# 6 Major Prop Firm Trading Platform Fingerprints (Phase 2)
PLATFORM_DETECT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("TopstepX", re.compile(r"\b(?:TOPSTEPX|PROJECTX|50KTC|100KTC|150KTC|UP&L|RP&L|FLATTEN\s+ALL)\b", re.IGNORECASE)),
    ("NinjaTrader", re.compile(r"\b(?:NINJATRADER|SIM101|BUY\s+MKT|SELL\s+MKT|REV\s+MKT|ATM\s+STRATEGY|CHART\s+TRADER)\b", re.IGNORECASE)),
    ("Tradovate", re.compile(r"\b(?:TRADOVATE|APEX_\d+|OPEN\s+P/L|TOTAL\s+P/L|EXIT\s+AT\s+MKT|LIQUIDATE\s+ALL)\b", re.IGNORECASE)),
    ("Quantower", re.compile(r"\b(?:QUANTOWER|DOM\s+SURFACE|TPO\s+PROFILE|NET\s+P&L)\b", re.IGNORECASE)),
    ("TradingView", re.compile(r"\b(?:TRADINGVIEW|PAPER\s+TRADING|BAR\s+REPLAY|ORDER\s+PANEL)\b", re.IGNORECASE)),
    ("MetaTrader", re.compile(r"\b(?:METATRADER|MT4|MT5|FREE\s+MARGIN|MARGIN\s+LEVEL)\b", re.IGNORECASE)),
]


RE_MULTI_HOST_BANNER = re.compile(
    r"\b([A-Z][a-z]{2,14})\s+(?:(Short|Long)\s+(\d{1,3})\s*/?([A-Z0-9]{2,6})|(No\s+Position|Flat))\b",
    re.IGNORECASE,
)


def parse_multi_host_banner(t_top: str) -> list[dict[str, Any]]:
    """
    Parse multi-host top headers such as TopstepTV's:
    `Andre Short 4 /ES 6986 | Jack No Position | Imani Short 4 /MYM 48,140`
    Returns list of per-host dicts with name, direction, position_size, and ticker.
    """
    if not t_top:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    skip_words = {"Opening", "Fast", "Markets", "Next", "Live", "Session", "Market", "Call", "Order"}
    for m in RE_MULTI_HOST_BANNER.finditer(t_top):
        name = m.group(1).strip()
        if name in skip_words or name.lower() in seen:
            continue
        seen.add(name.lower())
        if m.group(5):
            out.append({"name": name, "direction": "FLAT", "position_size": "FLAT", "ticker": None})
        else:
            side = (m.group(2) or "").upper()
            qty = m.group(3) or "1"
            sym = (m.group(4) or "").upper()
            is_long = side == "LONG"
            out.append({
                "name": name,
                "direction": "LONG" if is_long else "SHORT",
                "position_size": f"+{qty}" if is_long else f"-{qty}",
                "ticker": sym or None,
            })
    return out


def detect_platform_layout(raw_text: str) -> str:
    if not raw_text:
        return "unknown"
    for name, pat in PLATFORM_DETECT_RULES:
        if pat.search(raw_text):
            return name
    return "unknown"


def _classify_box_bg(bgr: np.ndarray, box_pts: Any) -> str:
    """Measure local HSV background color behind a RapidOCR polygon (red pill = SHORT, green pill = LONG)."""
    try:
        pts = np.array(box_pts, dtype=np.int32)
        h, w = bgr.shape[:2]
        x0 = max(0, int(np.min(pts[:, 0])) - 2)
        y0 = max(0, int(np.min(pts[:, 1])) - 2)
        x1 = min(w, int(np.max(pts[:, 0])) + 2)
        y1 = min(h, int(np.max(pts[:, 1])) + 2)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return "neutral"
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        green = float(np.mean((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 96) & (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 70)))
        red = float(np.mean(((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 70)))
        if red > max(0.14, green * 1.8):
            return "red"
        if green > max(0.14, red * 1.8):
            return "green"
    except Exception:
        pass
    return "neutral"


class OCRTemporalDebouncer:
    """
    Per-channel 2-of-3 frame temporal debouncer (Phase 2 / V3.1 hardened).
    Confirms a coherent (ticker, direction) frame bundle together so a single outlier frame
    on another instrument can NEVER splice mismatched ticker/prices onto an active position,
    and cold-start single frames emit `ocr_debounced=False` until 2-of-3 frames agree!
    """

    _BUNDLE_KEYS = (
        "ticker",
        "screen_direction",
        "screen_position",
        "entry_price",
        "stop_loss",
        "take_profit",
        "price_geometry_direction",
        "chart_visual_bias",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[str, deque[dict[str, Any]]] = {}
        self._confirmed: dict[str, dict[str, Any]] = {}

    def clear(self, channel_id: str) -> None:
        with self._lock:
            self._windows.pop(channel_id, None)
            self._confirmed.pop(channel_id, None)

    @classmethod
    def _extract_bundle(cls, parsed: dict[str, Any]) -> dict[str, Any]:
        return {k: parsed.get(k) for k in cls._BUNDLE_KEYS}

    def push(self, channel_id: str, parsed: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            win = self._windows.setdefault(channel_id, deque(maxlen=3))
            bundle = self._extract_bundle(parsed)
            win.append(bundle)
            out = dict(parsed)
            conf = self._confirmed.get(channel_id)

            # Vote atomically on (ticker, screen_direction) pairs so instrument + direction + prices stay coherent!
            votes: list[tuple[str | None, str]] = [
                (w["ticker"], w["screen_direction"])
                for w in win
                if w["screen_direction"] is not None
            ]
            if votes:
                # Pick highest vote count; tie-break by most recent appearance
                counts: dict[tuple[str | None, str], int] = {}
                for k in votes:
                    counts[k] = counts.get(k, 0) + 1
                best_key = max(counts.keys(), key=lambda k: (counts[k], max(i for i, v in enumerate(votes) if v == k)))
                if counts[best_key] >= 2:
                    # Confirmed 2-of-3! Take ALL trade fields coherently from the latest matching frame
                    best_frame = next(
                        w for w in reversed(win)
                        if (w["ticker"], w["screen_direction"]) == best_key
                    )
                    for k in self._BUNDLE_KEYS:
                        out[k] = best_frame.get(k)
                    out["ocr_debounced"] = True
                    self._confirmed[channel_id] = dict(best_frame)
                elif conf is not None:
                    # Single outlier frame disagrees with confirmed bundle -> hold the entire confirmed bundle cleanly!
                    for k in self._BUNDLE_KEYS:
                        out[k] = conf.get(k)
                    out["ocr_debounced"] = True
                else:
                    # Cold start (only 1 frame seen, or 1 LONG + 1 FLAT) -> candidate only, never confirmed!
                    out["ocr_debounced"] = False
            else:
                out["ocr_debounced"] = False
            return out


class CrossPlatformScreenOCR:
    def __init__(self):
        self.backend = "opencv_heuristic"
        self._rapid = None
        self._tesseract = shutil.which("tesseract")
        self._ocr_lock = threading.Lock()
        self.debouncer = OCRTemporalDebouncer()

        try:
            from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
            self.backend = "rapidocr_onnx"
        except Exception:
            if self._tesseract:
                self.backend = "tesseract_cli"
            else:
                try:
                    import Vision  # noqa: F401
                    import Quartz  # noqa: F401
                    self.backend = "macos_vision"
                except Exception:
                    self.backend = "opencv_heuristic"

    def _run_ocr_structured(self, bgr_crop: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
        """Run OCR returning (joined_text, avg_conf, structured_boxes_with_bg_hsv)."""
        if bgr_crop is None or bgr_crop.size == 0:
            return ("", 0.0, [])
        prep = _preprocess_for_ocr(bgr_crop)
        with self._ocr_lock:
            if self.backend == "rapidocr_onnx" and self._rapid is not None:
                try:
                    res, _ = self._rapid(prep)
                    if res:
                        texts = []
                        confs = []
                        boxes: list[dict[str, Any]] = []
                        for item in res:
                            if len(item) >= 3:
                                conf = float(item[2])
                                if conf >= 0.45:
                                    t = str(item[1])
                                    texts.append(t)
                                    confs.append(conf)
                                    boxes.append({"text": t, "conf": round(conf, 2), "bg_color": _classify_box_bg(prep, item[0])})
                            elif len(item) >= 2:
                                t = str(item[1])
                                texts.append(t)
                                confs.append(0.7)
                                boxes.append({"text": t, "conf": 0.7, "bg_color": _classify_box_bg(prep, item[0])})
                        avg_c = float(np.mean(confs)) if confs else 0.0
                        return (" ".join(texts), round(avg_c, 2), boxes)
                except Exception:
                    return ("", 0.0, [])
        txt, cf = self._run_ocr(bgr_crop)
        return (txt, cf, [])

    def _run_ocr(self, bgr_crop: np.ndarray) -> tuple[str, float]:
        if bgr_crop is None or bgr_crop.size == 0:
            return ("", 0.0)
        prep = _preprocess_for_ocr(bgr_crop)
        with self._ocr_lock:
            if self.backend == "rapidocr_onnx" and self._rapid is not None:
                try:
                    res, _ = self._rapid(prep)
                    if res:
                        texts = []
                        confs = []
                        for item in res:
                            if len(item) >= 3:
                                conf = float(item[2])
                                if conf >= 0.45:
                                    texts.append(str(item[1]))
                                    confs.append(conf)
                            elif len(item) >= 2:
                                texts.append(str(item[1]))
                                confs.append(0.7)
                        avg_c = float(np.mean(confs)) if confs else 0.0
                        return (" ".join(texts), round(avg_c, 2))
                except Exception:
                    return ("", 0.0)
            elif self.backend == "tesseract_cli" and self._tesseract:
                try:
                    # Windows-safe: TemporaryDirectory avoids open-handle PermissionError on cv2.imwrite!
                    with tempfile.TemporaryDirectory(prefix="pp_ocr_") as td:
                        img_path = str(Path(td) / "crop.png")
                        cv2.imwrite(img_path, prep)
                        out = subprocess.check_output(
                            [self._tesseract, img_path, "stdout", "--psm", "11"],
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=1.8,
                        )
                        txt = " ".join(out.split())
                        return (txt, 0.72 if txt else 0.0)
                except Exception:
                    return ("", 0.0)
            elif self.backend == "macos_vision":
                try:
                    import Vision
                    from Foundation import NSData
                    ok, buf = cv2.imencode(".png", prep)
                    if not ok:
                        return ("", 0.0)
                    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
                    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
                    req = Vision.VNRecognizeTextRequest.alloc().init()
                    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
                    req.setUsesLanguageCorrection_(False)  # Never autocorrect MNQ->MNO or ES->IS!
                    handler.performRequests_error_([req], None)
                    obs = req.results() or []
                    lines = []
                    confs = []
                    for o in obs:
                        cands = o.topCandidates_(1)
                        if cands:
                            lines.append(str(cands[0].string()))
                            confs.append(float(cands[0].confidence()))
                    avg_c = float(np.mean(confs)) if confs else 0.0
                    return (" ".join(lines), round(avg_c, 2))
                except Exception:
                    return ("", 0.0)
        return ("", 0.0)

    def parse_text_fields(
        self,
        t_dom: str,
        t_top: str,
        t_bottom: str = "",
        dom_green_ratio: float = 0.0,
        dom_red_ratio: float = 0.0,
        dom_boxes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Pure text-to-trading-fields parser with 6-platform detection & box-color pill disambiguation."""
        text_parts = [p for p in (t_dom, t_bottom, t_top) if p]
        raw_text = " | ".join(text_parts)[:480]
        platform_detected = detect_platform_layout(raw_text)

        # Account type & replay/sim watermark detection across all strips
        account_type = "unknown"
        is_sim_or_replay = False
        if RE_REPLAY_WATERMARK.search(raw_text):
            account_type = "replay"
            is_sim_or_replay = True
        elif RE_SIM_WATERMARK.search(raw_text):
            account_type = "sim"
            is_sim_or_replay = True
        elif RE_FUNDED_WATERMARK.search(raw_text):
            account_type = "funded"
        elif RE_EVAL_WATERMARK.search(raw_text):
            account_type = "eval"

        is_non_trading_page = bool(RE_NON_TRADING_PAGE.search(raw_text))

        # Anti-marquee & anti-watchlist guard on BOTH top_strip and dom_crop!
        dom_tickers = list(dict.fromkeys(m.group(1).upper() for m in TICKER_PATTERN.finditer(t_dom)))
        bot_tickers = list(dict.fromkeys(m.group(1).upper() for m in TICKER_PATTERN.finditer(t_bottom)))
        top_tickers = list(dict.fromkeys(m.group(1).upper() for m in TICKER_PATTERN.finditer(t_top)))
        dom_is_watchlist = len(dom_tickers) >= 3
        top_is_marquee = len(top_tickers) >= 3

        ticker = None
        if dom_tickers and not dom_is_watchlist:
            ticker = dom_tickers[0]
        elif bot_tickers and len(bot_tickers) < 3:
            ticker = bot_tickers[0]
        elif top_tickers and not top_is_marquee:
            ticker = top_tickers[0]

        # Search position sequentially across dom -> bottom -> top (never block top just because dom had a price tick!)
        screen_position = None
        screen_direction = None
        search_chunks = [c for c in (t_dom, t_bottom, "" if top_is_marquee else t_top) if c]
        if not is_non_trading_page:
            for chunk in search_chunks:
                found_in_chunk = False
                for kind, pat in POS_PATTERNS:
                    pm = pat.search(chunk)
                    if not pm:
                        continue
                    if kind == "side_qty_sym":
                        side = pm.group(1).upper()
                        qty = pm.group(2)
                        sym = pm.group(3).upper()
                        is_long = side in ("LONG", "BUY")
                        screen_direction = "LONG" if is_long else "SHORT"
                        screen_position = f"+{qty}" if is_long else f"-{qty}"
                        if not ticker and TICKER_PATTERN.fullmatch(sym):
                            ticker = sym
                        found_in_chunk = True
                        break
                    elif kind == "signed_sym":
                        val = pm.group(1)
                        screen_position = val
                        screen_direction = "SHORT" if val.startswith("-") else "LONG"
                        found_in_chunk = True
                        break
                    elif kind == "nt_at_price":
                        side = pm.group(1).upper()
                        qty = pm.group(2)
                        screen_direction = "LONG" if side == "L" else "SHORT"
                        screen_position = f"+{qty}" if side == "L" else f"-{qty}"
                        found_in_chunk = True
                        break
                    elif kind == "nt_qty_side_at_price":
                        qty = pm.group(1)
                        side = pm.group(2).upper()
                        screen_direction = "LONG" if side == "L" else "SHORT"
                        screen_position = f"+{qty}" if side == "L" else f"-{qty}"
                        found_in_chunk = True
                        break
                    elif kind == "pos_label":
                        val = pm.group(1).upper()
                        if val == "FLAT" or val in ("0", "+0", "-0"):
                            screen_position = "FLAT"
                            screen_direction = "FLAT"
                        elif val.startswith("-"):
                            screen_position = val
                            screen_direction = "SHORT"
                        elif val.startswith("+"):
                            screen_position = val
                            screen_direction = "LONG"
                        elif val.isdigit() and int(val) > 0:
                            # Disambiguate unsigned integer via DOM pill color (red pill = SHORT!)
                            if dom_red_ratio > max(0.015, dom_green_ratio * 1.8):
                                screen_direction = "SHORT"
                                screen_position = f"-{val}"
                            else:
                                screen_direction = "LONG"
                                screen_position = f"+{val}"
                        found_in_chunk = True
                        break
                    elif kind in ("flat_status", "bare_flat"):
                        screen_position = "FLAT"
                        screen_direction = "FLAT"
                        found_in_chunk = True
                        break
                if found_in_chunk:
                    break

        # Per-box colored pill fallback (e.g. NinjaTrader/TopstepX colored position cell '2' on red/green pill!)
        if screen_direction is None and dom_boxes and not is_non_trading_page:
            for bx in dom_boxes:
                bg = bx.get("bg_color")
                bt = str(bx.get("text", "")).strip()
                if bg in ("red", "green") and re.fullmatch(r"[+-]?\d{1,3}", bt):
                    qty = bt.lstrip("+-")
                    if qty != "0":
                        if bg == "red" or bt.startswith("-"):
                            screen_direction = "SHORT"
                            screen_position = f"-{qty}"
                        else:
                            screen_direction = "LONG"
                            screen_position = f"+{qty}"
                        break

        # Extract BOTH day_realized_pnl and unrealized_pnl cleanly (never steal Balance / $50K / Threshold!)
        day_pnl_usd: float | None = None
        day_pnl_text: str | None = None
        unreal_pnl_usd: float | None = None
        unreal_pnl_text: str | None = None
        generic_pnl_usd: float | None = None
        generic_pnl_text: str | None = None

        if not is_non_trading_page:
            for chunk in [c for c in (t_dom, t_bottom, t_top) if c]:
                for pm in PNL_LABELED_PATTERN.finditer(chunk):
                    lbl = pm.group(1).upper()
                    amt_str = pm.group(2).strip()
                    val = _parse_money_str(amt_str)
                    if val is None:
                        continue
                    if any(k in lbl for k in ("UP&L", "UP/L", "UPL", "UNREAL", "OPEN")):
                        if unreal_pnl_usd is None:
                            unreal_pnl_usd = val
                            unreal_pnl_text = amt_str
                    elif any(k in lbl for k in ("RP&L", "RP/L", "RPL", "REALIZED", "DAY", "DAILY", "CLOSED", "NET", "TOTAL")):
                        if day_pnl_usd is None:
                            day_pnl_usd = val
                            day_pnl_text = amt_str
                    else:
                        if generic_pnl_usd is None:
                            generic_pnl_usd = val
                            generic_pnl_text = amt_str

            # Fallback unlabeled dollar amount ONLY when not preceded by Balance/Equity/Threshold/Combine
            if day_pnl_usd is None and unreal_pnl_usd is None and generic_pnl_usd is None:
                for chunk in [c for c in (t_dom, t_bottom, t_top) if c]:
                    for pm in PNL_UNLABELED_PATTERN.finditer(chunk):
                        prefix = chunk[max(0, pm.start() - 28) : pm.start()]
                        if PNL_EXCLUDE_PREFIX.search(prefix):
                            continue
                        amt_str = pm.group(1).strip()
                        val = _parse_money_str(amt_str)
                        if val is not None:
                            generic_pnl_usd = val
                            generic_pnl_text = amt_str
                            break
                    if generic_pnl_usd is not None:
                        break

        # Choose primary pnl_usd / pnl_scope honestly (NEVER label unlabeled `unknown` as `day`!)
        if day_pnl_usd is not None:
            pnl_usd, pnl_text, pnl_scope = day_pnl_usd, day_pnl_text, "day"
        elif unreal_pnl_usd is not None:
            pnl_usd, pnl_text, pnl_scope = unreal_pnl_usd, unreal_pnl_text, "unrealized"
        elif generic_pnl_usd is not None:
            pnl_usd, pnl_text, pnl_scope = generic_pnl_usd, generic_pnl_text, "unknown"
        else:
            pnl_usd, pnl_text, pnl_scope = None, None, "unknown"

        # B01 guard: never treat non-trading pages or unexecuted trade plans (no explicit position size)
        # as active `screen_direction` positions! Price geometry belongs strictly to `chart_visual_bias`,
        # and only disambiguates an already-parsed unsigned non-zero position badge.
        if is_non_trading_page:
            chart_fields = {
                "entry_price": None,
                "stop_loss": None,
                "take_profit": None,
                "chart_timeframe": None,
                "chart_clock": None,
                "price_geometry_direction": None,
            }
        else:
            chart_fields = parse_chart_trade_fields(t_dom=t_dom, t_top=t_top, t_bottom=t_bottom)
            has_explicit_open_qty = bool(
                screen_position and str(screen_position).strip().upper() not in ("FLAT", "0", "+0", "-0", "—")
            )
            if screen_direction is None and has_explicit_open_qty and chart_fields["price_geometry_direction"]:
                screen_direction = chart_fields["price_geometry_direction"]

        return {
            "raw_text": raw_text or None,
            "platform_detected": platform_detected,
            "ticker": ticker,
            "screen_position": screen_position,
            "screen_direction": screen_direction,
            "pnl_usd": pnl_usd,
            "pnl_text": pnl_text,
            "pnl_scope": pnl_scope,
            "day_pnl_usd": day_pnl_usd,
            "day_pnl_text": day_pnl_text,
            "unrealized_pnl_usd": unreal_pnl_usd,
            "unrealized_pnl_text": unreal_pnl_text,
            "account_type": account_type,
            "is_sim_or_replay": is_sim_or_replay,
            "multi_host_positions": parse_multi_host_banner(t_top),
            "entry_price": chart_fields["entry_price"],
            "stop_loss": chart_fields["stop_loss"],
            "take_profit": chart_fields["take_profit"],
            "chart_timeframe": chart_fields["chart_timeframe"],
            "chart_clock": chart_fields["chart_clock"],
            "price_geometry_direction": chart_fields["price_geometry_direction"],
        }

    def inspect_screen(
        self,
        bgr: np.ndarray,
        dom_roi: list[float] | None = None,
        channel_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract chart ticker, position size, day/unrealized PnL, platform layout, and sim/replay watermarks."""
        h, w = bgr.shape[:2]
        top_strip = bgr[0 : max(28, int(h * 0.14)), :]
        bottom_strip = bgr[max(0, int(h * 0.76)) : h, :]

        eff_dom = dom_roi or [0.72, 0.10, 0.27, 0.78]
        dx0 = max(0, min(w - 1, int(eff_dom[0] * w)))
        dy0 = max(0, min(h - 1, int(eff_dom[1] * h)))
        dx1 = max(dx0 + 1, min(w, int((eff_dom[0] + eff_dom[2]) * w)))
        dy1 = max(dy0 + 1, min(h, int((eff_dom[1] + eff_dom[3]) * h)))
        dom_crop = bgr[dy0:dy1, dx0:dx1] if (dx1 - dx0 > 20 and dy1 - dy0 > 20) else bgr

        # Green/red saturated badge pixels in DOM crop
        hsv = cv2.cvtColor(dom_crop, cv2.COLOR_BGR2HSV)
        green_mask = (hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 85)
        red_mask = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 85)
        green_ratio = round(float(np.mean(green_mask)), 4)
        red_ratio = round(float(np.mean(red_mask)), 4)

        t_top, c_top = ("", 0.0)
        t_dom, c_dom, dom_boxes = ("", 0.0, [])
        t_bot, c_bot = ("", 0.0)
        if self.backend != "opencv_heuristic":
            t_dom, c_dom, dom_boxes = self._run_ocr_structured(dom_crop)
            t_top, c_top = self._run_ocr(top_strip)
            t_bot, c_bot = self._run_ocr(bottom_strip)

        parsed = self.parse_text_fields(
            t_dom=t_dom,
            t_top=t_top,
            t_bottom=t_bot,
            dom_green_ratio=green_ratio,
            dom_red_ratio=red_ratio,
            dom_boxes=dom_boxes,
        )
        geom = analyze_chart_geometry(bgr)
        visual_bias = geom["rr_box_direction"] or parsed.get("price_geometry_direction")
        parsed["chart_visual_bias"] = visual_bias
        if channel_id:
            parsed = self.debouncer.push(channel_id, parsed)
        confs = [c for c in (c_dom, c_top, c_bot) if c > 0]
        parsed.update({
            "ocr_backend": self.backend,
            "ocr_confidence": round(float(np.mean(confs)), 2) if confs else 0.0,
            "dom_green_ratio": green_ratio,
            "dom_red_ratio": red_ratio,
            "rr_box_direction": geom["rr_box_direction"],
            "rr_ratio": geom["rr_ratio"],
            "rr_entry_y_norm": geom["rr_entry_y_norm"],
            "axis_pills": geom["axis_pills"],
            "has_position_line": geom["has_position_line"],
            "chart_visual_bias": parsed.get("chart_visual_bias") or visual_bias,
        })
        return parsed
