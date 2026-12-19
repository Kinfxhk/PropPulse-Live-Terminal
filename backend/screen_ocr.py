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
from backend.instrument_registry import InstrumentRegistry, normalize_symbol_code

ROOT = Path(__file__).resolve().parent.parent
INSTRUMENTS_JSON = ROOT / "data" / "instruments_dict.json"

# Strip stray CJK / Kana / Hangul / fullwidth glyph hallucinations on Latin/English trading charts
# while keeping ASCII alphanumerics, punctuation, and currency symbols ($ € £ ¥ R$ ±).
_RE_NON_LATIN_OCR_NOISE = re.compile(
    r"[\u3000-\u303F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uAC00-\uD7AF\uFF01-\uFF5E]+"
)
_LATIN_ONLY_OCR_LANGS = {"en", "es", "pt"}


def sanitize_ocr_text_for_language(text: str, language: str | None) -> str:
    """Remove spurious CJK/fullwidth glyphs produced by multilingual RapidOCR on blurry English/Latin charts."""
    if not text:
        return ""
    lang = str(language or "").strip().lower()
    if lang not in _LATIN_ONLY_OCR_LANGS:
        return text
    cleaned = _RE_NON_LATIN_OCR_NOISE.sub(" ", text)
    return " ".join(cleaned.split())


def _sanitize_ocr_boxes_for_language(
    boxes: list[dict[str, Any]],
    language: str | None,
) -> list[dict[str, Any]]:
    lang = str(language or "").strip().lower()
    if lang not in _LATIN_ONLY_OCR_LANGS or not boxes:
        return boxes
    out: list[dict[str, Any]] = []
    for bx in boxes:
        cleaned = sanitize_ocr_text_for_language(str(bx.get("text", "")), lang)
        if cleaned:
            nb = dict(bx)
            nb["text"] = cleaned
            out.append(nb)
    return out


_DEFAULT_OCR_REGISTRY = InstrumentRegistry(dict_path=INSTRUMENTS_JSON)
TICKER_PATTERN = _DEFAULT_OCR_REGISTRY.get_ocr_ticker_pattern()

# Universal TradingView / broker header pattern (e.g. `NVDA · 5 · NASDAQ`, `0700 · 15 · HKEX`, `BTCUSDT.P · 1 · BINANCE`)
RE_TV_EXCHANGE_HEADER = re.compile(
    r"(?<![A-Za-z0-9])([A-Z0-9]{1,10}(?:\.[A-Z]{1,3})?)\s*[·•|,/\-]\s*"
    r"(?:\d{1,3}\s*[mMhHdDwW]?|1[DHW]|5m|15m|1H|4H|1D)\s*[·•|,/\-]\s*"
    r"(NASDAQ|NYSE|AMEX|ARCA|HKEX|TWSE|TSE|SSE|SZSE|BINANCE|BYBIT|OKX|COINBASE|HYPERLIQUID|BITGET|CME|CBOT|NYMEX|COMEX)\b"
)

# Position patterns: explicitly excludes order-ticket presets (`QTY:`, `SIZE:`, `CONTRACTS:`)
# and bare action buttons (`FLATTEN`) while supporting Futures, US/HK Stocks, FX & Crypto exchanges!
POS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("side_qty_sym", re.compile(
        r"\b(LONG|SHORT|BUY|SELL)\s+(\d{1,6}(?:\.\d{1,2})?)(?!\s*%)\s*(?:(?:LOTS?|SHARES?|SH|CONTRACTS?|CTS?)\s+(?:OF\s+)?)?[/\$]?([A-Z0-9]{1,10}(?:[./-][A-Z0-9]{1,4})?)\b",
        re.IGNORECASE,
    )),
    ("signed_sym", re.compile(
        r"(?<![A-Za-z0-9])([+-]\d{1,6})\s*[/\$]?([A-Z0-9]{2,10}(?:[./-][A-Z0-9]{1,4})?|CTS?)\b",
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
    ("tradovate_qty_at_price", re.compile(
        r"(?<![A-Za-z0-9])([+-]?\d{1,3})\s*@\s*(\d{2,6}(?:\.\d{1,4})?)(?![\dA-Za-z])",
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
# Supports: `+$1,250.00`, `-$450`, `$-450.00`, `($1,200.00)`, `( $450 )`, `Day P&L: -450.00`, `€340.50`, `£-250`, `R$ 1.250,50`, `HK$ 12,400`, `NT$ 8,500`, `¥50,000`, `+420.5 USDT`
_AMT = r"(?:\(\s*(?:HK\$|NT\$|R\$|[€£$¥])?\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?\s*\)|[+-]?\s*(?:HK\$|NT\$|R\$|[€£$¥])\s*[+-]?\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?(?![0-9KkMm])|[+-]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\s*(?:USDT|USDC)\b)"
_BARE_NUM = r"[+-]\s*\d+(?:,\d{3})*(?:\.\d{2})?(?![0-9KkMm])"

PNL_LABELED_PATTERN = re.compile(
    r"\b(U?P[&/I]?L|UPL|UNREAL(?:IZED)?(?:\s*P[&/I]?L)?|OPEN\s*P[&/I]?L|RP[&/I]?L|RPL|REALIZED(?:\s*P[&/I]?L)?|"
    r"DAY\s*P[&/I]?L|DAILY\s*P[&/I]?L|NET\s*P[&/I]?L|CLOSED\s*P[&/I]?L|TOTAL\s*P[&/I]?L|PROFIT|P[&/]L)\s*[:=]?\s*"
    rf"({_AMT}|{_BARE_NUM})",
    re.IGNORECASE,
)
PNL_EXCLUDE_PREFIX = re.compile(
    r"\b(?:BALANCE|BAL|EQUITY|THRESHOLD|TRAILING|MAX\s*LOSS|DLL|MLL|ACCOUNT|COMBINE|EVAL|FUNDED|BUYING\s*POWER|MARGIN|CASH|PRICE|COST|ONLY|WIN|FREE)\s*[:=]?\s*$",
    re.IGNORECASE,
)
# Unlabeled PnL fallback requires an explicit sign (`+$`, `-$`, `$-`, `($...)`) so unsigned asset prices
# like BTC `$46,921.50` or NVDA `$141.22` or Tencent `HK$341.00` are NEVER misread as P&L!
_SIGNED_AMT = (
    r"(?:\(\s*(?:HK\$|NT\$|R\$|[€£$¥])?\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?\s*\)"
    r"|[+-]\s*(?:HK\$|NT\$|R\$|[€£$¥])\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?(?![0-9KkMm])"
    r"|(?:HK\$|NT\$|R\$|[€£$¥])\s*[+-]\s*\d+(?:[,\.]\d{3})*(?:[.,]\d{1,2})?(?![0-9KkMm])"
    r"|[+-]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\s*(?:USDT|USDC)\b)"
)
PNL_UNLABELED_PATTERN = re.compile(rf"({_SIGNED_AMT})", re.IGNORECASE)
# Kept for backwards-compatibility with tests that import PNL_PATTERN directly
PNL_PATTERN = PNL_LABELED_PATTERN


_PNL_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "USDT": 1.0,
    "USDC": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "HKD": 1.0 / 7.8,
    "TWD": 1.0 / 32.0,
    "BRL": 1.0 / 5.5,
    "JPY": 1.0 / 150.0,
}


def _detect_money_currency(raw: str | None) -> str:
    if not raw:
        return "USD"
    u = raw.upper()
    if "HK$" in u:
        return "HKD"
    if "NT$" in u:
        return "TWD"
    if "R$" in u:
        return "BRL"
    if "USDT" in u:
        return "USDT"
    if "USDC" in u:
        return "USDC"
    if "€" in raw:
        return "EUR"
    if "£" in raw:
        return "GBP"
    if "¥" in raw:
        return "JPY"
    return "USD"


def pnl_to_usd_approx(val: float | None, currency: str | None) -> float | None:
    if val is None:
        return None
    rate = _PNL_FX_TO_USD.get((currency or "USD").upper(), 1.0)
    return round(val * rate, 2)


def _parse_money_str(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    neg = ("(" in s and ")" in s) or ("-" in s)
    # Strip currency symbols and signs
    cleaned = re.sub(r"(?:HK\$|NT\$|R\$|USDT|USDC|[€£$¥()+\-\s])", "", s, flags=re.IGNORECASE)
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
    """Upscale tiny crops (never blow up wide 1280px strips!) and boost contrast on dark trading UI themes."""
    if bgr_crop is None or bgr_crop.size == 0:
        return bgr_crop
    h, w = bgr_crop.shape[:2]
    out = bgr_crop
    if (h < 120 and w < 640) or (w < 240):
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


# Multi-Asset Trading Platform Fingerprints (Futures, Stocks/Options, FX/CFD, Crypto Perps)
# Explicit brand names are checked BEFORE generic UI-label heuristics (e.g. `UP&L` must not shadow `Futu`/`Binance`).
PLATFORM_BRAND_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("TopstepX", re.compile(r"\b(?:TOPSTEPX|PROJECTX)\b", re.IGNORECASE)),
    ("NinjaTrader", re.compile(r"\bNINJATRADER\b", re.IGNORECASE)),
    ("Tradovate", re.compile(r"\bTRADOVATE\b", re.IGNORECASE)),
    ("Quantower", re.compile(r"\bQUANTOWER\b", re.IGNORECASE)),
    ("TradingView", re.compile(r"\bTRADINGVIEW\b", re.IGNORECASE)),
    ("MetaTrader", re.compile(r"\b(?:METATRADER|MT4|MT5)\b", re.IGNORECASE)),
    ("Thinkorswim", re.compile(r"\bTHINKORSWIM\b", re.IGNORECASE)),
    ("Webull", re.compile(r"\b(?:WEBULL|TURBOTRADER)\b", re.IGNORECASE)),
    ("Futu", re.compile(r"\b(?:FUTU|MOOMOO)\b|富途牛牛|富途", re.IGNORECASE)),
    ("IBKR", re.compile(r"\b(?:INTERACTIVE\s+BROKERS|IBKR|TRADER\s+WORKSTATION)\b", re.IGNORECASE)),
    ("Binance", re.compile(r"\bBINANCE\b", re.IGNORECASE)),
    ("Bybit", re.compile(r"\bBYBIT\b", re.IGNORECASE)),
    ("OKX", re.compile(r"\bOKX\b", re.IGNORECASE)),
    ("Hyperliquid", re.compile(r"\bHYPERLIQUID\b", re.IGNORECASE)),
]

PLATFORM_DETECT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("TopstepX", re.compile(r"\b(?:TOPSTEPX|PROJECTX|50KTC|100KTC|150KTC|UP&L|RP&L|FLATTEN\s+ALL)\b", re.IGNORECASE)),
    ("NinjaTrader", re.compile(r"\b(?:NINJATRADER|SIM101|BUY\s+MKT|SELL\s+MKT|REV\s+MKT|ATM\s+STRATEGY|CHART\s+TRADER)\b", re.IGNORECASE)),
    ("Tradovate", re.compile(r"\b(?:TRADOVATE|APEX_\d+|OPEN\s+P/L|TOTAL\s+P/L|EXIT\s+AT\s+MKT|LIQUIDATE\s+ALL)\b", re.IGNORECASE)),
    ("Quantower", re.compile(r"\b(?:QUANTOWER|DOM\s+SURFACE|TPO\s+PROFILE|NET\s+P&L)\b", re.IGNORECASE)),
    ("TradingView", re.compile(r"\b(?:TRADINGVIEW|PAPER\s+TRADING|BAR\s+REPLAY|ORDER\s+PANEL)\b", re.IGNORECASE)),
    ("MetaTrader", re.compile(r"\b(?:METATRADER|MT4|MT5|FREE\s+MARGIN|MARGIN\s+LEVEL)\b", re.IGNORECASE)),
    ("Thinkorswim", re.compile(r"\b(?:THINKORSWIM|ACTIVE\s+TRADER|P/L\s+OPEN|P/L\s+DAY)\b", re.IGNORECASE)),
    ("Webull", re.compile(r"\b(?:WEBULL|TURBOTRADER|OPEN\s+P&L)\b", re.IGNORECASE)),
    ("Futu", re.compile(r"\b(?:FUTU|MOOMOO)\b|富途牛牛|富途", re.IGNORECASE)),
    ("IBKR", re.compile(r"\b(?:INTERACTIVE\s+BROKERS|IBKR|TRADER\s+WORKSTATION|TWS)\b", re.IGNORECASE)),
    ("Binance", re.compile(r"\b(?:BINANCE|USD[SⓈ]-M|MARK\s+PRICE|LIQ\.?\s*PRICE)\b", re.IGNORECASE)),
    ("Bybit", re.compile(r"\b(?:BYBIT|UNIFIED\s+TRADING|USDT\s+PERPETUAL)\b", re.IGNORECASE)),
    ("OKX", re.compile(r"\b(?:OKX|PERP\s+USDT)\b", re.IGNORECASE)),
    ("Hyperliquid", re.compile(r"\b(?:HYPERLIQUID|HLP|PERPS\s+EQUITY)\b", re.IGNORECASE)),
]


# Known OCR confusable substitutions ONLY inside explicit `Short/Long /TOKEN` multi-host banner badges
_BANNER_TICKER_FIXES: dict[str, str] = {
    "MNO": "MNQ",
    "NO": "NQ",
    "E5": "ES",
    "ME5": "MES",
    "MYN": "MYM",
    "MGG": "MGC",
    "GG": "GC",
    "C1": "CL",
    "MC1": "MCL",
}

_BANNER_SKIP_WORDS = {
    "Opening", "Fast", "Markets", "FastMarkets", "Next", "UpNext", "Live",
    "Session", "Market", "Call", "Order", "Morning", "Highlights", "MorningHighlights",
    "Afternoon", "Closing", "Bell", "Midday", "Topstep", "TopstepTV", "Tradeify",
    "Short", "Long", "Buy", "Sell", "Flat", "Position", "AvgEntry", "Entry",
    "Poll", "Vote", "Voting", "Giveaway", "Bonus", "Round", "Asia", "London",
    "Chat", "Screen", "Sponsor", "Promo", "Code", "Alert", "News", "Status",
    "Timer", "Clock", "Countdown", "Breaking", "Update", "Ticker", "Symbol",
}
_BANNER_SKIP_WORDS_LC = {w.lower() for w in _BANNER_SKIP_WORDS}

RE_MULTI_HOST_BANNER = re.compile(
    r"\b([A-Z][a-z]{2,14})\s+(?:"
    r"(Short|Long)\s*(?:(\d{1,3})(?!\s*%)\s+)?/?([A-Z][A-Z0-9]{1,5})(?:\s*([0-9][0-9,\.]{2,9}))?"
    r"|(No\s+Position|Flat)(?!\s+\d{1,3}\s*%)"
    r"|(?:P[&/]L\s*[:=]?\s*([+-]?\s*[S$€£]?\s*[+-]?\s*\d[\d,\.]*))"
    r")\b",
    re.IGNORECASE,
)

# Standalone status line inside a spatially clustered host column (e.g. `Short/MNO27,506`, `P&L:S5.456`, `No Position`)
RE_COL_POS_STATUS = re.compile(
    r"\b(Short|Long)\s*(?:(\d{1,3})(?!\s*%)\s+)?/\s*([A-Z][A-Z0-9]{1,5})\s*([0-9][0-9,\.]{1,9})?",
    re.IGNORECASE,
)
RE_COL_POS_NO_SLASH = re.compile(
    r"\b(Short|Long)\s+(\d{1,3})(?!\s*%)\s+([A-Z][A-Z0-9]{1,5})(?:\s+([0-9][0-9,\.]{1,9}))?\b",
    re.IGNORECASE,
)
RE_COL_PNL_STATUS = re.compile(
    r"\bP[&/]?L\s*[:=]?\s*([+-]?\s*[S$€£]?\s*[+-]?\s*\d[\d,\.]*)",
    re.IGNORECASE,
)
RE_COL_FLAT_STATUS = re.compile(r"\b(No\s+Position|Flat)\b", re.IGNORECASE)
RE_ACTIVE_SCREEN_HOST = re.compile(r"\b([A-Z][a-z]{2,14})['’]s\s*Screen\b", re.IGNORECASE)


def _normalize_banner_ticker(raw_sym: str) -> str:
    sym = re.sub(r"[^A-Z0-9]", "", (raw_sym or "").upper())
    # Strip trailing price digits mistakenly glued to contract (e.g. MNO27 -> MNO, MNQ27506 -> MNQ)
    m_glued = re.match(r"^([A-Z]{2,4})(\d{3,6})$", sym)
    if m_glued:
        sym = m_glued.group(1)
    # Strip 2-digit prefix of 5-digit price glued without space after 3-letter root (e.g. MNO27 from MNO27,506)
    m_short_glued = re.match(r"^(MNO|MNQ|MES|MYM|MGC|MCL|M2K)(\d{2})$", sym)
    if m_short_glued and m_short_glued.group(1) in ("MNO", "MNQ", "MES", "MYM", "MGC", "MCL", "M2K"):
        sym = m_short_glued.group(1)
    return _BANNER_TICKER_FIXES.get(sym, sym)


def _parse_banner_price(raw_px: str | None) -> float | None:
    if not raw_px:
        return None
    s = raw_px.strip()
    # Handle OCR reading thousands comma as dot on futures index prices (e.g. `27.506` -> `27506`)
    if re.fullmatch(r"\d{1,3}\.\d{3}", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", "")
    try:
        v = float(s)
        return round(v, 4) if 0.01 <= v <= 1_000_000.0 else None
    except Exception:
        return None


def _clean_banner_pnl(raw_pnl: str | None) -> str | None:
    if not raw_pnl:
        return None
    s = raw_pnl.strip()
    # OCR often misreads `$` as leading `S` in `P&L:S5.456` -> `$5,456`
    s = re.sub(r"^([+-]?)\s*S(?=\d)", r"\1$", s)
    if re.search(r"\d+\.\d{3}$", s) and "," not in s:
        s = re.sub(r"\.(\d{3})$", r",\1", s)
    if not any(c in s for c in ("$", "€", "£")):
        s = f"${s}" if not s.startswith(("-", "+")) else f"{s[0]}${s[1:]}"
    return s


def parse_multi_host_banner_boxes(top_boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Spatially cluster OCR boxes from the top studio scoreboard strip by X-column so
    2-row host cards (`Alice` over `P&L: $5,456`, `Cara` over `Short /MNQ 27,506`)
    stay accurately paired even when RapidOCR emits text row-by-row.
    """
    if not top_boxes:
        return []
    # Filter out scrolling market marquee boxes (top ~25% of top strip or containing AvgEntry / %Long / %Short)
    filtered: list[dict[str, Any]] = []
    for bx in top_boxes:
        txt = str(bx.get("text", "")).strip()
        if not txt:
            continue
        cy = float(bx.get("cy", 0.5))
        if cy < 0.25:
            continue
        if re.search(r"Avg\s*Entry|%\s*Long|%\s*Short|(?:Long|Short|Flat)\s+\d{1,3}\s*%|Up\s*Next|\bPOLL\b|\d{1,2}:\d{2}:\d{2}", txt, re.IGNORECASE):
            continue
        filtered.append(bx)
    if not filtered:
        return []

    # Group boxes into horizontal columns by cx proximity (sorted left-to-right)
    filtered.sort(key=lambda b: float(b.get("cx", 0.0)))
    cols: list[list[dict[str, Any]]] = []
    for bx in filtered:
        cx = float(bx.get("cx", 0.0))
        placed = False
        for col in cols:
            col_cx = sum(float(c.get("cx", 0.0)) for c in col) / len(col)
            if abs(cx - col_cx) <= 0.095:
                col.append(bx)
                placed = True
                break
        if not placed:
            cols.append([bx])

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for col in cols:
        col.sort(key=lambda b: float(b.get("cy", 0.0)))
        texts = [str(b.get("text", "")).strip() for b in col if str(b.get("text", "")).strip()]
        if not texts:
            continue
        # First box should start with a host first name (e.g. `Alice`, `Bob`, `Cara`)
        first = texts[0]
        m_name = re.match(r"^([A-Z][a-z]{2,14})\b", first)
        if not m_name:
            continue
        name = m_name.group(1)
        if name.lower() in _BANNER_SKIP_WORDS_LC or name.lower() in seen:
            continue
        rest = " ".join([first[m_name.end():].strip()] + texts[1:]).strip()
        if not rest:
            continue

        # Parse position or P&L or Flat from the column's status line
        m_pos = RE_COL_POS_STATUS.search(rest) or RE_COL_POS_NO_SLASH.search(rest)
        if m_pos:
            side = (m_pos.group(1) or "").upper()
            qty = m_pos.group(2)
            raw_sym = m_pos.group(3) or ""
            raw_px = m_pos.group(4)
            # If digits were glued to ticker before comma/dot (e.g. `MNO27` + `,506` in `Short/MNO27,506`)
            m_tail_px = re.search(r"/\s*[A-Z]{2,4}(\d{1,3}[,\.]\d{3}(?:\.\d{1,2})?)", rest, re.IGNORECASE)
            if m_tail_px:
                raw_px = m_tail_px.group(1)
            sym = _normalize_banner_ticker(raw_sym)
            entry_px = _parse_banner_price(raw_px)
            is_long = side == "LONG"
            seen.add(name.lower())
            out.append({
                "name": name,
                "direction": "LONG" if is_long else "SHORT",
                "position_size": (f"+{qty}" if is_long else f"-{qty}") if qty else ("LONG" if is_long else "SHORT"),
                "ticker": sym or None,
                "entry_price": entry_px,
                "pnl_text": None,
            })
            continue

        m_pnl = RE_COL_PNL_STATUS.search(rest)
        if m_pnl:
            seen.add(name.lower())
            out.append({
                "name": name,
                "direction": "FLAT",
                "position_size": "FLAT",
                "ticker": None,
                "entry_price": None,
                "pnl_text": _clean_banner_pnl(m_pnl.group(1)),
            })
            continue

        if RE_COL_FLAT_STATUS.search(rest):
            seen.add(name.lower())
            out.append({
                "name": name,
                "direction": "FLAT",
                "position_size": "FLAT",
                "ticker": None,
                "entry_price": None,
                "pnl_text": None,
            })

    return out


def parse_multi_host_banner(t_top: str, top_boxes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """
    Parse multi-host desk top headers such as:
    - Single-row: `Alice Short 4 /ES 6986 | Bob No Position | Cara Short 4 /MYM 48,140`
    - 2-row studio cards (spatial columns): `Alice (P&L: $5,456) | Bob (P&L: $6,000) | Cara (Short /MNQ 27,506)`
    Returns list of per-host dicts with name, direction, position_size, ticker, entry_price, pnl_text.
    """
    if top_boxes:
        box_hosts = parse_multi_host_banner_boxes(top_boxes)
        if box_hosts:
            return box_hosts
    if not t_top:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in RE_MULTI_HOST_BANNER.finditer(t_top):
        name = m.group(1).strip()
        if name.lower() in _BANNER_SKIP_WORDS_LC or name.lower() in seen:
            continue
        seen.add(name.lower())
        if m.group(6):
            out.append({
                "name": name,
                "direction": "FLAT",
                "position_size": "FLAT",
                "ticker": None,
                "entry_price": None,
                "pnl_text": None,
            })
        elif m.group(7):
            out.append({
                "name": name,
                "direction": "FLAT",
                "position_size": "FLAT",
                "ticker": None,
                "entry_price": None,
                "pnl_text": _clean_banner_pnl(m.group(7)),
            })
        else:
            side = (m.group(2) or "").upper()
            qty = m.group(3)
            sym = _normalize_banner_ticker(m.group(4) or "")
            entry_px = _parse_banner_price(m.group(5))
            is_long = side == "LONG"
            out.append({
                "name": name,
                "direction": "LONG" if is_long else "SHORT",
                "position_size": (f"+{qty}" if is_long else f"-{qty}") if qty else ("LONG" if is_long else "SHORT"),
                "ticker": sym or None,
                "entry_price": entry_px,
                "pnl_text": None,
            })
    return out


def detect_platform_layout(raw_text: str) -> str:
    if not raw_text:
        return "unknown"
    for name, pat in PLATFORM_BRAND_RULES:
        if pat.search(raw_text):
            return name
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
    MAX_PENDING_OCR = 3

    def __init__(self, registry: InstrumentRegistry | None = None):
        self.backend = "opencv_heuristic"
        self._rapid = None
        self._tesseract = shutil.which("tesseract")
        self._ocr_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_ocr = 0
        self.skipped_busy_count = 0
        self.debouncer = OCRTemporalDebouncer()
        self.registry: InstrumentRegistry = registry if registry is not None else _DEFAULT_OCR_REGISTRY

        try:
            from rapidocr_onnxruntime import RapidOCR
            try:
                self._rapid = RapidOCR(
                    intra_op_num_threads=2,
                    inter_op_num_threads=1,
                    use_angle_cls=False,
                    det_limit_side_len=640,
                )
            except TypeError:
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
                    try:
                        res, _ = self._rapid(prep, use_cls=False)
                    except TypeError:
                        res, _ = self._rapid(prep)
                    if res:
                        texts = []
                        confs = []
                        boxes: list[dict[str, Any]] = []
                        ph, pw = prep.shape[:2]
                        for item in res:
                            pts = item[0] if len(item) >= 1 else None
                            cx = cy = 0.5
                            if pts is not None:
                                try:
                                    arr_p = np.array(pts, dtype=np.float32)
                                    cx = round(float((arr_p[:, 0].min() + arr_p[:, 0].max()) * 0.5 / max(1, pw)), 4)
                                    cy = round(float((arr_p[:, 1].min() + arr_p[:, 1].max()) * 0.5 / max(1, ph)), 4)
                                except Exception:
                                    pass
                            if len(item) >= 3:
                                conf = float(item[2])
                                if conf >= 0.45:
                                    t = str(item[1])
                                    texts.append(t)
                                    confs.append(conf)
                                    boxes.append({"text": t, "conf": round(conf, 2), "bg_color": _classify_box_bg(prep, item[0]), "cx": cx, "cy": cy})
                            elif len(item) >= 2:
                                t = str(item[1])
                                texts.append(t)
                                confs.append(0.7)
                                boxes.append({"text": t, "conf": 0.7, "bg_color": _classify_box_bg(prep, item[0]), "cx": cx, "cy": cy})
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
                    try:
                        res, _ = self._rapid(prep, use_cls=False)
                    except TypeError:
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
        top_boxes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Pure text-to-trading-fields parser with 6-platform detection, multi-host banner columns & pill disambiguation."""
        text_parts = [p for p in (t_dom, t_bottom, t_top) if p]
        raw_text = " | ".join(text_parts)[:480]
        platform_detected = detect_platform_layout(raw_text)

        multi_host_positions = parse_multi_host_banner(t_top, top_boxes=top_boxes)
        active_screen_host: str | None = None
        for chunk in (t_dom, t_top, t_bottom):
            if not chunk:
                continue
            m_scr = RE_ACTIVE_SCREEN_HOST.search(chunk)
            if m_scr:
                active_screen_host = m_scr.group(1).strip()
                break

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

        # Anti-marquee & anti-watchlist guard on BOTH top_strip and dom_crop (using hot-updated registry pattern!)
        ticker_pat = self.registry.get_ocr_ticker_pattern()
        dom_tickers = list(dict.fromkeys(m.group(1).upper() for m in ticker_pat.finditer(t_dom)))
        bot_tickers = list(dict.fromkeys(m.group(1).upper() for m in ticker_pat.finditer(t_bottom)))
        top_tickers = list(dict.fromkeys(m.group(1).upper() for m in ticker_pat.finditer(t_top)))

        # Universal TradingView / Broker header extraction (`NVDA · 5 · NASDAQ`, `0700 · 15 · HKEX`, `BTCUSDT.P · 1 · BINANCE`)
        tv_header_ticker: str | None = None
        for hdr_chunk in (t_top, t_dom):
            if not hdr_chunk:
                continue
            m_tv = RE_TV_EXCHANGE_HEADER.search(hdr_chunk)
            if m_tv:
                raw_sym = m_tv.group(1).upper()
                exch = m_tv.group(2).upper()
                norm_tv, _ = normalize_symbol_code(f"{exch}:{raw_sym}")
                if norm_tv and (self.registry.get_entry(norm_tv) is not None or exch in ("NASDAQ", "NYSE", "AMEX", "HKEX", "TWSE", "TSE", "BINANCE", "BYBIT", "OKX", "HYPERLIQUID")):
                    tv_header_ticker = norm_tv
                    break

        dom_is_watchlist = len(dom_tickers) >= 3
        top_is_marquee = len(top_tickers) >= 3

        # Prefer explicit TradingView / broker exchange header (`NVDA · 5 · NASDAQ`, `0700 · 15 · HKEX`)
        # over unanchored DOM/bottom ticker mentions (e.g. a 2-row watchlist `SPY QQQ`).
        # An active position row (`LONG 1000 0700.HK`, `+500 NVDA`) still overrides below via `pos_ticker`!
        ticker = None
        if tv_header_ticker:
            ticker = tv_header_ticker
        elif dom_tickers and not dom_is_watchlist:
            ticker = dom_tickers[0]
        elif bot_tickers and len(bot_tickers) < 3:
            ticker = bot_tickers[0]
        elif top_tickers and not top_is_marquee:
            ticker = top_tickers[0]

        # Search position sequentially across dom -> bottom -> top (never block top just because dom had a price tick!)
        screen_position = None
        screen_direction = None
        pos_ticker: str | None = None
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
                        try:
                            qty_f = float(qty)
                        except Exception:
                            continue
                        if not ticker_pat.fullmatch(sym):
                            continue
                        ac = self.registry.get_asset_class(sym)
                        # Reject poll percentages, 0-size, or index prices misread as contract qty (e.g. `BUY 106.6 DXY`)
                        max_qty = 1_000_000.0 if ac in ("us_etf", "us_stock", "hk_stock", "intl_equity", "crypto") else 500.0
                        if qty_f <= 0.0 or qty_f > max_qty:
                            continue
                        if "." in qty and ac not in ("crypto",) and qty_f > 25.0:
                            continue
                        is_long = side in ("LONG", "BUY")
                        screen_direction = "LONG" if is_long else "SHORT"
                        screen_position = f"+{qty}" if is_long else f"-{qty}"
                        pos_ticker = sym
                        found_in_chunk = True
                        break
                    elif kind == "signed_sym":
                        val = pm.group(1)
                        sym_tok = pm.group(2).upper()
                        if sym_tok not in ("CT", "CTS") and not ticker_pat.fullmatch(sym_tok):
                            continue
                        screen_position = val
                        screen_direction = "SHORT" if val.startswith("-") else "LONG"
                        if sym_tok not in ("CT", "CTS"):
                            pos_ticker = sym_tok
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
                    elif kind == "tradovate_qty_at_price":
                        # Tradovate / NinjaTrader DOM position box: `2@27569.50` or `-3@6012.25`
                        raw_q = pm.group(1)
                        q_num = int(raw_q.lstrip("+-"))
                        if q_num > 0:
                            # Disambiguate unsigned qty using matching OCR box bg_color (red=SHORT, green=LONG)
                            box_bg = "neutral"
                            if dom_boxes:
                                tok = pm.group(0).replace(" ", "")
                                for bx in dom_boxes:
                                    if tok in str(bx.get("text", "")).replace(" ", ""):
                                        box_bg = bx.get("bg_color", "neutral")
                                        break
                            if raw_q.startswith("-") or box_bg == "red":
                                screen_direction = "SHORT"
                                screen_position = f"-{q_num}"
                            elif raw_q.startswith("+") or box_bg == "green":
                                screen_direction = "LONG"
                                screen_position = f"+{q_num}"
                            elif dom_red_ratio > max(0.015, dom_green_ratio * 1.8):
                                screen_direction = "SHORT"
                                screen_position = f"-{q_num}"
                            else:
                                screen_direction = "LONG"
                                screen_position = f"+{q_num}"
                            found_in_chunk = True
                            break
                    elif kind == "pos_label":
                        val = pm.group(1).upper()
                        if val == "FLAT" or (val.lstrip("+-").isdigit() and int(val.lstrip("+-")) == 0):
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
                    if qty.isdigit() and int(qty) > 0:
                        q_clean = str(int(qty))
                        if bg == "red" or bt.startswith("-"):
                            screen_direction = "SHORT"
                            screen_position = f"-{q_clean}"
                        else:
                            screen_direction = "LONG"
                            screen_position = f"+{q_clean}"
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

        # Multi-host studio banner promotion (e.g. `Cara Short /MNQ 27,506`):
        # If the DOM ROI didn't already capture an open position, promote the featured/active banner host's live position!
        # Conversely, when >=2 studio banner hosts are clearly read and ALL are flat, emit clean FLAT so exits clear promptly!
        promoted_entry_price: float | None = None
        if not is_non_trading_page and multi_host_positions and screen_direction is None:
            active_mh = [h for h in multi_host_positions if h.get("direction") in ("LONG", "SHORT")]
            chosen_mh: dict[str, Any] | None = None
            if active_screen_host:
                chosen_mh = next(
                    (h for h in active_mh if str(h.get("name", "")).lower() == active_screen_host.lower()),
                    None,
                )
            if chosen_mh is None and active_mh:
                chosen_mh = active_mh[0]
            if chosen_mh is not None:
                screen_direction = chosen_mh["direction"]
                screen_position = chosen_mh["position_size"]
                if chosen_mh.get("ticker"):
                    ticker = chosen_mh["ticker"]
                if chosen_mh.get("entry_price") is not None:
                    promoted_entry_price = float(chosen_mh["entry_price"])
            elif len(multi_host_positions) >= 2:
                screen_direction = "FLAT"
                screen_position = "FLAT"

        # Avoid attributing another co-host's top-banner P&L to the whole tile when a different host's screen is active
        if active_screen_host and multi_host_positions:
            scr_mh = next(
                (h for h in multi_host_positions if str(h.get("name", "")).lower() == active_screen_host.lower()),
                None,
            )
            if scr_mh and scr_mh.get("pnl_text"):
                v_mh = _parse_money_str(scr_mh["pnl_text"])
                if v_mh is not None:
                    day_pnl_usd = v_mh
                    day_pnl_text = scr_mh["pnl_text"]
                    pnl_usd, pnl_text, pnl_scope = day_pnl_usd, day_pnl_text, "day"
            elif scr_mh and scr_mh.get("direction") in ("LONG", "SHORT") and day_pnl_text:
                # Active screen host is in a trade (banner shows position, not P&L); don't steal co-host's top-banner P&L!
                cohost_pnls = {h.get("pnl_text") for h in multi_host_positions if h is not scr_mh and h.get("pnl_text")}
                if any(_parse_money_str(cp) == day_pnl_usd for cp in cohost_pnls if cp):
                    day_pnl_usd = None
                    day_pnl_text = None
                    if unreal_pnl_usd is not None:
                        pnl_usd, pnl_text, pnl_scope = unreal_pnl_usd, unreal_pnl_text, "unrealized"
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
            if chart_fields["entry_price"] is None and promoted_entry_price is not None:
                chart_fields["entry_price"] = promoted_entry_price
            has_explicit_open_qty = bool(
                screen_position and str(screen_position).strip().upper() not in ("FLAT", "0", "+0", "-0", "—")
            )
            if screen_direction is None and has_explicit_open_qty and chart_fields["price_geometry_direction"]:
                screen_direction = chart_fields["price_geometry_direction"]

        if pos_ticker:
            ticker = pos_ticker

        pnl_currency = _detect_money_currency(pnl_text)
        day_pnl_currency = _detect_money_currency(day_pnl_text) if day_pnl_text else pnl_currency
        pnl_usd_equiv = pnl_to_usd_approx(pnl_usd, pnl_currency)
        day_pnl_usd_equiv = pnl_to_usd_approx(day_pnl_usd, day_pnl_currency)

        return {
            "raw_text": raw_text or None,
            "platform_detected": platform_detected,
            "ticker": ticker,
            "screen_position": screen_position,
            "screen_direction": screen_direction,
            "pnl_usd": pnl_usd,
            "pnl_currency": pnl_currency,
            "pnl_usd_equiv": pnl_usd_equiv,
            "pnl_text": pnl_text,
            "pnl_scope": pnl_scope,
            "day_pnl_usd": day_pnl_usd,
            "day_pnl_currency": day_pnl_currency,
            "day_pnl_usd_equiv": day_pnl_usd_equiv,
            "day_pnl_text": day_pnl_text,
            "unrealized_pnl_usd": unreal_pnl_usd,
            "unrealized_pnl_text": unreal_pnl_text,
            "account_type": account_type,
            "is_sim_or_replay": is_sim_or_replay,
            "multi_host_positions": multi_host_positions,
            "active_screen_host": active_screen_host,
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
        language: str | None = None,
    ) -> dict[str, Any]:
        """Extract chart ticker, position size, day/unrealized PnL, platform layout, and sim/replay watermarks."""
        with self._pending_lock:
            if self._pending_ocr >= self.MAX_PENDING_OCR:
                self.skipped_busy_count += 1
                return {"skipped": "ocr_busy"}
            self._pending_ocr += 1
        try:
            return self._inspect_screen_impl(bgr, dom_roi=dom_roi, channel_id=channel_id, language=language)
        finally:
            with self._pending_lock:
                self._pending_ocr = max(0, self._pending_ocr - 1)

    def _inspect_screen_impl(
        self,
        bgr: np.ndarray,
        dom_roi: list[float] | None = None,
        channel_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        h, w = bgr.shape[:2]
        top_strip = bgr[0 : max(28, int(h * 0.14)), :]
        bottom_strip = bgr[max(0, int(h * 0.76)) : h, :]

        eff_dom = dom_roi or [0.72, 0.10, 0.27, 0.52]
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

        t_top, c_top, top_boxes = ("", 0.0, [])
        t_dom, c_dom, dom_boxes = ("", 0.0, [])
        t_bot, c_bot = ("", 0.0)
        if self.backend != "opencv_heuristic":
            t_top, c_top, top_boxes = self._run_ocr_structured(top_strip)
            t_dom, c_dom, dom_boxes = self._run_ocr_structured(dom_crop)
            t_top = sanitize_ocr_text_for_language(t_top, language)
            t_dom = sanitize_ocr_text_for_language(t_dom, language)
            top_boxes = _sanitize_ocr_boxes_for_language(top_boxes, language)
            dom_boxes = _sanitize_ocr_boxes_for_language(dom_boxes, language)
            # Skip redundant bottom-strip OCR when top multi-host scoreboard already yielded active hosts
            if not parse_multi_host_banner(t_top, top_boxes=top_boxes):
                t_bot, c_bot = self._run_ocr(bottom_strip)
                t_bot = sanitize_ocr_text_for_language(t_bot, language)

        parsed = self.parse_text_fields(
            t_dom=t_dom,
            t_top=t_top,
            t_bottom=t_bot,
            dom_green_ratio=green_ratio,
            dom_red_ratio=red_ratio,
            dom_boxes=dom_boxes,
            top_boxes=top_boxes,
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
