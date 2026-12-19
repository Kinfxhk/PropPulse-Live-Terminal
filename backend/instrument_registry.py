"""
Unified Multi-Asset Instrument Registry (Single Source of Truth).

Supports ALL tradable asset classes with hot-reloadable user custom Watchlist:
- `futures`: CME / Eurex / HKEX / B3 futures & index contracts (NQ/MNQ, ES/MES, GC, CL, HSI, DAX...)
- `us_etf`: US broad/sector ETFs & volatility (SPY, QQQ, IWM, DIA, TQQQ, SQQQ, SMH, VIX, GLD, TLT)
- `us_stock`: Popular US equities (NVDA, TSLA, AAPL, MSFT, AMZN, GOOGL, META, AMD, PLTR, COIN, MSTR...)
- `hk_stock`: Hong Kong equities normalized to 4-digit `.HK` (0700.HK, 9988.HK, 3690.HK, 1810.HK...)
- `intl_equity`: Taiwan (`.TW`/`.TWO`), Japan (`.T`), China A-shares (`.SS`/`.SZ`), UK/EU equities via Watchlist
- `forex_cfd`: Spot FX & CFDs (EURUSD, GBPUSD, USDJPY, GBPJPY, AUDUSD, USDCAD, USDCHF, DXY)
- `crypto`: Spot & perpetual contracts (BTC, ETH, SOL, XRP, DOGE, BNB, SUI, HYPE, LINK, AVAX, ADA, PEPE...)

3-Tier Precision Matching prevents false positives against common English/Romance words (`ON`, `ALL`,
`COIN`, `ARM`, `DIA`, `SOL`, `ES`, `SI`, `LINK`, `HYPE`) and bare numbers (`700`, `9988`).
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
INST_DICT_PATH = ROOT / "data" / "instruments_dict.json"

VALID_ASSET_CLASSES = (
    "futures",
    "us_etf",
    "us_stock",
    "hk_stock",
    "intl_equity",
    "forex_cfd",
    "crypto",
)

# Ambiguous tickers that collide with everyday English/Spanish/Portuguese words or short 1-2 char tokens.
# In speech these require `$TICKER`, uppercase non-romance exact token, or explicit trade-verb adjacency!
AMBIGUOUS_SPEECH_TICKERS: set[str] = {
    "SI", "ES", "CL", "GC", "NG", "HG", "ZB", "ZN", "ZC", "ZS", "ZW",
    "DIA", "SOL", "SPY", "WIN", "MU", "ARM", "COIN", "META", "HOOD",
    "LINK", "HYPE", "SUI", "ADA",
    # Common 1-4 letter English words that a user might add to custom Watchlist
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "AI", "ON", "IT", "SO", "OR", "AT", "IN", "TO", "UP", "GO", "NO", "BE",
    "ALL", "ARE", "FOR", "NOW", "LOW", "NET", "TOP", "MAX", "MIN", "DAY",
    "WAY", "RUN", "CAN", "MAN", "ONE", "TWO", "SEE", "SAY", "BIG", "NEW",
    "OLD", "KEY", "GAP", "BUY", "SELL", "CALL", "PUT", "HOLD", "OPEN",
    "HIGH", "CASH", "COST", "REAL", "LOVE", "PLAY", "FAST", "GOOD", "FREE",
    "BEST", "LIVE", "FLAT", "LONG", "SHORT", "GAIN", "LOSS", "STOP", "FUND",
    "UBER", "NICE", "SAVE", "WORK", "TEAM", "TRUE", "WELL", "FIVE", "FOUR",
}

# Everyday English words that collide with ticker symbols in speech:
# require `$TICKER`, uppercase exact token, or explicit equity/options framing (`shares of coin`, `coin calls`).
# Never match bare `bought coin` / `sold link`!
ENGLISH_WORD_TICKERS: set[str] = {
    "DIA", "SOL", "SPY", "WIN", "ARM", "COIN", "META", "HOOD", "LINK", "HYPE",
    "AI", "ON", "IT", "SO", "OR", "AT", "IN", "TO", "UP", "GO", "NO", "BE",
    "ALL", "ARE", "FOR", "NOW", "LOW", "NET", "TOP", "MAX", "MIN", "DAY",
    "WAY", "RUN", "CAN", "MAN", "ONE", "TWO", "SEE", "SAY", "BIG", "NEW",
    "OLD", "KEY", "GAP", "BUY", "SELL", "CALL", "PUT", "HOLD", "OPEN",
    "HIGH", "CASH", "COST", "REAL", "LOVE", "PLAY", "FAST", "GOOD", "FREE",
    "BEST", "LIVE", "FLAT", "LONG", "SHORT", "GAIN", "LOSS", "STOP", "FUND",
    "UBER", "NICE", "SAVE", "WORK", "TEAM", "TRUE", "WELL", "FIVE", "FOUR",
}

ROMANCE_COLLISION_WORDS: set[str] = {"SI", "ES", "DIA", "SOL", "UNO", "DOS", "MAS", "VER", "SER", "POR"}

# Known futures micro/index aliases -> canonical futures root (used by `CustomChannelCreate` & fallback lookup)
STATIC_MICRO_TO_CANONICAL: dict[str, str] = {
    "MNQ": "NQ",
    "US100": "NQ",
    "NAS100": "NQ",
    "NDX": "NQ",
    "MES": "ES",
    "US500": "ES",
    "SPX": "ES",
    "MYM": "YM",
    "US30": "YM",
    "M2K": "RTY",
    "US2000": "RTY",
    "MGC": "GC",
    "MCL": "CL",
    "SIL": "SI",
    "MHG": "HG",
    "QG": "NG",
    "M6E": "6E",
    "M6B": "6B",
    "M6J": "6J",
    "M6A": "6A",
    "M6C": "6C",
    "MHI": "HK50",
    "HSI": "HK50",
    "FDXM": "GER40",
    "FDAX": "GER40",
    "DAX": "GER40",
}

# Known bare crypto token roots so adding `BTC`, `WIF`, `BONK`, `ARB`, etc. with `asset_class="auto"` infers `crypto`
KNOWN_CRYPTO_ROOTS: set[str] = {
    "BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "SUI", "HYPE", "LINK", "AVAX", "ADA", "PEPE",
    "WIF", "BONK", "ARB", "TON", "APT", "NEAR", "AAVE", "UNI", "SHIB", "TAO", "PENDLE",
    "ENA", "ONDO", "TRUMP", "FARTCOIN", "VIRTUAL", "PENGU", "BERA", "LTC", "BCH", "DOT",
    "ATOM", "FIL", "INJ", "SEI", "TIA", "JUP", "PYTH", "RENDER", "FET", "RNDR", "WLD",
    "STRK", "ZK", "EIGEN", "TRX", "XLM", "HBAR", "MATIC", "POL", "CRV", "LDO", "MKR",
    "FLOKI", "POPCAT", "MEW", "BOME", "ORDI", "SATS", "ICP", "STX", "KAS", "ALGO", "VET",
}

# ISO FX & precious-metal currency codes for 6-char FX pair inference (e.g. `EURGBP`, `USDHKD`, `XAUUSD`)
_ISO_FX_CODES: set[str] = {
    "USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "HKD", "CNH", "CNY",
    "SGD", "TWD", "MXN", "BRL", "ZAR", "NOK", "SEK", "TRY", "XAU", "XAG",
}

# Canonical PropPulse futures/FX/index symbol -> Yahoo Finance public chart ticker
STATIC_YAHOO_SYMBOL_MAP: dict[str, str] = {
    "NQ": "NQ=F",
    "MNQ": "NQ=F",
    "US100": "NQ=F",
    "NAS100": "NQ=F",
    "NDX": "^NDX",
    "ES": "ES=F",
    "MES": "ES=F",
    "US500": "ES=F",
    "SPX": "^GSPC",
    "YM": "YM=F",
    "MYM": "YM=F",
    "US30": "YM=F",
    "RTY": "RTY=F",
    "M2K": "RTY=F",
    "GC": "GC=F",
    "MGC": "GC=F",
    "XAUUSD": "GC=F",
    "CL": "CL=F",
    "MCL": "CL=F",
    "SI": "SI=F",
    "XAGUSD": "SI=F",
    "HG": "HG=F",
    "NG": "NG=F",
    "ZB": "ZB=F",
    "ZN": "ZN=F",
    "ZC": "ZC=F",
    "6E": "6E=F",
    "EURUSD": "EURUSD=X",
    "6B": "6B=F",
    "GBPUSD": "GBPUSD=X",
    "6J": "6J=F",
    "USDJPY": "USDJPY=X",
    "GBPJPY": "GBPJPY=X",
    "6A": "6A=F",
    "AUDUSD": "AUDUSD=X",
    "6C": "6C=F",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "DXY": "DX-Y.NYB",
    "GER40": "^GDAXI",
    "DAX": "^GDAXI",
    "UK100": "^FTSE",
    "HK50": "^HSI",
    "HSI": "^HSI",
    "NKD": "NKD=F",
    "VIX": "^VIX",
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "DOGE": "DOGE-USD",
    "BNB": "BNB-USD",
    "SUI": "SUI20947-USD",
    "HYPE": "HYPE32196-USD",
    "LINK": "LINK-USD",
    "AVAX": "AVAX-USD",
    "ADA": "ADA-USD",
    "PEPE": "PEPE24478-USD",
}

ASSET_ORACLE_HIT_PCT: dict[str, float] = {
    "forex_cfd": 0.06,
    "futures": 0.08,
    "us_etf": 0.08,
    "us_stock": 0.20,
    "hk_stock": 0.20,
    "intl_equity": 0.20,
    "crypto": 0.35,
}

FUTURES_MONTH_ROOTS = {
    "NQ", "MNQ", "ES", "MES", "YM", "MYM", "RTY", "M2K",
    "GC", "MGC", "SI", "SIL", "HG", "MHG", "CL", "MCL",
    "NG", "QG", "6E", "M6E", "6B", "M6B", "6J", "M6J",
    "6A", "M6A", "6C", "M6C", "ZB", "UB", "ZN", "ZF", "ZT",
    "NKD", "NIY", "HSI", "MHI", "MBT", "BTC", "ZC", "ZS", "ZW",
    "FDAX", "FDXM", "WIN", "WDO",
}

_RE_CRYPTO_PAIR = re.compile(r"^([A-Z0-9]{2,10})(?:/?USD[TC]?(?:\.P)?|-PERP)$")
_RE_HK_CODE = re.compile(r"^(?:HKEX:|HK:)?0*(\d{1,5})(?:\.HK)?$")
_RE_EXCHANGE_PREFIX = re.compile(r"^(?:NASDAQ|NYSE|AMEX|ARCA|BATS|BINANCE|BYBIT|OKX|COINBASE|HYPERLIQUID|BITGET|HKEX|HK|TWSE|TSE|SSE|SZSE):(.+)$")


def map_profile_to_asset_class(market_profile: str | None) -> str:
    """Map channel `MarketProfile` onto a valid `AssetClass` (never leak `hk_equity`/`us_equity` into `TileState.asset_class`)."""
    mp = (market_profile or "auto").strip().lower()
    if mp == "hk_equity":
        return "hk_stock"
    if mp == "us_equity":
        return "us_stock"
    if mp in VALID_ASSET_CLASSES:
        return mp
    return "auto"


def profile_matches_asset_classes(market_profile: str | None, allowed: set[str] | list[str]) -> bool:
    """Check whether a channel with no active instrument yet matches the user's `filter_asset_classes`."""
    if not allowed:
        return True
    allowed_set = set(allowed)
    mp = (market_profile or "auto").strip().lower()
    if mp == "hk_equity":
        return "hk_stock" in allowed_set
    if mp == "us_equity":
        return bool({"us_stock", "us_etf"} & allowed_set)
    mapped = map_profile_to_asset_class(mp)
    return mapped in allowed_set


def normalize_symbol_code(raw: str) -> tuple[str, str]:
    """
    Normalize any user/OCR symbol into `(canonical_symbol, inferred_asset_class)`.
    Examples:
      - `00700.HK` / `HKEX:700` / `700.HK` -> `("0700.HK", "hk_stock")`
      - `2330.TW` / `TWSE:2330` -> `("2330.TW", "intl_equity")`
      - `$nvda` / `NASDAQ:NVDA` -> `("NVDA", "us_stock")`
      - `BTCUSDT.P` / `HYPE-PERP` -> `("BTC", "crypto")` / `("HYPE", "crypto")`
    """
    s = (raw or "").strip().upper().lstrip("$")
    if not s:
        return ("", "us_stock")

    # Strip futures leading slash only if followed by alphanumeric
    if s.startswith("/") and len(s) > 1:
        s = s[1:]

    exch_prefix = ""
    m_ex = _RE_EXCHANGE_PREFIX.match(s)
    if m_ex:
        exch_prefix = s.split(":", 1)[0]
        s = m_ex.group(1).strip()

    # Hong Kong stocks (normalize to exact 4-digit Yahoo/HKEX canonical e.g. `0700.HK`, `9988.HK`)
    if s.endswith(".HK") or exch_prefix in ("HKEX", "HK"):
        m_hk = re.match(r"^0*(\d{1,5})(?:\.HK)?$", s)
        if m_hk:
            digits = m_hk.group(1)
            padded = digits.zfill(4) if len(digits) <= 4 else digits
            return (f"{padded}.HK", "hk_stock")

    # Taiwan / Japan / China A-shares / Europe / London / Canada / Australia suffixes
    if exch_prefix == "TWSE" and s.isdigit():
        return (f"{s}.TW", "intl_equity")
    if exch_prefix == "TSE" and s.isdigit():
        return (f"{s}.T", "intl_equity")
    if exch_prefix == "SSE" and s.isdigit():
        return (f"{s}.SS", "intl_equity")
    if exch_prefix == "SZSE" and s.isdigit():
        return (f"{s}.SZ", "intl_equity")
    if re.match(r"^[A-Z0-9]{1,8}\.(?:TW|TWO|T|SS|SZ|L|DE|PA|TO|AX|SI|KS|KQ)$", s):
        return (s, "intl_equity")

    # Crypto spot/perp pairs (`BTCUSDT`, `HYPE-PERP`, `SOL/USDT`, `ETHUSDT.P`)
    if exch_prefix in ("BINANCE", "BYBIT", "OKX", "COINBASE", "HYPERLIQUID", "BITGET"):
        m_cp = _RE_CRYPTO_PAIR.match(s)
        if m_cp:
            root = m_cp.group(1)
            if root.startswith("1000") and len(root) >= 6:
                root = root[4:]
            return (root, "crypto")
        return (s, "crypto")

    m_cp = _RE_CRYPTO_PAIR.match(s)
    if m_cp and m_cp.group(1) not in ("XAU", "XAG", "EUR", "GBP", "AUD", "NZD", "CAD", "CHF", "JPY"):
        root = m_cp.group(1)
        if root.startswith("1000") and len(root) >= 6:
            root = root[4:]
        return (root, "crypto")

    # Clean US/global equity ticker (`NVDA`, `BRK.B`, `BRK-B`, `RKLB`), FX pairs, crypto roots & futures micros
    s = re.sub(r"[^A-Z0-9.\-/]", "", s)
    s_noslash = s.replace("/", "")
    if s_noslash == "DXY" or (
        len(s_noslash) == 6
        and s_noslash.isalpha()
        and s_noslash[:3] in _ISO_FX_CODES
        and s_noslash[3:] in _ISO_FX_CODES
        and s_noslash[:3] != s_noslash[3:]
    ):
        return (s_noslash, "forex_cfd")
    if s in KNOWN_CRYPTO_ROOTS:
        return (s, "crypto")
    if s in STATIC_MICRO_TO_CANONICAL or s in FUTURES_MONTH_ROOTS:
        return (s, "futures")
    return (s, "us_stock")


def build_custom_entry(item: dict[str, Any] | str) -> dict[str, Any] | None:
    """Convert a user Watchlist item (string or dict) into a normalized registry instrument entry."""
    raw_sym = ""
    label = ""
    aliases: list[str] = []
    explicit_ac = "auto"

    if isinstance(item, str):
        parts = [p.strip() for p in item.split(":")]
        raw_sym = parts[0]
        if len(parts) >= 2 and parts[1]:
            label = parts[1]
            aliases = [a.strip() for a in parts[1].split(",") if a.strip()]
    elif isinstance(item, dict):
        raw_sym = str(item.get("symbol") or "").strip()
        label = str(item.get("label") or "").strip()
        raw_al = item.get("aliases") or []
        if isinstance(raw_al, str):
            aliases = [a.strip() for a in raw_al.split(",") if a.strip()]
        elif isinstance(raw_al, list):
            aliases = [str(a).strip() for a in raw_al if str(a).strip()]
        explicit_ac = str(item.get("asset_class") or "auto").strip().lower()

    canon, inferred_ac = normalize_symbol_code(raw_sym)
    if not canon or len(canon) > 20:
        return None
    asset_class = explicit_ac if explicit_ac in VALID_ASSET_CLASSES else inferred_ac

    # Build strict, zero-false-positive regex for the custom symbol
    variants = [canon]
    if asset_class == "hk_stock" and canon.endswith(".HK"):
        num_part = canon[:-3].lstrip("0") or "0"
        padded4 = num_part.zfill(4)
        padded5 = num_part.zfill(5)
        variants = list(dict.fromkeys([f"{padded4}.HK", f"{padded5}.HK", f"{num_part}.HK", f"HKEX:{padded4}", f"HK:{padded4}"]))
        contract_regex = (
            rf"(?:(?<![A-Za-z0-9])(?:HKEX:|HK:)?0{{0,4}}{re.escape(num_part)}\.HK(?![A-Za-z0-9])"
            rf"|(?<![A-Za-z0-9])(?:HKEX:|HK:)0{{0,4}}{re.escape(num_part)}(?![A-Za-z0-9])"
            rf"|(?<!\d)0{{0,4}}{re.escape(num_part)}(?:號|港股))"
        )
    elif asset_class == "intl_equity" and "." in canon:
        base, sfx = canon.split(".", 1)
        variants = [canon]
        if base.isdigit():
            contract_regex = rf"(?<![A-Za-z0-9]){re.escape(base)}\.{re.escape(sfx)}(?![A-Za-z0-9])"
        else:
            contract_regex = rf"(?<![A-Za-z0-9]){re.escape(canon)}(?![A-Za-z0-9])"
    elif asset_class == "crypto":
        variants = [canon, f"{canon}USDT", f"{canon}USDC", f"{canon}USD", f"{canon}-PERP", f"{canon}USDT.P"]
        contract_regex = rf"\b(?:{re.escape(canon)}/?USD[TC]?(?:\.P)?|{re.escape(canon)}-PERP|{re.escape(canon)})\b"
    else:
        contract_regex = rf"(?<![A-Za-z0-9]){re.escape(canon)}(?![A-Za-z0-9])"

    spoken_aliases: list[str] = []
    if label:
        spoken_aliases.append(label.lower())
    for a in aliases:
        al = a.lower()
        if al and al not in spoken_aliases:
            spoken_aliases.append(al)
    # Add lowercase ticker alias ONLY when unambiguous & >= 3 chars (never bare numbers or English words!)
    if (
        asset_class not in ("hk_stock", "intl_equity")
        and len(canon) >= 3
        and canon.isalpha()
        and canon not in AMBIGUOUS_SPEECH_TICKERS
        and canon.lower() not in spoken_aliases
    ):
        spoken_aliases.append(canon.lower())

    ambiguous = bool(
        canon in AMBIGUOUS_SPEECH_TICKERS
        or (len(canon) <= 2 and canon.isalpha())
    )

    return {
        "canonical": canon,
        "name": label or canon,
        "zh_name": label or canon,
        "category": asset_class,
        "asset_class": asset_class,
        "ambiguous_short": ambiguous,
        "custom": True,
        "variants": variants,
        "contract_regex": contract_regex,
        "spoken_aliases": spoken_aliases,
    }


# Market-profile conditioned Whisper prompts (each stays well below Whisper's 224-token limit)
_BASE_WHISPER_PROMPTS: dict[str, dict[str, str]] = {
    "futures": {
        "en": (
            "Live futures & prop firm trading: NQ, MNQ, ES, MES, YM, MYM, RTY, M2K, GC, MGC, CL, MCL, "
            "XAUUSD, US30, Topstep, TopstepX, Tradeify, Apex, NinjaTrader, Tradovate, "
            "long, short, flat, contracts, micros, minis, stopped out, take profit, breakeven, order filled."
        ),
        "es": (
            "Trading en vivo de futuros y cuentas fondeadas: NQ, MNQ, ES, MES, oro, GC, MGC, Nasdaq, "
            "Apex, Topstep, Tradeify, largo, corto, compra, venta, fuera, stop loss, take profit."
        ),
        "pt": (
            "Trading ao vivo de futuros e mesa proprietária: NQ, MNQ, ES, mini índice, WIN, WDO, ouro, "
            "comprado, vendido, zerado, fora, stopado, gain, loss."
        ),
        "zh": (
            "實盤期貨與交易直播：納指 NQ、微納 MNQ、標普 ES、道指 YM、黃金 GC、原油 CL、恆指 HSI、"
            "做多、做空、空倉、觀望、進場、平倉、止蝕、止損、止盈、爆倉。"
        ),
        "yue": (
            "實盤期貨直播：納指 NQ、標普 ES、黃金、原油、恆指、做多、沽空、空倉、觀望、入咗多、入咗空、止蝕、平倉、爆倉。"
        ),
    },
    "us_equity": {
        "en": (
            "Live US stocks & options trading: SPY, QQQ, IWM, NVDA, TSLA, AAPL, MSFT, AMZN, GOOGL, META, AMD, "
            "PLTR, COIN, MSTR, shares, calls, puts, 0DTE, long, short, flat, breakout, pullback, stop loss, take profit, "
            "Thinkorswim, Webull, TradingView, IBKR."
        ),
        "es": (
            "Trading en vivo de acciones y opciones de EE.UU.: SPY, QQQ, IWM, NVDA, TSLA, AAPL, MSFT, AMD, PLTR, COIN, "
            "MSTR, acciones, calls, puts, largo, corto, compra, venta, stop loss, take profit."
        ),
        "pt": (
            "Trading ao vivo de ações e opções americanas: SPY, QQQ, IWM, NVDA, TSLA, AAPL, MSFT, AMD, PLTR, COIN, "
            "MSTR, ações, calls, puts, comprado, vendido, zerado, stopado, gain, loss."
        ),
        "zh": (
            "美股與期權實盤直播：SPY、QQQ、輝達 NVDA、特斯拉 TSLA、蘋果 AAPL、微軟 MSFT、AMD、PLTR、MSTR、COIN，"
            "買入、沽空、幾百股、Call、Put、末日期權、止蝕、止盈、突破、回調。"
        ),
        "yue": (
            "美股期權直播：SPY、QQQ、NVDA 輝達、TSLA 特斯拉、AAPL、AMD、PLTR、MSTR、COIN，"
            "買股、沽空、買 Call、買 Put、0DTE、入咗幾百股、止蝕、平倉。"
        ),
    },
    "hk_equity": {
        "en": (
            "Live Hong Kong stocks & HSI trading: 0700.HK Tencent, 9988.HK Alibaba, 3690.HK Meituan, "
            "1810.HK Xiaomi, 1211.HK BYD, 0388.HK HKEX, 0005.HK HSBC, 2800.HK, 3033.HK, HSI, Futu, bull, bear, shares, lots."
        ),
        "es": (
            "Trading en vivo de acciones de Hong Kong y HSI: 0700.HK Tencent, 9988.HK Alibaba, 3690.HK Meituan, "
            "1810.HK Xiaomi, 1211.HK BYD, HSI, largo, corto, compra, venta, stop loss, take profit."
        ),
        "pt": (
            "Trading ao vivo de ações de Hong Kong e HSI: 0700.HK Tencent, 9988.HK Alibaba, 3690.HK Meituan, "
            "1810.HK Xiaomi, 1211.HK BYD, HSI, comprado, vendido, zerado, stopado, gain, loss."
        ),
        "zh": (
            "港股與恆指實盤直播：騰訊 0700.HK、阿里巴巴 9988.HK、美團 3690.HK、小米 1810.HK、比亞迪 1211.HK、"
            "港交所 0388.HK、匯豐 0005.HK、京東 9618.HK、中芯 0981.HK、盈富 2800.HK、恆指、富途牛牛、牛證、熊證、買入幾手、止蝕。"
        ),
        "yue": (
            "港股實盤直播：騰訊 700號、阿里 9988、美團 3690、小米 1810、比亞迪 1211、港交所 388、匯豐大笨象 5號仔、"
            "盈富 2800、南方恒科 3033、恆指、牛證、熊證、入咗幾手、沽貨、止蝕、平倉。"
        ),
    },
    "crypto": {
        "en": (
            "Live crypto spot & perpetual futures trading: BTC, ETH, SOL, XRP, DOGE, BNB, SUI, HYPE, LINK, PEPE, "
            "USDT, perp, leverage, 10x, 20x, long, short, flat, liquidation, funding rate, Binance, Bybit, OKX, Hyperliquid."
        ),
        "es": (
            "Trading en vivo de criptomonedas y futuros perpetuos: BTC, ETH, SOL, XRP, DOGE, BNB, SUI, HYPE, LINK, PEPE, "
            "USDT, apalancamiento, largo, corto, compra, venta, liquidación, Binance, Bybit, OKX, Hyperliquid."
        ),
        "pt": (
            "Trading ao vivo de criptomoedas e futuros perpétuos: BTC, ETH, SOL, XRP, DOGE, BNB, SUI, HYPE, LINK, PEPE, "
            "USDT, alavancagem, comprado, vendido, zerado, liquidação, Binance, Bybit, OKX, Hyperliquid."
        ),
        "zh": (
            "加密貨幣與永續合約直播：比特幣 BTC、以太坊 ETH、SOL、XRP、DOGE、BNB、SUI、HYPE、PEPE、"
            "USDT、開多、開空、槓桿、合約、資金費率、止損、止盈、爆倉、插針、幣安、Bybit、Hyperliquid。"
        ),
        "yue": (
            "幣圈實盤合約直播：比特幣 BTC、以太坊 ETH、SOL、DOGE、HYPE、SUI、PEPE、USDT、"
            "開多、開空、幾十倍槓桿、平倉、止蝕、爆倉、插針。"
        ),
    },
    "auto": {
        "en": (
            "Live multi-asset trading: futures NQ, MNQ, ES, GC, CL; stocks & ETFs SPY, QQQ, NVDA, TSLA, AAPL, AMD, PLTR, MSTR; "
            "crypto BTC, ETH, SOL, HYPE; FX EURUSD, XAUUSD; long, short, flat, contracts, shares, calls, puts, stopped out, take profit."
        ),
        "es": (
            "Trading en vivo multi-activo: NQ, MNQ, ES, GC, CL, XAUUSD, SPY, QQQ, NVDA, TSLA, BTC, ETH, SOL, "
            "largo, corto, compra, venta, acciones, contratos, stop loss, take profit."
        ),
        "pt": (
            "Trading ao vivo multi-ativo: NQ, ES, WIN, WDO, ouro, SPY, NVDA, TSLA, BTC, ETH, SOL, "
            "comprado, vendido, zerado, ações, contratos, stopado, gain, loss."
        ),
        "zh": (
            "全市場交易直播：期貨納指 NQ、標普 ES、黃金 GC、恆指 HSI；美股 SPY、QQQ、輝達 NVDA、特斯拉 TSLA、PLTR；"
            "港股騰訊 0700.HK、阿里 9988.HK、美團 3690.HK；加密比特幣 BTC、ETH、SOL；做多、做空、空倉、股、手、口、Call、Put、止蝕、平倉。"
        ),
        "yue": (
            "全市場實盤直播：納指 NQ、黃金、恆指、美股 NVDA、TSLA、SPY、QQQ、港股騰訊 700號、阿里 9988、美團 3690、"
            "比特幣 BTC、ETH、SOL、做多、沽空、空倉、入咗多、入咗空、買股、買 Call、買 Put、止蝕、平倉。"
        ),
    },
}


class InstrumentRegistry:
    """Thread-safe, hot-reloadable multi-asset instrument registry."""

    def __init__(
        self,
        dict_path: Path = INST_DICT_PATH,
        custom_symbols: list[dict[str, Any] | str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.dict_path = Path(dict_path)
        self._base_instruments: list[dict[str, Any]] = []
        self._custom_symbols: list[dict[str, Any] | str] = []
        self.instruments: list[dict[str, Any]] = []
        self.by_canonical: dict[str, dict[str, Any]] = {}
        self.by_variant: dict[str, dict[str, Any]] = {}
        self._compiled: list[tuple[str, re.Pattern[str], re.Pattern[str], list[str], bool, str]] = []
        self._ocr_ticker_pattern: re.Pattern[str] = re.compile(r"(?!)")
        self._listeners: list[Callable[[], None]] = []
        self._load_base()
        self.set_custom_symbols(custom_symbols or [])

    def _load_base(self) -> None:
        data = json.loads(self.dict_path.read_text(encoding="utf-8"))
        base: list[dict[str, Any]] = []
        for raw in data.get("instruments", []):
            item = dict(raw)
            if "asset_class" not in item:
                cat = str(item.get("category") or "")
                if cat == "crypto":
                    item["asset_class"] = "crypto"
                elif cat == "fx" and item["canonical"] in ("6E", "6B", "USDJPY", "GBPJPY", "6A", "USDCAD", "USDCHF", "DXY"):
                    item["asset_class"] = "forex_cfd"
                elif cat in VALID_ASSET_CLASSES:
                    item["asset_class"] = cat
                else:
                    item["asset_class"] = "futures"
            item.setdefault("ambiguous_short", item["canonical"] in AMBIGUOUS_SPEECH_TICKERS)
            item.setdefault("custom", False)
            base.append(item)
        self._base_instruments = base

    def add_change_listener(self, cb: Callable[[], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def set_custom_symbols(self, custom_symbols: list[dict[str, Any] | str]) -> None:
        with self._lock:
            self._custom_symbols = list(custom_symbols or [])
            merged: list[dict[str, Any]] = [dict(i) for i in self._base_instruments]
            seen = {i["canonical"] for i in merged}
            by_idx = {i["canonical"]: idx for idx, i in enumerate(merged)}
            # Build preliminary variant->canonical index for base catalog so custom `MNQ`/`MES`/`US100`
            # fold onto built-in canonical entries instead of spawning duplicate `us_stock` rows!
            base_variant_to_canon: dict[str, str] = {}
            for item in merged:
                c = item["canonical"]
                base_variant_to_canon[c] = c
                for v in item.get("variants") or []:
                    vu = str(v).strip().upper().lstrip("/$")
                    if vu:
                        base_variant_to_canon.setdefault(vu, c)
                        if "/" in vu:
                            base_variant_to_canon.setdefault(vu.replace("/", ""), c)
            for alias_k, alias_target in STATIC_MICRO_TO_CANONICAL.items():
                if alias_target in by_idx:
                    base_variant_to_canon.setdefault(alias_k, alias_target)

            for raw_item in self._custom_symbols:
                entry = build_custom_entry(raw_item)
                if not entry:
                    continue
                canon = entry["canonical"]
                resolved_existing = base_variant_to_canon.get(canon)
                if resolved_existing and resolved_existing in by_idx:
                    # Enrich existing built-in entry with any extra custom aliases/label without losing built-in rules
                    idx = by_idx[resolved_existing]
                    existing = dict(merged[idx])
                    extra_al = [a for a in entry["spoken_aliases"] if a not in existing.get("spoken_aliases", [])]
                    if extra_al:
                        existing["spoken_aliases"] = list(existing.get("spoken_aliases", [])) + extra_al
                    merged[idx] = existing
                elif canon in seen:
                    idx = by_idx[canon]
                    existing = dict(merged[idx])
                    extra_al = [a for a in entry["spoken_aliases"] if a not in existing.get("spoken_aliases", [])]
                    if extra_al:
                        existing["spoken_aliases"] = list(existing.get("spoken_aliases", [])) + extra_al
                    merged[idx] = existing
                else:
                    seen.add(canon)
                    by_idx[canon] = len(merged)
                    merged.append(entry)

            compiled: list[tuple[str, re.Pattern[str], re.Pattern[str], list[str], bool, str]] = []
            for inst in merged:
                raw_rx = str(inst["contract_regex"]).replace(r"1!)?\b", r"1!)?(?![A-Za-z0-9])")
                if raw_rx.endswith(r"\b"):
                    raw_rx = raw_rx[:-2] + r"(?![A-Za-z0-9])"
                pat_ci = re.compile(raw_rx, re.IGNORECASE)
                pat_cs = re.compile(raw_rx)
                aliases = sorted(set(str(a).strip().lower() for a in (inst.get("spoken_aliases") or []) if str(a).strip()), key=len, reverse=True)
                amb = bool(inst.get("ambiguous_short") or (inst["canonical"] in AMBIGUOUS_SPEECH_TICKERS))
                compiled.append((inst["canonical"], pat_ci, pat_cs, aliases, amb, str(inst.get("asset_class") or "futures")))

            self.instruments = merged
            self.by_canonical = {i["canonical"]: i for i in merged}
            by_var: dict[str, dict[str, Any]] = {}
            for item in merged:
                by_var[item["canonical"]] = item
                for v in item.get("variants") or []:
                    vu = str(v).strip().upper().lstrip("/$")
                    if vu:
                        by_var.setdefault(vu, item)
                        if "/" in vu:
                            by_var.setdefault(vu.replace("/", ""), item)
            for alias_k, alias_target in STATIC_MICRO_TO_CANONICAL.items():
                if alias_target in self.by_canonical:
                    by_var.setdefault(alias_k, self.by_canonical[alias_target])
            self.by_variant = by_var
            self._compiled = compiled
            self._ocr_ticker_pattern = self._compile_ocr_ticker_pattern(merged)
            listeners = list(self._listeners)

        for cb in listeners:
            try:
                cb()
            except Exception:
                pass

    @staticmethod
    def _compile_ocr_ticker_pattern(instruments: list[dict[str, Any]]) -> re.Pattern[str]:
        tokens: list[str] = []
        skip_ocr_words = {"GOLD", "IND", "DOL", "DX", "MET"}
        for item in instruments:
            for v in item.get("variants", []):
                v_clean = str(v).strip().upper()
                if not v_clean or v_clean in skip_ocr_words:
                    continue
                if len(v_clean) == 1 and v_clean.isalpha():
                    # Never match bare single-letter words like `A` / `F` / `C` in raw OCR without `$` or exchange prefix
                    tokens.append(rf"\${re.escape(v_clean)}")
                    continue
                if "/" in v_clean:
                    a, b = v_clean.split("/", 1)
                    tokens.append(f"{re.escape(a)}/?{re.escape(b)}")
                elif v_clean in FUTURES_MONTH_ROOTS:
                    tokens.append(f"{re.escape(v_clean)}(?:[FGHJKMNQUVXZ]\\d{{1,4}}|1!)?")
                else:
                    tokens.append(re.escape(v_clean))
        if not tokens:
            tokens = [r"M?NQ(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?", r"M?ES(?:[FGHJKMNQUVXZ]\d{1,4}|1!)?"]
        uniq = sorted(set(tokens), key=len, reverse=True)
        return re.compile(r"(?<![A-Za-z0-9])(?:/|\$)?(" + "|".join(uniq) + r")(?![A-Za-z0-9])")

    def get_ocr_ticker_pattern(self) -> re.Pattern[str]:
        with self._lock:
            return self._ocr_ticker_pattern

    def get_entry(self, canonical: str | None) -> dict[str, Any] | None:
        if not canonical:
            return None
        with self._lock:
            key = canonical.strip().upper().lstrip("/$")
            if key in self.by_canonical:
                return self.by_canonical[key]
            if key in self.by_variant:
                return self.by_variant[key]
            # Strip trailing futures contract month code (e.g. `MNQH26`, `ESH2026`, `NQ1!`)
            m_fut = re.match(r"^([A-Z0-9]{2,5})(?:[FGHJKMNQUVXZ]\d{1,4}|1!)$", key)
            if m_fut and m_fut.group(1) in self.by_variant:
                return self.by_variant[m_fut.group(1)]
            norm_key, _ = normalize_symbol_code(key)
            if norm_key in self.by_canonical:
                return self.by_canonical[norm_key]
            return self.by_variant.get(norm_key)

    def get_asset_class(self, canonical: str | None) -> str:
        entry = self.get_entry(canonical)
        if entry:
            return str(entry.get("asset_class") or "futures")
        if not canonical:
            return "auto"
        _, inferred = normalize_symbol_code(canonical)
        return inferred

    def is_known_symbol(self, raw_sym: str | None) -> bool:
        if not raw_sym:
            return False
        s = raw_sym.strip().upper().lstrip("/$")
        if self.get_entry(s) is not None:
            return True
        canon, _, _ = self.detect_from_text(s, is_speech=False)
        return canon is not None

    def canonicalize_ocr_ticker(self, raw_ticker: str | None) -> tuple[str | None, str | None]:
        """Resolve an OCR ticker string (e.g. `MNQH26`, `00700.HK`, `BTCUSDT.P`, `NVDA`) to `(canonical, raw)`."""
        if not raw_ticker:
            return (None, None)
        cleaned = raw_ticker.strip().upper().lstrip("/$")
        canon, raw_m, _ = self.detect_from_text(cleaned, is_speech=False)
        if canon:
            return (canon, raw_m or cleaned)
        norm_sym, _ = normalize_symbol_code(cleaned)
        if norm_sym and self.get_entry(norm_sym):
            return (norm_sym, cleaned)
        return (None, None)

    def detect_from_text(
        self,
        text: str,
        *,
        is_speech: bool = False,
        language: str = "en",
        anchor_pos: int | None = None,
    ) -> tuple[str | None, str | None, list[str]]:
        """
        3-tier precision instrument detection returning `(canonical_symbol, raw_match, all_canonicals)`.
        - Picks instrument closest to `anchor_pos` (e.g., trade verb) instead of JSON catalog order.
        - Language-aware & ambiguity-guarded: prevents Spanish `si`/`es`/`dia`/`sol` and English
          everyday words (`coin`, `arm`, `hood`, `link`, `hype`, `met`, `all`, `on`) from false-triggering.
        - Recognizes explicit `$TICKER` cashtags (e.g. `$NVDA`, `$COIN`, `$F`) with high precision!
        """
        if not text:
            return (None, None, [])

        with self._lock:
            compiled = list(self._compiled)

        hits: list[tuple[int, str, str]] = []
        text_lc = text.lower()
        non_en_romance = language in ("es", "pt")

        for canon, pat_ci, pat_cs, aliases, amb_short, asset_class in compiled:
            matched_pos: int | None = None
            matched_raw: str | None = None

            # Tier A: Explicit cashtag `$SYMBOL` (highest confidence for stocks/crypto/custom short tickers!)
            if canon.replace(".", "").isalnum() and asset_class != "hk_stock":
                m_cash = re.search(rf"\$({re.escape(canon)})(?![A-Za-z0-9])", text, re.IGNORECASE)
                if m_cash:
                    matched_pos = m_cash.start(1)
                    matched_raw = m_cash.group(1).upper()

            if matched_pos is None:
                if is_speech and amb_short:
                    # Strictly case-sensitive UPPERCASE check first
                    m = pat_cs.search(text)
                    if m:
                        tok_up = m.group(0).upper()
                        # Romance languages: never match bare uppercase SI/ES/DIA/SOL unless prefixed or suffixed
                        if non_en_romance and tok_up in ROMANCE_COLLISION_WORDS:
                            if not re.search(rf"[/\$]{re.escape(tok_up)}\b|\b(?:M?{re.escape(tok_up)}\d|{re.escape(tok_up)}1!|{re.escape(tok_up)}USDT)", text):
                                m = None
                        # Single-letter tickers (e.g. custom `F`, `C`, `X`) never match bare uppercase in speech without `$` or trade verb!
                        if m is not None and len(tok_up) == 1:
                            m = None
                    # Context-guarded lowercase/mixed match ONLY immediately adjacent to explicit trade verb/unit!
                    if m is None and not (non_en_romance and canon in ROMANCE_COLLISION_WORDS):
                        if len(canon) == 1 or canon in ENGLISH_WORD_TICKERS:
                            # Single-letter & everyday English word tickers (`F`, `COIN`, `ARM`, `HOOD`, `LINK`, `HYPE`, `META`):
                            # NEVER match bare `bought coin` / `bought a`; require explicit shares/options/futures/perps framing!
                            ctx_m = re.search(
                                rf"\b(?:\d{{1,5}}\s+)?(?:shares?\s+of|calls?\s+on|puts?\s+on|contracts?\s+of)\s+({re.escape(canon.lower())})\b"
                                rf"|\b({re.escape(canon.lower())})\s+(?:calls?|puts?|shares?|stock|futures?|perps?)\b",
                                text_lc,
                            )
                        else:
                            # Non-word short tickers (e.g. `es`, `gc`, `cl`, `si`, `mu`): allow trade verb or explicit 1-3 digit qty (never 4-5 digit prices like `stopped at 21450 es` or `price is 5840 es`!)
                            ctx_m = re.search(
                                rf"\b(?:long|short|buy(?:ing)?|sell(?:ing)?|bought|sold|calls?\s+on|puts?\s+on"
                                rf"|\d{{1,5}}\s+(?:shares?|contracts?|lots?|minis?|micros?)\s+of"
                                rf"|(?<!\bat\s)(?<!\bis\s)(?<!\bto\s)(?<!\bfrom\s)(?<!\bnear\s)(?<!\baround\s)\d{{1,3}})\s+({re.escape(canon.lower())})\b"
                                rf"|\b({re.escape(canon.lower())})\s+(?:calls?|puts?|shares?|stock|futures?|perps?|breakout|longs?|shorts?)\b",
                                text_lc,
                            )
                        if ctx_m:
                            grp = 1 if ctx_m.group(1) else 2
                            matched_pos = ctx_m.start(grp)
                            matched_raw = ctx_m.group(grp).upper()
                    elif m is not None:
                        matched_pos = m.start()
                        matched_raw = m.group(0).upper()
                else:
                    # Non-ambiguous symbols or OCR mode
                    if asset_class == "hk_stock" or (asset_class == "intl_equity" and "." in canon):
                        m = pat_ci.search(text)
                    elif len(canon) == 1 and canon.isalpha():
                        # 1-letter custom symbol without `$` requires trade context even outside amb_short
                        m = None
                    else:
                        m = pat_ci.search(text)
                    if m is not None:
                        matched_pos = m.start()
                        matched_raw = m.group(0).upper()

            if matched_pos is None:
                for al in aliases:
                    if is_speech and (al.upper() in AMBIGUOUS_SPEECH_TICKERS or (len(al) <= 2 and al.isascii())):
                        continue
                    is_ascii = all(ord(ch) < 128 for ch in al)
                    if is_ascii:
                        am = re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", text_lc)
                        if am:
                            matched_pos = am.start()
                            matched_raw = al.upper()
                            break
                    else:
                        idx = text_lc.find(al)
                        if idx >= 0:
                            matched_pos = idx
                            matched_raw = al.upper()
                            break

            if matched_pos is not None and matched_raw is not None:
                hits.append((matched_pos, canon, matched_raw))

        if not hits:
            return (None, None, [])

        if anchor_pos is not None:
            hits.sort(key=lambda h: (abs(h[0] - anchor_pos), h[0]))
        else:
            hits.sort(key=lambda h: h[0])

        all_canon = list(dict.fromkeys(h[1] for h in hits))
        return (hits[0][1], hits[0][2], all_canon)

    def get_oracle_hit_threshold(self, instrument: str | None) -> float:
        ac = self.get_asset_class(instrument)
        return ASSET_ORACLE_HIT_PCT.get(ac, 0.08)

    def get_yahoo_symbol(self, instrument: str | None) -> str | None:
        if not instrument:
            return None
        raw = instrument.strip().upper().lstrip("/$")
        if not raw or raw in ("—", "！"):
            return None
        if raw in STATIC_YAHOO_SYMBOL_MAP:
            return STATIC_YAHOO_SYMBOL_MAP[raw]
        entry = self.get_entry(raw)
        if entry:
            canon = entry["canonical"]
            if canon in STATIC_YAHOO_SYMBOL_MAP:
                return STATIC_YAHOO_SYMBOL_MAP[canon]
        norm_sym, inferred_ac = normalize_symbol_code(raw)
        if norm_sym in STATIC_YAHOO_SYMBOL_MAP:
            return STATIC_YAHOO_SYMBOL_MAP[norm_sym]
        if entry is None:
            entry = self.get_entry(norm_sym)
        ac = str(entry.get("asset_class")) if entry else inferred_ac
        target = entry["canonical"] if entry else norm_sym
        if ac == "crypto":
            return f"{target}-USD"
        if ac == "forex_cfd":
            clean_fx = target.replace("/", "")
            if len(clean_fx) == 6 and clean_fx.isalpha():
                return f"{clean_fx}=X"
            return None
        if ac in ("us_etf", "us_stock"):
            # Yahoo uses hyphen for share classes (`BRK.B` -> `BRK-B`)
            if re.fullmatch(r"[A-Z]{1,6}(?:[.\-][A-Z]{1,2})?", target):
                return target.replace(".", "-")
            return None
        if ac in ("hk_stock", "intl_equity"):
            if re.fullmatch(r"[A-Z0-9]{1,8}\.[A-Z]{1,3}", target):
                return target
            return None
        return None

    def get_binance_symbol(self, instrument: str | None) -> str | None:
        """Return Binance spot USDT pair (e.g. `BTCUSDT`, `HYPEUSDT`) for crypto assets, else None."""
        if not instrument:
            return None
        raw = instrument.strip().upper().lstrip("/$")
        entry = self.get_entry(raw)
        norm_sym, inferred_ac = normalize_symbol_code(raw)
        if entry is None:
            entry = self.get_entry(norm_sym)
        ac = str(entry.get("asset_class")) if entry else inferred_ac
        target = entry["canonical"] if entry else norm_sym
        if ac != "crypto":
            return None
        if re.fullmatch(r"[A-Z0-9]{2,10}", target):
            return f"{target}USDT"
        return None

    def build_whisper_prompt(
        self,
        language: str | None = "en",
        market_profile: str | None = "auto",
        channel_instruments: list[str] | None = None,
    ) -> str:
        """Build a compact (<224 Whisper tokens) domain-conditioned initial_prompt per stream."""
        lang = language if language in ("en", "es", "pt", "zh", "yue") else "en"
        mp = (market_profile or "auto").strip().lower()
        # Map granular profiles to prompt buckets
        bucket = mp if mp in _BASE_WHISPER_PROMPTS else ("us_equity" if mp in ("us_etf", "us_stock") else ("hk_equity" if mp == "hk_stock" else "auto"))
        lang_map = _BASE_WHISPER_PROMPTS.get(bucket, _BASE_WHISPER_PROMPTS["auto"])
        # Never fall back to English for non-English streams; use the stream's own language auto prompt first!
        base = lang_map.get(lang) or _BASE_WHISPER_PROMPTS["auto"].get(lang) or _BASE_WHISPER_PROMPTS["auto"]["en"]

        extra_terms: list[str] = []
        for sym in (channel_instruments or [])[:6]:
            s = str(sym or "").strip().upper()
            if s and s not in ("—", "！") and s not in base:
                entry = self.get_entry(s)
                if entry and lang in ("zh", "yue") and entry.get("zh_name") and entry["zh_name"] != s:
                    extra_terms.append(f"{entry['zh_name']} {s}")
                else:
                    extra_terms.append(s)

        with self._lock:
            custom_entries = [i for i in self.instruments if i.get("custom")]

        for ce in custom_entries[:8]:
            tok = ce["canonical"]
            if tok not in base and tok not in extra_terms:
                if lang in ("zh", "yue") and ce.get("zh_name") and ce["zh_name"] != tok:
                    extra_terms.append(f"{ce['zh_name']} {tok}")
                else:
                    extra_terms.append(tok)

        if not extra_terms:
            return base
        # Keep total prompt concise so Whisper never silently truncates core vocabulary
        suffix = ", ".join(extra_terms[:10])
        prefix = " 關注標的：" if lang in ("zh", "yue") else " Watchlist: "
        return f"{base}{prefix}{suffix}."

    def get_catalog_payload(self) -> list[dict[str, Any]]:
        """Lightweight metadata payload for frontend filters, Watchlist display, and localized names."""
        with self._lock:
            return [
                {
                    "canonical": i["canonical"],
                    "name": i.get("name") or i["canonical"],
                    "zh_name": i.get("zh_name") or i["canonical"],
                    "asset_class": i.get("asset_class") or "futures",
                    "category": i.get("category") or i.get("asset_class") or "futures",
                    "custom": bool(i.get("custom", False)),
                }
                for i in self.instruments
            ]
