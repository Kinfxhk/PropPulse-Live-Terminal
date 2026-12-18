"""
Multimodal Trading Signal, Strict `！` Conflict/Uncertainty Engine, Congruence Scorer,
and Top-Bar Prop Firm Consensus Calculator (Phase-1 Hardened).

HARD INVARIANT (User Rule):
Whenever there is a contradiction or insufficient evidence where the system cannot
make a reasonable judgment, it MUST output `！` with a clear reason — NEVER guess!
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.models_schema import (
    ConflictDetail,
    CongruenceInfo,
    TileState,
    UNCERTAIN_MARK,
    UserSettings,
)
from backend.slm_refiner import LocalSLMRefiner

ROOT = Path(__file__).resolve().parent.parent
INST_DICT_PATH = ROOT / "data" / "instruments_dict.json"

# ---- Guard filters (Negation, Hypothetical, Past-Tense Recap, Third-Party Chat, Promo) ----
RE_PROMO_NOISE = re.compile(
    r"\b(?:use\s+code|promo\s+code|coupon\s+code|\d+%\s+off|free\s+\$?\d+k?\s+(?:eval|account|combine)|"
    r"hit\s+the\s+like\s+button|smash\s+the\s+like|link\s+in\s+(?:the\s+)?description|giveaway)\b",
    re.IGNORECASE,
)
RE_EDUCATIONAL_ADVICE = re.compile(
    r"\b(?:always\s+respect\s+your|never\s+break\s+your|make\s+sure\s+you\s+set\s+your|when\s+you\s+enter\s+(?:long|short))\b",
    re.IGNORECASE,
)
RE_NEGATED_LONG = re.compile(
    r"(?:\b(?:not|don't|do\s+not|ain't|never|no\s+way\s+i(?:'m| am))\s+(?:going\s+long|taking\s+(?:a\s+)?long|buying|entering\s+long|long\s+here)\b|"
    r"\bno\s+estoy\s+largo\b|\bn[ãa]o\s+estou\s+comprado\b|唔做多|不做多|沒進場做多|唔會買)",
    re.IGNORECASE,
)
RE_NEGATED_SHORT = re.compile(
    r"(?:\b(?:not|don't|do\s+not|ain't|never|no\s+way\s+i(?:'m| am))\s+(?:going\s+short|taking\s+(?:a\s+)?short|selling|entering\s+short|short\s+here)\b|"
    r"\bno\s+estoy\s+corto\b|\bn[ãa]o\s+estou\s+vendido\b|唔做空|不做空|沒進場做空|唔會沽)",
    re.IGNORECASE,
)
RE_CONDITIONAL_HYPOTHETICAL = re.compile(
    r"\b(?:if\s+(?:it|we|price|nq|es|gc|cl|ym|i)\b|if\s+i\s+had|would\s+have\s+(?:bought|sold|made|been\s+up)|"
    r"i'd\s+be\s+up|almost\s+got\s+filled|missed\s+(?:my|the)\s+fill|didn't\s+get\s+filled|"
    r"was\s+about\s+to|thinking\s+about\s+(?:going|taking)|might\s+go\s+(?:long|short))\b",
    re.IGNORECASE,
)
RE_PAST_RECAP = re.compile(
    r"\b(?:yesterday|last\s+week|last\s+night|earlier\s+today|earlier\s+i\s+(?:bought|sold|took|made)|"
    r"this\s+morning\s+i\s+(?:bought|sold|took)|back\s+at\s+the\s+open|on\s+monday|on\s+friday|in\s+the\s+recap)\b",
    re.IGNORECASE,
)
RE_THIRD_PARTY = re.compile(
    r"\b(?:someone\s+in\s+chat|in\s+the\s+chat\s+(?:bought|sold|went\s+(?:long|short)|is\s+(?:long|short))|"
    r"my\s+(?:buddy|friend)\s+(?:bought|sold|went\s+(?:long|short)|is\s+(?:long|short)|got\s+stopped)|"
    r"chat\s+says?|viewer\s+(?:bought|sold|went\s+(?:long|short)))\b",
    re.IGNORECASE,
)
RE_SIM_SPEECH = re.compile(
    r"(?:\b(?:sim\s+account|on\s+(?:my\s+)?sim\b|demo\s+account|paper\s+trad(?:e|ing)|practice\s+account|bar\s+replay|doesn(?:'t| not)\s+count)\b|"
    r"模擬倉|模擬單|模擬戶口)",
    re.IGNORECASE,
)
RE_COPY_ACCOUNTS = re.compile(
    r"\b(?:across|on)\s+(\d{1,2})\s+(?:apex|topstep|tradeify|funded|copy[\-\s]*traded|eval|pa|xfa)?\s*accounts?\b",
    re.IGNORECASE,
)

# ---- Multi-language trade & sentiment regexes (ASCII uses \b; CJK/Cantonese NEVER uses \b!) ----
RE_LONG_ENTRY = re.compile(
    r"(?:\b(?:i(?:'m| am)?\s+(?:in\s+)?long|entered\s+long|going\s+long|bought\s+\d|taking\s+(?:a\s+)?long|"
    r"filled\s+(?:on\s+)?long|got\s+tagged\s+in\s+long|flipping\s+long|reversed?\s+(?:from\s+short\s+)?to\s+long|"
    r"long\s+\d{1,4}(?:\.\d+)?\s*(?:nq|mnq|es|mes|gc|mgc|cl|mcl|ym|mym|rty|m2k|xauusd|us30|contracts?|minis?|micros?|lots?)|"
    r"estoy\s+largo|entr[eé]\s+(?:en\s+)?compra|compr[eé]\s+\d|estou\s+comprado|comprado\s+no)\b|"
    r"進場做多|已做多|買入進場|入咗多|做多進場|買入\d+口)",
    re.IGNORECASE,
)
RE_SHORT_ENTRY = re.compile(
    r"(?:\b(?:i(?:'m| am)?\s+(?:in\s+)?short|entered\s+short|going\s+short|sold\s+\d|taking\s+(?:a\s+)?short|"
    r"filled\s+(?:on\s+)?short|got\s+tagged\s+in\s+short|flipping\s+short|reversed?\s+(?:from\s+long\s+)?to\s+short|"
    r"short\s+\d{1,4}(?:\.\d+)?\s*(?:nq|mnq|es|mes|gc|mgc|cl|mcl|ym|mym|rty|m2k|xauusd|us30|contracts?|minis?|micros?|lots?)|"
    r"estoy\s+corto|entr[eé]\s+(?:en\s+)?venta|vend[ií]\s+\d|estou\s+vendido|vendido\s+no)\b|"
    r"進場做空|已做空|賣出進場|入咗空|沽空進場|做空\d+口|沽空\d+[口張])",
    re.IGNORECASE,
)
RE_GENERIC_ENTRY = re.compile(
    r"(?:\b(?:i(?:'m| am)\s+in\s+(?:a\s+trade|the\s+trade|now|here|it)|just\s+got\s+filled|order\s+filled|"
    r"we(?:'re| are)\s+in\s+the\s+trade|got\s+tagged\s+in)\b|已進場|成交了|入咗場)",
    re.IGNORECASE,
)
RE_FLAT_WAIT = re.compile(
    r"(?:\b(?:not\s+in\s+yet|i(?:'m| am)\s+(?:not\s+in|flat|out\s+of\s+the\s+market|all\s+flat)|"
    r"(?:still\s+waiting|i(?:'m| am)\s+waiting)(?!\s+(?:for\s+(?:my\s+)?(?:tp|target|runner|it\s+to\s+hit\s+target)))|"
    r"no\s+trades?(?:\s+yet|\s+today)?|sitting\s+on\s+(?:my\s+)?hands|hands\s+off|not\s+touching\s+this|"
    r"haven(?:'t| not)\s+taken|no\s+estoy\s+dentro|esperando|estou\s+zerado|aguardando)\b|"
    r"還沒進場|未下單|仲未入|未落單|先觀望|空倉|無單)",
    re.IGNORECASE,
)
RE_PARTIAL_EXIT = re.compile(
    r"(?:\b(?:scaled\s+out|trimmed\s+\d|took\s+partials?|taking\s+partials?|leaving\s+\d?\s*runners?|still\s+(?:long|short)\s+\d)\b|"
    r"減倉|先平一半|留尾倉)",
    re.IGNORECASE,
)
RE_SCALE_IN = re.compile(
    r"(?:\b(?:added\s+\d+\s+more|adding\s+\d+\s+more|scaled\s+in|scaling\s+in|averaging\s+down)\b|加倉|補倉)",
    re.IGNORECASE,
)
RE_BREAKEVEN_STOP = re.compile(
    r"(?:\b(?:mov(?:e|ing|ed)\s+(?:my\s+)?stops?\s+to\s+(?:breakeven|be)|stops?\s+(?:at|to)\s+(?:breakeven|be)|set\s+stop\s+to\s+be)\b|"
    r"止損移到保本|移至保本|推保本)",
    re.IGNORECASE,
)
RE_EXIT_WIN = re.compile(
    r"(?:\b(?:took\s+profit|tp\d?\s*(?:hit|smashed)|target\s+hit|locked\s+in\s+(?:profit|gains?|\$\d)|"
    r"nice\s+winner|bagged\s+it|closed\s+(?:in\s+)?profit|i(?:'m| am)\s+up\s+\$\d|made\s+\$\d|"
    r"green\s+(?:on\s+the\s+)?day|gain\s+no\s+dia|gan[eé]\s+\$?\d)\b|"
    r"獲利了結|止盈|今天賺|賺咗)",
    re.IGNORECASE,
)
RE_DAY_GREEN_CLAIM = re.compile(
    r"(?:\b(?:green\s+(?:on\s+the\s+)?day|up\s+on\s+the\s+day|gain\s+no\s+dia)\b|今天賺|當日盈利|今日賺)",
    re.IGNORECASE,
)
RE_TRADE_LOSS = re.compile(
    r"(?:\b(?:stopped\s+out|wicked\s+out|stop\s+(?:got\s+)?hit|took\s+a\s+loss|lost\s+\$\d|stopado|perdi|perd[ií])\b|"
    r"停損|止蝕|止損了|輸咗一單)",
    re.IGNORECASE,
)
RE_DAY_RED_CLAIM = re.compile(
    r"(?:\b(?:red\s+(?:on\s+the\s+)?day|down\s+\$\d+\s+(?:on\s+the\s+day|today)|"
    r"hit\s+(?:my\s+)?(?:dll|mll|daily\s+loss\s+limit|max\s+loss)|locked\s+(?:me\s+)?out|"
    r"auto[\-\s]?liq(?:uidated)?|trailing\s+drawdown\s+(?:got|hit|blew)|"
    r"blew\s+(?:the\s+|my\s+)?(?:eval|account|funded|xfa|pa|combine)|"
    r"done\s+for\s+the\s+day.*(?:red|loss)|cooked\s+for\s+the\s+day)\b|"
    r"爆倉|輸爆日限|今天輸|今日輸|虧損收工)",
    re.IGNORECASE,
)
RE_EXIT_FLAT = re.compile(
    r"(?:\b(?:flattened|i(?:'m| am)\s+flat\s+now|out\s+of\s+the\s+trade|closed\s+(?:it|out|position)|"
    r"scratch(?:ed)?\s+(?:the\s+trade|it)|stopped\s+(?:out\s+)?at\s+breakeven|out\s+at\s+breakeven|"
    r"cerr[eé]\s+(?:la\s+operaci[oó]n|posici[oó]n)|zerei)\b|"
    r"平倉了|平咗倉|出來了|走人)",
    re.IGNORECASE,
)
RE_BULL_BIAS = re.compile(
    r"(?:\b(?:bullish|looking\s+(?:for\s+)?longs?|bias\s+is\s+(?:up|long|bull)|want\s+to\s+buy|going\s+higher|alcista|comprador)\b|"
    r"看升|看漲|睇升|偏多)",
    re.IGNORECASE,
)
RE_BEAR_BIAS = re.compile(
    r"(?:\b(?:bearish|looking\s+(?:for\s+)?shorts?|bias\s+is\s+(?:down|short|bear)|want\s+to\s+sell|going\s+lower|bajista|vendedor)\b|"
    r"看跌|睇跌|偏空)",
    re.IGNORECASE,
)
RE_HEDGING_WORDS = re.compile(
    r"(?:\b(?:technically|on\s+my\s+other\s+account|actually\s+i\s+took|kind\s+of\s+in)\b|另一個戶口)",
    re.IGNORECASE,
)
# Bilingual speech disfluency detectors (self-corrections / retractions + restarts / stutters, 0 extra RAM)
RE_SELF_CORRECTION = re.compile(
    r"(?:\b(?:no\s+wait|wait\s+no|actually\s+no|no\s+actually|never\s*mind|scratch\s+that|"
    r"i\s+mean[,\s—-]+no|i\s+made\b[^.!?]{0,18}\bno\b|i\s+make\b[^.!?]{0,18}\bno\b|"
    r"i(?:'m| am)\s+(?:in|long|short)\b[^.!?]{0,18}\b(?:no|wait|actually\s+i(?:'m| am)\s+not|flat)|"
    r"sorry\s+no|not\s+long[,\s]+short|not\s+short[,\s]+long)\b|"
    r"(?:唔係唔係|等陣唔係|唔係[，,\s]*其實|講錯咗|講錯了|我係話唔係|收返|唔係做多|唔係做空|其實冇入場|其實我冇))",
    re.IGNORECASE,
)
RE_WORD_RESTART = re.compile(
    r"(?:\b([a-z]{1,8})(?:[\-–—,\.\s]+)\1\b|\b([a-z]{2,8}\s+[a-z]{2,8})\s+(?:[\-–—,\.]\s*)?\2\b|"
    r"(我|其實|即係|就係|咁|呢個|佢)\s*[，,、…\.\-—\s]{0,2}\3)",
    re.IGNORECASE,
)
RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
RE_LATIN_WORD = re.compile(r"[A-Za-z0-9']+")


def detect_speech_disfluencies(text: str, language: str = "en") -> dict[str, Any]:
    """
    Lightweight bilingual disfluency & cadence metrics (<0.1ms, 0 extra models):
    - `self_corrections`: mid-sentence retractions / verbal pivots ('I make... no', 'no wait', '唔係唔係')
    - `restarts`: immediate stutters / repeated phrase restarts ('I- I', 'you could... you could', '我…我')
    - `word_count`: unified EN word + CJK semantic-word estimate for `speech_rate_wps`
    """
    s = (text or "").strip()
    if not s:
        return {"self_corrections": 0, "restarts": 0, "word_count": 0.0}
    sc_hits = len(RE_SELF_CORRECTION.findall(s))
    rs_hits = len(RE_WORD_RESTART.findall(s))
    latin_n = len(RE_LATIN_WORD.findall(s))
    cjk_n = len(RE_CJK_CHAR.findall(s))
    wc = round(latin_n + cjk_n * 0.58, 1)
    return {"self_corrections": sc_hits, "restarts": rs_hits, "word_count": wc}
# Supports 1–4 digits AND decimal CFD lots (`2.5 lots`), while rejecting `10 ES points`!
RE_SIZE = re.compile(
    r"(?:(?<!\d\.)\b(\d{1,4}(?:\.\d{1,2})?)\s*(?:contracts?|cts?|minis?|micros?|lots?|"
    r"(?:m?nq|m?es|m?ym|m?gc|m?cl|rty|m2k|xauusd|us30)(?!\s*(?:points?|ticks?|handles?)))\b|"
    r"(\d{1,4}(?:\.\d{1,2})?)\s*(?:口|張|手))",
    re.IGNORECASE,
)
# Fixed right boundary `(?!\d)` so `$1500` parses as `1500.0` (never `$150`), and excludes `$50K` / account balances!
RE_MONEY = re.compile(r"([+-]?\s*\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?)(?![0-9KkMm])")
RE_MONEY_ACCT_CTX = re.compile(
    r"\b(?:account|eval|combine|challenge|balance|funded|apex|topstep|tradeify)\b",
    re.IGNORECASE,
)
RE_DAY_PNL_CTX = re.compile(r"\b(?:on\s+the\s+day|for\s+the\s+day|today)\b|今天|今日|當日", re.IGNORECASE)

# Pre-move directional prediction patterns (EN + ZH) for the "I Told You" Prediction Oracle
RE_PRED_BULL = re.compile(
    r"(?:\b(?:going\s+to|gonna|will|expect(?:ing)?|watch\s+(?:it|this|[a-z]{2,6})\s+to?|about\s+to|looking\s+for|think\s+(?:it|we|[a-z]{2,6})\s+(?:will|gonna|'ll)?)\s+"
    r"(?:rip|pump|rally|squeeze|break\s*(?:up|higher|out)|push\s+higher|go\s+(?:up|higher|long)|moon|bounce|run\s+up|hit\s+new\s+highs)\b|"
    r"\b(?:bullish\s+on|calls\s+on|next\s+stop\s+(?:is\s+)?higher|target(?:ing)?\s+(?:higher|upside))\b|"
    r"(?:睇升|看升|看漲|看多|必升|會升|會漲|準備抽升|衝上去|破頂|反彈向上|目標向上))",
    re.IGNORECASE,
)
RE_PRED_BEAR = re.compile(
    r"(?:\b(?:going\s+to|gonna|will|expect(?:ing)?|watch\s+(?:it|this|[a-z]{2,6})\s+to?|about\s+to|looking\s+for|think\s+(?:it|we|[a-z]{2,6})\s+(?:will|gonna|'ll)?)\s+"
    r"(?:dump|crash|drop|flush|tank|sell\s*off|break\s*(?:down|lower)|push\s+lower|go\s+(?:down|lower|short)|puke|roll\s+over|hit\s+new\s+lows)\b|"
    r"\b(?:bearish\s+on|puts\s+on|next\s+stop\s+(?:is\s+)?lower|target(?:ing)?\s+(?:lower|downside))\b|"
    r"(?:睇跌|看跌|看空|必跌|會跌|準備插水|插落去|破底|跌穿|崩盤|目標向下))",
    re.IGNORECASE,
)
RE_PRED_NEG = re.compile(
    r"(?:\b(?:not|don'?t|won'?t|never|isn'?t|aren'?t|wouldn'?t)\s+(?:going\s+to|gonna|think|expect|bullish|bearish|rip|dump|rally|drop|crash)\b|"
    r"(?:唔會升|唔會跌|不會升|不會跌|唔睇升|唔睇跌|不看升|不看跌))",
    re.IGNORECASE,
)
RE_PRED_TARGET = re.compile(
    r"(?:\b(?:to|target(?:ing)?|hit|reach|at)\s+(\d{3,6}(?:\.\d{1,2})?)\b|(?:目標(?:價)?|去到|見到)\s*(\d{3,6}(?:\.\d{1,2})?))",
    re.IGNORECASE,
)
RE_I_TOLD_YOU = re.compile(
    r"(?:\b(?:i\s+told\s+you(?:\s+(?:so|guys|all))?|told\s+(?:you|ya|y'?all)(?:\s+(?:so|guys))?|called\s+it|"
    r"i\s+called\s+(?:that|this|the\s+(?:top|bottom|move|drop|rip|dump|rally|bounce))|"
    r"just\s+like\s+i\s+said|as\s+i\s+(?:predicted|called|said)|sniper\s+call|boom\s+called\s+it|who\s+called\s+it)\b|"
    r"(?:我早講過|一早講咗|一早話咗|早話咗|我早說過|我就說|我就話|講中晒|中晒|神預言|正如我所說|話咗會升|話咗會跌|早就講咗))",
    re.IGNORECASE,
)

# Ambiguous 2-letter tickers that collide with everyday Spanish/Portuguese/English words
AMBIGUOUS_SHORT_TICKERS = {"SI", "ES", "CL", "GC", "NG", "HG", "ZB", "ZN", "ZC", "ZS", "ZW"}

# Canonical micro -> clean normalized micro symbol when merge_micro_contracts=False
MICRO_STRIP_MONTH = re.compile(r"^(M?(?:NQ|ES|YM|GC|CL|6E|6B|6J|6A|6C)|M2K|RTY|SIL|MBT|MET|NKD|ZB|ZN|ZC|ZS|ZW)(?:[FGHJKMNQUVXZ]\d{1,4}|1!)$")


def normalize_unmerged_contract(raw_contract: str | None, fallback_canon: str) -> str:
    """Strip month/year suffixes (MNQH26 -> MNQ) so unmerged micro buckets never fragment."""
    if not raw_contract:
        return fallback_canon
    rc = raw_contract.strip().upper().lstrip("/")
    m = MICRO_STRIP_MONTH.match(rc)
    if m:
        return m.group(1)
    if rc in ("MNQ", "MES", "MYM", "M2K", "MGC", "MCL", "M6E", "M6B", "M6J", "M6A", "M6C", "SIL", "MBT", "MET",
              "NQ", "ES", "YM", "RTY", "GC", "CL", "SI", "HG", "NG", "6E", "6B", "6J", "6A", "6C",
              "USDJPY", "USDCAD", "GBPJPY", "USDCHF", "XAUUSD", "XAGUSD", "US30", "US100", "US500", "GER40", "DAX", "BTC", "ETH", "SOL"):
        return rc
    return fallback_canon


class InstrumentNormalizer:
    def __init__(self, dict_path: Path = INST_DICT_PATH):
        data = json.loads(dict_path.read_text(encoding="utf-8"))
        self.instruments: list[dict[str, Any]] = data["instruments"]
        self.by_canonical: dict[str, dict[str, Any]] = {i["canonical"]: i for i in self.instruments}
        self._compiled: list[tuple[str, re.Pattern[str], re.Pattern[str], list[str]]] = []
        for inst in self.instruments:
            raw_rx = inst["contract_regex"].replace(r"1!)?\b", r"1!)?(?![A-Za-z0-9])")
            if raw_rx.endswith(r"\b"):
                raw_rx = raw_rx[:-2] + r"(?![A-Za-z0-9])"
            pat_ci = re.compile(raw_rx, re.IGNORECASE)
            pat_cs = re.compile(raw_rx)
            aliases = sorted(inst["spoken_aliases"], key=len, reverse=True)
            self._compiled.append((inst["canonical"], pat_ci, pat_cs, aliases))

    def detect_from_text(
        self,
        text: str,
        *,
        is_speech: bool = False,
        language: str = "en",
        anchor_pos: int | None = None,
    ) -> tuple[str | None, str | None, list[str]]:
        """
        Returns (canonical_symbol, raw_contract_match, all_detected_canonicals).
        - Picks instrument closest to `anchor_pos` (e.g. trade verb) instead of JSON catalog order!
        - Language-aware: prevents Spanish 'si' -> SI and 'es' -> ES false positives while
          allowing lowercase English trading context ('long 2 es', 'buying cl').
        """
        if not text:
            return (None, None, [])
        hits: list[tuple[int, str, str]] = []  # (char_pos, canonical, raw_match)
        text_lc = text.lower()
        non_en_romance = language in ("es", "pt")

        for canon, pat_ci, pat_cs, aliases in self._compiled:
            matched_pos: int | None = None
            matched_raw: str | None = None

            if is_speech and canon in AMBIGUOUS_SHORT_TICKERS:
                m = pat_cs.search(text)
                if m and non_en_romance and m.group(0).upper() in ("SI", "ES") and not re.search(r"[/\$](?:ES|SI)\b|\b(?:M?ES\d|ES1!|SI1!)", text):
                    m = None
                # Allow lowercase English short ticker ONLY when immediately preceded by qty or buy/sell/long/short verb!
                if m is None and not non_en_romance:
                    ctx_m = re.search(
                        rf"\b(?:long|short|buy(?:ing)?|sell(?:ing)?|bought|sold|\d{{1,4}})\s+({canon.lower()})\b",
                        text_lc,
                    )
                    if ctx_m:
                        matched_pos = ctx_m.start(1)
                        matched_raw = ctx_m.group(1).upper()
                if m is not None:
                    matched_pos = m.start()
                    matched_raw = m.group(0).upper()
            else:
                m = pat_ci.search(text)
                if m is not None:
                    matched_pos = m.start()
                    matched_raw = m.group(0).upper()

            if matched_pos is None:
                for al in aliases:
                    if is_speech and len(al) <= 2 and al.upper() in AMBIGUOUS_SHORT_TICKERS:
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

        # Order by proximity to trade verb if present, else by order of appearance in utterance!
        if anchor_pos is not None:
            hits.sort(key=lambda h: (abs(h[0] - anchor_pos), h[0]))
        else:
            hits.sort(key=lambda h: h[0])

        all_canon = list(dict.fromkeys(h[1] for h in hits))
        return (hits[0][1], hits[0][2], all_canon)


class FusionEngine:
    def __init__(self):
        self.normalizer = InstrumentNormalizer()
        self.slm = LocalSLMRefiner()
        # Remember each channel's recent verbal claim for 25s (with timestamp)
        self._recent_claims: dict[str, tuple[float, dict[str, Any]]] = {}
        # Track when direction_bias was last refreshed (15-min TTL decay)
        self._bias_updated_at: dict[str, float] = {}
        # Track OCR position direction transitions: (last_scr_dir, entered_from_flat, changed_mono_ts)
        self._ocr_dir_state: dict[str, tuple[str | None, bool, float]] = {}

    def extract_prediction_and_brag(
        self,
        text: str,
        *,
        language: str = "en",
        default_instrument: str | None = None,
    ) -> dict[str, Any]:
        """
        Bilingual (EN + ZH) detector for:
        1. Pre-move directional predictions (`prediction_call`) with optional target price
        2. Post-move "I Told You" / "Called it" brag claims (`i_told_you_claim`) for Oracle fact-checking!
        """
        out: dict[str, Any] = {"prediction": None, "i_told_you": None}
        if not text or not text.strip():
            return out
        raw = text.strip()
        if RE_THIRD_PARTY.search(raw):
            return out

        inst, raw_c, _ = self.normalizer.detect_from_text(raw, is_speech=True, language=language)
        eff_inst = inst or (default_instrument if default_instrument and default_instrument != "—" else None)

        # 1. Detect "I Told You" / "Called it" / "我早講過" claims
        if RE_I_TOLD_YOU.search(raw):
            claimed_dir: str | None = None
            if re.search(r"\b(?:up|higher|rip|pump|rally|long|bounce)\b|升|漲|彈|多", raw, re.IGNORECASE):
                claimed_dir = "LONG"
            elif re.search(r"\b(?:down|lower|dump|drop|crash|short|flush)\b|跌|插|空|崩", raw, re.IGNORECASE):
                claimed_dir = "SHORT"
            out["i_told_you"] = {
                "instrument": eff_inst,
                "claimed_direction": claimed_dir,
                "quote": raw[:220],
            }
            return out

        # 2. Detect pre-move directional predictions (excluding past-tense recaps & negations)
        if RE_PAST_RECAP.search(raw) or RE_PRED_NEG.search(raw):
            return out

        has_bull = bool(RE_PRED_BULL.search(raw))
        has_bear = bool(RE_PRED_BEAR.search(raw))
        if has_bull and not has_bear:
            pred_dir = "LONG"
        elif has_bear and not has_bull:
            pred_dir = "SHORT"
        else:
            return out

        target_price: float | None = None
        tm = RE_PRED_TARGET.search(raw)
        if tm:
            try:
                target_price = float(tm.group(1) or tm.group(2))
            except Exception:
                target_price = None

        out["prediction"] = {
            "instrument": eff_inst or "NQ",
            "raw_contract": raw_c,
            "direction": pred_dir,
            "target_price": target_price,
            "quote": raw[:220],
        }
        return out

    def clear_channel_context(self, channel_id: str) -> None:
        """Clear cached verbal claims, OCR transition history & bias TTL on reconnect, host switch, or seek."""
        self._recent_claims.pop(channel_id, None)
        self._bias_updated_at.pop(channel_id, None)
        self._ocr_dir_state.pop(channel_id, None)

    def parse_utterance(self, text: str, language: str = "en") -> dict[str, Any]:
        """Extract structured trading intent & guards from a single transcript utterance."""
        if not text or RE_PROMO_NOISE.search(text) or RE_EDUCATIONAL_ADVICE.search(text):
            return {
                "instrument": None, "raw_contract": None, "all_instruments": [],
                "long_entry": False, "short_entry": False, "generic_entry": False,
                "flat_wait": False, "partial_exit": False, "scale_in": False,
                "exit_win": False, "day_green_claim": False, "trade_loss": False,
                "day_red_claim": False, "exit_loss": False, "exit_flat": False,
                "bull_bias": False, "bear_bias": False, "hedging": False,
                "is_sim_speech": False, "copy_account_count": None,
                "size_str": None, "money_val": None, "is_day_money": False,
                "is_trade_related": False, "verbal_conflict": None,
            }

        is_conditional = bool(RE_CONDITIONAL_HYPOTHETICAL.search(text))
        is_past_recap = bool(RE_PAST_RECAP.search(text))
        is_third_party = bool(RE_THIRD_PARTY.search(text))
        is_sim_speech = bool(RE_SIM_SPEECH.search(text))
        neg_long = bool(RE_NEGATED_LONG.search(text))
        neg_short = bool(RE_NEGATED_SHORT.search(text))
        be_stop = bool(RE_BREAKEVEN_STOP.search(text))

        block_live_trade = is_conditional or is_past_recap or is_third_party

        m_long = None if (neg_long or block_live_trade) else RE_LONG_ENTRY.search(text)
        m_short = None if (neg_short or block_live_trade) else RE_SHORT_ENTRY.search(text)
        m_gen = None if (neg_long or neg_short or block_live_trade) else RE_GENERIC_ENTRY.search(text)

        long_in = bool(m_long)
        short_in = bool(m_short)
        gen_in = bool(m_gen) and not (long_in or short_in)
        flat_wait = bool(RE_FLAT_WAIT.search(text)) or neg_long or neg_short
        partial_exit = (not block_live_trade) and bool(RE_PARTIAL_EXIT.search(text))
        scale_in = (not block_live_trade) and bool(RE_SCALE_IN.search(text))
        day_green_claim = (not block_live_trade) and bool(RE_DAY_GREEN_CLAIM.search(text))
        exit_win = (not block_live_trade) and (not partial_exit) and bool(RE_EXIT_WIN.search(text))
        trade_loss = (not block_live_trade) and bool(RE_TRADE_LOSS.search(text))
        day_red_claim = (not block_live_trade) and bool(RE_DAY_RED_CLAIM.search(text))
        exit_loss = trade_loss or day_red_claim
        exit_flat = (not block_live_trade) and (not be_stop) and (not partial_exit) and bool(RE_EXIT_FLAT.search(text))
        bull_bias = bool(RE_BULL_BIAS.search(text)) and not neg_long
        bear_bias = bool(RE_BEAR_BIAS.search(text)) and not neg_short
        hedging = bool(RE_HEDGING_WORDS.search(text))

        # Anchor instrument resolution to the trade verb position so "Ignoring NQ, short 2 GC" picks GC!
        anchor_m = m_long or m_short or m_gen
        anchor_pos = anchor_m.start() if anchor_m else None
        canon, raw_ct, all_insts = self.normalizer.detect_from_text(
            text, is_speech=True, language=language, anchor_pos=anchor_pos
        )

        # If both trade_loss and "still green on the day" appear, do NOT misclassify stop-loss as WIN!
        if trade_loss and day_green_claim:
            exit_win = False

        copy_m = RE_COPY_ACCOUNTS.search(text)
        copy_account_count = int(copy_m.group(1)) if copy_m else None

        size_m = RE_SIZE.search(text)
        size_str = size_m.group(0).strip() if size_m else None

        # Extract trade money while skipping account-size references ("$50,000 Topstep account")
        money_val = None
        for mm in RE_MONEY.finditer(text):
            after_ctx = text[mm.end() : mm.end() + 26]
            before_ctx = text[max(0, mm.start() - 18) : mm.start()]
            if RE_MONEY_ACCT_CTX.search(after_ctx) or re.search(r"\b(?:account|balance|threshold|eval|combine)\s*$", before_ctx, re.IGNORECASE):
                continue
            raw_m = mm.group(1).replace("$", "").replace(",", "").replace(" ", "")
            try:
                val = float(raw_m)
                if abs(val) >= 25_000 and not copy_account_count:
                    continue  # Guard against misreading account balances ($50k/$150k) as single-trade PnL
                if exit_loss and val > 0 and not re.search(r"\b(?:up|made)\s+\$", text[max(0, mm.start() - 12) : mm.end()], re.IGNORECASE):
                    val = -val
                money_val = val
                break
            except Exception:
                continue

        is_day_money = bool(RE_DAY_PNL_CTX.search(text)) or day_green_claim or day_red_claim

        is_trade_related = any([
            canon, long_in, short_in, gen_in, flat_wait, partial_exit, scale_in,
            exit_win, exit_loss, exit_flat, bull_bias, bear_bias,
        ])

        # Internal verbal conflict detection (NEVER guess!)
        # Note: Exit + immediate reversal ("Stopped out on long, flipping short 2 NQ") is a FLIP, not a conflict!
        verbal_conflict: str | None = None
        if long_in and short_in:
            verbal_conflict = "同一句發言同時出現做多與做空進場，無法合理判斷"
        elif (long_in or short_in) and flat_wait and not (exit_loss or exit_win or exit_flat):
            verbal_conflict = "發言同時提及進場與未下單/空倉，語意矛盾"
        elif bull_bias and bear_bias and not (long_in or short_in):
            verbal_conflict = "同時表達看升與看跌偏向，無明確單一方向"

        return {
            "instrument": canon,
            "raw_contract": raw_ct,
            "all_instruments": all_insts,
            "long_entry": long_in,
            "short_entry": short_in,
            "generic_entry": gen_in,
            "flat_wait": flat_wait,
            "partial_exit": partial_exit,
            "scale_in": scale_in,
            "exit_win": exit_win,
            "day_green_claim": day_green_claim,
            "trade_loss": trade_loss,
            "day_red_claim": day_red_claim,
            "exit_loss": exit_loss,
            "exit_flat": exit_flat,
            "bull_bias": bull_bias,
            "bear_bias": bear_bias,
            "hedging": hedging,
            "is_sim_speech": is_sim_speech,
            "copy_account_count": copy_account_count,
            "size_str": size_str,
            "money_val": money_val,
            "is_day_money": is_day_money,
            "is_trade_related": is_trade_related,
            "verbal_conflict": verbal_conflict,
        }

    def evaluate_congruence(
        self,
        face_info: dict[str, Any],
        action_info: dict[str, Any],
        voice_stress_pct: float | None,
        parsed_speech: dict[str, Any] | None,
        direct_contradictions: list[ConflictDetail],
    ) -> CongruenceInfo:
        """
        4-Channel Congruence / Observation Consistency scorer.
        Emits `！` (level='！', score=None) whenever baseline is uncalibrated, pose extreme, or no face exists.
        """
        chips: list[str] = []

        def _clip_chip(text: str, max_len: int = 56) -> str:
            s = str(text or "").strip()
            if len(s) <= max_len:
                return s
            cut = s[: max_len - 1].rstrip()
            # Never leave an unclosed parenthesis when clipping a conflict chip!
            if cut.count("(") > cut.count(")"):
                cut = cut.rsplit("(", 1)[0].rstrip()
            if cut.count("（") > cut.count("）"):
                cut = cut.rsplit("（", 1)[0].rstrip()
            return f"{cut}…"

        # Channel 1: Direct Screen-vs-Speech Ground-Truth Contradictions (highest authority!)
        screen_contradictions = [c for c in direct_contradictions if "screen_ocr" in c.sources]
        if screen_contradictions:
            reasons = [c.reason for c in screen_contradictions]
            chips.extend([f"！ {_clip_chip(r)}" for r in reasons[:2]])
            return CongruenceInfo(
                score=18,
                level="LOW",
                display_text="！ 明顯矛盾(口頭與畫面不符)",
                evidence_chips=chips,
                conflict_reason="; ".join(reasons),
            )

        if direct_contradictions and not (face_info.get("face_detected") and face_info.get("calibrated")):
            reasons = [c.reason for c in direct_contradictions]
            return CongruenceInfo(
                score=None,
                level="！",
                display_text="！ 語意矛盾無法判定",
                evidence_chips=[f"！ {_clip_chip(r)}" for r in reasons[:2]],
                conflict_reason="; ".join(reasons),
            )

        cam_kind = str(face_info.get("cam_kind") or ("human_real" if face_info.get("face_detected") else "no_cam"))
        micro_applicable = bool(face_info.get("micro_expression_applicable", True))

        # Honest Voice + OCR Pivot for 2D / Cartoon / VTuber Avatars & Static Logos (NEVER fake facial scores!)
        if cam_kind in ("avatar_2d_vtuber", "static_logo") or (face_info.get("face_detected") and not micro_applicable):
            av_chips: list[str] = []
            if cam_kind == "avatar_2d_vtuber":
                av_chips.append("2D/VTuber皮套：停用臉部微表情，改以聲線＋OCR核對")
            else:
                av_chips.append("靜態圖/Logo：停用臉部追蹤，改以聲線＋OCR監察")
            stressed = voice_stress_pct is not None and voice_stress_pct > 22.0
            hedged = bool(parsed_speech and parsed_speech.get("hedging"))
            if stressed:
                av_chips.append(f"真人聲調緊繃(+{int(voice_stress_pct or 0)}%)")
            if hedged:
                av_chips.append("出現閃爍措辭")
            if stressed and hedged:
                lbl = "VTuber·聲調緊繃" if cam_kind == "avatar_2d_vtuber" else "靜態圖·聲調緊繃"
                return CongruenceInfo(score=None, level="MEDIUM", display_text=lbl, evidence_chips=av_chips[:4])
            lbl = "VTuber·聲線+OCR" if cam_kind == "avatar_2d_vtuber" else "靜態圖·聲線+OCR"
            return CongruenceInfo(score=None, level="HIGH", display_text=lbl, evidence_chips=av_chips[:4])

        face_ok = bool(face_info.get("face_detected"))
        calibrated = bool(face_info.get("calibrated"))

        if not face_ok:
            return CongruenceInfo(
                score=None,
                level="！",
                display_text="！ 未偵測人臉(不猜測)",
                evidence_chips=["鏡頭未見有效人臉，暫不評估臉部"],
                conflict_reason="未偵測有效人臉鏡頭，系統依原則標記「！」不猜測",
            )

        if face_info.get("side_profile"):
            return CongruenceInfo(
                score=None,
                level="！",
                display_text="！ 側臉/低頭角度過大",
                evidence_chips=["頭部偏航 >40° 或俯仰 >25°，暫停微表情判讀"],
                conflict_reason="頭部角度過大或人臉過小時暫停微表情判讀",
            )

        if not calibrated:
            return CongruenceInfo(
                score=None,
                level="！",
                display_text="！ 個人基準線校準中",
                evidence_chips=["收集平靜自然表情基準中"],
                conflict_reason="尚未完成個人表情基準校準，暫不輸出偏移分數",
            )

        penalty = 0
        blinks_5s = int(face_info.get("blinks_last_5s") or 0)
        if blinks_5s >= 4:
            penalty += 18
            chips.append(f"眨眼爆發({blinks_5s}次/5s)")
        if float(face_info.get("lip_delta") or 0.0) > 0.22:
            penalty += 14
            chips.append("抿嘴/壓抑微表情")
        if float(face_info.get("brow_delta") or 0.0) > 0.24:
            penalty += 10
            chips.append("眉間緊鎖壓力")
        if float(face_info.get("smile_asymmetry") or 0.0) > 0.22:
            penalty += 12
            chips.append("不對稱嘴角拉扯")
        if float(face_info.get("cheek_flush_delta") or 0.0) > 4.5:
            penalty += 10
            chips.append(f"臉頰潮紅(+{float(face_info.get('cheek_flush_delta')):.1f})")
        if float(face_info.get("gaze_aversion") or 0.0) > 0.58:
            penalty += 10
            chips.append("視線明顯偏離")
        if face_info.get("head_shake") and parsed_speech and (
            parsed_speech.get("long_entry") or parsed_speech.get("exit_win") or parsed_speech.get("bull_bias")
        ):
            penalty += 22
            chips.append("言語肯定但微搖頭")

        if voice_stress_pct is not None and voice_stress_pct > 22.0:
            penalty += 16
            chips.append(f"聲調緊繃(+{int(voice_stress_pct)}%)")
        if parsed_speech and parsed_speech.get("hedging"):
            penalty += 16
            chips.append("出現閃爍措辭")

        if action_info.get("hand_near_face"):
            penalty += 12
            chips.append("手部觸臉動作")

        score = max(10, min(98, 94 - penalty))
        if not chips:
            chips.append("表情/聲線與個人基準相符")

        if score >= 72:
            return CongruenceInfo(score=score, level="HIGH", display_text=f"畫面語音相符 ({score})", evidence_chips=chips[:4])
        if score >= 45:
            return CongruenceInfo(score=score, level="MEDIUM", display_text=f"表情緊繃偏移 ({score})", evidence_chips=chips[:4])
        return CongruenceInfo(
            score=score,
            level="LOW",
            display_text=f"多訊號明顯偏移 ({score})",
            evidence_chips=chips[:4],
            conflict_reason="多通道微表情/聲調壓力顯著偏離個人基準（僅供覆核參考，非誠信斷言）",
        )

    def apply_multimodal_update(
        self,
        tile: TileState,
        settings: UserSettings,
        *,
        speech_text: str | None = None,
        ocr_info: dict[str, Any] | None = None,
        face_info: dict[str, Any] | None = None,
        action_info: dict[str, Any] | None = None,
        voice_stress_pct: float | None = None,
    ) -> dict[str, Any]:
        """
        Fuse Speech + Screen OCR + Face + Action into TileState.
        Enforces strict `！` on every unresolved contradiction, atomic position flips,
        sim/replay isolation, stale-OCR gating, and bias TTL decay.
        """
        ocr_info = ocr_info or {}
        face_info = face_info or {}
        action_info = action_info or {}
        now_m = time.monotonic()

        parsed = self.parse_utterance(speech_text, language=tile.language) if speech_text else None
        # Optional Phase-3 local SLM verification ONLY when configured & rule-engine sees trade speech
        if parsed and parsed["is_trade_related"] and self.slm.enabled and speech_text:
            slm_out = self.slm.refine(speech_text, language=tile.language)
            if slm_out is not None:
                if (not slm_out["speaker_is_self"]) or slm_out["intent"] in ("recap", "hypothetical", "negated", "other"):
                    parsed["long_entry"] = False
                    parsed["short_entry"] = False
                    parsed["generic_entry"] = False
                    parsed["exit_win"] = False
                    parsed["exit_loss"] = False
                    parsed["exit_flat"] = False
                    parsed["is_trade_related"] = False
                elif slm_out["account_type"] in ("sim", "replay"):
                    parsed["is_sim_speech"] = True

        if parsed and parsed["is_trade_related"]:
            self._recent_claims[tile.channel_id] = (now_m, parsed)

        # Active verbal context: NEVER let non-trade casual chat ("hit like!") wipe an active 25s claim!
        recent_entry = self._recent_claims.get(tile.channel_id)
        recent_valid = recent_entry if (recent_entry and (now_m - recent_entry[0] <= 25.0)) else None
        if parsed and parsed["is_trade_related"]:
            active_claim = parsed
            claim_ts = now_m
        elif recent_valid:
            active_claim = recent_valid[1]
            claim_ts = recent_valid[0]
        else:
            active_claim = None
            claim_ts = 0.0

        conflicts: list[ConflictDetail] = []
        transition: dict[str, Any] = {"event": None}

        if not tile.is_live and not tile.is_replay_test:
            tile.status = "OFFLINE"
            tile.status_light = "grey"
            tile.in_trade_while_red = False
            tile.direction_bias = "FLAT"
            tile.entry_price = None
            tile.entry_time_utc = None
            tile.stop_loss = None
            tile.take_profit = None
            tile.positions.clear()
            return transition

        # Decay stale verbal bias after 15 minutes when not in a trade
        bias_ts = self._bias_updated_at.get(tile.channel_id)
        if tile.status != "IN_TRADE" and bias_ts and (now_m - bias_ts > 900.0):
            tile.direction_bias = "FLAT"
            self._bias_updated_at.pop(tile.channel_id, None)

        prev_status = tile.status
        prev_dir = tile.direction
        prev_inst = tile.instrument

        # Check OCR staleness AND 2-of-3 debouncer confirmation BEFORE instrument / position / PnL resolution!
        ocr_stale = bool(ocr_info.get("is_stale", False))
        ocr_unconfirmed = ocr_info.get("ocr_debounced") is False
        ocr_pos_valid = (not ocr_stale) and (not ocr_unconfirmed)
        ocr_captured_m = float(ocr_info.get("captured_mono_s") or 0.0)
        scr_pos = ocr_info.get("screen_position") if ocr_pos_valid else None
        scr_dir = ocr_info.get("screen_direction") if ocr_pos_valid else None
        scr_pnl = None if ocr_stale else ocr_info.get("pnl_usd")
        scr_pnl_scope = (ocr_info.get("pnl_scope") or "unknown") if not ocr_stale else "unknown"
        scr_day_pnl = None if ocr_stale else ocr_info.get("day_pnl_usd")
        scr_day_pnl_text = None if ocr_stale else ocr_info.get("day_pnl_text")
        scr_unreal_pnl_text = None if ocr_stale else ocr_info.get("unrealized_pnl_text")
        scr_entry_price = ocr_info.get("entry_price") if ocr_pos_valid else None
        scr_stop_loss = ocr_info.get("stop_loss") if ocr_pos_valid else None
        scr_take_profit = ocr_info.get("take_profit") if ocr_pos_valid else None
        scr_chart_tf = None if ocr_stale else ocr_info.get("chart_timeframe")
        scr_chart_clock = None if ocr_stale else ocr_info.get("chart_clock")
        scr_visual_bias = None if ocr_stale else ocr_info.get("chart_visual_bias")

        if scr_chart_tf:
            tile.chart_timeframe = str(scr_chart_tf)
        if scr_chart_clock:
            tile.chart_clock = str(scr_chart_clock)
        if scr_visual_bias in ("LONG", "SHORT"):
            tile.chart_visual_bias = scr_visual_bias
        elif not ocr_stale and ocr_info.get("rr_box_direction") is None and ocr_info.get("price_geometry_direction") is None:
            tile.chart_visual_bias = None

        # Track SIM / REPLAY / EVAL / FUNDED account badges & detected trading platform layout
        ocr_acct = ocr_info.get("account_type")
        if not ocr_stale and ocr_acct and ocr_acct != "unknown":
            tile.account_type = ocr_acct
        ocr_plat = ocr_info.get("platform_detected")
        if not ocr_stale and ocr_plat and ocr_plat != "unknown":
            tile.platform_detected = str(ocr_plat)
        if (not ocr_stale and ocr_info.get("is_sim_or_replay")) or (parsed and parsed.get("is_sim_speech")):
            tile.is_sim_or_replay = True
            if tile.account_type == "unknown":
                tile.account_type = "sim"
        elif not ocr_stale and ocr_acct in ("funded", "live", "eval") and not ocr_info.get("is_sim_or_replay"):
            # Explicit live/funded/eval badge on fresh OCR clears any prior sim/replay flag (H09)
            tile.is_sim_or_replay = False

        # 1. Resolve Instrument (only using FRESH OCR; unconfirmed cold-start OCR must not overwrite active instrument!)
        ocr_text_for_inst = (ocr_info.get("ticker") or "") if (not ocr_stale and (ocr_pos_valid or not tile.positions)) else ""
        ocr_canon, ocr_raw, _ = self.normalizer.detect_from_text(ocr_text_for_inst)
        sp_canon = active_claim["instrument"] if active_claim else None
        sp_raw = active_claim["raw_contract"] if active_claim else None

        if ocr_canon and sp_canon and ocr_canon != sp_canon:
            conflicts.append(
                ConflictDetail(
                    field="instrument",
                    reason=f"口頭提及 {sp_canon} 但畫面圖表顯示 {ocr_canon}",
                    sources=["speech", "screen_ocr"],
                )
            )
            tile.instrument = UNCERTAIN_MARK
            tile.raw_contract = None  # CRITICAL: Clear stale raw_contract so `！` NEVER leaks into unmerged consensus!
        elif sp_canon:
            if sp_canon != prev_inst and tile.status != "IN_TRADE":
                tile.direction_bias = "FLAT"
            tile.instrument = sp_canon
            tile.raw_contract = sp_raw
        elif ocr_canon:
            if ocr_canon != prev_inst and tile.status != "IN_TRADE":
                tile.direction_bias = "FLAT"
            tile.instrument = ocr_canon
            tile.raw_contract = ocr_raw

        # Per-instrument lifecycle lookup (H02 & H04: decouples instrument identity AND conflict display from open trades!)
        inst_key = tile.instrument if tile.instrument not in ("—", UNCERTAIN_MARK, "") else None
        existing_pos = tile.positions.get(inst_key) if inst_key else None
        inst_was_open = (existing_pos is not None) or (inst_key is None and prev_status == "IN_TRADE")
        inst_prev_dir = (
            existing_pos.get("direction")
            if existing_pos
            else (prev_dir if (prev_status == "IN_TRADE" and prev_inst == tile.instrument) else None)
        )
        inst_trade_id = existing_pos.get("trade_id") if existing_pos else None

        # 2. Scope-Separated PnL Updates (NEVER treat `unknown` scope as `day` RED_DAY!)
        if not ocr_stale:
            if scr_unreal_pnl_text:
                tile.unrealized_pnl_text = scr_unreal_pnl_text
            if scr_day_pnl_text:
                tile.day_realized_pnl_text = scr_day_pnl_text
                tile.daily_pnl_text = scr_day_pnl_text
            elif ocr_info.get("pnl_text"):
                if scr_pnl_scope == "unrealized":
                    tile.unrealized_pnl_text = ocr_info["pnl_text"]
                elif scr_pnl_scope == "day":
                    tile.day_realized_pnl_text = ocr_info["pnl_text"]
                    tile.daily_pnl_text = ocr_info["pnl_text"]
                else:
                    tile.daily_pnl_text = ocr_info["pnl_text"]

        is_red_day = tile.status == "RED_DAY" or tile.in_trade_while_red
        eff_day_pnl = scr_day_pnl if scr_day_pnl is not None else (scr_pnl if scr_pnl_scope == "day" else None)
        if eff_day_pnl is not None:
            if eff_day_pnl < -20.0:
                is_red_day = True
            elif eff_day_pnl >= 0.0 and tile.status in ("RED_DAY", "WATCHING"):
                # Trader recovered to green on the day -> clear RED_DAY lock!
                is_red_day = False
                tile.in_trade_while_red = False

        # Track real OCR direction transitions so a persistent LONG position keeps conflicting with
        # "I am flat", whereas a genuine FLAT -> LONG transition >= 1.5s AFTER saying "waiting" is a clean new entry!
        prev_ocr_dir, entered_from_flat, ocr_dir_since = self._ocr_dir_state.get(tile.channel_id, (None, False, 0.0))
        if not ocr_stale and scr_dir is not None and scr_dir != prev_ocr_dir:
            entered_from_flat = (prev_ocr_dir == "FLAT") and (scr_dir in ("LONG", "SHORT"))
            ocr_dir_since = ocr_captured_m if ocr_captured_m > 0.0 else now_m
            self._ocr_dir_state[tile.channel_id] = (scr_dir, entered_from_flat, ocr_dir_since)

        # 3. Cross-check active verbal claim against fresh Screen OCR
        ocr_is_new_entry_after_claim = bool(
            entered_from_flat and claim_ts > 0.0 and ocr_dir_since >= claim_ts + 1.5
        )
        ocr_flipped_after_claim = bool(
            claim_ts > 0.0 and ocr_dir_since >= claim_ts + 2.0 and prev_ocr_dir in ("LONG", "SHORT")
        )

        if active_claim:
            if active_claim["verbal_conflict"]:
                conflicts.append(ConflictDetail(field="direction", reason=active_claim["verbal_conflict"], sources=["speech"]))

            if not ocr_stale:
                if active_claim["flat_wait"] and scr_dir in ("LONG", "SHORT") and not ocr_is_new_entry_after_claim:
                    conflicts.append(
                        ConflictDetail(
                            field="status",
                            reason=f"口頭強調未下單/空倉，但畫面 OCR 顯示持倉 {scr_pos} ({scr_dir})",
                            sources=["speech", "screen_ocr"],
                        )
                    )
                if active_claim["long_entry"] and scr_dir == "SHORT" and not ocr_flipped_after_claim:
                    conflicts.append(
                        ConflictDetail(
                            field="direction",
                            reason=f"口頭喊做多進場，但畫面持倉為空單 {scr_pos}",
                            sources=["speech", "screen_ocr"],
                        )
                    )
                if active_claim["short_entry"] and scr_dir == "LONG" and not ocr_flipped_after_claim:
                    conflicts.append(
                        ConflictDetail(
                            field="direction",
                            reason=f"口頭喊做空進場，但畫面持倉為多單 {scr_pos}",
                            sources=["speech", "screen_ocr"],
                        )
                    )
                # Same-scope PnL contradiction ONLY when both verbal & OCR are explicitly day-level PnL!
                if active_claim.get("day_green_claim") and eff_day_pnl is not None and eff_day_pnl < -50.0:
                    conflicts.append(
                        ConflictDetail(
                            field="pnl",
                            reason=f"口頭宣稱當日盈利，但畫面當日盈虧顯示 {scr_day_pnl_text or ocr_info.get('pnl_text')}",
                            sources=["speech", "screen_ocr"],
                        )
                    )

        # 4. State Transitions (blocked whenever conflicts exist; SIM/replay trades flagged!)
        is_sim_trade = tile.is_sim_or_replay or bool(parsed and parsed.get("is_sim_speech"))
        if parsed and parsed["is_trade_related"]:
            if not conflicts:
                # Handle combined stop-out + immediate reversal ("Stopped out on long, flipping short 2 NQ")
                if parsed["exit_loss"] and (parsed["long_entry"] or parsed["short_entry"]):
                    new_dir = "LONG" if parsed["long_entry"] else "SHORT"
                    if parsed["day_red_claim"]:
                        is_red_day = True
                    tile.status = "IN_TRADE"
                    tile.direction = new_dir
                    tile.direction_bias = new_dir
                    self._bias_updated_at[tile.channel_id] = now_m
                    tile.position_size = parsed["size_str"] or scr_pos or "—"
                    tile.evidence_source = "matched" if scr_dir == new_dir else "verbal"
                    tile.in_trade_while_red = is_red_day
                    if not is_sim_trade:
                        transition = {
                            "event": "FLIP",
                            "trade_id": inst_trade_id,
                            "close_outcome": "LOSS",
                            "close_pnl_usd": None if parsed["is_day_money"] else parsed["money_val"],
                            "direction": new_dir,
                            "instrument": tile.instrument,
                            "position_size": tile.position_size,
                            "evidence": speech_text[:100],
                        }
                elif parsed["exit_loss"]:
                    if parsed["day_red_claim"]:
                        is_red_day = True
                    tile.status = "RED_DAY" if is_red_day else "WATCHING"
                    tile.direction = "FLAT"
                    tile.direction_bias = "FLAT"
                    tile.position_size = "FLAT"
                    tile.in_trade_while_red = False
                    if parsed["money_val"] is not None:
                        pnl_str = f"-${abs(parsed['money_val']):,.0f}"
                        if parsed["is_day_money"]:
                            tile.day_realized_pnl_text = pnl_str
                            tile.daily_pnl_text = pnl_str
                        else:
                            tile.trade_realized_pnl_text = pnl_str
                    if inst_was_open and not is_sim_trade:
                        transition = {
                            "event": "CLOSE",
                            "trade_id": inst_trade_id,
                            "instrument": tile.instrument,
                            "outcome": "LOSS",
                            "pnl_usd": parsed["money_val"],
                            "pnl_scope": "day" if parsed["is_day_money"] else "trade",
                            "evidence": speech_text[:100],
                        }
                elif parsed["exit_win"]:
                    if parsed["day_green_claim"]:
                        is_red_day = False
                        tile.in_trade_while_red = False
                    tile.status = "RED_DAY" if is_red_day else "WATCHING"
                    tile.direction = "FLAT"
                    tile.direction_bias = "FLAT"
                    tile.position_size = "FLAT"
                    if parsed["money_val"] is not None:
                        pnl_str = f"+${abs(parsed['money_val']):,.0f}"
                        if parsed["is_day_money"]:
                            tile.day_realized_pnl_text = pnl_str
                            tile.daily_pnl_text = pnl_str
                        else:
                            tile.trade_realized_pnl_text = pnl_str
                    if inst_was_open and not is_sim_trade:
                        transition = {
                            "event": "CLOSE",
                            "trade_id": inst_trade_id,
                            "instrument": tile.instrument,
                            "outcome": "WIN",
                            "pnl_usd": parsed["money_val"],
                            "pnl_scope": "day" if parsed["is_day_money"] else "trade",
                            "evidence": speech_text[:100],
                        }
                elif parsed["partial_exit"] and inst_was_open:
                    # Partial TP / scaling out keeps the runner IN_TRADE!
                    if parsed["size_str"]:
                        tile.position_size = parsed["size_str"]
                    elif scr_pos:
                        tile.position_size = scr_pos
                elif parsed["scale_in"] and inst_was_open:
                    if parsed["size_str"]:
                        tile.position_size = parsed["size_str"]
                    elif scr_pos:
                        tile.position_size = scr_pos
                elif parsed["exit_flat"]:
                    tile.status = "RED_DAY" if is_red_day else "WATCHING"
                    tile.direction = "FLAT"
                    tile.direction_bias = "FLAT"
                    tile.position_size = "FLAT"
                    tile.in_trade_while_red = False
                    if inst_was_open and not is_sim_trade:
                        transition = {
                            "event": "CLOSE",
                            "trade_id": inst_trade_id,
                            "instrument": tile.instrument,
                            "outcome": UNCERTAIN_MARK,
                            "pnl_usd": None,
                            "pnl_scope": "trade",
                            "evidence": f"平倉但盈虧未明: {speech_text[:80]}",
                        }
                elif parsed["long_entry"]:
                    tile.status = "IN_TRADE"
                    tile.direction = "LONG"
                    tile.direction_bias = "LONG"
                    self._bias_updated_at[tile.channel_id] = now_m
                    tile.position_size = parsed["size_str"] or scr_pos or "—"
                    tile.evidence_source = "matched" if scr_dir == "LONG" else "verbal"
                    tile.in_trade_while_red = is_red_day
                    if not is_sim_trade:
                        if inst_was_open and inst_prev_dir == "SHORT":
                            transition = {"event": "FLIP", "trade_id": inst_trade_id, "close_outcome": UNCERTAIN_MARK, "direction": "LONG", "instrument": tile.instrument, "position_size": tile.position_size, "evidence": speech_text[:100]}
                        elif not inst_was_open:
                            transition = {"event": "OPEN", "direction": "LONG", "instrument": tile.instrument, "position_size": tile.position_size, "evidence": speech_text[:100]}
                elif parsed["short_entry"]:
                    tile.status = "IN_TRADE"
                    tile.direction = "SHORT"
                    tile.direction_bias = "SHORT"
                    self._bias_updated_at[tile.channel_id] = now_m
                    tile.position_size = parsed["size_str"] or scr_pos or "—"
                    tile.evidence_source = "matched" if scr_dir == "SHORT" else "verbal"
                    tile.in_trade_while_red = is_red_day
                    if not is_sim_trade:
                        if inst_was_open and inst_prev_dir == "LONG":
                            transition = {"event": "FLIP", "trade_id": inst_trade_id, "close_outcome": UNCERTAIN_MARK, "direction": "SHORT", "instrument": tile.instrument, "position_size": tile.position_size, "evidence": speech_text[:100]}
                        elif not inst_was_open:
                            transition = {"event": "OPEN", "direction": "SHORT", "instrument": tile.instrument, "position_size": tile.position_size, "evidence": speech_text[:100]}
                elif parsed["generic_entry"]:
                    # Strict No-Guessing: NEVER borrow stale direction_bias! Require fresh OCR or emit `！`!
                    tile.status = "IN_TRADE"
                    if scr_dir in ("LONG", "SHORT"):
                        tile.direction = scr_dir
                        tile.evidence_source = "matched"
                    else:
                        tile.direction = UNCERTAIN_MARK
                        tile.evidence_source = "conflict"
                        conflicts.append(ConflictDetail(field="direction", reason="口頭稱已進場但未說明多空方向且無畫面佐證", sources=["speech"]))
                    tile.position_size = parsed["size_str"] or scr_pos or "—"
                    if not inst_was_open and not conflicts and not is_sim_trade:
                        transition = {"event": "OPEN", "direction": tile.direction, "instrument": tile.instrument, "position_size": tile.position_size, "evidence": speech_text[:100]}
                elif parsed["flat_wait"]:
                    tile.status = "RED_DAY" if is_red_day else "WATCHING"
                    tile.direction = "FLAT"
                    tile.position_size = "FLAT"
                    tile.in_trade_while_red = False
                    tile.evidence_source = "verbal"
                    if parsed["bull_bias"]:
                        tile.direction_bias = "LONG"
                        self._bias_updated_at[tile.channel_id] = now_m
                    elif parsed["bear_bias"]:
                        tile.direction_bias = "SHORT"
                        self._bias_updated_at[tile.channel_id] = now_m
                    else:
                        tile.direction_bias = "FLAT"
                    if inst_was_open and not is_sim_trade:
                        transition = {"event": "CLOSE", "trade_id": inst_trade_id, "instrument": tile.instrument, "outcome": UNCERTAIN_MARK, "pnl_usd": None, "evidence": f"口頭確認空倉: {speech_text[:80]}"}
                else:
                    if parsed["bull_bias"]:
                        tile.direction_bias = "LONG"
                        self._bias_updated_at[tile.channel_id] = now_m
                        if tile.status == "OFFLINE":
                            tile.status = "WATCHING"
                    elif parsed["bear_bias"]:
                        tile.direction_bias = "SHORT"
                        self._bias_updated_at[tile.channel_id] = now_m
                        if tile.status == "OFFLINE":
                            tile.status = "WATCHING"
        elif scr_dir in ("LONG", "SHORT") and not conflicts and ocr_pos_valid:
            # Pure screen OCR position detection (per-instrument lifecycle: H02 + H04 safe!)
            tile.status = "IN_TRADE"
            tile.direction = scr_dir
            tile.direction_bias = scr_dir
            self._bias_updated_at[tile.channel_id] = now_m
            tile.position_size = scr_pos or "—"
            tile.evidence_source = "ocr"
            tile.in_trade_while_red = is_red_day
            if not is_sim_trade:
                if inst_was_open and inst_prev_dir in ("LONG", "SHORT") and inst_prev_dir != scr_dir:
                    transition = {"event": "FLIP", "trade_id": inst_trade_id, "close_outcome": UNCERTAIN_MARK, "direction": scr_dir, "instrument": tile.instrument, "position_size": tile.position_size, "evidence": f"畫面OCR反手 {scr_pos}"}
                elif not inst_was_open:
                    transition = {"event": "OPEN", "direction": scr_dir, "instrument": tile.instrument, "position_size": tile.position_size, "evidence": f"畫面OCR偵測 {scr_pos}"}
        elif scr_dir == "FLAT" and (tile.status in ("IN_TRADE", "UNCERTAIN") or inst_was_open) and not conflicts and ocr_pos_valid:
            # Recover cleanly from IN_TRADE, UNCERTAIN conflict, or per-instrument open position when OCR confirms FLAT!
            tile.status = "RED_DAY" if is_red_day else "WATCHING"
            tile.direction = "FLAT"
            tile.direction_bias = "FLAT"
            tile.position_size = "FLAT"
            tile.in_trade_while_red = False
            tile.evidence_source = "ocr"
            if inst_was_open and not is_sim_trade:
                transition = {"event": "CLOSE", "trade_id": inst_trade_id, "instrument": tile.instrument, "outcome": UNCERTAIN_MARK, "pnl_usd": None, "evidence": "畫面OCR轉為FLAT(盈虧待確認)"}
        elif tile.status == "OFFLINE":
            tile.status = "WATCHING"

        # 5. Enforce strict `！` state whenever ANY unresolved conflict exists (including instrument & pnl!)
        if conflicts:
            tile.conflicts = conflicts
            tile.evidence_source = "conflict"
            tile.status_light = "conflict"  # CRITICAL: NEVER stay bright green on PnL or instrument conflict!
            for c in conflicts:
                if c.field in ("direction", "status"):
                    tile.direction = UNCERTAIN_MARK
                    tile.status = "UNCERTAIN"
                if c.field == "status":
                    tile.position_size = UNCERTAIN_MARK
        else:
            tile.conflicts = []
            if tile.status == "IN_TRADE":
                if tile.in_trade_while_red and settings.red_overrides_green:
                    tile.status_light = "red"
                else:
                    tile.status_light = "green"
            elif tile.status == "RED_DAY":
                tile.status_light = "red"
            elif tile.status == "WATCHING":
                tile.status_light = "yellow"
            elif tile.status == "UNCERTAIN":
                tile.status_light = "conflict"
            else:
                tile.status_light = "grey"

        # 5b. Per-instrument synchronized Entry / SL / TP / Entry Timestamp & positions table (H02 + H04)
        # Never carry prices or entry_time_utc across DIFFERENT instruments!
        if not conflicts and tile.status == "IN_TRADE" and tile.direction in ("LONG", "SHORT"):
            is_brand_new_or_flip = (
                (not inst_was_open)
                or (inst_prev_dir in ("LONG", "SHORT") and tile.direction != inst_prev_dir)
                or transition.get("event") in ("OPEN", "FLIP")
            )
            if is_brand_new_or_flip:
                tile.entry_time_utc = datetime.now(timezone.utc).isoformat()
                tile.entry_price = float(scr_entry_price) if scr_entry_price is not None else None
                tile.stop_loss = float(scr_stop_loss) if scr_stop_loss is not None else None
                tile.take_profit = float(scr_take_profit) if scr_take_profit is not None else None
            else:
                # Continuing an already-open position on THIS exact instrument: restore its own fields, update any fresh levels
                base_entry = existing_pos.get("entry_price") if existing_pos else tile.entry_price
                base_sl = existing_pos.get("stop_loss") if existing_pos else tile.stop_loss
                base_tp = existing_pos.get("take_profit") if existing_pos else tile.take_profit
                base_time = existing_pos.get("entry_time_utc") if existing_pos else tile.entry_time_utc
                tile.entry_price = float(scr_entry_price) if scr_entry_price is not None else base_entry
                tile.stop_loss = float(scr_stop_loss) if scr_stop_loss is not None else base_sl
                tile.take_profit = float(scr_take_profit) if scr_take_profit is not None else base_tp
                tile.entry_time_utc = base_time or datetime.now(timezone.utc).isoformat()

            if transition.get("event") in ("OPEN", "FLIP"):
                transition["entry_price"] = tile.entry_price
                transition["stop_loss"] = tile.stop_loss
                transition["take_profit"] = tile.take_profit

            if inst_key:
                kept_tid = None if is_brand_new_or_flip else (existing_pos.get("trade_id") if existing_pos else None)
                tile.positions[inst_key] = {
                    "trade_id": kept_tid,
                    "direction": tile.direction,
                    "size": tile.position_size,
                    "raw_contract": tile.raw_contract,
                    "entry_price": tile.entry_price,
                    "stop_loss": tile.stop_loss,
                    "take_profit": tile.take_profit,
                    "entry_time_utc": tile.entry_time_utc,
                }
        elif not conflicts and tile.direction == "FLAT":
            tile.entry_price = None
            tile.entry_time_utc = None
            tile.stop_loss = None
            tile.take_profit = None
            if inst_key:
                tile.positions.pop(inst_key, None)

        # 6. Update 4-channel Congruence (pass `active_claim` so head_shake works with recent speech too!)
        tile.congruence = self.evaluate_congruence(face_info, action_info, voice_stress_pct, active_claim, conflicts)
        return transition

    def compute_top_consensus(
        self,
        visible_tiles: list[TileState],
        settings: UserSettings,
        *,
        include_non_live: bool = False,
    ) -> dict[str, Any]:
        """
        Compute live directional distribution across currently visible tiled streams (<= 12).
        Phase-1 Hardened:
        - Strict `source_kind` separation + excludes SIM/Bar-Replay watermarks & crashed workers from live consensus!
        - Deduplicates by `canonical_trader_id` (multi-platform mirrors never double-vote!)
        - Normalized unmerged micro buckets (MNQH26 -> MNQ)
        - Never leaks `！` conflicted tiles into bull/bear votes
        - 50% conflict (`uncertain >= dir_total`) -> `UNCERTAIN` (never 100% BULL!)
        - Active in-trade positions take precedence over stale flat biases (biases never outvote live money!)
        - Split band (<60% directional lead -> `！`分歧) & low-coverage guard
        """
        buckets: dict[str, dict[str, Any]] = {}
        global_uncertain_tiles: list[dict[str, Any]] = []

        # Exclude offline & circuit-broken dead workers
        active_tiles = [
            t for t in visible_tiles
            if (t.is_live or t.is_replay_test) and t.status != "OFFLINE" and not t.worker.circuit_open
        ]

        live_tiles = [t for t in active_tiles if t.source_kind == "live" and not t.is_sim_or_replay]
        excluded_non_live = 0
        if live_tiles:
            eligible_raw = live_tiles
            excluded_non_live = len(active_tiles) - len(live_tiles)
            source_scope = "live"
        elif include_non_live and active_tiles:
            kinds = {t.source_kind for t in active_tiles}
            source_scope = next(iter(kinds)) if len(kinds) == 1 else "mixed_non_live"
            eligible_raw = active_tiles
        else:
            eligible_raw = [
                t for t in active_tiles
                if (t.source_kind == "live" or (t.source_kind == "unknown" and t.is_live and not t.is_replay_test))
                and not t.is_sim_or_replay
            ]
            source_scope = "live" if live_tiles else ("untagged_live" if eligible_raw else "none")

        # Deduplicate multi-platform mirrors of the same individual trader (and optionally expand multi-host banners!)
        seen_traders: set[str] = set()
        eligible: list[TileState] = []
        for t in eligible_raw:
            if settings.consensus_granularity == "host" and len(t.sub_hosts) >= 2 and any(sh.instrument for sh in t.sub_hosts):
                for sh in t.sub_hosts:
                    if not sh.instrument and sh.direction == "FLAT":
                        continue
                    dkey = f"{t.channel_id}:{sh.label}".strip().lower()
                    if dkey in seen_traders:
                        continue
                    seen_traders.add(dkey)
                    virtual = t.model_copy(
                        update={
                            "active_host_name": f"{sh.label} ({t.channel_name})" if sh.label != t.channel_name else sh.label,
                            "active_host_id": dkey,
                            "instrument": sh.instrument or t.instrument,
                            "raw_contract": sh.raw_contract or sh.instrument or t.raw_contract,
                            "direction": sh.direction,
                            "direction_bias": sh.direction,
                            "position_size": sh.position_size,
                            "entry_price": sh.entry_price,
                            "status": "IN_TRADE" if sh.direction in ("LONG", "SHORT") else "WATCHING",
                            "status_light": "green" if sh.direction in ("LONG", "SHORT") else "yellow",
                        }
                    )
                    eligible.append(virtual)
                continue
            dedup_key = (t.active_host_id or t.active_host_name or t.channel_id).strip().lower()
            if dedup_key in seen_traders:
                continue
            seen_traders.add(dedup_key)
            eligible.append(t)

        active_live_count = len(eligible)

        for t in eligible:
            if t.instrument in ("—", "", UNCERTAIN_MARK) or t.status_light == "conflict":
                if t.instrument == UNCERTAIN_MARK or t.status_light == "conflict":
                    # Still count conflicted tile inside its instrument bucket if instrument is known
                    if t.instrument not in ("—", "", UNCERTAIN_MARK):
                        pass
                    else:
                        global_uncertain_tiles.append({
                            "channel_id": t.channel_id,
                            "trader": t.active_host_name,
                            "reason": t.conflicts[0].reason if t.conflicts else "品種或方向無法判定",
                        })
                        continue
                else:
                    continue

            inst_key = t.instrument
            if not settings.merge_micro_contracts and t.raw_contract:
                inst_key = normalize_unmerged_contract(t.raw_contract, t.instrument)

            b = buckets.setdefault(
                inst_key,
                {
                    "instrument": inst_key,
                    "zh_name": (self.normalizer.by_canonical.get(t.instrument) or {}).get("zh_name", inst_key),
                    "total_traders": 0,
                    "bull_count": 0,
                    "bear_count": 0,
                    "flat_count": 0,
                    "uncertain_count": 0,
                    "in_trade_bull": 0,
                    "in_trade_bear": 0,
                    "bias_bull": 0,
                    "bias_bear": 0,
                    "bull_weight": 0.0,
                    "bear_weight": 0.0,
                    "in_trade_bull_weight": 0.0,
                    "in_trade_bear_weight": 0.0,
                    "flat_weight": 0.0,
                    "in_trade_count": 0,
                    "bull_traders": [],
                    "bear_traders": [],
                    "flat_traders": [],
                    "uncertain_traders": [],
                },
            )
            b["total_traders"] += 1
            is_in_trade = t.status == "IN_TRADE"
            if is_in_trade:
                b["in_trade_count"] += 1

            eff_dir = t.direction if t.status in ("IN_TRADE", "UNCERTAIN") else t.direction_bias
            if t.status_light == "conflict" or eff_dir == UNCERTAIN_MARK:
                b["uncertain_count"] += 1
                b["uncertain_traders"].append({
                    "channel_id": t.channel_id,
                    "name": t.active_host_name,
                    "status_light": t.status_light,
                    "reason": t.conflicts[0].reason if t.conflicts else "訊號矛盾無法判定",
                })
                continue

            if settings.consensus_mode == "equal":
                w = 1.0
            else:
                sub_w = math.log10(max(100, t.subscribers) + 100)
                st_w = 1.5 if is_in_trade else (0.5 if t.status == "RED_DAY" else 0.75)
                w = round(sub_w * st_w, 3)

            entry_card = {
                "channel_id": t.channel_id,
                "name": t.active_host_name,
                "subscribers": t.subscribers,
                "status_light": t.status_light,
                "position_size": t.position_size,
                "raw_contract": t.raw_contract,
                "evidence_source": t.evidence_source,
                "is_in_trade": is_in_trade,
                "congruence_score": t.congruence.score,
                "weight": w,
            }

            if eff_dir == "LONG":
                b["bull_count"] += 1
                b["bull_weight"] += w
                b["bull_traders"].append(entry_card)
                if is_in_trade:
                    b["in_trade_bull"] += 1
                    b["in_trade_bull_weight"] += w
                else:
                    b["bias_bull"] += 1
            elif eff_dir == "SHORT":
                b["bear_count"] += 1
                b["bear_weight"] += w
                b["bear_traders"].append(entry_card)
                if is_in_trade:
                    b["in_trade_bear"] += 1
                    b["in_trade_bear_weight"] += w
                else:
                    b["bias_bear"] += 1
            else:
                b["flat_count"] += 1
                b["flat_weight"] += w
                b["flat_traders"].append(entry_card)

        items = []
        for b in buckets.values():
            # Include uncertain tiles in percentage denominator so 2 LONG + 2 `！` NEVER claims 100% BULL!
            unc_weight = float(b["uncertain_count"])
            denom = b["bull_weight"] + b["bear_weight"] + b["flat_weight"] + unc_weight
            if denom > 0:
                bull_pct = round(b["bull_weight"] / denom * 100.0, 1)
                bear_pct = round(b["bear_weight"] / denom * 100.0, 1)
                flat_pct = round(max(0.0, (b["flat_weight"] / denom) * 100.0), 1)
            else:
                bull_pct = bear_pct = flat_pct = 0.0

            dir_total = b["bull_count"] + b["bear_count"]
            in_trade_dir_total = b["in_trade_bull"] + b["in_trade_bear"]
            coverage_pct = round((dir_total / max(1, b["total_traders"])) * 100.0, 1)
            verdict_note = ""

            # When real IN_TRADE positions exist, flat verbal biases can NEVER flip the verdict against real money!
            eval_bull_w = b["in_trade_bull_weight"] if in_trade_dir_total > 0 else b["bull_weight"]
            eval_bear_w = b["in_trade_bear_weight"] if in_trade_dir_total > 0 else b["bear_weight"]
            eval_total_w = eval_bull_w + eval_bear_w
            lead_share = (max(eval_bull_w, eval_bear_w) / eval_total_w) if eval_total_w > 0 else 0.0

            if b["uncertain_count"] >= dir_total and b["uncertain_count"] > 0:
                verdict = UNCERTAIN_MARK
                verdict_note = f"待核/矛盾佔比過高 ({b['uncertain_count']}/{b['total_traders']})"
            elif dir_total == 0:
                verdict = "FLAT"
                verdict_note = f"全部 {b['flat_count']} 台觀望"
            elif b["total_traders"] >= 3 and (coverage_pct < 30.0 or (dir_total == 1 and in_trade_dir_total == 0)):
                verdict = "FLAT"
                verdict_note = f"僅 {dir_total} 台有方向，其餘 {b['flat_count']} 台觀望"
            elif eval_total_w > 0 and lead_share < 0.58:
                verdict = UNCERTAIN_MARK
                verdict_note = f"多空分歧 ({b['bull_count']}:{b['bear_count']})"
            elif eval_bull_w > eval_bear_w:
                verdict = "LONG"
                verdict_note = (
                    "單台樣本 (1/1)" if b["total_traders"] == 1
                    else (f"實倉偏多 ({b['in_trade_bull']}:{b['in_trade_bear']})" if in_trade_dir_total > 0 else f"口頭偏多 ({b['bull_count']}/{b['total_traders']})")
                )
            else:
                verdict = "SHORT"
                verdict_note = (
                    "單台樣本 (1/1)" if b["total_traders"] == 1
                    else (f"實倉偏空 ({b['in_trade_bull']}:{b['in_trade_bear']})" if in_trade_dir_total > 0 else f"口頭偏空 ({b['bear_count']}/{b['total_traders']})")
                )

            b["bull_pct"] = bull_pct
            b["bear_pct"] = bear_pct
            b["flat_pct"] = flat_pct
            b["directional_coverage_pct"] = coverage_pct
            b["verdict"] = verdict
            b["verdict_note"] = verdict_note
            items.append(b)

        # Rank active in-trade instruments first, then total visible traders
        items.sort(key=lambda x: (-x["in_trade_count"], -x["total_traders"], x["instrument"]))
        return {
            "mode": settings.consensus_mode,
            "merge_micro_contracts": settings.merge_micro_contracts,
            "source_scope": source_scope,
            "excluded_non_live": excluded_non_live,
            "active_live_tiles": active_live_count,
            "instruments": items,
            "global_uncertain": global_uncertain_tiles,
        }
