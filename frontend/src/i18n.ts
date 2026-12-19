export type UILang = "zh" | "en";

const STORAGE_KEY = "proppulse.lang";

export function detectBrowserLocaleTag(): string {
  try {
    if (typeof navigator !== "undefined") {
      const list = Array.isArray(navigator.languages) && navigator.languages.length > 0
        ? navigator.languages
        : [navigator.language];
      const first = list.find((x) => typeof x === "string" && x.trim().length > 0);
      if (first) return first.trim();
    }
  } catch {
    // ignore
  }
  return "en-US";
}

export function detectBrowserLang(): UILang {
  const tag = detectBrowserLocaleTag().toLowerCase();
  return tag.startsWith("zh") ? "zh" : "en";
}

export function detectBrowserTimezone(): string | null {
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    if (typeof tz === "string" && tz.includes("/")) return tz;
    if (tz === "UTC") return "UTC";
  } catch {
    // ignore
  }
  return null;
}

export function hasStoredLang(): boolean {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    return v === "en" || v === "zh";
  } catch {
    return false;
  }
}

export function readStoredLang(fallback?: UILang): UILang {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v === "en" || v === "zh") return v;
  } catch {
    // ignore
  }
  return fallback ?? detectBrowserLang();
}

export function saveStoredLang(lang: UILang): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // ignore
  }
}

/** Concise bilingual helper: returns Traditional Chinese when lang === 'zh', English when lang === 'en'. */
export function bi(lang: UILang, zh: string, en: string): string {
  return lang === "en" ? en : zh;
}

const INSTRUMENT_EN_NAMES: Record<string, string> = {
  NQ: "Nasdaq-100 Futures",
  MNQ: "Micro Nasdaq Futures",
  ES: "S&P 500 Futures",
  MES: "Micro S&P 500 Futures",
  YM: "Dow Futures",
  MYM: "Micro Dow Futures",
  RTY: "Russell 2000 Futures",
  M2K: "Micro Russell Futures",
  GC: "Gold Futures",
  MGC: "Micro Gold Futures",
  SI: "Silver Futures",
  CL: "Crude Oil Futures",
  MCL: "Micro Crude Futures",
  NG: "Natural Gas Futures",
  "6E": "Euro FX Futures",
  "6B": "British Pound Futures",
  "6J": "Japanese Yen Futures",
  EURUSD: "EUR/USD",
  GBPUSD: "GBP/USD",
  USDJPY: "USD/JPY",
  XAUUSD: "Spot Gold (XAU/USD)",
  DXY: "US Dollar Index",
  SPY: "S&P 500 ETF (SPY)",
  QQQ: "Nasdaq-100 ETF (QQQ)",
  US100: "US Tech 100",
  US500: "US 500",
  US30: "US 30",
  GER40: "DAX 40",
  BTC: "Bitcoin",
  ETH: "Ethereum",
  SOL: "Solana",
  XRP: "XRP / Ripple",
  DOGE: "Dogecoin",
  BNB: "BNB",
  SUI: "Sui",
  HYPE: "Hyperliquid",
  LINK: "Chainlink",
  AVAX: "Avalanche",
  ADA: "Cardano",
  PEPE: "Pepe",
  IWM: "Russell 2000 ETF (IWM)",
  DIA: "Dow Jones ETF (DIA)",
  TQQQ: "ProShares 3x QQQ (TQQQ)",
  SQQQ: "ProShares -3x QQQ (SQQQ)",
  SMH: "Semiconductor ETF (SMH)",
  VIX: "Volatility Index (VIX)",
  GLD: "Gold ETF (GLD)",
  TLT: "20+ Yr Treasury ETF (TLT)",
  NVDA: "NVIDIA",
  TSLA: "Tesla",
  AAPL: "Apple",
  MSFT: "Microsoft",
  AMZN: "Amazon",
  GOOGL: "Alphabet / Google",
  META: "Meta Platforms",
  AMD: "AMD",
  PLTR: "Palantir",
  COIN: "Coinbase",
  MSTR: "Strategy (MSTR)",
  NFLX: "Netflix",
  AVGO: "Broadcom",
  SMCI: "Super Micro",
  ARM: "Arm Holdings",
  INTC: "Intel",
  MU: "Micron",
  SOFI: "SoFi",
  HOOD: "Robinhood",
  BABA: "Alibaba ADR",
  GME: "GameStop",
  AMC: "AMC",
  TSM: "TSMC ADR",
  JPM: "JPMorgan Chase",
  CRWD: "CrowdStrike",
  ORCL: "Oracle",
  "0700.HK": "Tencent",
  "9988.HK": "Alibaba HK",
  "3690.HK": "Meituan",
  "9888.HK": "Baidu HK",
  "1810.HK": "Xiaomi",
  "1211.HK": "BYD",
  "9618.HK": "JD.com HK",
  "0388.HK": "HKEX",
  "0005.HK": "HSBC",
  "0941.HK": "China Mobile",
  "0981.HK": "SMIC",
  "2800.HK": "Tracker Fund HK",
  "3033.HK": "CSOP HS Tech ETF",
};

export function tInstrumentName(lang: UILang, code: string, zhName?: string, enName?: string): string {
  if (lang !== "en") return zhName || code;
  return enName || INSTRUMENT_EN_NAMES[code.toUpperCase()] || code;
}

export function fmtInstrumentPill(
  lang: UILang,
  code: string,
  zhName?: string,
  enName?: string,
  assetClass?: string
): string {
  const up = (code || "").toUpperCase();
  if (assetClass === "hk_stock" || up.endsWith(".HK")) {
    const label = lang === "en" ? (enName || INSTRUMENT_EN_NAMES[up] || "") : (zhName || "");
    if (label && label.toUpperCase() !== up) {
      return `${up} ${label}`;
    }
  }
  return code;
}

const ASSET_CLASS_NAMES: Record<string, { zh: string; en: string }> = {
  futures: { zh: "期貨", en: "Futures" },
  us_etf: { zh: "美股ETF", en: "US ETF" },
  us_stock: { zh: "美股", en: "US Stocks" },
  hk_stock: { zh: "港股", en: "HK Stocks" },
  intl_equity: { zh: "環球股市", en: "Global" },
  forex_cfd: { zh: "外匯/CFD", en: "FX/CFD" },
  crypto: { zh: "加密貨幣", en: "Crypto" },
};

export function tAssetClass(lang: UILang, ac: string): string {
  const rec = ASSET_CLASS_NAMES[ac];
  return rec ? bi(lang, rec.zh, rec.en) : ac;
}

export function inferPlatformFromUrl(url: string): "youtube" | "twitch" | "kick" | "x" | "custom" | null {
  const s = (url || "").trim().toLowerCase();
  if (!s.startsWith("http://") && !s.startsWith("https://")) return null;
  try {
    const host = new URL(s).hostname.toLowerCase();
    if (host.includes("youtube.com") || host.includes("youtu.be")) return "youtube";
    if (host.includes("twitch.tv")) return "twitch";
    if (host.includes("kick.com")) return "kick";
    if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) return "x";
    return "custom";
  } catch {
    return null;
  }
}

/**
 * Mirror backend `normalize_symbol_code` for optimistic Watchlist dedup/canonicalization
 * (`00700.HK` / `HKEX:700` -> `0700.HK`, `TWSE:2330` -> `2330.TW`, `$nvda` -> `NVDA`, `BTCUSDT.P` -> `BTC`).
 */
export function canonicalizeWatchSymbol(raw: string): string {
  let s = (raw || "").trim().toUpperCase().replace(/^\$+/, "");
  if (!s) return "";
  if (s.startsWith("/") && s.length > 1) s = s.slice(1);
  let exch = "";
  const mEx = /^(NASDAQ|NYSE|AMEX|ARCA|BATS|BINANCE|BYBIT|OKX|COINBASE|HYPERLIQUID|BITGET|HKEX|HK|TWSE|TSE|SSE|SZSE):(.+)$/.exec(s);
  if (mEx) {
    exch = mEx[1];
    s = mEx[2].trim();
  }
  if (s.endsWith(".HK") || exch === "HKEX" || exch === "HK") {
    const mHk = /^0*(\d{1,5})(?:\.HK)?$/.exec(s);
    if (mHk) {
      const digits = mHk[1];
      const padded = digits.length <= 4 ? digits.padStart(4, "0") : digits;
      return `${padded}.HK`;
    }
  }
  if (exch === "TWSE" && /^\d+$/.test(s)) return `${s}.TW`;
  if (exch === "TSE" && /^\d+$/.test(s)) return `${s}.T`;
  if (exch === "SSE" && /^\d+$/.test(s)) return `${s}.SS`;
  if (exch === "SZSE" && /^\d+$/.test(s)) return `${s}.SZ`;
  const mCp = /^([A-Z0-9]{2,10})(?:\/?USD[TC]?(?:\.P)?|-PERP)$/.exec(s);
  if (mCp && !["XAU", "XAG", "EUR", "GBP", "AUD", "NZD", "CAD", "CHF", "JPY"].includes(mCp[1])) {
    let root = mCp[1];
    if (root.startsWith("1000") && root.length >= 6) root = root.slice(4);
    return root;
  }
  return s.replace(/[^A-Z0-9.\-/]/g, "");
}

/**
 * Ordered phrase/pattern translation table for backend-generated Chinese telemetry strings
 * (congruence labels, action states, judgment headlines/commentary, metrics, conflict reasons).
 * Preserves numbers, tickers, quotes, and `！` uncertainty markers cleanly when `lang === "en"`.
 */
const SERVER_ZH_TO_EN: [string, string][] = [
  // X.com & custom channel validation errors
  [
    "目前 X.com 僅支援視訊直播（x.com/i/broadcasts/... 或直播貼文 x.com/<user>/status/...），暫不支援純語音 X Spaces。",
    "X.com currently supports video livestreams only (x.com/i/broadcasts/... or live post x.com/<user>/status/...). Audio-only X Spaces are not supported yet.",
  ],
  [
    "X.com 請貼上實際直播網址（x.com/i/broadcasts/... 或直播貼文 x.com/<user>/status/...），而非帳戶主頁。",
    "Please paste an actual X.com livestream URL (x.com/i/broadcasts/... or live post x.com/<user>/status/...), not a profile URL.",
  ],
  [
    "無效的 X.com 直播連結，請貼上 x.com/i/broadcasts/... 或 x.com/<user>/status/... 網址。",
    "Invalid X.com livestream link. Please paste an x.com/i/broadcasts/... or x.com/<user>/status/... URL.",
  ],
  [
    "此直播連結已存在於頻道清單中，請勿重複新增。",
    "This livestream URL is already in your channel list.",
  ],
  // Full sentences first (longest match wins!)
  [
    "畫面未偵測有效人臉（標記「！」不猜測臉部），持續依語音與圖表監察。",
    "No valid face detected (marked '!' — no guessing); monitoring via speech and chart OCR.",
  ],
  [
    "頭部角度過大（側臉/低頭），暫停臉部偏移評估（標「！」不猜測）。",
    "Head angle too steep (side-profile/tilted); facial scoring paused ('!' — no guessing).",
  ],
  [
    "已鎖定人臉，正累積個人基準線（暫標「！」不猜測）。",
    "Face locked; calibrating personal neutral baseline ('!' until ready).",
  ],
  [
    "臉部與聲線穩定、符合個人基準，判定「",
    "Face & voice stable against baseline — rated '",
  ],
  [
    "偵測臉部/聲學緊繃偏移，判定「",
    "Facial/vocal tension shift detected — rated '",
  ],
  [
    "多通道訊號顯著偏移，判定「",
    "Significant multimodal shift detected — rated '",
  ],
  [
    "動作觀察：疑似正在操作下單/平倉區（",
    "Action: Likely interacting with order/DOM zone (",
  ],
  [
    "動作觀察：身體前傾/視線鎖定盯盤準備操作（",
    "Action: Leaning in / locked onto chart preparing entry (",
  ],
  [
    "動作觀察：一般滑鼠操作/瀏覽圖表（",
    "Action: Routine mouse / chart navigation (",
  ],
  ["動作觀察：正常講解/看圖互動中。", "Action: Normal commentary / chart walkthrough."],
  ["動作觀察：！ 訊號不足，暫不猜測。", "Action: ! Insufficient signal — not guessing."],
  ["手部追蹤偵測觸臉姿態。", "Hand tracking detected face-touch gesture."],
  ["姿態追蹤偵測突然後仰／退縮反應。", "Pose tracking detected sudden recoil / pull-back."],
  ["動作追蹤偵測雙手舉高／抱頭反應。", "Motion tracking detected hands raised / shock gesture."],
  ["！ 衝突警示：", "! Conflict alert: "],
  ["口頭強調未下單/空倉，但畫面 OCR 顯示持倉", "Verbal flat/waiting claim conflicts with screen OCR position"],
  ["同一句發言同時出現做多與做空進場，無法合理判斷", "Same utterance mentions both LONG and SHORT entry — ambiguous"],
  ["發言同時提及進場與未下單/空倉，語意矛盾", "Utterance mentions both active entry and flat/waiting — conflicting"],
  ["同時表達看升與看跌偏向，無明確單一方向", "Expresses both bullish and bearish bias — no single direction"],
  ["未偵測有效人臉鏡頭，系統依原則標記「！」不猜測", "No valid face webcam detected — marked '!' without guessing"],
  ["頭部偏航 >40° 或俯仰 >25°，暫停微表情判讀", "Head yaw >40° or pitch >25° — facial scoring paused"],
  ["頭部角度過大或人臉過小時暫停微表情判讀", "Head angle too steep or face too small — facial scoring paused"],
  ["尚未完成個人表情基準校準，暫不輸出偏移分數", "Personal baseline still calibrating — score withheld"],
  ["鏡頭未見有效人臉，暫不評估臉部", "No valid face visible — facial scoring skipped"],
  ["收集平靜自然表情基準中", "Collecting neutral expression baseline"],
  ["2D/VTuber皮套：停用臉部微表情，改以聲線＋OCR核對", "2D/VTuber avatar: facial scoring disabled, using voice + OCR"],
  ["靜態圖/Logo：停用臉部追蹤，改以聲線＋OCR監察", "Static logo/image: face tracking disabled, using voice + OCR"],
  ["鏡頭與下單區皆無有效訊號", "No active signal from webcam or order zone"],
  ["多通道微表情/聲調壓力顯著偏離個人基準（僅供覆核參考，非誠信斷言）", "Multimodal expression/vocal stress shifted from baseline (for review only, not a veracity claim)"],
  ["口頭稱已進場但未說明多空方向且無畫面佐證", "Claimed entry verbally without direction or screen corroboration"],
  ["口頭宣稱當日盈利，但畫面當日盈虧顯示", "Claimed green day verbally while screen daily P&L shows"],
  ["口頭確認空倉:", "Verbal flat confirmation:"],
  ["平倉但盈虧未明:", "Closed position (P&L unconfirmed):"],
  ["畫面OCR轉為FLAT(盈虧待確認)", "Screen OCR turned FLAT (P&L pending)"],
  ["畫面OCR反手", "Screen OCR flip"],
  ["品種或方向無法判定", "Instrument or direction uncertain"],
  ["訊號矛盾無法判定", "Conflicting signals — uncertain"],
  ["過去 60 分鐘內本工具未錄得對應事前預言（事後宣稱） / No pre-move call recorded in last 60m", "No pre-move call recorded in last 60m (post-hoc claim)"],
  ["，與目前確認倉位", ", conflicts with confirmed position"],
  ["不符（僅作候選提示，未覆寫現有價格）。", "(advisory candidate only — live levels not overwritten)."],
  ["！VLM候選與現有倉位(", "! VLM candidate conflicts with active position ("],
  [")不符:", "):"],
  ["VLM 讀到 ", "VLM read "],
  ["模擬測試 · ", "Demo · "],
  ["僅反映本工具開啟期間依畫面/語音標記之觀察事件，不代表券商對帳單或真實交易勝率。", "Session-only observed markers from stream audio/OCR — NOT audited brokerage P&L."],

  // Congruence & action labels
  ["！ 明顯矛盾(口頭與畫面不符)", "! Contradiction (Speech vs. Screen)"],
  ["！ 語意矛盾無法判定", "! Ambiguous Speech"],
  ["！ 未偵測人臉(不猜測)", "! No Face (No Guess)"],
  ["！ 側臉/低頭角度過大", "! Side Profile / Steep Angle"],
  ["！ 個人基準線校準中", "! Calibrating Baseline"],
  ["！ 校準中", "! Calibrating"],
  ["畫面語音相符", "Audio-Visual Aligned"],
  ["表情緊繃偏移", "Tension Shift"],
  ["多訊號明顯偏移", "High Signal Shift"],
  ["VTuber·聲調緊繃", "VTuber · Vocal Stress"],
  ["VTuber·聲線+OCR", "VTuber · Voice+OCR"],
  ["靜態圖·聲調緊繃", "Static · Vocal Stress"],
  ["靜態圖·聲線+OCR", "Static · Voice+OCR"],
  ["！ 無法判斷動作(無鏡頭/無變化)", "! Action Unknown (No Cam/Motion)"],
  ["！ 動作訊號矛盾(點擊聲vs分心大動作)", "! Action Conflict (Click vs. Motion)"],
  ["！ 動作證據不足", "! Insufficient Action Signal"],
  ["廣告插播暫停追蹤", "Ad Break · Tracking Paused"],
  ["僅語音+OCR模式", "Voice + OCR Mode"],
  ["純觀看模式", "Watch-Only Mode"],
  ["DOM/下單區變動", "DOM / order-zone motion"],
  ["滑鼠圖表移動", "Mouse chart motion"],
  ["視線鎖定", "Gaze locked"],
  ["點擊瞬態音", "Click transient audio"],
  ["！ 待判定", "! Pending"],
  ["！ 待偵測", "! Detecting"],
  ["疑似正在下單/平倉", "Order / Exit Activity"],
  ["疑似正在操作下單/平倉區", "Order / Exit Activity"],
  ["緊盯盤面準備下單", "Stalking Entry"],
  ["滑鼠操作/畫圖/翻頁", "Mouse / Charting"],
  ["解說/口頭互動中", "Commentary / Chat"],

  // Evidence chips & signals
  ["表情/聲線與個人基準相符", "Expression & voice match baseline"],
  ["眨眼爆發", "Blink burst"],
  ["次/5s", "/5s"],
  ["抿嘴/壓抑微表情", "Lip press / suppressed"],
  ["眉間緊鎖壓力", "Brow furrow tension"],
  ["不對稱嘴角拉扯", "Asymmetric mouth pull"],
  ["臉頰潮紅", "Cheek flush"],
  ["視線明顯偏離", "Gaze aversion"],
  ["言語肯定但微搖頭", "Affirmative speech + head shake"],
  ["真人聲調緊繃", "Human vocal tension"],
  ["聲調緊繃", "Vocal tension"],
  ["出現閃爍措辭", "Hedging language"],
  ["手部觸臉動作", "Face-touch gesture"],
  ["手部觸臉(安撫/緊張)", "Face touch (soothing/tense)"],
  ["手部觸臉", "Face touch"],
  ["突然後仰/退縮", "Sudden recoil / pull-back"],
  ["突然後仰", "Sudden recoil"],
  ["雙手舉高/抱頭反應", "Hands raised / shock gesture"],
  ["雙手舉高", "Hands raised"],
  ["手腕微點擊衝量", "Wrist click impulse"],
  ["點頭確認動作", "Head nod confirmation"],
  ["托腮思考姿態", "Chin-rest posture"],
  ["身體前傾盯盤", "Leaning in on chart"],
  ["姿態定格鎖定", "Posture locked"],
  ["肩臂微點擊動作", "Subtle click motion"],
  ["大幅滑鼠/手勢擺動", "Wide mouse/hand motion"],
  ["DOM/下單區局部變動", "DOM/order-zone motion"],
  ["偵測點擊/熱鍵聲", "Click/hotkey audio"],
  ["視線緊鎖圖表", "Gaze locked on chart"],
  ["無開Cam/遮擋", "No cam / occluded"],
  ["SIM/回放帳戶", "SIM / Replay"],

  // Metric chips & tags
  ["眨眼 ", "Blink "],
  ["唇張力 ", "Lip "],
  ["潮紅 ", "Flush "],
  ["頭姿 ", "Pose "],
  ["聲調+", "Voice +"],
  ["[旁白/來賓]", "[Guest/VO]"],
  ["[手動覆核]", "[Manual]"],
  ["畫面OCR偵測", "Screen OCR"],
  ["反手平倉:", "Flip close:"],
  ["反手開倉:", "Flip open:"],
  ["反手", "Flip"],
  ["單台樣本", "Single stream"],
  ["實倉偏多", "Held Long"],
  ["實倉偏空", "Held Short"],
  ["口頭偏多", "Verbal Bull"],
  ["口頭偏空", "Verbal Bear"],
  ["多空分歧", "Split"],
  ["待核/矛盾佔比過高", "Too many uncertain/conflicts"],
  ["觀望", "Flat"],
  ["VLM 識圖差異候選", "VLM Mismatch Candidate"],
  ["VLM 深度識圖", "VLM Chart Inspect"],
  ["視覺掃描完成", "Vision scan complete"],
  ["直播格手動更正", "Tile manual override"],
  ["模擬測試", "Simulated Demo"],
  ["\"I Told You\" 核實", "\"I Told You\" Fact-Check"],
  ["原句：「", "Quote: \""],
  ["」（", "' ("],
  ["）。", ")."],
  ["」", "'"],
  ["「", "'"],
  ["、", ", "],
  ["（", " ("],
  ["）", ")"],
  ["：", ": "],
  ["。", "."],
];

/** Translate backend-origin Chinese telemetry strings into crisp English when `lang === "en"`. */
export function tServerText(lang: UILang, text: string | null | undefined): string {
  if (!text) return "";
  if (lang !== "en") return text;
  let out = text;
  // Pattern-based fixes that do NOT break full-sentence `！` keys first
  out = out.replace(/全部\s*(\d+)\s*台觀望/g, "All $1 flat");
  out = out.replace(/僅\s*(\d+)\s*台有方向，其餘\s*(\d+)\s*台觀望/g, "Only $1 directional, $2 flat");
  out = out.replace(/Worker\s*重啟中\s*\(([^)]+)\)\.\.\./g, "Restarting worker ($1)...");
  out = out.replace(/單台記憶體超標\s*\(([^)]+)\)，隔離熱重啟/g, "Worker RAM cap exceeded ($1) — isolated restart");
  out = out.replace(/單台超過\s*(\d+)s\s*無遙測回應，自動重啟/g, "No telemetry for $1s — auto-restarting");
  out = out.replace(/連續異常崩潰\s*(\d+)\s*次，已觸發隔離斷路器（其他頻道不受影響）/g, "Crashed $1× consecutively — circuit breaker tripped (other channels unaffected)");
  out = out.replace(/口頭喊做多進場，但畫面持倉為空單/g, "Verbal LONG entry conflicts with screen SHORT position");
  out = out.replace(/口頭喊做空進場，但畫面持倉為多單/g, "Verbal SHORT entry conflicts with screen LONG position");
  out = out.replace(/口頭提及\s+([A-Z0-9]+)\s+但畫面圖表顯示\s+([A-Z0-9]+)/g, "Mentioned $1 verbally while chart shows $2");
  out = out.replace(/口頭喊(做多|多)/g, "Verbal LONG");
  out = out.replace(/口頭喊(做空|空)/g, "Verbal SHORT");
  out = out.replace(/但畫面顯示/g, "while screen shows");
  out = out.replace(/✅\s*事前已喊\s+([^，]+)，紀錄吻合/g, "✅ Prior call $1 verified in transcript");
  out = out.replace(/有事前\s+(.+?)\s+紀錄，尚待市場報價／人工確認結果/g, "Prior call ($1) found; awaiting price or manual confirmation");
  out = out.replace(/！先前喊\s+(.+?)\s+實際走反/g, "! Prior call ($1) moved opposite");
  out = out.replace(/！先前預言\s+([^，]+)，現宣稱\s+([^\s]+)\s+命中（前後方向相反）/g, "! Prior call $1 contradicts current $2 claim");
  for (const [zh, en] of SERVER_ZH_TO_EN) {
    if (out.includes(zh)) {
      out = out.split(zh).join(en);
    }
  }
  out = out.replace(/！\s*/g, "! ");
  out = out.replace(/\.([A-Z])/g, ". $1");
  return out.replace(/\s{2,}/g, " ").trim();
}
