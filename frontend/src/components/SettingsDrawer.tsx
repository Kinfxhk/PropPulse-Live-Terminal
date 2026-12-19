import React, { useEffect, useMemo, useRef, useState } from "react";
import { Archive, CheckCircle2, ClipboardPaste, Cpu, FileText, Flame, Loader2, Pin, Plus, RefreshCw, RotateCcw, Settings, Sparkles, Terminal, Trash2, Upload, X } from "lucide-react";
import { api, fmtCountdown, fmtSubs } from "../api";
import { bi, canonicalizeWatchSymbol, fmtInstrumentPill, inferPlatformFromUrl, tAssetClass, tServerText, type UILang } from "../i18n";
import type { AIDiscoveryResult, AIProviderConfig, AIProviderKind, AIWarmupState, ASREngine, ASRStats, AssetClass, CLIToolKind, ChannelSummary, CustomSymbolEntry, InstrumentCatalogItem, MarketProfile, UserSettings } from "../types";

export type SettingsTab = "system" | "ai" | "filters" | "channels";

interface Props {
  lang?: UILang;
  initialTab?: SettingsTab;
  settings: UserSettings;
  asrStats?: ASRStats;
  instrumentsCatalog?: InstrumentCatalogItem[];
  aiWarmup?: AIWarmupState;
  serverUtc?: string;
  allChannels: ChannelSummary[];
  demoActive?: boolean;
  onClose: () => void;
  onUpdateSettings: (patch: Partial<UserSettings>) => Promise<boolean> | boolean | void;
  onNotifyError?: (msg: string) => void;
}

const FIRMS = ["Topstep", "Apex", "Tradeify", "Lucid", "Take Profit Trader", "MyFundedFutures", "NinjaTrader", "FundedNext"];
const PLATFORMS = ["youtube", "kick", "twitch", "x", "custom"];
const ASSET_CLASSES: AssetClass[] = ["futures", "us_etf", "us_stock", "hk_stock", "intl_equity", "forex_cfd", "crypto"];
const MARKET_PROFILES: { id: MarketProfile; zh: string; en: string }[] = [
  { id: "auto", zh: "自動（全市場）", en: "Auto (All Markets)" },
  { id: "futures", zh: "期貨 / 指數", en: "Futures / Indices" },
  { id: "us_equity", zh: "美股 / ETF / 期權", en: "US Stocks / ETF / Options" },
  { id: "hk_equity", zh: "港股", en: "HK Stocks" },
  { id: "intl_equity", zh: "環球股市 (台/日/歐)", en: "Intl Equities (TW/JP/EU)" },
  { id: "crypto", zh: "加密貨幣 / 合約", en: "Crypto Spot / Perps" },
  { id: "forex_cfd", zh: "外匯 / CFD", en: "Forex / CFD" },
];
const FALLBACK_INSTRUMENTS = [
  "NQ", "ES", "GC", "CL", "YM", "RTY", "HK50",
  "SPY", "QQQ", "NVDA", "TSLA", "AAPL", "AMD", "PLTR", "MSTR",
  "0700.HK", "9988.HK", "3690.HK", "1810.HK",
  "EURUSD", "USDJPY", "XAUUSD", "BTC", "ETH", "SOL", "HYPE",
];
const LANGS = [
  { id: "en", zh: "English", en: "English" },
  { id: "auto", zh: "自動 (Auto)", en: "Auto" },
  { id: "zh", zh: "中文", en: "Chinese" },
  { id: "yue", zh: "粵語", en: "Cantonese" },
];
const CHANNEL_LANG_CYCLE = ["en", "auto", "zh", "yue"] as const;
const INSTRUMENTS = FALLBACK_INSTRUMENTS;
const TIMEZONES = [
  { id: "America/New_York", zh: "紐約 (ET)", en: "New York (ET)" },
  { id: "America/Chicago", zh: "芝加哥 (CT / CME)", en: "Chicago (CT / CME)" },
  { id: "America/Los_Angeles", zh: "洛杉磯 (PT)", en: "Los Angeles (PT)" },
  { id: "Europe/London", zh: "倫敦 (GMT/BST)", en: "London (GMT/BST)" },
  { id: "Europe/Berlin", zh: "法蘭克福 / 柏林 (CET)", en: "Frankfurt / Berlin (CET)" },
  { id: "Asia/Hong_Kong", zh: "香港 / 台北 (UTC+8)", en: "Hong Kong / Taipei (UTC+8)" },
  { id: "Asia/Singapore", zh: "新加坡 (SGT)", en: "Singapore (SGT)" },
  { id: "Asia/Tokyo", zh: "東京 (JST)", en: "Tokyo (JST)" },
  { id: "Australia/Sydney", zh: "雪梨 (AEST)", en: "Sydney (AEST)" },
  { id: "UTC", zh: "UTC", en: "UTC" },
];
const LIGHTS = [
  { id: "green", zh: "已進場 (綠)", en: "In Trade (Green)" },
  { id: "yellow", zh: "觀望 (黃)", en: "Watching (Yellow)" },
  { id: "red", zh: "當日虧損 (紅)", en: "Red Day (Red)" },
  { id: "conflict", zh: "！ 衝突待核", en: "! Conflict" },
];

const DEFAULT_AI_CONFIG: AIProviderConfig = {
  provider: "disabled",
  base_url: "",
  api_key: "",
  model: "",
  vision_model: "",
  cli_tool: "claude",
  cli_model_path: "",
  enable_vlm_chart_boost: false,
  vlm_cooldown_s: 15,
  temperature: 0.2,
  max_tokens: 700,
};

const AI_DEFAULT_URLS: Record<string, string> = {
  lmstudio: "http://127.0.0.1:1234/v1",
  ollama: "http://127.0.0.1:11434",
  llamacpp: "http://127.0.0.1:8080/v1",
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com",
  gemini: "https://generativelanguage.googleapis.com/v1beta/openai",
  openrouter: "https://openrouter.ai/api/v1",
  custom_api: "http://127.0.0.1:8000/v1",
};

export const SettingsDrawer: React.FC<Props> = ({
  lang = "zh",
  initialTab = "system",
  settings,
  asrStats,
  instrumentsCatalog,
  aiWarmup,
  serverUtc,
  allChannels,
  demoActive,
  onClose,
  onUpdateSettings,
  onNotifyError,
}) => {
  const [tab, setTab] = useState<SettingsTab>(initialTab);
  const serverAiMerged: AIProviderConfig = { ...DEFAULT_AI_CONFIG, ...(settings.ai || {}) };
  const serverAiSig = JSON.stringify(serverAiMerged);
  const [aiDraft, setAiDraft] = useState<AIProviderConfig>(() => serverAiMerged);
  const [aiDirty, setAiDirty] = useState(false);
  const lastServerAiSigRef = useRef<string>(serverAiSig);
  const savedNoticeTimerRef = useRef<number>(0);
  const [aiDiscovery, setAiDiscovery] = useState<AIDiscoveryResult | null>(null);
  const [aiProbing, setAiProbing] = useState(false);
  const [aiSaving, setAiSaving] = useState(false);
  const [aiSaveError, setAiSaveError] = useState<string | null>(null);
  const [aiTesting, setAiTesting] = useState(false);
  const [aiTestResult, setAiTestResult] = useState<{ ok: boolean; msg: string } | null>(null);
  const [aiSavedNotice, setAiSavedNotice] = useState(false);
  const [aiWarmupNow, setAiWarmupNow] = useState<number>(() => Date.now());
  const isWarmingLocal = aiWarmup?.state === "warming";

  useEffect(() => {
    if (!isWarmingLocal) return;
    setAiWarmupNow(Date.now());
    const id = window.setInterval(() => setAiWarmupNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [isWarmingLocal]);

  const serverSkewMs = useMemo(() => {
    if (!serverUtc) return 0;
    const sMs = Date.parse(serverUtc);
    return Number.isNaN(sMs) ? 0 : Date.now() - sMs;
  }, [serverUtc]);

  const settingsWarmupElapsedS = (() => {
    if (!isWarmingLocal || !aiWarmup?.started_utc) return 0;
    const ms = Date.parse(aiWarmup.started_utc);
    return Number.isNaN(ms) ? 0 : Math.max(0, Math.floor((aiWarmupNow - serverSkewMs - ms) / 1000));
  })();

  // H13: Never wipe unsaved AI draft when 4 Hz WebSocket snapshots arrive with identical server config!
  useEffect(() => {
    if (!aiDirty && serverAiSig !== lastServerAiSigRef.current) {
      lastServerAiSigRef.current = serverAiSig;
      setAiDraft({ ...DEFAULT_AI_CONFIG, ...(settings.ai || {}) });
    }
  }, [serverAiSig, aiDirty, settings.ai]);

  useEffect(() => () => window.clearTimeout(savedNoticeTimerRef.current), []);

  const editAiDraft = (updater: (prev: AIProviderConfig) => AIProviderConfig) => {
    setAiDirty(true);
    setAiSavedNotice(false);
    setAiSaveError(null);
    setAiDraft(updater);
  };

  const handleRevertAI = () => {
    const fresh = { ...DEFAULT_AI_CONFIG, ...(settings.ai || {}) };
    lastServerAiSigRef.current = JSON.stringify(fresh);
    setAiDraft(fresh);
    setAiDirty(false);
    setAiSavedNotice(false);
    setAiSaveError(null);
  };

  const handleDiscoverAI = async () => {
    setAiProbing(true);
    try {
      const res = await api.discoverAI();
      setAiDiscovery(res);
    } catch (e: any) {
      onNotifyError?.(e?.message || bi(lang, "自動偵測失敗", "Auto-detect failed"));
    } finally {
      setAiProbing(false);
    }
  };

  useEffect(() => {
    if (tab === "ai" && !aiDiscovery && !aiProbing) {
      handleDiscoverAI();
    }
  }, [tab]);

  // M09: Only display "Saved" AFTER server confirms; keep draft & show retry state on failure!
  const handleSaveAI = async () => {
    if (aiSaving) return;
    setAiSaving(true);
    setAiSavedNotice(false);
    setAiSaveError(null);
    window.clearTimeout(savedNoticeTimerRef.current);
    try {
      const result = await onUpdateSettings({ ai: aiDraft });
      if (result === false) {
        setAiSaveError(bi(lang, "儲存失敗，草稿已保留供重試", "Save failed — draft preserved for retry"));
        return;
      }
      setAiDirty(false);
      lastServerAiSigRef.current = JSON.stringify(aiDraft);
      setAiSavedNotice(true);
      savedNoticeTimerRef.current = window.setTimeout(() => setAiSavedNotice(false), 2500);
    } catch (e: any) {
      setAiSaveError(e?.message || bi(lang, "儲存失敗，草稿已保留供重試", "Save failed — draft preserved for retry"));
    } finally {
      setAiSaving(false);
    }
  };

  const handleTestAI = async () => {
    setAiTesting(true);
    setAiTestResult(null);
    try {
      const res = await api.testAI(aiDraft);
      if (res.ok) {
        setAiTestResult({
          ok: true,
          msg: `${res.meta?.provider || aiDraft.provider} (${res.meta?.model || "ok"}) · ${res.meta?.latency_ms ?? 0}ms · ${res.reply || "OK"}`,
        });
      } else {
        setAiTestResult({ ok: false, msg: res.error || "Connection failed" });
      }
    } catch (e: any) {
      setAiTestResult({ ok: false, msg: e?.message || "Test failed" });
    } finally {
      setAiTesting(false);
    }
  };
  const [newName, setNewName] = useState("");
  const [newUrl, setNewUrl] = useState("");
  const [newPlatform, setNewPlatform] = useState("youtube");
  const [newLang, setNewLang] = useState<"en" | "auto" | "zh" | "yue">("en");
  const [newMarketProfile, setNewMarketProfile] = useState<MarketProfile>("auto");
  const [newDefaultInst, setNewDefaultInst] = useState("");
  const [newSubs, setNewSubs] = useState<string>("0");
  const [watchSym, setWatchSym] = useState("");
  const [watchLabel, setWatchLabel] = useState("");
  const [watchAssetClass, setWatchAssetClass] = useState<AssetClass>("auto");
  const [filterInstClass, setFilterInstClass] = useState<string>("all");
  const [adding, setAdding] = useState(false);
  const [addError, setAddError] = useState<string | null>(null);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [bulkStatus, setBulkStatus] = useState<string | null>(null);
  const [bulkBusy, setBulkBusy] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Local debounced slider values so dragging never floods PUT /api/settings
  const [draftMaxTiles, setDraftMaxTiles] = useState(settings.max_tiles);
  const [draftMinSubs, setDraftMinSubs] = useState(settings.min_subscribers);
  const [draftWarnS, setDraftWarnS] = useState(settings.latency_warn_s);
  const [draftAlertS, setDraftAlertS] = useState(settings.latency_alert_s);
  const debounceRef = useRef<number>(0);

  useEffect(() => {
    setDraftMaxTiles(settings.max_tiles);
    setDraftMinSubs(settings.min_subscribers);
    setDraftWarnS(settings.latency_warn_s);
    setDraftAlertS(settings.latency_alert_s);
  }, [settings.max_tiles, settings.min_subscribers, settings.latency_warn_s, settings.latency_alert_s]);

  useEffect(() => () => window.clearTimeout(debounceRef.current), []);

  const commitDebounced = (patch: Partial<UserSettings>) => {
    window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      onUpdateSettings(patch);
    }, 180);
  };

  const toggleArr = (arr: string[], val: string) =>
    arr.includes(val) ? arr.filter((x) => x !== val) : [...arr, val];

  const handleAddCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    setAddError(null);
    const name = newName.trim();
    const url = newUrl.trim();
    if (!name || !url) {
      setAddError(bi(lang, "請填寫交易員名稱與直播網址", "Please enter trader name and stream URL"));
      return;
    }
    if (!url.startsWith("https://") && !url.startsWith("http://")) {
      setAddError(bi(lang, "網址必須以 https:// 或 http:// 開頭", "URL must start with https:// or http://"));
      return;
    }
    const parsedSubs = newSubs.trim() === "" ? 0 : Math.max(0, Math.floor(Number(newSubs) || 0));
    const parsedInst = newDefaultInst.trim().replace(/^\$/, "").toUpperCase();
    setAdding(true);
    try {
      await api.addCustomChannel({
        name,
        url,
        platform: newPlatform,
        subscribers: parsedSubs,
        language: newLang,
        market_profile: newMarketProfile,
        prop_firms: [],
        default_instruments: parsedInst ? [parsedInst] : [],
      });
      setNewName("");
      setNewUrl("");
      setNewDefaultInst("");
    } catch (err: any) {
      setAddError(tServerText(lang, err?.message) || bi(lang, "加入頻道失敗", "Failed to add channel"));
    } finally {
      setAdding(false);
    }
  };

  const handleExportTxt = async () => {
    try {
      const txt = await api.exportChannelsText();
      const blob = new Blob([txt], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `proppulse-channels-${new Date().toISOString().slice(0, 10)}.txt`;
      a.click();
      URL.revokeObjectURL(url);
      setBulkStatus(bi(lang, "已匯出純文字清單 (.txt)", "Exported plain-text list (.txt)"));
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "匯出文字檔失敗：", "Export TXT failed: ")}${err?.message || "Unknown"}`);
    }
  };

  const handleExportFullBackup = async () => {
    try {
      const payload = await api.exportFullBackup();
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `proppulse-backup-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setBulkStatus(
        bi(
          lang,
          `已下載完整備份 (${payload.channels?.length ?? 0} 台＋設定＋ROI，不含明文 API Key)`,
          `Backup downloaded (${payload.channels?.length ?? 0} channels + settings + ROIs, API keys excluded)`
        )
      );
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "完整備份失敗：", "Backup failed: ")}${err?.message || "Unknown"}`);
    }
  };

  const handlePasteImport = async () => {
    const txt = pasteText.trim();
    if (!txt || bulkBusy) return;
    setBulkBusy(true);
    setBulkStatus(null);
    try {
      const res = await api.importChannelsText(txt);
      setPasteText("");
      setPasteOpen(false);
      setBulkStatus(
        bi(
          lang,
          `已匯入 ${res.imported} 個直播台${res.skipped ? `（略過重複/無效 ${res.skipped}）` : ""}`,
          `Imported ${res.imported} channels${res.skipped ? ` (${res.skipped} skipped)` : ""}`
        )
      );
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "批量貼上匯入失敗：", "Paste import failed: ")}${err?.message || "Invalid links"}`);
    } finally {
      setBulkBusy(false);
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBulkBusy(true);
    setBulkStatus(null);
    try {
      const raw = await file.text();
      const trimmed = raw.trim();
      const looksJson = file.name.toLowerCase().endsWith(".json") || trimmed.startsWith("{") || trimmed.startsWith("[");
      if (looksJson) {
        let parsed: any;
        try {
          parsed = JSON.parse(trimmed);
        } catch {
          throw new Error(bi(lang, "JSON 檔案格式無效，請檢查語法是否完整", "Invalid JSON file syntax — please check the file contents"));
        }
        if (parsed && !Array.isArray(parsed) && (parsed.kind === "proppulse_workspace_backup" || parsed.settings || parsed.overrides)) {
          const res = await api.restoreFullBackup(parsed);
          setBulkStatus(
            bi(
              lang,
              `已還原備份：+${res.imported_channels} 頻道、${res.restored_overrides} 項釘選/ROI${res.restored_settings ? "、系統設定" : ""}`,
              `Restored backup: +${res.imported_channels} channels, ${res.restored_overrides} overrides${res.restored_settings ? ", settings" : ""}`
            )
          );
        } else {
          const list = Array.isArray(parsed) ? parsed : parsed?.channels;
          if (!Array.isArray(list)) {
            throw new Error(bi(lang, "JSON 結構不符（需為頻道清單或工作區備份）", "Unsupported JSON structure (expected channel list or workspace backup)"));
          }
          const res = await api.importChannels(list);
          setBulkStatus(
            bi(
              lang,
              `已匯入 ${res.imported} 個直播台${res.skipped ? `（略過 ${res.skipped}）` : ""}`,
              `Imported ${res.imported} channels${res.skipped ? ` (${res.skipped} skipped)` : ""}`
            )
          );
        }
      } else {
        const res = await api.importChannelsText(raw);
        setBulkStatus(
          bi(
            lang,
            `已從文字檔匯入 ${res.imported} 個直播台${res.skipped ? `（略過 ${res.skipped}）` : ""}`,
            `Imported ${res.imported} channels from text${res.skipped ? ` (${res.skipped} skipped)` : ""}`
          )
        );
      }
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "匯入／還原失敗：", "Import / Restore failed: ")}${err?.message || "Invalid file"}`);
    } finally {
      setBulkBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDeleteCustom = async (cid: string, name: string) => {
    if (!window.confirm(bi(lang, `確定刪除自訂頻道「${name}」？`, `Delete custom channel "${name}"?`))) return;
    try {
      await api.deleteCustomChannel(cid);
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "刪除頻道失敗：", "Failed to delete channel: ")}${err?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  const handleResetFilters = () => {
    onUpdateSettings({
      min_subscribers: 0,
      filter_platforms: ["youtube", "kick", "twitch", "x", "custom"],
      filter_languages: [],
      filter_firms: [],
      filter_asset_classes: [],
      filter_instruments: [],
      filter_lights: [],
      cam_only: false,
    });
  };

  const customSymbolsList: CustomSymbolEntry[] = settings.custom_symbols || [];

  const handleAddWatchSymbol = async (e: React.FormEvent) => {
    e.preventDefault();
    const rawSym = watchSym.trim();
    if (!rawSym) return;
    const symNorm = canonicalizeWatchSymbol(rawSym);
    if (!symNorm) {
      onNotifyError?.(bi(lang, "無效的商品代號，請輸入如 NVDA、0700.HK、2330.TW 或 BTC。", "Invalid symbol. Enter e.g. NVDA, 0700.HK, 2330.TW, or BTC."));
      return;
    }
    const filteredExisting = customSymbolsList.filter((c) => canonicalizeWatchSymbol(c.symbol) !== symNorm);
    if (filteredExisting.length >= 120) {
      onNotifyError?.(bi(lang, "自訂 Watchlist 已達上限（120 個），請先移除部分標的再新增。", "Custom Watchlist limit reached (120 max). Remove a symbol first."));
      return;
    }
    const rawLbl = watchLabel.trim();
    const aliases = rawLbl
      ? rawLbl
          .split(/[,，/]/)
          .map((x) => x.trim())
          .filter(Boolean)
      : [];
    const next: CustomSymbolEntry[] = [
      ...filteredExisting,
      {
        symbol: symNorm,
        label: aliases[0] || "",
        aliases,
        asset_class: watchAssetClass,
      },
    ];
    const ok = await onUpdateSettings({ custom_symbols: next });
    if (ok !== false) {
      setWatchSym("");
      setWatchLabel("");
      setWatchAssetClass("auto");
    }
  };

  const handleRemoveWatchSymbol = (sym: string) => {
    const symNorm = canonicalizeWatchSymbol(sym) || sym.toUpperCase();
    const nextCustom = customSymbolsList.filter((c) => canonicalizeWatchSymbol(c.symbol) !== symNorm && c.symbol !== sym);
    const patch: Partial<UserSettings> = { custom_symbols: nextCustom };
    if ((settings.filter_instruments || []).some((f) => f.toUpperCase() === symNorm || f === sym)) {
      patch.filter_instruments = (settings.filter_instruments || []).filter((f) => f.toUpperCase() !== symNorm && f !== sym);
    }
    if (filterInstClass === "custom" && nextCustom.length === 0) {
      setFilterInstClass("all");
    }
    onUpdateSettings(patch);
  };

  const filterInstrumentItems: InstrumentCatalogItem[] = useMemo(() => {
    const base =
      instrumentsCatalog && instrumentsCatalog.length > 0
        ? instrumentsCatalog
        : INSTRUMENTS.map((code) => ({
            canonical: code,
            name: code,
            zh_name: code,
            asset_class: code.endsWith(".HK") ? "hk_stock" : ("futures" as AssetClass),
            category: "futures",
            custom: false,
          }));
    const existingKeys = new Set(base.map((i) => i.canonical));
    const orphans: InstrumentCatalogItem[] = (settings.filter_instruments || [])
      .filter((code) => !existingKeys.has(code))
      .map((code) => ({
        canonical: code,
        name: code,
        zh_name: code,
        asset_class: code.endsWith(".HK") ? "hk_stock" : ("us_stock" as AssetClass),
        category: "custom",
        custom: true,
      }));
    return orphans.length > 0 ? [...base, ...orphans] : base;
  }, [instrumentsCatalog, settings.filter_instruments]);

  const effFilterInstClass = filterInstClass === "custom" && customSymbolsList.length === 0 ? "all" : filterInstClass;

  const visibleFilterInstruments = useMemo(() => {
    if (effFilterInstClass === "all") return filterInstrumentItems;
    if (effFilterInstClass === "custom") return filterInstrumentItems.filter((i) => i.custom);
    return filterInstrumentItems.filter((i) => i.asset_class === effFilterInstClass);
  }, [filterInstrumentItems, effFilterInstClass]);

  const selectedAsrEngine: ASREngine = settings.asr_engine || "auto";
  const isAppleSilicon = Boolean(asrStats?.apple_silicon);
  const mlxInstalled = Boolean(asrStats?.available_engines?.includes("mlx-whisper"));
  const activeAsrBackend = asrStats?.backend || asrStats?.active_engine || "faster-whisper";
  const statsMatchesAsrChoice = !asrStats?.requested_engine || asrStats.requested_engine === selectedAsrEngine;
  const effectiveAsrFallbackCode = statsMatchesAsrChoice
    ? asrStats?.fallback_code ?? null
    : selectedAsrEngine === "mlx-whisper"
      ? !isAppleSilicon
        ? "mlx_requires_apple_silicon"
        : !mlxInstalled
          ? "mlx_not_installed"
          : null
      : null;

  const asrEngineOptions: {
    id: ASREngine;
    title: string;
    badge?: { text: string; tone: "ok" | "warn" };
    advantage: string;
  }[] = [
    {
      id: "auto",
      title: bi(lang, "自動（現行預設）", "Auto (Default)"),
      advantage: bi(
        lang,
        "維持現行穩定行為（優先 faster-whisper，缺少時自動改用可用本機引擎），不改變既有配置。",
        "Preserves current default behavior (prefers faster-whisper, falling back to any available local engine) without changing existing setups."
      ),
    },
    {
      id: "faster-whisper",
      title: "faster-whisper",
      advantage: bi(
        lang,
        "全平台適用（macOS / Linux / Windows），CPU int8 較省 RAM，NVIDIA GPU 自動啟用 CUDA 加速。",
        "Cross-platform (macOS / Linux / Windows); lower RAM usage on CPU int8 with automatic NVIDIA CUDA acceleration."
      ),
    },
    ...(isAppleSilicon
      ? [
          {
            id: "mlx-whisper" as ASREngine,
            title: "mlx-whisper",
            badge: mlxInstalled
              ? { text: bi(lang, "Apple Silicon · 已安裝", "Apple Silicon · Installed"), tone: "ok" as const }
              : { text: bi(lang, "未安裝 · 將回退", "Not Installed · Falls Back"), tone: "warn" as const },
            advantage: bi(
              lang,
              "Apple Silicon 專屬 Metal 加速、速度優先、推論延遲更低（較吃統一記憶體，需額外安裝 mlx-whisper）。",
              "Apple Silicon Metal acceleration for speed-first, lower-latency transcription (uses more unified memory; requires mlx-whisper)."
            ),
          },
        ]
      : []),
  ];

  const asrFallbackNotice = (() => {
    if (!effectiveAsrFallbackCode) return null;
    const hasTarget = activeAsrBackend !== "none";
    const fbTargetZh = hasTarget ? `已自動回退至 ${activeAsrBackend}` : "且目前未安裝可用本機回退引擎";
    const fbTargetEn = hasTarget ? `automatically fell back to ${activeAsrBackend}` : "and no fallback local engine is installed";
    if (effectiveAsrFallbackCode === "mlx_requires_apple_silicon") {
      return bi(
        lang,
        `目前設定為 mlx-whisper，但此裝置並非 Apple Silicon，${fbTargetZh}。`,
        `mlx-whisper is selected, but this host is not Apple Silicon — ${fbTargetEn}.`
      );
    }
    if (effectiveAsrFallbackCode === "mlx_not_installed") {
      return bi(
        lang,
        `尚未安裝 mlx-whisper（可執行 pip install -r requirements-macos-optional.txt 安裝），目前${fbTargetZh}。`,
        `mlx-whisper is not installed (install via pip install -r requirements-macos-optional.txt) — ${fbTargetEn}.`
      );
    }
    if (effectiveAsrFallbackCode === "mlx_runtime_fallback") {
      return bi(
        lang,
        `mlx-whisper 載入失敗，${fbTargetZh}。`,
        `mlx-whisper failed to initialize — ${fbTargetEn}.`
      );
    }
    if (effectiveAsrFallbackCode === "faster_whisper_not_installed") {
      return bi(
        lang,
        `尚未安裝 faster-whisper，${fbTargetZh}。`,
        `faster-whisper is not installed — ${fbTargetEn}.`
      );
    }
    return tServerText(lang, asrStats?.fallback_reason || "") || null;
  })();

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={bi(lang, "系統設定與頻道目錄", "System settings and channel catalog")}
      className="fixed inset-0 z-50 flex justify-end"
      style={{ background: "var(--shade)" }}
      onClick={onClose}
    >
      <div
        className="flex h-full w-full max-w-[460px] flex-col border-l"
        style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex h-10 items-center justify-between border-b px-3.5"
          style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
        >
          <div className="flex items-center gap-1.5">
            <Settings className="h-4 w-4" style={{ color: "var(--accent)" }} />
            <h2 className="text-[13px] font-semibold" style={{ color: "var(--ink)" }}>
              {bi(lang, `系統設定、篩選與 ${allChannels.length} 頻道目錄`, `Settings, Filters & ${allChannels.length} Channels`)}
            </h2>
          </div>
          <button type="button" onClick={onClose} className="pp-icon-btn" aria-label={bi(lang, "關閉設定", "Close settings")}>
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Native Segmented Tabs */}
        <div
          className="border-b px-3 py-2"
          style={{ background: "var(--bg)", borderColor: "var(--rule)" }}
        >
          <div className="segments w-full">
            {[
              { id: "system", label: bi(lang, "效能延遲", "System") },
              { id: "ai", label: bi(lang, "AI 引擎", "AI Engine") },
              { id: "filters", label: bi(lang, "商品篩選", "Markets") },
              { id: "channels", label: `${bi(lang, "頻道", "Channels")} (${allChannels.length})` },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                aria-pressed={tab === t.id}
                onClick={() => setTab(t.id as SettingsTab)}
                className="flex-1"
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 space-y-3.5 overflow-y-auto p-3.5 text-xs">
          {tab === "system" && (
            <>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "記憶體上限保護（跨平台 macOS / Linux / Windows）", "RAM Ceiling Guard (macOS / Linux / Windows)")}
                  </label>
                  {!settings.ram_unlimited && ![16, 24, 32].includes(settings.ram_cap_gb) && (
                    <span className="pp-mono text-[10.5px]" style={{ color: "var(--accent)" }}>
                      {bi(lang, `目前自訂：${settings.ram_cap_gb} GB`, `Custom: ${settings.ram_cap_gb} GB`)}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
                  {([16, 24, 32] as const).map((cap) => (
                    <button
                      key={cap}
                      type="button"
                      aria-pressed={!settings.ram_unlimited && settings.ram_cap_gb === cap}
                      onClick={() => onUpdateSettings({ ram_cap_gb: cap, ram_unlimited: false })}
                      className="pp-btn h-8"
                    >
                      {cap} GB {cap === 16 ? bi(lang, "精省", "Eco") : cap === 24 ? bi(lang, "平衡", "Balanced") : bi(lang, "高配", "Pro")}
                    </button>
                  ))}
                  <button
                    type="button"
                    aria-pressed={Boolean(settings.ram_unlimited)}
                    onClick={() => onUpdateSettings({ ram_unlimited: true })}
                    className="pp-btn h-8"
                  >
                    {bi(lang, "無限制", "Unlimited")}
                  </button>
                </div>
                <p className="text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>
                  {settings.ram_unlimited
                    ? bi(
                        lang,
                        "已啟用無限制：不再按「本工具用量 / 上限」比例降載，分析幀率改用 24 GB+ 較高檔位。系統可回收記憶體／Swap 緊急保護，以及每條串流 600 MB 清理、950 MB 防洩漏重啟仍然會生效。",
                        "Unlimited active: disables app-usage / cap ratio shedding and uses the higher 24 GB+ analysis FPS tier. Host reclaimable-memory / swap emergency protection and per-worker 600 MB GC / 950 MB leak restarts still remain active."
                      )
                    : bi(
                        lang,
                        "達 80% / 90% / 95% 上限時依序降載小框 CV FPS 至純看直播（設 15 秒回復滯後防震盪）。選擇「無限制」只會停用比例降載，系統記憶體緊急保護與單條串流 600 MB 清理 / 950 MB 防洩漏重啟仍然會生效。",
                        "Gracefully degrades compact tile CV FPS at 80% / 90% / 95% ceiling with 15s hysteresis. Choosing Unlimited only disables cap-ratio shedding; host emergency memory protection and per-worker 600 MB GC / 950 MB leak restarts remain active."
                      )}
                </p>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, `同屏上限：${draftMaxTiles} 個（硬上限 12）`, `Max Tiles: ${draftMaxTiles} (Hard Cap 12)`)}
                  </label>
                  <input
                    type="range"
                    min={1}
                    max={12}
                    value={draftMaxTiles}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setDraftMaxTiles(v);
                      commitDebounced({ max_tiles: v });
                    }}
                    className="w-full"
                  />
                </div>
                <div className="space-y-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "平鋪版面模式", "Wall Layout Mode")}
                  </label>
                  <select
                    value={settings.layout_mode}
                    onChange={(e) => onUpdateSettings({ layout_mode: e.target.value as UserSettings["layout_mode"] })}
                    className="pp-input w-full px-2 py-1"
                  >
                    <option value="bento">{bi(lang, "訂閱數加權大小框 (Bento)", "Subscriber-Weighted (Bento)")}</option>
                    <option value="grid">{bi(lang, "均分網格 (Equal Grid)", "Equal Grid")}</option>
                    <option value="focus">{bi(lang, "單一大焦點模式 (Focus)", "Single Hero (Focus)")}</option>
                  </select>
                </div>
              </div>

              <div className="space-y-1">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "AI 分析引擎模式", "AI Analysis Mode")}
                </label>
                <select
                  value={settings.analysis_mode}
                  onChange={(e) => onUpdateSettings({ analysis_mode: e.target.value as UserSettings["analysis_mode"] })}
                  className="pp-input w-full px-2 py-1"
                >
                  <option value="full">{bi(lang, "全能（表情+動作+語音+OCR）", "Full (Face+Pose+ASR+OCR)")}</option>
                  <option value="audio_ocr">{bi(lang, "省資源（僅語音+OCR）", "Light (ASR + OCR Only)")}</option>
                  <option value="watch_only">{bi(lang, "純看直播（暫停 AI）", "Watch Only (AI Paused)")}</option>
                </select>
              </div>

              <div
                className="space-y-2.5 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "語音轉錄引擎（ASR）與 Whisper 模型", "Speech Recognition Engine (ASR) & Whisper Model")}
                  </label>
                  <span className="pp-mono text-[10.5px]" style={{ color: "var(--muted)" }}>
                    {bi(lang, "實際生效：", "Active: ")}
                    {activeAsrBackend}
                  </span>
                </div>

                <div
                  role="radiogroup"
                  aria-label={bi(lang, "ASR 語音引擎", "ASR Speech Engine")}
                  className="space-y-1.5"
                >
                  {asrEngineOptions.map((opt) => {
                    const checked = selectedAsrEngine === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={checked}
                        onClick={() => onUpdateSettings({ asr_engine: opt.id })}
                        className="flex w-full flex-col gap-0.5 rounded-md border px-2.5 py-2 text-left transition"
                        style={{
                          background: checked ? "var(--selected)" : "var(--paper)",
                          borderColor: checked ? "var(--accent)" : "var(--rule)",
                        }}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <span className="text-[11.5px] font-semibold" style={{ color: "var(--ink)" }}>
                            {opt.title}
                          </span>
                          {opt.badge && (
                            <span
                              className="rounded px-1.5 py-px text-[10px] font-medium"
                              style={{
                                background: opt.badge.tone === "ok" ? "var(--up-bg)" : "var(--warn-bg)",
                                color: opt.badge.tone === "ok" ? "var(--up)" : "var(--warn)",
                              }}
                            >
                              {opt.badge.text}
                            </span>
                          )}
                        </div>
                        <span className="text-[10.5px] leading-snug" style={{ color: "var(--soft)" }}>
                          {opt.advantage}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {asrFallbackNotice && (
                  <div
                    role="status"
                    className="flex flex-wrap items-center justify-between gap-2 rounded border px-2 py-1.5 text-[11px]"
                    style={{ background: "var(--warn-bg)", borderColor: "var(--warn)", color: "var(--warn)" }}
                  >
                    <span className="flex-1 leading-snug">{asrFallbackNotice}</span>
                    {!isAppleSilicon && selectedAsrEngine === "mlx-whisper" && (
                      <button
                        type="button"
                        onClick={() => onUpdateSettings({ asr_engine: "auto" })}
                        className="pp-btn h-6 shrink-0 px-2 text-[10.5px]"
                      >
                        {bi(lang, "切回自動", "Switch to Auto")}
                      </button>
                    )}
                  </div>
                )}

                <div className="space-y-1 pt-0.5">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "Whisper 轉錄模型", "Whisper ASR Model")}
                  </label>
                  <select
                    aria-label={bi(lang, "Whisper 轉錄模型", "Whisper ASR Model")}
                    value={settings.whisper_model}
                    onChange={(e) => onUpdateSettings({ whisper_model: e.target.value })}
                    className="pp-input w-full px-2 py-1"
                  >
                    <option value="tiny.en">{bi(lang, "tiny.en（純英文極速 ~150MB）", "tiny.en (English-only · Fastest ~150MB)")}</option>
                    <option value="base.en">{bi(lang, "base.en（純英文推薦·更準 ~300MB）", "base.en (English-only · Recommended ~300MB)")}</option>
                    <option value="small.en">{bi(lang, "small.en（純英文高準 ~600MB）", "small.en (English-only · High Accuracy ~600MB)")}</option>
                    <option value="tiny">{bi(lang, "tiny（多語極速 ~150MB）", "tiny (Multilingual · Fastest ~150MB)")}</option>
                    <option value="base">{bi(lang, "base（多語推薦·英/中/粵 ~350MB）", "base (Multilingual · EN/ZH/YUE ~350MB)")}</option>
                    <option value="small">{bi(lang, "small（多語高準 ~650MB）", "small (Multilingual · High Accuracy ~650MB)")}</option>
                    <option value="medium">{bi(lang, "medium（多語進階準確·較慢/較食 RAM ~1.5GB）", "medium (Multilingual · Higher Accuracy · Slower / More RAM ~1.5GB)")}</option>
                    <option value="large-v3-turbo">{bi(lang, "large-v3-turbo（多語高準度·較慢/高 RAM ~1.6GB）", "large-v3-turbo (Multilingual · Top Accuracy · Slower / High RAM ~1.6GB)")}</option>
                    {settings.whisper_model === "large-v3" && (
                      <option value="large-v3">{bi(lang, "large-v3（既有設定·最慢/高 RAM ~3GB）", "large-v3 (Existing Config · Slowest / High RAM ~3GB)")}</option>
                    )}
                  </select>
                  <div className="text-[10.5px] leading-snug" style={{ color: "var(--muted)" }}>
                    {bi(
                      lang,
                      "較大模型的辨識準度更高，但代價是轉錄速度較慢、佔用更多 RAM；多路同開建議先用 base / small，需要更高準度再切換 medium 或 large-v3-turbo。",
                      "Larger models improve transcription accuracy at the cost of slower speed and higher RAM usage; prefer base / small for multi-stream walls, or choose medium / large-v3-turbo for higher accuracy."
                    )}
                  </div>
                  {settings.whisper_model.endsWith(".en") && (
                    <div className="text-[10px]" style={{ color: "var(--muted)" }}>
                      {bi(
                        lang,
                        "純英文模型專攻美盤英文台（更快更準）；如需聽寫中文／粵語台請選 base、small、medium 或 large-v3-turbo。",
                        "English-only model maximizes speed & accuracy on US desks; switch to base, small, medium, or large-v3-turbo for multilingual streams."
                      )}
                    </div>
                  )}
                </div>
              </div>

              <div
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "Whisper 語音 & OCR 模組控制（即時省 CPU）", "Whisper ASR & Screen OCR Controls (CPU Saver)")}
                  </div>
                  <span className="text-[10.5px]" style={{ color: "var(--muted)" }}>
                    {bi(lang, "每台直播格亦可單獨開關", "Per-tile overrides supported")}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="space-y-1.5">
                    <label className="flex items-center gap-2 font-medium" style={{ color: "var(--ink)" }}>
                      <input
                        type="checkbox"
                        checked={settings.enable_asr ?? true}
                        onChange={(e) => onUpdateSettings({ enable_asr: e.target.checked })}
                      />
                      <span>{bi(lang, "啟用 Whisper 語音轉錄", "Enable Whisper ASR")}</span>
                    </label>
                    <select
                      value={settings.asr_scope ?? "all"}
                      disabled={settings.enable_asr === false}
                      onChange={(e) => onUpdateSettings({ asr_scope: e.target.value as UserSettings["asr_scope"] })}
                      className="pp-input w-full px-2 py-1 disabled:opacity-50"
                    >
                      <option value="all">{bi(lang, "範圍：全部開播台", "Scope: All Live Tiles")}</option>
                      <option value="hero_medium">{bi(lang, "範圍：僅主格＋中格（推薦省 CPU）", "Scope: Hero + Medium Only")}</option>
                      <option value="hero_only">{bi(lang, "範圍：僅主格 Hero", "Scope: Hero Only")}</option>
                      <option value="off">{bi(lang, "預設暫停（僅單台手動開啟）", "Default Off (Per-Tile Opt-In)")}</option>
                    </select>
                  </div>
                  <div className="space-y-1.5">
                    <label className="flex items-center gap-2 font-medium" style={{ color: "var(--ink)" }}>
                      <input
                        type="checkbox"
                        checked={settings.enable_ocr ?? true}
                        onChange={(e) => onUpdateSettings({ enable_ocr: e.target.checked })}
                      />
                      <span>{bi(lang, "啟用畫面倉位／PnL OCR", "Enable Screen OCR")}</span>
                    </label>
                    <select
                      value={settings.ocr_scope ?? "all"}
                      disabled={settings.enable_ocr === false}
                      onChange={(e) => onUpdateSettings({ ocr_scope: e.target.value as UserSettings["ocr_scope"] })}
                      className="pp-input w-full px-2 py-1 disabled:opacity-50"
                    >
                      <option value="all">{bi(lang, "範圍：全部開播台（分級節流）", "Scope: All Live Tiles (Tiered)")}</option>
                      <option value="hero_medium">{bi(lang, "範圍：僅主格＋中格（推薦省 CPU）", "Scope: Hero + Medium Only")}</option>
                      <option value="hero_only">{bi(lang, "範圍：僅主格 Hero", "Scope: Hero Only")}</option>
                      <option value="off">{bi(lang, "預設暫停（僅單台手動開啟）", "Default Off (Per-Tile Opt-In)")}</option>
                    </select>
                  </div>
                </div>
              </div>

              <div className="space-y-1">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "顯示時區（排程與時間軸對齊）", "Display Timezone (Schedule & Timeline Alignment)")}
                </label>
                <select
                  value={settings.target_timezone}
                  onChange={(e) => onUpdateSettings({ target_timezone: e.target.value })}
                  className="pp-input w-full px-2 py-1"
                >
                  {!TIMEZONES.some((t) => t.id === settings.target_timezone) && settings.target_timezone && (
                    <option value={settings.target_timezone}>
                      {settings.target_timezone} ({bi(lang, "本機時區", "Local")})
                    </option>
                  )}
                  {TIMEZONES.map((tz) => (
                    <option key={tz.id} value={tz.id}>
                      {bi(lang, tz.zh, tz.en)}
                    </option>
                  ))}
                </select>
              </div>

              <div
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "低延遲與落後修復", "Low-Latency & Drift Recovery")}
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="pp-mono text-[11px]" style={{ color: "var(--soft)" }}>
                      {bi(lang, `警告閾值：${draftWarnS}s`, `Warn Threshold: ${draftWarnS}s`)}
                    </label>
                    <input
                      type="range"
                      min={2}
                      max={10}
                      step={0.5}
                      value={draftWarnS}
                      onChange={(e) => {
                        const w = Number(e.target.value);
                        const a = Math.max(draftAlertS, w + 1.5);
                        setDraftWarnS(w);
                        setDraftAlertS(a);
                        commitDebounced({ latency_warn_s: w, latency_alert_s: a });
                      }}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="pp-mono text-[11px]" style={{ color: "var(--soft)" }}>
                      {bi(lang, `落後警示：${draftAlertS}s`, `Lag Alert: ${draftAlertS}s`)}
                    </label>
                    <input
                      type="range"
                      min={4}
                      max={20}
                      step={0.5}
                      value={draftAlertS}
                      onChange={(e) => {
                        const a = Number(e.target.value);
                        const w = Math.min(draftWarnS, Math.max(2, a - 1.5));
                        setDraftAlertS(a);
                        setDraftWarnS(w);
                        commitDebounced({ latency_warn_s: w, latency_alert_s: a });
                      }}
                      className="w-full"
                    />
                  </div>
                </div>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.auto_soft_catchup}
                    onChange={(e) => onUpdateSettings({ auto_soft_catchup: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>
                    {bi(
                      lang,
                      "自動 1.06× 溫和追趕緩衝落後（延遲 >2.5s 輕微提速，>8.5s 跳至最新 -1.2s 緩衝邊緣）",
                      "Auto 1.06× gentle buffer catch-up (>2.5s soft ramp; jumps to -1.2s cushion only above 8.5s)"
                    )}
                  </span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.prefer_lowest_latency_mirror}
                    onChange={(e) => onUpdateSettings({ prefer_lowest_latency_mirror: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>
                    {bi(
                      lang,
                      "多平台偏好順序（Kick / Twitch 優先於 YouTube）",
                      "Multi-platform latency priority (prefer Kick / Twitch over YouTube)"
                    )}
                  </span>
                </label>
              </div>

              <div
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.red_overrides_green}
                    onChange={(e) => onUpdateSettings({ red_overrides_green: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>
                    {bi(
                      lang,
                      "當日已虧損且仍在持倉時，主燈優先顯示紅燈（關閉則顯示綠燈＋紅邊框與日負標記）",
                      "Red Day overrides Green In-Trade light (when off: green light + red border & badge)"
                    )}
                  </span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.show_offline_tiles}
                    onChange={(e) => onUpdateSettings({ show_offline_tiles: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>
                    {bi(
                      lang,
                      "平鋪區顯示未開播灰燈頻道（含下次開播時間倒數）",
                      "Show offline grey tiles on wall (with countdown to next broadcast)"
                    )}
                  </span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.cam_only}
                    onChange={(e) => onUpdateSettings({ cam_only: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>
                    {bi(
                      lang,
                      "只看有開 Cam 直播主（離鏡 5 分鐘寬限，轉頭不閃退）",
                      "Only show webcam hosts (5-minute grace window so head turns never flicker)"
                    )}
                  </span>
                </label>
                <div className="pt-1">
                  <label className="block text-[11px]" style={{ color: "var(--muted)" }}>
                    {bi(
                      lang,
                      "yt-dlp 瀏覽器 Cookie（可選，用於 YouTube 反機器人驗證與 X.com 直播登入探測）",
                      "yt-dlp Browser Cookies (optional, for YouTube bot-check & X.com livestream auth)"
                    )}
                  </label>
                  <select
                    value={settings.cookies_from_browser || ""}
                    onChange={(e) => onUpdateSettings({ cookies_from_browser: e.target.value || null })}
                    className="pp-input mt-1 w-full px-2 py-1"
                  >
                    <option value="">{bi(lang, "不使用 Cookie（預設）", "None (Default)")}</option>
                    <option value="chrome">Google Chrome</option>
                    <option value="firefox">Firefox / Zen</option>
                    <option value="edge">Microsoft Edge</option>
                    <option value="safari">Safari (macOS)</option>
                  </select>
                </div>
              </div>

              {/* Dedicated Test / Simulation Mode inside Settings */}
              <div
                className="flex items-center justify-between gap-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div>
                  <div className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "離線模擬測試流 (Synthetic)", "Offline Synthetic Demo Streams")}
                  </div>
                  <div className="text-[11px]" style={{ color: "var(--muted)" }}>
                    {bi(
                      lang,
                      "僅用於驗證 UI 與隔離管線；已與實時直播統計嚴格分流。",
                      "For UI & worker isolation testing only; strictly segregated from live stats."
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    (demoActive ? api.stopDemo() : api.startDemo(8)).catch((e) =>
                      onNotifyError?.(e?.message || bi(lang, "操作失敗", "Action failed"))
                    )
                  }
                  className={demoActive ? "pp-btn" : "pp-btn pp-btn-solid"}
                >
                  {demoActive ? bi(lang, "停止測試流", "Stop Demo") : bi(lang, "啟動 8 路測試", "Start 8-Ch Demo")}
                </button>
              </div>
            </>
          )}

          {tab === "ai" && (
            <div className="space-y-3">
              {/* Auto-Discovery Banner */}
              <div
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-semibold" style={{ color: "var(--ink)" }}>
                    <Cpu className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                    <span>{bi(lang, "本機 AI 伺服器與 CLI 自動偵測", "Local AI Servers & Safe CLI Discovery")}</span>
                  </div>
                  <button
                    type="button"
                    onClick={handleDiscoverAI}
                    disabled={aiProbing}
                    className="pp-btn h-[22px] px-2 text-[11px]"
                  >
                    <RefreshCw className={`h-3 w-3 ${aiProbing ? "animate-spin" : ""}`} />
                    {bi(lang, "重新偵測", "Scan")}
                  </button>
                </div>

                {aiDiscovery && (
                  <div className="space-y-2 text-[11px]">
                    <div className="grid grid-cols-3 gap-1.5">
                      {(["lmstudio", "ollama", "llamacpp"] as const).map((srvKey) => {
                        const srv = aiDiscovery.servers[srvKey];
                        const label = srvKey === "lmstudio" ? "LM Studio" : srvKey === "ollama" ? "Ollama" : "llama.cpp";
                        return (
                          <button
                            key={srvKey}
                            type="button"
                            onClick={() =>
                              editAiDraft((prev) => ({
                                ...prev,
                                provider: srvKey,
                                base_url: srv?.base_url || AI_DEFAULT_URLS[srvKey],
                                model: srv?.models?.[0] || prev.model,
                              }))
                            }
                            className="pp-btn h-auto flex-col items-start gap-0.5 p-1.5 text-left"
                            aria-pressed={aiDraft.provider === srvKey}
                          >
                            <div className="flex w-full items-center justify-between">
                              <span className="font-semibold">{label}</span>
                              <span
                                className="h-1.5 w-1.5 rounded-full"
                                style={{ background: srv?.online ? "var(--up)" : "var(--off)" }}
                              />
                            </div>
                            <span className="pp-mono text-[10px]" style={{ color: "var(--muted)" }}>
                              {srv?.online
                                ? `${srv.models.length} ${bi(lang, "模型在線", "models")}`
                                : bi(lang, "未啟動", "Offline")}
                            </span>
                          </button>
                        );
                      })}
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center gap-1 text-[10.5px] font-medium" style={{ color: "var(--muted)" }}>
                        <Terminal className="h-3 w-3" />
                        <span>{bi(lang, "本機已安裝 CLI（白名單安全執行，點擊即可切換）：", "Installed Local CLIs (allowlisted, zero shell=True):")}</span>
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {aiDiscovery.clis.map((c) => (
                          <button
                            key={c.tool}
                            type="button"
                            disabled={!c.installed}
                            aria-pressed={aiDraft.provider === "cli" && aiDraft.cli_tool === c.tool}
                            onClick={() =>
                              editAiDraft((prev) => ({
                                ...prev,
                                provider: "cli",
                                cli_tool: c.tool,
                                enable_vlm_chart_boost: c.supports_vision ? prev.enable_vlm_chart_boost : false,
                              }))
                            }
                            className="pp-btn pp-mono h-[22px] px-2 text-[10.5px]"
                            style={{ opacity: c.installed ? 1 : 0.45 }}
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{ background: c.installed ? "var(--up)" : "var(--off)" }}
                            />
                            {c.tool}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Provider Selector */}
              <div className="space-y-1">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "AI 引擎供應商（供 AI Chat 及 VLM 圖表深度識別使用）", "AI Provider (Live Desk Chat & VLM Chart Boost)")}
                </label>
                <select
                  value={aiDraft.provider}
                  onChange={(e) => {
                    const nextP = e.target.value as AIProviderKind;
                    editAiDraft((prev) => ({
                      ...prev,
                      provider: nextP,
                      base_url: AI_DEFAULT_URLS[nextP] || "",
                      api_key: nextP === prev.provider ? prev.api_key : "",
                    }));
                  }}
                  className="pp-input w-full px-2 py-1.5"
                >
                  <option value="disabled">{bi(lang, "關閉外部 AI（使用免費離線即時摘要）", "Disabled (Offline Deterministic Digest)")}</option>
                  <option value="lmstudio">LM Studio (Local · :1234)</option>
                  <option value="ollama">Ollama (Local · :11434)</option>
                  <option value="llamacpp">llama.cpp server (Local · :8080)</option>
                  <option value="cli">{bi(lang, "本機 CLI（claude / codex / gemini / ollama / llama-cli / grok）", "Local CLI (claude / codex / gemini / ollama / llama-cli / grok)")}</option>
                  <option value="openai">OpenAI API</option>
                  <option value="anthropic">Anthropic Claude API</option>
                  <option value="gemini">Google Gemini API</option>
                  <option value="openrouter">OpenRouter API</option>
                  <option value="custom_api">{bi(lang, "自訂 OpenAI 相容 API（vLLM / DeepSeek / Groq / xAI）", "Custom OpenAI-Compatible API")}</option>
                </select>
              </div>

              {aiDraft.provider === "cli" ? (
                <div className="space-y-2 rounded-md border p-2.5" style={{ background: "var(--bg)", borderColor: "var(--line)" }}>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <label className="font-semibold" style={{ color: "var(--ink)" }}>{bi(lang, "CLI 工具", "CLI Tool")}</label>
                      <select
                        value={aiDraft.cli_tool}
                        onChange={(e) => {
                          const nextTool = e.target.value as CLIToolKind;
                          editAiDraft((prev) => ({
                            ...prev,
                            cli_tool: nextTool,
                            enable_vlm_chart_boost:
                              nextTool === "grok" || nextTool === "llama-cli" ? false : prev.enable_vlm_chart_boost,
                          }));
                        }}
                        className="pp-input pp-mono w-full px-2 py-1"
                      >
                        <option value="claude">claude (Claude Code)</option>
                        <option value="codex">codex (OpenAI Codex)</option>
                        <option value="gemini">gemini (Gemini CLI)</option>
                        <option value="ollama">ollama (ollama run)</option>
                        <option value="llama-cli">llama-cli (GGUF · text only)</option>
                        <option value="grok">grok (Grok CLI · text only)</option>
                      </select>
                    </div>
                    <div className="space-y-1">
                      <label className="font-semibold" style={{ color: "var(--ink)" }}>
                        {bi(lang, "模型名稱（選填）", "Model Override (Optional)")}
                      </label>
                      <input
                        value={aiDraft.model}
                        onChange={(e) => editAiDraft((prev) => ({ ...prev, model: e.target.value }))}
                        placeholder={aiDraft.cli_tool === "ollama" ? "qwen2.5:7b" : "default"}
                        className="pp-input pp-mono w-full px-2 py-1"
                      />
                    </div>
                  </div>
                  {aiDraft.cli_tool === "llama-cli" && (
                    <div className="space-y-1">
                      <label className="font-semibold" style={{ color: "var(--ink)" }}>
                        {bi(lang, "本機 .gguf 模型路徑", "Local .gguf Model Path")}
                      </label>
                      <input
                        value={aiDraft.cli_model_path}
                        onChange={(e) => editAiDraft((prev) => ({ ...prev, cli_model_path: e.target.value }))}
                        placeholder="/path/to/model.gguf"
                        className="pp-input pp-mono w-full px-2 py-1"
                      />
                    </div>
                  )}
                  <p className="text-[10.5px]" style={{ color: "var(--muted)" }}>
                    {bi(
                      lang,
                      "安全保護：僅允許白名單內 6 個 CLI，採非互動 stdin 管線與逾時中止，絕不使用 shell=True。",
                      "Security: strictly allowlisted 6 CLIs via exec + stdin pipe with hard timeout (never shell=True)."
                    )}
                  </p>
                </div>
              ) : aiDraft.provider !== "disabled" ? (
                <div className="space-y-2 rounded-md border p-2.5" style={{ background: "var(--bg)", borderColor: "var(--line)" }}>
                  <div className="space-y-1">
                    <label className="font-semibold" style={{ color: "var(--ink)" }}>API Base URL</label>
                    <input
                      value={aiDraft.base_url}
                      onChange={(e) => editAiDraft((prev) => ({ ...prev, base_url: e.target.value }))}
                      placeholder={AI_DEFAULT_URLS[aiDraft.provider] || "http://127.0.0.1:1234/v1"}
                      className="pp-input pp-mono w-full px-2 py-1"
                    />
                  </div>

                  {["openai", "anthropic", "gemini", "openrouter", "custom_api"].includes(aiDraft.provider) && (
                    <div className="space-y-1">
                      <div className="flex items-center justify-between">
                        <label className="font-semibold" style={{ color: "var(--ink)" }}>API Key</label>
                        {aiDraft.has_api_key && (
                          <span className="text-[10px]" style={{ color: "var(--up)" }}>
                            {bi(lang, "已安全儲存在本機 (0600)", "Saved locally (0600)")}
                          </span>
                        )}
                      </div>
                      <input
                        type="password"
                        value={aiDraft.api_key}
                        onChange={(e) => editAiDraft((prev) => ({ ...prev, api_key: e.target.value }))}
                        placeholder={aiDraft.has_api_key ? bi(lang, "sk-•••• (留空保留原本金鑰)", "sk-•••• (leave blank to keep existing key)") : "sk-... / AIza..."}
                        className="pp-input pp-mono w-full px-2 py-1"
                      />
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <label className="font-semibold" style={{ color: "var(--ink)" }}>
                        {bi(lang, "對話模型 (Chat)", "Chat Model")}
                      </label>
                      <input
                        value={aiDraft.model}
                        onChange={(e) => editAiDraft((prev) => ({ ...prev, model: e.target.value }))}
                        placeholder={aiDraft.provider === "lmstudio" ? "auto" : "gpt-4o-mini / qwen2.5"}
                        className="pp-input pp-mono w-full px-2 py-1"
                      />
                    </div>
                    <div className="space-y-1">
                      <label className="font-semibold" style={{ color: "var(--ink)" }}>
                        {bi(lang, "識圖模型 (VLM 選填)", "Vision Model (Optional)")}
                      </label>
                      <input
                        value={aiDraft.vision_model}
                        onChange={(e) => editAiDraft((prev) => ({ ...prev, vision_model: e.target.value }))}
                        placeholder="qwen2.5-vl / gpt-4o"
                        className="pp-input pp-mono w-full px-2 py-1"
                      />
                    </div>
                  </div>

                  {/* Discovered model chips for LM Studio / Ollama */}
                  {aiDiscovery?.servers?.[aiDraft.provider]?.models?.length ? (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {aiDiscovery.servers[aiDraft.provider].models.slice(0, 8).map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => editAiDraft((prev) => ({ ...prev, model: m }))}
                          className="pp-btn pp-mono h-[20px] px-1.5 text-[10px]"
                          aria-pressed={aiDraft.model === m}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                  ) : null}
                </div>
              ) : null}

              {/* VLM Deep Chart Boost Toggle */}
              {aiDraft.provider !== "disabled" && (
                <div className="space-y-2 rounded-md border p-2.5" style={{ background: "var(--bg)", borderColor: "var(--line)" }}>
                  <label className="flex cursor-pointer items-start gap-2">
                    <input
                      type="checkbox"
                      disabled={aiDraft.provider === "cli" && (aiDraft.cli_tool === "grok" || aiDraft.cli_tool === "llama-cli")}
                      checked={
                        aiDraft.provider === "cli" && (aiDraft.cli_tool === "grok" || aiDraft.cli_tool === "llama-cli")
                          ? false
                          : aiDraft.enable_vlm_chart_boost
                      }
                      onChange={(e) => editAiDraft((prev) => ({ ...prev, enable_vlm_chart_boost: e.target.checked }))}
                      className="mt-0.5"
                    />
                    <div>
                      <div className="flex items-center gap-1 font-semibold" style={{ color: "var(--ink)" }}>
                        <Sparkles className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                        <span>{bi(lang, "事件觸發 VLM 圖表深度補強（進場價 / SL / TP / 手數）", "Event-Driven VLM Chart Boost (Entry / SL / TP / Size)")}</span>
                      </div>
                      <p className="text-[10.5px]" style={{ color: "var(--muted)" }}>
                        {aiDraft.provider === "cli" && (aiDraft.cli_tool === "grok" || aiDraft.cli_tool === "llama-cli")
                          ? bi(
                              lang,
                              `${aiDraft.cli_tool} 僅支援純文字對話，無法進行圖表識圖（請改用 LM Studio / Ollama / OpenAI / Claude / Gemini 或支援圖像的 CLI）。`,
                              `${aiDraft.cli_tool} is text-only and does not support chart image inspection.`
                            )
                          : bi(
                              lang,
                              "僅在偵測「下單點擊」或「！矛盾」時（受冷卻保護）才自動送單幀截圖給視覺模型深度複核，平時維持 0 額外開銷；直播格詳情內亦隨時支援一鍵「AI 識圖」。",
                              "Triggers only on ORDER_CLICK or ！ conflict (with cooldown) so idle overhead stays zero; 1-click manual VLM Inspect is always available inside each tile."
                            )}
                      </p>
                    </div>
                  </label>
                </div>
              )}

              {/* Save + Revert + Test Actions */}
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" disabled={aiSaving} onClick={handleSaveAI} className="pp-btn pp-btn-solid px-3">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {aiSaving
                    ? bi(lang, "儲存中…", "Saving…")
                    : aiSavedNotice
                    ? bi(lang, "已儲存", "Saved")
                    : bi(lang, "儲存 AI 設定", "Save AI Settings")}
                </button>
                {aiDirty && !aiSaving && (
                  <button type="button" onClick={handleRevertAI} className="pp-btn px-2.5">
                    {bi(lang, "還原", "Revert")}
                  </button>
                )}
                {aiDraft.provider !== "disabled" && (
                  <button type="button" onClick={handleTestAI} disabled={aiTesting} className="pp-btn px-3">
                    {aiTesting ? bi(lang, "測試中…", "Testing…") : bi(lang, "測試連線", "Test Connection")}
                  </button>
                )}
                {(aiDraft.provider === "ollama" || aiDraft.provider === "lmstudio" || aiDraft.provider === "llamacpp") && !aiDirty && (
                  <button
                    type="button"
                    disabled={isWarmingLocal}
                    onClick={() => api.warmupAI(true).catch(() => {})}
                    className="pp-btn px-2.5"
                    title={bi(lang, "預先將本機模型權重載入記憶體，減少首次提問冷啟動等待", "Preload local model weights into memory to reduce cold-start delay")}
                  >
                    {isWarmingLocal ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Flame className="h-3.5 w-3.5" />}
                    {isWarmingLocal
                      ? bi(lang, `預熱中 ${settingsWarmupElapsedS}s`, `Warming ${settingsWarmupElapsedS}s`)
                      : bi(lang, "預熱模型", "Warm Up Model")}
                  </button>
                )}
              </div>

              {!aiDirty && aiDraft.provider !== "disabled" && aiWarmup && aiWarmup.state !== "idle" && (
                <div
                  role="status"
                  className="flex items-center gap-2 rounded-md border px-2.5 py-1.5 text-[11px]"
                  style={{
                    background:
                      aiWarmup.state === "warming"
                        ? "var(--warn-bg)"
                        : aiWarmup.state === "ready"
                        ? "var(--up-bg)"
                        : "var(--down-bg)",
                    borderColor:
                      aiWarmup.state === "warming"
                        ? "var(--warn)"
                        : aiWarmup.state === "ready"
                        ? "var(--up)"
                        : "var(--down)",
                    color:
                      aiWarmup.state === "warming"
                        ? "var(--warn)"
                        : aiWarmup.state === "ready"
                        ? "var(--up)"
                        : "var(--down)",
                  }}
                >
                  {aiWarmup.state === "warming" && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />}
                  <span className="pp-mono">
                    {aiWarmup.state === "warming"
                      ? bi(
                          lang,
                          `模型預熱中（${aiWarmup.model || aiWarmup.provider} · ${settingsWarmupElapsedS}s）— 權重載入記憶體中，完成後即可秒回`,
                          `Warming up model (${aiWarmup.model || aiWarmup.provider} · ${settingsWarmupElapsedS}s) — loading weights into memory`
                        )
                      : aiWarmup.state === "ready"
                      ? bi(
                          lang,
                          `✓ 模型已預熱就緒（${aiWarmup.model || aiWarmup.provider}${typeof aiWarmup.latency_ms === "number" ? ` · ${(aiWarmup.latency_ms / 1000).toFixed(1)}s` : ""}）`,
                          `✓ Model warm & ready (${aiWarmup.model || aiWarmup.provider}${typeof aiWarmup.latency_ms === "number" ? ` · ${(aiWarmup.latency_ms / 1000).toFixed(1)}s` : ""})`
                        )
                      : bi(
                          lang,
                          `預熱失敗：${aiWarmup.error || "無法連接本機模型服務"}`,
                          `Warmup failed: ${aiWarmup.error || "Could not reach local model server"}`
                        )}
                  </span>
                </div>
              )}

              {aiSaveError && (
                <div
                  className="rounded-md border px-2.5 py-1.5 text-[10.5px]"
                  style={{ background: "var(--down-bg)", borderColor: "var(--down)", color: "var(--down)" }}
                >
                  {aiSaveError}
                </div>
              )}

              {aiTestResult && (
                <div
                  className="pp-mono rounded-md border px-2.5 py-2 text-[10.5px]"
                  style={{
                    background: aiTestResult.ok ? "var(--up-bg)" : "var(--down-bg)",
                    borderColor: aiTestResult.ok ? "var(--up)" : "var(--down)",
                    color: aiTestResult.ok ? "var(--up)" : "var(--down)",
                  }}
                >
                  {aiTestResult.ok ? "✓ " : "✗ "}
                  {aiTestResult.msg}
                </div>
              )}
            </div>
          )}

          {tab === "filters" && (
            <>
              <div className="flex items-center justify-between">
                <span className="text-[11px]" style={{ color: "var(--muted)" }}>
                  {bi(lang, "以下條件即時套用於直播牆顯示（不會中止背景已開播監控）", "Filters apply immediately to wall display without stopping background workers")}
                </span>
                <button type="button" onClick={handleResetFilters} className="pp-btn h-[22px] text-[10.5px]">
                  <RotateCcw className="h-3 w-3" />
                  {bi(lang, "重設篩選", "Reset")}
                </button>
              </div>

              <div className="space-y-1">
                <label className="pp-mono font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, `最低訂閱數篩選：${fmtSubs(draftMinSubs)}`, `Min Subscribers: ${fmtSubs(draftMinSubs)}`)}
                </label>
                <input
                  type="range"
                  min={0}
                  max={250000}
                  step={5000}
                  value={draftMinSubs}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setDraftMinSubs(v);
                    commitDebounced({ min_subscribers: v });
                  }}
                  className="w-full"
                />
              </div>

              <form
                onSubmit={handleAddWatchSymbol}
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "自訂商品／股票追蹤清單 (Watchlist)", "Custom Symbol / Stock Watchlist")}
                  </label>
                  <span className="pp-mono text-[10px]" style={{ color: "var(--muted)" }}>
                    {customSymbolsList.length}/120
                  </span>
                </div>
                <p className="text-[10.5px] leading-snug" style={{ color: "var(--muted)" }}>
                  {bi(
                    lang,
                    "已內建期貨、外匯、熱門美股／ETF、港股及加密主流幣；可隨時新增冷門美股、港股（0981.HK）、台股（2330.TW）或幣種，即時熱同步至語音、OCR 與報價驗證。",
                    "Futures, FX, popular US stocks/ETFs, HK stocks & major crypto are built in. Add any custom ticker (e.g. RKLB, 0981.HK, 2330.TW, HYPE) to hot-sync ASR, OCR & live Oracle quotes."
                  )}
                </p>
                <div className="grid grid-cols-12 gap-1.5">
                  <input
                    value={watchSym}
                    onChange={(e) => setWatchSym(e.target.value)}
                    placeholder={bi(lang, "代號 (如 RKLB / 2330.TW)", "Symbol (RKLB / 2330.TW)")}
                    aria-label={bi(lang, "自訂商品代號", "Custom symbol")}
                    className="pp-input pp-mono col-span-5 px-2 py-1"
                  />
                  <input
                    value={watchLabel}
                    onChange={(e) => setWatchLabel(e.target.value)}
                    placeholder={bi(lang, "別名 (選填，如 台積電)", "Aliases (opt, e.g. TSMC)")}
                    aria-label={bi(lang, "自訂商品別名", "Custom symbol aliases")}
                    className="pp-input col-span-4 px-2 py-1"
                  />
                  <select
                    value={watchAssetClass}
                    onChange={(e) => setWatchAssetClass(e.target.value as AssetClass)}
                    aria-label={bi(lang, "資產類別", "Asset class")}
                    className="pp-input col-span-3 px-1.5 py-1 text-[11px]"
                  >
                    <option value="auto">{bi(lang, "自動", "Auto")}</option>
                    <option value="us_stock">{bi(lang, "美股", "US")}</option>
                    <option value="us_etf">ETF</option>
                    <option value="hk_stock">{bi(lang, "港股", "HK")}</option>
                    <option value="intl_equity">{bi(lang, "環球", "Intl")}</option>
                    <option value="forex_cfd">{bi(lang, "外匯", "FX")}</option>
                    <option value="crypto">{bi(lang, "加密", "Crypto")}</option>
                    <option value="futures">{bi(lang, "期貨", "Fut")}</option>
                  </select>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="pp-mono text-[10px]" style={{ color: "var(--muted)" }}>
                    {customSymbolsList.length}/120
                  </span>
                  <button
                    type="submit"
                    disabled={!watchSym.trim() || customSymbolsList.length >= 120}
                    className="pp-btn pp-btn-solid h-[24px] px-2.5 text-[11px]"
                  >
                    <Plus className="h-3 w-3" />
                    {bi(lang, "加入 Watchlist", "Add Symbol")}
                  </button>
                </div>
                {customSymbolsList.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    {customSymbolsList.map((item) => (
                      <span
                        key={item.symbol}
                        className="pp-mono inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10.5px]"
                        style={{ background: "var(--paper)", borderColor: "var(--rule)", color: "var(--ink)" }}
                      >
                        <span>
                          {item.symbol}
                          {item.label ? ` ${item.label}` : ""}
                        </span>
                        <span className="text-[9.5px]" style={{ color: "var(--muted)" }}>
                          {tAssetClass(lang, item.asset_class)}
                        </span>
                        <button
                          type="button"
                          onClick={() => handleRemoveWatchSymbol(item.symbol)}
                          aria-label={`${bi(lang, "移除", "Remove")} ${item.symbol}`}
                          className="ml-0.5 rounded px-0.5 hover:opacity-80"
                          style={{ color: "var(--down)" }}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </form>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "平台篩選", "Platforms")}
                </label>
                <div className="flex flex-wrap gap-1">
                  {PLATFORMS.map((p) => (
                    <button
                      key={p}
                      type="button"
                      aria-pressed={settings.filter_platforms.includes(p)}
                      onClick={() => onUpdateSettings({ filter_platforms: toggleArr(settings.filter_platforms, p) })}
                      className="pp-btn uppercase"
                    >
                      {p === "x" ? "X (Twitter)" : p}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "資產類別篩選（不選＝全部）", "Asset Classes (empty = all)")}
                </label>
                <div className="flex flex-wrap gap-1">
                  {ASSET_CLASSES.map((ac) => (
                    <button
                      key={ac}
                      type="button"
                      aria-pressed={(settings.filter_asset_classes || []).includes(ac)}
                      onClick={() =>
                        onUpdateSettings({
                          filter_asset_classes: toggleArr(settings.filter_asset_classes || [], ac),
                        })
                      }
                      className="pp-btn"
                    >
                      {tAssetClass(lang, ac)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "語言篩選（不選＝全部）", "Languages (empty = all)")}
                </label>
                <div className="flex flex-wrap gap-1">
                  {LANGS.map((l) => (
                    <button
                      key={l.id}
                      type="button"
                      aria-pressed={settings.filter_languages.includes(l.id)}
                      onClick={() => onUpdateSettings({ filter_languages: toggleArr(settings.filter_languages, l.id) })}
                      className="pp-btn"
                    >
                      {bi(lang, l.zh, l.en)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "交易商品篩選（不選＝全部）", "Instruments / Symbols (empty = all)")}
                  </label>
                  <select
                    value={effFilterInstClass}
                    onChange={(e) => setFilterInstClass(e.target.value)}
                    aria-label={bi(lang, "篩選商品分類", "Filter instrument category")}
                    className="pp-input h-[22px] px-1.5 text-[10.5px]"
                  >
                    <option value="all">{bi(lang, "全部分類", "All Classes")}</option>
                    <option value="futures">{tAssetClass(lang, "futures")}</option>
                    <option value="us_etf">{tAssetClass(lang, "us_etf")}</option>
                    <option value="us_stock">{tAssetClass(lang, "us_stock")}</option>
                    <option value="hk_stock">{tAssetClass(lang, "hk_stock")}</option>
                    <option value="intl_equity">{tAssetClass(lang, "intl_equity")}</option>
                    <option value="crypto">{tAssetClass(lang, "crypto")}</option>
                    <option value="forex_cfd">{tAssetClass(lang, "forex_cfd")}</option>
                    {customSymbolsList.length > 0 && <option value="custom">{bi(lang, "自訂 Watchlist", "Custom Watchlist")}</option>}
                  </select>
                </div>
                <div className="flex max-h-36 flex-wrap gap-1 overflow-y-auto pr-0.5">
                  {visibleFilterInstruments.map((item) => (
                    <button
                      key={item.canonical}
                      type="button"
                      aria-pressed={settings.filter_instruments.includes(item.canonical)}
                      onClick={() =>
                        onUpdateSettings({
                          filter_instruments: toggleArr(settings.filter_instruments, item.canonical),
                        })
                      }
                      className="pp-btn pp-mono"
                      title={bi(lang, item.zh_name, item.name)}
                    >
                      {fmtInstrumentPill(lang, item.canonical, item.zh_name, item.name, item.asset_class)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "Prop Firm 篩選（不選＝全部）", "Prop Firms (empty = all)")}
                </label>
                <div className="flex flex-wrap gap-1">
                  {FIRMS.map((f) => (
                    <button
                      key={f}
                      type="button"
                      aria-pressed={settings.filter_firms.includes(f)}
                      onClick={() => onUpdateSettings({ filter_firms: toggleArr(settings.filter_firms, f) })}
                      className="pp-btn"
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  {bi(lang, "狀態燈號篩選（不選＝全部）", "Status Lights (empty = all)")}
                </label>
                <div className="flex flex-wrap gap-1">
                  {LIGHTS.map((l) => (
                    <button
                      key={l.id}
                      type="button"
                      aria-pressed={settings.filter_lights.includes(l.id)}
                      onClick={() => onUpdateSettings({ filter_lights: toggleArr(settings.filter_lights, l.id) })}
                      className="pp-btn"
                    >
                      {bi(lang, l.zh, l.en)}
                    </button>
                  ))}
                </div>
              </div>
            </>
          )}

          {tab === "channels" && (
            <>
              <form
                onSubmit={handleAddCustom}
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1 font-semibold" style={{ color: "var(--ink)" }}>
                    <Plus className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                    {bi(lang, "新增 / 匯入與備份直播台", "Add, Import & Backup Streams")}
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".txt,.csv,.json,text/plain,application/json"
                      onChange={handleImportFile}
                      className="hidden"
                    />
                    <button
                      type="button"
                      disabled={bulkBusy}
                      onClick={() => fileInputRef.current?.click()}
                      className="pp-btn h-[22px] text-[10.5px]"
                      title={bi(lang, "匯入 .txt 文字檔、.csv、頻道 .json 或完整工作區備份 .json", "Import .txt, .csv, channels .json, or full workspace backup .json")}
                    >
                      <Upload className="h-3 w-3" />
                      {bi(lang, "匯入檔/還原", "Import/Restore")}
                    </button>
                    <button
                      type="button"
                      onClick={() => setPasteOpen((v) => !v)}
                      aria-pressed={pasteOpen}
                      className="pp-btn h-[22px] text-[10.5px]"
                      title={bi(lang, "直接貼上多行 YouTube / Twitch / Kick / X 連結（每行一條）", "Paste multiple YouTube / Twitch / Kick / X URLs (one per line)")}
                    >
                      <ClipboardPaste className="h-3 w-3" />
                      {bi(lang, "貼上連結", "Paste Links")}
                    </button>
                    <button
                      type="button"
                      onClick={handleExportTxt}
                      className="pp-btn h-[22px] text-[10.5px]"
                      title={bi(lang, "匯出純文字連結清單 (.txt)", "Export plain-text channel list (.txt)")}
                    >
                      <FileText className="h-3 w-3" />
                      {bi(lang, "匯出 .txt", "Export .txt")}
                    </button>
                    <button
                      type="button"
                      onClick={handleExportFullBackup}
                      className="pp-btn h-[22px] text-[10.5px]"
                      title={bi(lang, "下載完整工作區備份 (.json：含頻道、釘選/ROI、設定；自動去除 API Key)", "Download full workspace backup (.json: channels, pins/ROIs & settings; API keys excluded)")}
                    >
                      <Archive className="h-3 w-3" />
                      {bi(lang, "完整備份", "Backup")}
                    </button>
                  </div>
                </div>
                {pasteOpen && (
                  <div className="space-y-1.5 rounded border p-2" style={{ background: "var(--paper)", borderColor: "var(--line)" }}>
                    <textarea
                      rows={4}
                      value={pasteText}
                      onChange={(e) => setPasteText(e.target.value)}
                      placeholder={bi(
                        lang,
                        "每行一條網址，或用「名稱 | 網址 | 商品 | 語言」：\nhttps://www.youtube.com/@ChannelA/live\nDesk B | https://x.com/i/broadcasts/1abc... | NVDA | en\n港股台 | https://www.twitch.tv/hk_desk | 0700.HK | yue",
                        "One URL per line, or 'Name | URL | Symbol | Lang':\nhttps://www.youtube.com/@ChannelA/live\nDesk B | https://x.com/i/broadcasts/1abc... | NVDA | en\nHK Desk | https://www.twitch.tv/hk_desk | 0700.HK | yue"
                      )}
                      className="pp-input pp-mono w-full px-2 py-1.5 text-[11px]"
                    />
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10px]" style={{ color: "var(--muted)" }}>
                        {bi(lang, "自動識別 YouTube / Twitch / Kick / X.com 並略過重複網址", "Auto-detects YouTube / Twitch / Kick / X.com & skips duplicates")}
                      </span>
                      <button
                        type="button"
                        disabled={bulkBusy || !pasteText.trim()}
                        onClick={handlePasteImport}
                        className="pp-btn pp-btn-solid h-[24px] px-2.5 text-[11px]"
                      >
                        {bulkBusy ? bi(lang, "匯入中…", "Importing…") : bi(lang, "批量匯入", "Import Lines")}
                      </button>
                    </div>
                  </div>
                )}
                {bulkStatus && (
                  <div
                    role="status"
                    className="rounded border px-2 py-1 text-[11px]"
                    style={{ background: "var(--up-bg)", borderColor: "var(--up)", color: "var(--up)" }}
                  >
                    ✓ {bulkStatus}
                  </div>
                )}
                <div className="grid grid-cols-3 gap-1.5">
                  <input
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    placeholder={bi(lang, "交易員名稱", "Trader Name")}
                    className="pp-input col-span-1 px-2 py-1"
                  />
                  <select
                    value={newPlatform}
                    onChange={(e) => setNewPlatform(e.target.value)}
                    className="pp-input px-2 py-1"
                  >
                    <option value="youtube">YouTube</option>
                    <option value="kick">Kick</option>
                    <option value="twitch">Twitch</option>
                    <option value="x">X (Twitter)</option>
                    <option value="custom">Custom</option>
                  </select>
                  <select
                    value={newLang}
                    onChange={(e) => setNewLang(e.target.value as "en" | "auto" | "zh" | "yue")}
                    className="pp-input px-2 py-1"
                  >
                    <option value="en">English</option>
                    <option value="auto">{bi(lang, "自動偵測 (Auto)", "Auto-Detect")}</option>
                    <option value="zh">{bi(lang, "中文", "Chinese")}</option>
                    <option value="yue">{bi(lang, "粵語", "Cantonese")}</option>
                  </select>
                </div>
                <input
                  value={newUrl}
                  onChange={(e) => {
                    const v = e.target.value;
                    setNewUrl(v);
                    const inf = inferPlatformFromUrl(v);
                    if (inf) setNewPlatform(inf);
                  }}
                  placeholder={bi(
                    lang,
                    "https://youtube.com/@ch/live · Twitch · Kick · x.com/i/broadcasts/...",
                    "https://youtube.com/@ch/live · Twitch · Kick · x.com/i/broadcasts/..."
                  )}
                  className="pp-input w-full px-2 py-1"
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <select
                    value={newMarketProfile}
                    onChange={(e) => setNewMarketProfile(e.target.value as MarketProfile)}
                    aria-label={bi(lang, "市場焦點", "Market focus")}
                    className="pp-input px-2 py-1 text-[11px]"
                  >
                    {MARKET_PROFILES.map((mp) => (
                      <option key={mp.id} value={mp.id}>
                        {bi(lang, mp.zh, mp.en)}
                      </option>
                    ))}
                  </select>
                  <input
                    value={newDefaultInst}
                    onChange={(e) => setNewDefaultInst(e.target.value.toUpperCase())}
                    placeholder={bi(lang, "預設商品 (選填: NVDA / 0700.HK / NQ)", "Default symbol (opt: NVDA / 0700.HK)")}
                    className="pp-input pp-mono px-2 py-1 text-[11px]"
                  />
                </div>
                {addError && (
                  <div className="text-[11px] font-medium" style={{ color: "var(--down)" }}>
                    {addError}
                  </div>
                )}
                <div className="flex items-center justify-between gap-2">
                  <input
                    type="number"
                    min={0}
                    value={newSubs}
                    onChange={(e) => setNewSubs(e.target.value)}
                    className="pp-input pp-mono w-28 px-2 py-1"
                    placeholder={bi(lang, "訂閱數 (可為 0)", "Subs (0 ok)")}
                  />
                  <button type="submit" disabled={adding} className="pp-btn pp-btn-solid">
                    {adding ? bi(lang, "加入中...", "Adding...") : bi(lang, "加入並釘選", "Add & Pin")}
                  </button>
                </div>
              </form>

              <div className="divide-y rounded-md border" style={{ borderColor: "var(--line)" }}>
                {allChannels.map((ch) => {
                  const isCustom = ch.channel_id.startsWith("ch_custom_");
                  return (
                    <div
                      key={ch.channel_id}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5"
                      style={{ borderColor: "var(--rule)" }}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full"
                            style={{
                              background: ch.is_live
                                ? "var(--up)"
                                : ch.is_upcoming
                                ? "var(--accent)"
                                : "var(--off)",
                            }}
                          />
                          <span className="truncate font-semibold" style={{ color: "var(--ink)" }}>
                            {ch.channel_name}
                          </span>
                          <span className="pp-mono shrink-0 text-[10px]" style={{ color: "var(--muted)" }}>
                            {fmtSubs(ch.subscribers)}
                          </span>
                        </div>
                        <div className="pp-mono truncate text-[10px]" style={{ color: "var(--muted)" }}>
                          {ch.is_live
                            ? `${bi(lang, "直播中", "LIVE")} · ${tServerText(lang, ch.live_title) || ch.active_host_name}`
                            : ch.is_upcoming && ch.upcoming_countdown_s !== null
                            ? bi(lang, `已建房 · 倒數 ${fmtCountdown(ch.upcoming_countdown_s, lang)}`, `Scheduled · Starts in ${fmtCountdown(ch.upcoming_countdown_s, lang)}`)
                            : ch.schedule_next_local
                            ? `${bi(lang, "預計", "Est.")} ${ch.schedule_next_local} (${ch.schedule_next_et})`
                            : bi(lang, "離線", "Offline")}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            const cur = (ch.language || "en").toLowerCase();
                            const idx = CHANNEL_LANG_CYCLE.indexOf(cur as (typeof CHANNEL_LANG_CYCLE)[number]);
                            const nextLang = CHANNEL_LANG_CYCLE[(idx + 1) % CHANNEL_LANG_CYCLE.length];
                            api
                              .setSlotLanguage(ch.channel_id, nextLang)
                              .catch((err) => onNotifyError?.(err?.message || bi(lang, "切換語言失敗", "Switch channel language failed")));
                          }}
                          className="pp-mono rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase transition-colors"
                          style={{
                            borderColor: "var(--line)",
                            color: "var(--soft)",
                            background: "var(--bg)",
                          }}
                          title={bi(
                            lang,
                            `該台語音與 OCR 語言：${(ch.language || "en").toUpperCase()}（EN 模式會自動過濾雜訊中文字）· 點擊切換 EN → AUTO → ZH → YUE`,
                            `Stream Whisper & OCR language: ${(ch.language || "en").toUpperCase()} (EN strips CJK OCR noise) · Click to cycle EN → AUTO → ZH → YUE`
                          )}
                        >
                          {(ch.language || "en").toUpperCase()}
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            const nextVal = e.altKey || e.shiftKey ? null : !(ch.asr_active ?? true);
                            api
                              .setSlotModules(ch.channel_id, { asr_enabled: nextVal })
                              .catch((err) => onNotifyError?.(err?.message || bi(lang, "切換語音失敗", "Toggle ASR failed")));
                          }}
                          aria-pressed={ch.asr_active ?? true}
                          className="rounded border px-1.5 py-0.5 text-[10px] font-semibold transition-colors"
                          style={{
                            borderColor: (ch.asr_active ?? true) ? "var(--up)" : "var(--line)",
                            color: (ch.asr_active ?? true) ? "var(--up)" : "var(--muted)",
                            background: (ch.asr_active ?? true) ? "var(--up-bg)" : "transparent",
                            opacity: (ch.asr_active ?? true) ? 1 : 0.6,
                            textDecoration: (ch.asr_active ?? true) ? "none" : "line-through",
                          }}
                          title={bi(
                            lang,
                            `Whisper 語音轉錄：${(ch.asr_active ?? true) ? "運行中" : "已暫停"}${ch.asr_override !== null && ch.asr_override !== undefined ? "（單台覆寫）" : "（跟隨全局）"} · 點擊切換，Shift+點擊恢復全局`,
                            `Whisper ASR: ${(ch.asr_active ?? true) ? "ON" : "PAUSED"}${ch.asr_override !== null && ch.asr_override !== undefined ? " (override)" : " (global)"} · Click to toggle, Shift+click to reset`
                          )}
                        >
                          ASR{ch.asr_override !== null && ch.asr_override !== undefined ? "·" : ""}
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            const nextVal = e.altKey || e.shiftKey ? null : !(ch.ocr_active ?? true);
                            api
                              .setSlotModules(ch.channel_id, { ocr_enabled: nextVal })
                              .catch((err) => onNotifyError?.(err?.message || bi(lang, "切換 OCR 失敗", "Toggle OCR failed")));
                          }}
                          aria-pressed={ch.ocr_active ?? true}
                          className="rounded border px-1.5 py-0.5 text-[10px] font-semibold transition-colors"
                          style={{
                            borderColor: (ch.ocr_active ?? true) ? "var(--accent)" : "var(--line)",
                            color: (ch.ocr_active ?? true) ? "var(--accent)" : "var(--muted)",
                            background: (ch.ocr_active ?? true) ? "var(--accent-bg)" : "transparent",
                            opacity: (ch.ocr_active ?? true) ? 1 : 0.6,
                            textDecoration: (ch.ocr_active ?? true) ? "none" : "line-through",
                          }}
                          title={bi(
                            lang,
                            `畫面 OCR：${(ch.ocr_active ?? true) ? "運行中" : "已暫停"}${ch.ocr_override !== null && ch.ocr_override !== undefined ? "（單台覆寫）" : "（跟隨全局）"} · 點擊切換，Shift+點擊恢復全局`,
                            `Screen OCR: ${(ch.ocr_active ?? true) ? "ON" : "PAUSED"}${ch.ocr_override !== null && ch.ocr_override !== undefined ? " (override)" : " (global)"} · Click to toggle, Shift+click to reset`
                          )}
                        >
                          OCR{ch.ocr_override !== null && ch.ocr_override !== undefined ? "·" : ""}
                        </button>
                        {isCustom && (
                          <button
                            type="button"
                            onClick={() => handleDeleteCustom(ch.channel_id, ch.channel_name)}
                            className="pp-icon-btn"
                            style={{ color: "var(--down)" }}
                            title={bi(lang, "刪除此自訂頻道", "Delete custom channel")}
                            aria-label={bi(lang, "刪除自訂頻道", "Delete custom channel")}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            api.pinSlot(ch.channel_id, !ch.pinned).catch((e) => onNotifyError?.(e?.message || bi(lang, "操作失敗", "Action failed")))
                          }
                          aria-pressed={ch.pinned}
                          className="pp-icon-btn"
                          title={ch.pinned ? bi(lang, "取消釘選", "Unpin") : bi(lang, "釘選置頂", "Pin to top")}
                        >
                          <Pin className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
