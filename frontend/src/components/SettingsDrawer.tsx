import React, { useEffect, useRef, useState } from "react";
import { Download, Pin, Plus, RotateCcw, Settings, Trash2, Upload, X } from "lucide-react";
import { api, fmtCountdown, fmtSubs } from "../api";
import { bi, type UILang } from "../i18n";
import type { ChannelSummary, UserSettings } from "../types";

interface Props {
  lang?: UILang;
  settings: UserSettings;
  allChannels: ChannelSummary[];
  demoActive?: boolean;
  onClose: () => void;
  onUpdateSettings: (patch: Partial<UserSettings>) => void;
  onNotifyError?: (msg: string) => void;
}

const FIRMS = ["Topstep", "Apex", "Tradeify", "Lucid", "Take Profit Trader", "MyFundedFutures", "NinjaTrader", "FundedNext"];
const PLATFORMS = ["youtube", "kick", "twitch", "custom"];
const LANGS = [
  { id: "en", label: "English" },
  { id: "zh", label: "中文" },
];
const INSTRUMENTS = ["NQ", "ES", "GC", "CL", "YM", "RTY", "SI", "EURUSD", "USDJPY", "GBPUSD", "XAUUSD", "BTC"];
const TIMEZONES = [
  { id: "Asia/Hong_Kong", label: "香港 / 台北 (UTC+8)" },
  { id: "America/New_York", label: "紐約 (ET)" },
  { id: "America/Chicago", label: "芝加哥 (CT / CME)" },
  { id: "Europe/London", label: "倫敦 (GMT/BST)" },
  { id: "Asia/Tokyo", label: "東京 (JST)" },
  { id: "Asia/Singapore", label: "新加坡 (SGT)" },
  { id: "UTC", label: "UTC" },
];
const LIGHTS = [
  { id: "green", label: "已進場 (綠)" },
  { id: "yellow", label: "觀望 (黃)" },
  { id: "red", label: "當日虧損 (紅)" },
  { id: "conflict", label: "！ 衝突待核" },
];

export const SettingsDrawer: React.FC<Props> = ({
  lang = "zh",
  settings,
  allChannels,
  demoActive,
  onClose,
  onUpdateSettings,
  onNotifyError,
}) => {
  const [tab, setTab] = useState<"system" | "filters" | "channels">("system");
  const [newName, setNewName] = useState("");
  const [newUrl, setNewUrl] = useState("");
  const [newPlatform, setNewPlatform] = useState("youtube");
  const [newLang, setNewLang] = useState<"en" | "zh">("en");
  const [newSubs, setNewSubs] = useState<string>("0");
  const [adding, setAdding] = useState(false);
  const [addError, setAddError] = useState<string | null>(null);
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
      setAddError("請填寫交易員名稱與直播網址");
      return;
    }
    if (!url.startsWith("https://") && !url.startsWith("http://")) {
      setAddError("網址必須以 https:// 或 http:// 開頭");
      return;
    }
    const parsedSubs = newSubs.trim() === "" ? 0 : Math.max(0, Math.floor(Number(newSubs) || 0));
    setAdding(true);
    try {
      await api.addCustomChannel({
        name,
        url,
        platform: newPlatform,
        subscribers: parsedSubs,
        language: newLang,
        prop_firms: [],
        default_instruments: ["NQ"],
      });
      setNewName("");
      setNewUrl("");
    } catch (err: any) {
      setAddError(err?.message || bi(lang, "加入頻道失敗", "Failed to add channel"));
    } finally {
      setAdding(false);
    }
  };

  const handleExportChannels = async () => {
    try {
      const payload = await api.exportChannels();
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `proppulse-channels-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "匯出失敗：", "Export failed: ")}${err?.message || "Unknown"}`);
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      const list = Array.isArray(parsed) ? parsed : parsed?.channels;
      if (!Array.isArray(list)) throw new Error("Invalid JSON: expected { channels: [...] }");
      await api.importChannels(list);
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "匯入頻道清單失敗：", "Import failed: ")}${err?.message || "Invalid JSON"}`);
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDeleteCustom = async (cid: string, name: string) => {
    if (!window.confirm(`確定刪除自訂頻道「${name}」？`)) return;
    try {
      await api.deleteCustomChannel(cid);
    } catch (err: any) {
      onNotifyError?.(`刪除頻道失敗：${err?.message || "未知錯誤"}`);
    }
  };

  const handleResetFilters = () => {
    onUpdateSettings({
      min_subscribers: 0,
      filter_platforms: ["youtube", "kick", "twitch", "custom"],
      filter_languages: ["en", "zh"],
      filter_firms: [],
      filter_instruments: [],
      filter_lights: [],
      cam_only: false,
    });
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="系統設定與頻道目錄"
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
              系統設定、篩選與 {allChannels.length} 頻道目錄
            </h2>
          </div>
          <button type="button" onClick={onClose} className="pp-icon-btn" aria-label="關閉設定">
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
              { id: "system", label: "效能與延遲" },
              { id: "filters", label: "自訂篩選" },
              { id: "channels", label: `全部頻道 (${allChannels.length})` },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                aria-pressed={tab === t.id}
                onClick={() => setTab(t.id as "system" | "filters" | "channels")}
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
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  記憶體上限保護（跨平台 macOS / Linux / Windows）
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {([16, 24, 32] as const).map((cap) => (
                    <button
                      key={cap}
                      type="button"
                      aria-pressed={settings.ram_cap_gb === cap}
                      onClick={() => onUpdateSettings({ ram_cap_gb: cap })}
                      className="pp-btn h-8"
                    >
                      {cap} GB {cap === 16 ? "精省" : cap === 24 ? "平衡" : "高配"}
                    </button>
                  ))}
                </div>
                <p className="text-[11px]" style={{ color: "var(--muted)" }}>
                  達 80% / 90% / 95% 上限時依序降載小框 CV FPS 至純看直播，並設 15 秒回復滯後防震盪。
                </p>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    同屏上限：{draftMaxTiles} 個（硬上限 12）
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
                    平鋪版面模式
                  </label>
                  <select
                    value={settings.layout_mode}
                    onChange={(e) => onUpdateSettings({ layout_mode: e.target.value as UserSettings["layout_mode"] })}
                    className="pp-input w-full px-2 py-1"
                  >
                    <option value="bento">訂閱數加權大小框 (Bento)</option>
                    <option value="grid">均分網格 (Equal Grid)</option>
                    <option value="focus">單一大焦點模式 (Focus)</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    AI 分析引擎模式
                  </label>
                  <select
                    value={settings.analysis_mode}
                    onChange={(e) => onUpdateSettings({ analysis_mode: e.target.value as UserSettings["analysis_mode"] })}
                    className="pp-input w-full px-2 py-1"
                  >
                    <option value="full">全能（表情+動作+語音+OCR）</option>
                    <option value="audio_ocr">省資源（僅語音+OCR）</option>
                    <option value="watch_only">純看直播（暫停 AI）</option>
                  </select>
                </div>
                <div className="space-y-1">
                  <label className="font-semibold" style={{ color: "var(--ink)" }}>
                    Whisper 快速穩定模型
                  </label>
                  <select
                    value={settings.whisper_model}
                    onChange={(e) => onUpdateSettings({ whisper_model: e.target.value })}
                    className="pp-input w-full px-2 py-1"
                  >
                    <option value="tiny">tiny (極速 ~150MB)</option>
                    <option value="base">base (推薦·穩定多語 ~350MB)</option>
                    <option value="small">small (較準多語 ~650MB)</option>
                  </select>
                </div>
              </div>

              <div className="space-y-1">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  顯示時區（排程與時間軸對齊）
                </label>
                <select
                  value={settings.target_timezone}
                  onChange={(e) => onUpdateSettings({ target_timezone: e.target.value })}
                  className="pp-input w-full px-2 py-1"
                >
                  {TIMEZONES.map((tz) => (
                    <option key={tz.id} value={tz.id}>
                      {tz.label}
                    </option>
                  ))}
                </select>
              </div>

              <div
                className="space-y-2 rounded-md border p-2.5"
                style={{ background: "var(--bg)", borderColor: "var(--line)" }}
              >
                <div className="font-semibold" style={{ color: "var(--ink)" }}>
                  低延遲與落後修復
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="pp-mono text-[11px]" style={{ color: "var(--soft)" }}>
                      警告閾值：{draftWarnS}s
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
                      落後警示：{draftAlertS}s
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
                  <span>自動 1.25× 無痛追趕緩衝落後（超過 4.5s 自動瞬間跳到最新影格）</span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.prefer_lowest_latency_mirror}
                    onChange={(e) => onUpdateSettings({ prefer_lowest_latency_mirror: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>多平台偏好順序（Kick / Twitch 優先於 YouTube）</span>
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
                  <span>當日已虧損且仍在持倉時，主燈優先顯示紅燈（關閉則顯示綠燈＋紅邊框與日負標記）</span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.show_offline_tiles}
                    onChange={(e) => onUpdateSettings({ show_offline_tiles: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>平鋪區顯示未開播灰燈頻道（含下次開播時間倒數）</span>
                </label>
                <label className="flex items-start gap-2" style={{ color: "var(--soft)" }}>
                  <input
                    type="checkbox"
                    checked={settings.cam_only}
                    onChange={(e) => onUpdateSettings({ cam_only: e.target.checked })}
                    className="mt-0.5"
                  />
                  <span>只看有開 Cam 直播主（離鏡 5 分鐘寬限，轉頭不閃退）</span>
                </label>
                <div className="pt-1">
                  <label className="block text-[11px]" style={{ color: "var(--muted)" }}>
                    yt-dlp 瀏覽器 Cookie（可選，遇 YouTube 反機器人驗證時啟用）
                  </label>
                  <select
                    value={settings.cookies_from_browser || ""}
                    onChange={(e) => onUpdateSettings({ cookies_from_browser: e.target.value || null })}
                    className="pp-input mt-1 w-full px-2 py-1"
                  >
                    <option value="">不使用 Cookie（預設）</option>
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
                    離線模擬測試流 (Synthetic)
                  </div>
                  <div className="text-[11px]" style={{ color: "var(--muted)" }}>
                    僅用於驗證 UI 與隔離管線；已與實時直播統計嚴格分流。
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    (demoActive ? api.stopDemo() : api.startDemo(8)).catch((e) =>
                      onNotifyError?.(e?.message || "操作失敗")
                    )
                  }
                  className={demoActive ? "pp-btn" : "pp-btn pp-btn-solid"}
                >
                  {demoActive ? "停止測試流" : "啟動 8 路測試"}
                </button>
              </div>
            </>
          )}

          {tab === "filters" && (
            <>
              <div className="flex items-center justify-between">
                <span className="text-[11px]" style={{ color: "var(--muted)" }}>
                  以下條件即時套用於直播牆顯示（不會中止背景已開播監控）
                </span>
                <button type="button" onClick={handleResetFilters} className="pp-btn h-[22px] text-[10.5px]">
                  <RotateCcw className="h-3 w-3" />
                  重設篩選
                </button>
              </div>

              <div className="space-y-1">
                <label className="pp-mono font-semibold" style={{ color: "var(--ink)" }}>
                  最低訂閱數篩選：{fmtSubs(draftMinSubs)}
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

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  平台篩選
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
                      {p}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  語言篩選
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
                      {l.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  交易品種篩選（不選＝全部）
                </label>
                <div className="flex flex-wrap gap-1">
                  {INSTRUMENTS.map((inst) => (
                    <button
                      key={inst}
                      type="button"
                      aria-pressed={settings.filter_instruments.includes(inst)}
                      onClick={() =>
                        onUpdateSettings({ filter_instruments: toggleArr(settings.filter_instruments, inst) })
                      }
                      className="pp-btn pp-mono"
                    >
                      {inst}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="font-semibold" style={{ color: "var(--ink)" }}>
                  Prop Firm 篩選（不選＝全部）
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
                  狀態燈號篩選（不選＝全部）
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
                      {l.label}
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
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1 font-semibold" style={{ color: "var(--ink)" }}>
                    <Plus className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                    {bi(lang, "新增自訂直播網址", "Add Livestream URL")}
                  </div>
                  <div className="flex items-center gap-1">
                    <input ref={fileInputRef} type="file" accept=".json,application/json" onChange={handleImportFile} className="hidden" />
                    <button type="button" onClick={() => fileInputRef.current?.click()} className="pp-btn h-[22px] text-[10.5px]">
                      <Upload className="h-3 w-3" />
                      {bi(lang, "匯入 JSON", "Import")}
                    </button>
                    <button type="button" onClick={handleExportChannels} className="pp-btn h-[22px] text-[10.5px]">
                      <Download className="h-3 w-3" />
                      {bi(lang, "匯出", "Export")}
                    </button>
                  </div>
                </div>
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
                    <option value="custom">Custom</option>
                  </select>
                  <select
                    value={newLang}
                    onChange={(e) => setNewLang(e.target.value as "en" | "zh")}
                    className="pp-input px-2 py-1"
                  >
                    <option value="en">English</option>
                    <option value="zh">中文</option>
                  </select>
                </div>
                <input
                  value={newUrl}
                  onChange={(e) => setNewUrl(e.target.value)}
                  placeholder="https://youtube.com/@channel/live 或 Twitch/Kick 網址"
                  className="pp-input w-full px-2 py-1"
                />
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
                    placeholder="訂閱數 (可為 0)"
                  />
                  <button type="submit" disabled={adding} className="pp-btn pp-btn-solid">
                    {adding ? "加入中..." : "加入並釘選"}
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
                            ? `直播中 · ${ch.live_title || ch.active_host_name}`
                            : ch.is_upcoming && ch.upcoming_countdown_s !== null
                            ? `已建房 · 倒數 ${fmtCountdown(ch.upcoming_countdown_s)}`
                            : ch.schedule_next_local
                            ? `預計 ${ch.schedule_next_local} (${ch.schedule_next_et})`
                            : "離線"}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-0.5">
                        {isCustom && (
                          <button
                            type="button"
                            onClick={() => handleDeleteCustom(ch.channel_id, ch.channel_name)}
                            className="pp-icon-btn"
                            style={{ color: "var(--down)" }}
                            title="刪除此自訂頻道"
                            aria-label="刪除自訂頻道"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            api.pinSlot(ch.channel_id, !ch.pinned).catch((e) => onNotifyError?.(e?.message || "操作失敗"))
                          }
                          aria-pressed={ch.pinned}
                          className="pp-icon-btn"
                          title={ch.pinned ? "取消釘選" : "釘選置頂"}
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
