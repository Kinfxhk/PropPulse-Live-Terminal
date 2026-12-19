import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Box,
  Brain,
  Camera,
  Cpu,
  Eye,
  EyeOff,
  FlaskConical,
  Lock,
  MessageSquareText,
  MoreHorizontal,
  RefreshCw,
  Settings,
  Sparkles,
  Trophy,
  Unlock,
  VolumeX,
  Zap,
} from "lucide-react";
import { api } from "../api";
import { bi, detectBrowserTimezone, fmtInstrumentPill, tAssetClass, tInstrumentName, tServerText, type UILang } from "../i18n";
import { Appearance } from "./Appearance";
import type { DockTab } from "./SpeechFeedPanel";
import type { AIWarmupState, ConsensusPayload, InstrumentConsensus, MemoryInfo, TileState, UserSettings } from "../types";

interface Props {
  consensus: ConsensusPayload;
  settings: UserSettings;
  lang: UILang;
  onToggleLang: () => void;
  memory: MemoryInfo;
  aiWarmup?: AIWarmupState;
  visibleTiles: TileState[];
  demoActive: boolean;
  offlineMode?: boolean;
  speechOpen: boolean;
  dockTab: DockTab;
  judgmentCount: number;
  scorecardOpen: boolean;
  layoutLocked: boolean;
  activeFilterCount: number;
  onToggleLayoutLock: () => void;
  onMuteAll: () => void;
  onOpenDockTab: (tab: DockTab) => void;
  onToggleScorecard: () => void;
  onOpenSettings: () => void;
  onUpdateSettings: (patch: Partial<UserSettings>) => void;
  onSyncAll: () => void;
  onHighlightTile: (cid: string) => void;
  onNotifyError?: (msg: string) => void;
}

function getTzShortLabel(date: Date, tz: string): string {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: tz,
      timeZoneName: "short",
    }).formatToParts(date);
    return parts.find((p) => p.type === "timeZoneName")?.value || tz.split("/").pop() || "LOCAL";
  } catch {
    return "LOCAL";
  }
}

export const TopConsensusBar: React.FC<Props> = ({
  consensus,
  settings,
  lang,
  onToggleLang,
  memory,
  aiWarmup,
  visibleTiles,
  demoActive,
  offlineMode,
  speechOpen,
  dockTab,
  judgmentCount,
  scorecardOpen,
  layoutLocked,
  activeFilterCount,
  onToggleLayoutLock,
  onMuteAll,
  onOpenDockTab,
  onToggleScorecard,
  onOpenSettings,
  onUpdateSettings,
  onSyncAll,
  onHighlightTile,
  onNotifyError,
}) => {
  const [selectedInst, setSelectedInst] = useState<string | null>(null);
  const [stripAssetClass, setStripAssetClass] = useState<string>("all");
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const [clockText, setClockText] = useState("");
  const [scanning, setScanning] = useState(false);
  const headerRef = useRef<HTMLElement | null>(null);

  // Smooth anchor for historical replay clock progression
  const replayAnchorRef = useRef<{ epochMs: number; localMs: number } | null>(null);
  const syncedReplayEpochMs = (() => {
    const epochs: number[] = [];
    for (const t of visibleTiles) {
      if (t.is_live && t.latency?.stream_wall_utc) {
        const ms = Date.parse(t.latency.stream_wall_utc);
        if (!Number.isNaN(ms) && Math.abs(Date.now() - ms) > 600_000) {
          epochs.push(ms);
        }
      }
    }
    if (epochs.length === 0) return null;
    epochs.sort((a, b) => a - b);
    return epochs[Math.floor(epochs.length / 2)];
  })();

  useEffect(() => {
    if (syncedReplayEpochMs !== null) {
      replayAnchorRef.current = { epochMs: syncedReplayEpochMs, localMs: Date.now() };
    } else {
      replayAnchorRef.current = null;
    }
  }, [syncedReplayEpochMs]);

  useEffect(() => {
    const tick = () => {
      const anchor = replayAnchorRef.current;
      const refDate = anchor ? new Date(anchor.epochMs + (Date.now() - anchor.localMs)) : new Date();
      const tz = settings.target_timezone || detectBrowserTimezone() || "America/New_York";
      try {
        const localDate = new Intl.DateTimeFormat("sv-SE", {
          timeZone: tz,
          month: "2-digit",
          day: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }).format(refDate);
        const tzAbbr = getTzShortLabel(refDate, tz);
        const etStr = new Intl.DateTimeFormat("sv-SE", {
          timeZone: "America/New_York",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }).format(refDate);
        const prefix = anchor ? (lang === "en" ? "SYNC " : "同步 ") : "";
        setClockText(
          tz === "America/New_York"
            ? `${prefix}${localDate} ${tzAbbr}`
            : `${prefix}${localDate} · NY ${etStr} ET`
        );
      } catch {
        setClockText(refDate.toISOString().slice(0, 19).replace("T", " ") + " UTC");
      }
    };
    tick();
    const id = window.setInterval(tick, 500);
    return () => window.clearInterval(id);
  }, [settings.target_timezone, syncedReplayEpochMs]);

  // Close popovers on Esc or outside click
  useEffect(() => {
    if (!selectedInst && !moreMenuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSelectedInst(null);
        setMoreMenuOpen(false);
      }
    };
    const onPointerDown = (e: MouseEvent) => {
      if (headerRef.current && !headerRef.current.contains(e.target as Node)) {
        setSelectedInst(null);
        setMoreMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onPointerDown);
    };
  }, [selectedInst, moreMenuOpen]);

  // Include local MSE buffer lag alerts even when upstream_lag_s is unknown!
  const laggingTiles = visibleTiles.filter(
    (t) =>
      t.latency.state === "lagging" ||
      (t.latency.total_lag_s === null && (t.latency.client_buffer_lag_s || 0) >= settings.latency_alert_s)
  );
  const worstLagTile = laggingTiles.reduce<TileState | null>((best, t) => {
    const curLag = t.latency.total_lag_s ?? t.latency.client_buffer_lag_s ?? 0;
    const bestLag = best ? best.latency.total_lag_s ?? best.latency.client_buffer_lag_s ?? 0 : -1;
    return curLag > bestLag ? t : best;
  }, null);
  const maxLag = worstLagTile ? worstLagTile.latency.total_lag_s ?? worstLagTile.latency.client_buffer_lag_s ?? 0 : 0;
  const maxLagSimulated = Boolean(worstLagTile?.latency.is_simulated_drift);
  const anyLagging = laggingTiles.length > 0;
  const activeStripClasses = Array.from(
    new Set(consensus.instruments.map((i) => i.asset_class).filter((x): x is string => Boolean(x && x !== "auto")))
  );
  const effStripClass = stripAssetClass !== "all" && activeStripClasses.includes(stripAssetClass) ? stripAssetClass : "all";
  const stripInstruments =
    effStripClass === "all"
      ? consensus.instruments
      : consensus.instruments.filter((i) => i.asset_class === effStripClass);
  const expandedItem: InstrumentConsensus | undefined = stripInstruments.find((i) => i.instrument === selectedInst);

  const handleScan = async () => {
    if (offlineMode || scanning) return;
    setScanning(true);
    try {
      await api.scanDiscovery();
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "掃描失敗：", "Scan failed: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    } finally {
      setScanning(false);
    }
  };

  const handleToggleDemo = async () => {
    if (demoActive) {
      try {
        await api.stopDemo();
      } catch (e: any) {
        onNotifyError?.(`${bi(lang, "停止測試失敗：", "Stop demo failed: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
      }
      return;
    }
    const realLiveCount = visibleTiles.filter((t) => t.source_kind === "live" && t.is_live).length;
    if (
      realLiveCount > 0 &&
      !window.confirm(
        bi(
          lang,
          `目前有 ${realLiveCount} 個實時直播正在追蹤。啟動模擬測試流會暫時覆蓋畫面，確定要啟動？`,
          `${realLiveCount} live streams are currently active. Starting Demo Mode will temporarily replace them. Continue?`
        )
      )
    ) {
      return;
    }
    try {
      await api.startDemo(8);
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "啟動測試失敗：", "Start demo failed: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  const fmtTraderTag = (t: {
    position_size?: string;
    raw_contract?: string | null;
    is_in_trade?: boolean;
    congruence_score?: number | null;
  }) => {
    const parts: string[] = [];
    if (t.is_in_trade === false) parts.push(bi(lang, "偏向", "Bias"));
    if (t.raw_contract) parts.push(t.raw_contract);
    if (t.position_size && t.position_size !== "FLAT") parts.push(t.position_size);
    if (typeof t.congruence_score === "number") parts.push(`${bi(lang, "指", "Score ")}${t.congruence_score}`);
    return parts.join(" · ") || "—";
  };

  return (
    <header
      ref={headerRef}
      className="sticky top-0 z-40 border-b"
      style={{ background: "var(--bar)", borderColor: "var(--line)" }}
    >
      {/* Row 1: Compact Native Toolbar (strictly 36px, zero wrap) */}
      <div className="flex h-9 flex-nowrap items-center justify-between gap-1.5 overflow-hidden px-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex shrink-0 items-center gap-1.5">
            <Activity className="h-4 w-4" style={{ color: "var(--accent)" }} />
            <span className="text-[13px] font-semibold tracking-tight" style={{ color: "var(--ink)" }}>
              PropPulse
            </span>
          </div>

          <span
            className="pp-mono hidden truncate rounded px-1.5 py-0.5 text-[11px] font-medium md:inline"
            style={{ background: "var(--paper)", color: "var(--soft)", border: "1px solid var(--rule)" }}
          >
            {clockText}
          </span>

          <span
            className="pp-mono hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium sm:inline"
            style={{ background: "var(--paper)", color: "var(--soft)", border: "1px solid var(--rule)" }}
            title={bi(lang, "同屏平鋪數 / 上限（硬上限 12）", "Visible tiles / cap (hard max 12)")}
          >
            {visibleTiles.length}/{settings.max_tiles}
          </span>

          {offlineMode && (
            <span
              className="hidden shrink-0 rounded px-1.5 py-0.5 text-[10.5px] font-semibold lg:inline"
              style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
            >
              {bi(lang, "離線預覽", "Offline")}
            </span>
          )}
        </div>

        {/* Right: Dense Native Controls + Overflow Menu + 3-Theme Switcher */}
        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={() => onUpdateSettings({ global_overlay_enabled: !settings.global_overlay_enabled })}
            aria-pressed={settings.global_overlay_enabled}
            className="pp-btn hidden md:inline-flex"
            title={bi(lang, "一鍵開關全部直播框的追蹤評估畫面 (快捷鍵 O)", "Toggle tracking overlay on all tiles (Hotkey O)")}
          >
            {settings.global_overlay_enabled ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            <span className="hidden xl:inline">{bi(lang, "追蹤", "Track")}</span>
          </button>

          <button
            type="button"
            onClick={() => onUpdateSettings({ three_d_hud_enabled: !settings.three_d_hud_enabled })}
            aria-pressed={settings.three_d_hud_enabled}
            className="pp-btn hidden lg:inline-flex"
            title={bi(lang, "單一共享 WebGL Context Three.js 3D 頭姿骨架", "Shared WebGL Three.js 3D Head-Pose HUD")}
          >
            <Box className="h-3.5 w-3.5" />
            <span>3D</span>
          </button>

          <button
            type="button"
            onClick={onSyncAll}
            className={`pp-btn pp-mono hidden sm:inline-flex ${anyLagging ? "pp-lag-alert-btn" : ""}`}
            title={
              maxLagSimulated
                ? bi(lang, "偵測到模擬測試漂移 — 點擊跳轉最新緩衝邊緣", "Simulated drift detected — click to jump to live edge")
                : bi(lang, "跳轉播放器至最新緩衝邊緣（快捷鍵 S）", "Jump all players to live edge (Hotkey S)")
            }
          >
            <Zap className="h-3.5 w-3.5" />
            <span>
              {anyLagging
                ? `${maxLag.toFixed(1)}s${maxLagSimulated ? bi(lang, " 模", " sim") : ""}`
                : bi(lang, "追最新", "Sync")}
            </span>
          </button>

          <button
            type="button"
            onClick={onMuteAll}
            className="pp-btn hidden lg:inline-flex"
            title={bi(lang, "一鍵靜音本分頁全部畫面聲音（AI 後端仍持續聽寫全部 12 路 · 快捷鍵 M）", "Mute all players in this tab (Backend ASR keeps transcribing all 12 · Hotkey M)")}
          >
            <VolumeX className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">{bi(lang, "靜音", "Mute")}</span>
          </button>

          <button
            type="button"
            onClick={onToggleLayoutLock}
            aria-pressed={layoutLocked}
            className="pp-btn hidden xl:inline-flex"
            title={bi(lang, "鎖定目前平鋪順序，避免快市時直播格跳位（快捷鍵 L）", "Lock tile order to prevent jumping (Hotkey L)")}
          >
            {layoutLocked ? <Lock className="h-3.5 w-3.5" /> : <Unlock className="h-3.5 w-3.5" />}
            <span>{bi(lang, "鎖位", "Lock")}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              const cur = settings.cam_filter_mode || (settings.cam_only ? "cam_or_vtuber" : "all");
              const next = cur === "all" ? "human_only" : cur === "human_only" ? "cam_or_vtuber" : "all";
              onUpdateSettings({ cam_filter_mode: next, cam_only: next !== "all" });
            }}
            aria-pressed={(settings.cam_filter_mode || (settings.cam_only ? "cam_or_vtuber" : "all")) !== "all"}
            className="pp-btn hidden md:inline-flex"
            title={bi(
              lang,
              "鏡頭篩選：全部 → 只看真人Cam → 真人+VTuber（點擊切換）",
              "Camera filter: All -> Human Cam Only -> Human + VTuber"
            )}
          >
            <Camera className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">
              {(settings.cam_filter_mode || (settings.cam_only ? "cam_or_vtuber" : "all")) === "human_only"
                ? bi(lang, "真人Cam", "Human")
                : (settings.cam_filter_mode || (settings.cam_only ? "cam_or_vtuber" : "all")) === "cam_or_vtuber"
                ? bi(lang, "含VTuber", "Cam+VT")
                : bi(lang, "有Cam", "Cam")}
            </span>
          </button>

          <button
            type="button"
            onClick={() => onOpenDockTab("judgments")}
            aria-pressed={speechOpen && dockTab === "judgments"}
            className="pp-btn"
            title={bi(lang, "打開即時 AI 追蹤判斷評論面板", "Open real-time AI Tracking Judgments panel")}
          >
            <Brain className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">{bi(lang, "判斷", "Signals")}</span>
            {judgmentCount > 0 && (
              <span className="pp-mono text-[10px]" style={{ color: "var(--muted)" }}>
                {judgmentCount}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => onOpenDockTab("speech")}
            aria-pressed={speechOpen && dockTab === "speech"}
            className="pp-btn hidden md:inline-flex"
            title={bi(lang, "打開統一語音發言串（全靜音時仍實時轉錄）", "Open unified speech transcript feed")}
          >
            <MessageSquareText className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">{bi(lang, "發言", "Speech")}</span>
          </button>

          <button
            type="button"
            onClick={() => onOpenDockTab("ai_chat")}
            aria-pressed={speechOpen && dockTab === "ai_chat"}
            className="pp-btn hidden sm:inline-flex"
            title={
              aiWarmup?.state === "warming"
                ? bi(lang, "本機 AI 模型預熱載入中…（點擊打開 AI 助手）", "Warming up local AI model… (Click to open AI Chat)")
                : bi(lang, "打開即時 AI 交易室問答與多台總結（LM Studio / Ollama / llama.cpp / API / CLI）", "Open Live Desk AI Chat & Multi-Stream Summary")
            }
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">{bi(lang, "AI 助手", "AI Chat")}</span>
            {aiWarmup?.state === "warming" && (
              <span
                className="inline-flex items-center gap-1 rounded px-1 py-0.5 text-[9.5px] font-semibold"
                style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
              >
                <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full" style={{ background: "var(--warn)" }} />
                {bi(lang, "預熱中", "Warming")}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={onToggleScorecard}
            aria-pressed={scorecardOpen}
            className="pp-btn hidden sm:inline-flex"
            title={bi(
              lang,
              '本次觀察紀錄與「I Told You」預言準確度榜（嚴格來源隔離）',
              'Observed Session Log & "I Told You" Prediction Oracle Leaderboard'
            )}
          >
            <Trophy className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">{bi(lang, "紀錄/預言", "Log/Oracle")}</span>
          </button>

          <button
            type="button"
            onClick={handleScan}
            disabled={scanning || offlineMode}
            className="pp-btn hidden lg:inline-flex"
            style={{ width: 26, padding: 0 }}
            title={offlineMode ? bi(lang, "離線預覽已停用網路掃描", "Offline mode") : bi(lang, "立即重新掃描頻道開播狀態", "Rescan live channels")}
            aria-label={bi(lang, "重新掃描", "Rescan")}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${scanning ? "animate-spin" : ""}`} />
          </button>

          <button
            type="button"
            onClick={handleToggleDemo}
            aria-pressed={demoActive}
            className="pp-btn hidden xl:inline-flex"
            title={bi(lang, "離峰休市時啟動 8 路多模態測試流", "Toggle 8-channel offline multimodal demo")}
          >
            <FlaskConical className="h-3.5 w-3.5" />
            <span>{demoActive ? bi(lang, "停測", "Stop") : bi(lang, "測試", "Demo")}</span>
          </button>

          {/* Compact Overflow Menu for <1280px viewports so ZERO controls become unreachable */}
          <button
            type="button"
            onClick={() => setMoreMenuOpen((v) => !v)}
            aria-pressed={moreMenuOpen}
            aria-label={bi(lang, "更多工具", "More tools")}
            className="pp-btn xl:hidden"
            style={{ width: 26, padding: 0 }}
            title={bi(lang, "更多操作（全靜音、鎖位、3D、測試流、觀察紀錄）", "More actions (Mute, Lock, 3D, Demo, Log)")}
          >
            <MoreHorizontal className="h-3.5 w-3.5" />
          </button>

          {/* RAM Guard Readout (colored strictly by RAM pressure — playback shed shown separately!) */}
          <div
            className="pp-mono hidden shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium xl:inline-flex"
            style={{
              background: (memory.ram_shed_level || 0) >= 2 ? "var(--down-bg)" : (memory.ram_shed_level || 0) === 1 ? "var(--warn-bg)" : "var(--paper)",
              color: (memory.ram_shed_level || 0) >= 2 ? "var(--down)" : (memory.ram_shed_level || 0) === 1 ? "var(--warn)" : "var(--soft)",
              border: "1px solid var(--rule)",
            }}
            title={bi(
              lang,
              `本工具進程樹 ${memory.app_tree_gb ?? 0} GB / ${settings.ram_unlimited ? "無限制（仍保留系統緊急保護與單路 950 MB 防洩漏重啟）" : `上限 ${settings.ram_cap_gb} GB`} · 系統可回收 ${memory.reclaimable_gb ?? "-"} GB · Swap ${memory.swap_percent ?? 0}%${(memory.playback_shed_level || 0) > 0 ? ` · 播放護航降載 PB-L${memory.playback_shed_level}` : ""}`,
              `App process tree ${memory.app_tree_gb ?? 0} GB / ${settings.ram_unlimited ? "Unlimited (host emergency guard & per-worker 950 MB leak restart still active)" : `cap ${settings.ram_cap_gb} GB`} · Reclaimable ${memory.reclaimable_gb ?? "-"} GB · Swap ${memory.swap_percent ?? 0}%${(memory.playback_shed_level || 0) > 0 ? ` · Playback protection PB-L${memory.playback_shed_level}` : ""}`
            )}
          >
            <Cpu className="h-3 w-3" />
            {settings.ram_unlimited
              ? `${(memory.app_tree_gb ?? 0).toFixed(1)}G/${bi(lang, "無限制", "Unlimited")}`
              : `${(memory.app_tree_gb ?? 0).toFixed(1)}/${settings.ram_cap_gb}G`}
            {(memory.playback_shed_level || 0) > 0 && (
              <span
                className="rounded px-1 text-[9.5px] font-semibold"
                style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
              >
                PB-L{memory.playback_shed_level}
              </span>
            )}
          </div>

          <Appearance lang={lang} />

          <button
            type="button"
            onClick={onToggleLang}
            className="pp-btn pp-mono px-1.5 text-[10.5px] font-semibold"
            title={bi(lang, "切換介面語言：繁體中文 / English", "Switch interface language to Traditional Chinese")}
            aria-label="Language"
          >
            {lang === "zh" ? "EN" : "中文"}
          </button>

          <button
            type="button"
            onClick={onOpenSettings}
            className="pp-btn relative"
            title={bi(lang, "系統設定、篩選與頻道目錄", "Settings, filters & channels")}
            aria-label={bi(lang, "設定", "Settings")}
          >
            <Settings className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">{bi(lang, "設定", "Settings")}</span>
            {activeFilterCount > 0 && (
              <span
                className="pp-mono rounded-full px-1 text-[9.5px] font-semibold"
                style={{ background: "var(--selected)", color: "var(--accent)" }}
                title={bi(lang, `已啟用 ${activeFilterCount} 項篩選`, `${activeFilterCount} active filters`)}
              >
                {activeFilterCount}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Overflow Menu Popover (<1280px) */}
      {moreMenuOpen && (
        <div
          className="absolute right-2.5 top-9 z-50 flex w-56 flex-col gap-1 rounded-md border p-1.5 text-xs xl:hidden"
          style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
        >
          <button
            type="button"
            onClick={() => {
              onUpdateSettings({ global_overlay_enabled: !settings.global_overlay_enabled });
              setMoreMenuOpen(false);
            }}
            aria-pressed={settings.global_overlay_enabled}
            className="pp-btn justify-start"
          >
            {settings.global_overlay_enabled ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            {bi(lang, `追蹤疊加：${settings.global_overlay_enabled ? "開" : "關"}`, `Tracking Overlay: ${settings.global_overlay_enabled ? "ON" : "OFF"}`)}
          </button>
          <button
            type="button"
            onClick={() => {
              onUpdateSettings({ three_d_hud_enabled: !settings.three_d_hud_enabled });
              setMoreMenuOpen(false);
            }}
            aria-pressed={settings.three_d_hud_enabled}
            className="pp-btn justify-start"
          >
            <Box className="h-3.5 w-3.5" />
            {bi(lang, `3D 頭姿骨架：${settings.three_d_hud_enabled ? "開" : "關"}`, `3D Head-Pose HUD: ${settings.three_d_hud_enabled ? "ON" : "OFF"}`)}
          </button>
          <button
            type="button"
            onClick={() => {
              onMuteAll();
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <VolumeX className="h-3.5 w-3.5" />
            {bi(lang, "全部靜音 (M)", "Mute All (M)")}
          </button>
          <button
            type="button"
            onClick={() => {
              onToggleLayoutLock();
              setMoreMenuOpen(false);
            }}
            aria-pressed={layoutLocked}
            className="pp-btn justify-start"
          >
            {layoutLocked ? <Lock className="h-3.5 w-3.5" /> : <Unlock className="h-3.5 w-3.5" />}
            {bi(lang, `鎖定平鋪順序 (L)：${layoutLocked ? "開" : "關"}`, `Lock Tile Order (L): ${layoutLocked ? "ON" : "OFF"}`)}
          </button>
          <button
            type="button"
            onClick={() => {
              onOpenDockTab("speech");
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <MessageSquareText className="h-3.5 w-3.5" />
            {bi(lang, "統一語音發言串", "Unified Speech Feed")}
          </button>
          <button
            type="button"
            onClick={() => {
              onOpenDockTab("ai_chat");
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {bi(lang, "AI 助手與多台總結", "AI Desk Chat")}
          </button>
          <button
            type="button"
            onClick={() => {
              onToggleScorecard();
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <Trophy className="h-3.5 w-3.5" />
            {bi(lang, "本次觀察紀錄", "Observed Session Log")}
          </button>
          <button
            type="button"
            onClick={() => {
              onSyncAll();
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <Zap className="h-3.5 w-3.5" />
            {bi(lang, "追到最新畫面 (S)", "Sync to Live Edge (S)")}
          </button>
          <button
            type="button"
            disabled={scanning || offlineMode}
            onClick={() => {
              handleScan();
              setMoreMenuOpen(false);
            }}
            className="pp-btn justify-start"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${scanning ? "animate-spin" : ""}`} />
            {bi(lang, "重新掃描頻道", "Rescan Channels")}
          </button>
          <button
            type="button"
            onClick={() => {
              handleToggleDemo();
              setMoreMenuOpen(false);
            }}
            aria-pressed={demoActive}
            className="pp-btn justify-start"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            {demoActive ? bi(lang, "停止模擬測試流", "Stop Demo Streams") : bi(lang, "啟動 8 路模擬測試", "Start 8-Stream Demo")}
          </button>
        </div>
      )}

      {/* Row 2: Ultra-Dense Top Multi-Instrument Distribution Strip (30px, horizontal scroll) */}
      <div
        className="no-scrollbar flex h-[30px] flex-nowrap items-center gap-1.5 overflow-x-auto border-t px-2.5"
        style={{ background: "var(--paper)", borderColor: "var(--rule)" }}
      >
        <span className="shrink-0 text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
          {bi(lang, "可見持倉分布", "Positions")}
        </span>

        {consensus.source_scope &&
          consensus.source_scope !== "live" &&
          consensus.source_scope !== "none" &&
          consensus.source_scope !== "untagged_live" && (
            <span
              className="shrink-0 rounded px-1.5 py-px text-[10px] font-semibold"
              style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
            >
              {consensus.source_scope === "synthetic"
                ? bi(lang, "模擬流", "Demo")
                : consensus.source_scope === "replay"
                ? bi(lang, "錄播回放", "Replay")
                : bi(lang, "非直播", "Non-Live")}
            </span>
          )}

        <button
          type="button"
          onClick={() =>
            onUpdateSettings({ consensus_mode: settings.consensus_mode === "smart" ? "equal" : "smart" })
          }
          className="h-[20px] shrink-0 rounded px-1.5 text-[10.5px] font-medium transition"
          style={{ background: "var(--bar)", color: "var(--accent)", border: "1px solid var(--rule)" }}
          title={bi(lang, "切換：平等計數（預設）vs 自訂權重（非預測模型）", "Toggle Equal Count vs Custom Weighted")}
        >
          {settings.consensus_mode === "smart" ? bi(lang, "自訂權重", "Weighted") : bi(lang, "平等計數", "Equal")}
        </button>

        <button
          type="button"
          onClick={() =>
            onUpdateSettings({
              consensus_granularity: settings.consensus_granularity === "host" ? "channel" : "host",
            })
          }
          className="hidden h-[20px] shrink-0 rounded px-1.5 text-[10.5px] font-medium transition md:inline-flex md:items-center"
          style={{ background: "var(--bar)", color: "var(--soft)", border: "1px solid var(--rule)" }}
          title={bi(
            lang,
            "多人台計票方式：按台計 1 票 vs 展開多主持各自計票",
            "Multi-host vote granularity: 1 per Channel vs per Individual Sub-Host"
          )}
        >
          {settings.consensus_granularity === "host" ? bi(lang, "按主持", "By Host") : bi(lang, "按台", "By Ch")}
        </button>

        <button
          type="button"
          onClick={() => onUpdateSettings({ merge_micro_contracts: !settings.merge_micro_contracts })}
          className="hidden h-[20px] shrink-0 rounded px-1.5 text-[10.5px] font-medium transition sm:inline-flex sm:items-center"
          style={{ background: "var(--bar)", color: "var(--soft)", border: "1px solid var(--rule)" }}
          title={bi(lang, "切換合併微型合約 (NQ+MNQ -> NQ) 或分開計算", "Merge micro contracts (NQ+MNQ -> NQ) or keep separate")}
        >
          {settings.merge_micro_contracts ? bi(lang, "合併微約", "Merge Micro") : bi(lang, "分開微約", "Split Micro")}
        </button>

        <button
          type="button"
          onClick={() =>
            onUpdateSettings({
              layout_mode:
                settings.layout_mode === "grid" ? "bento" : settings.layout_mode === "bento" ? "focus" : "grid",
            })
          }
          className="hidden h-[20px] shrink-0 rounded px-1.5 text-[10.5px] font-medium transition md:inline-flex md:items-center"
          style={{ background: "var(--bar)", color: "var(--soft)", border: "1px solid var(--rule)" }}
          title={bi(lang, "切換直播牆版面：均分等格 / 訂閱主次格 (Bento) / 單一焦點", "Switch layout: Equal Grid / Bento / Focus")}
        >
          {settings.layout_mode === "grid"
            ? bi(lang, "等格", "Grid")
            : settings.layout_mode === "bento"
            ? bi(lang, "主次格", "Bento")
            : bi(lang, "焦點", "Focus")}
        </button>

        <span className="h-3.5 w-px shrink-0" style={{ background: "var(--rule)" }} />

        {activeStripClasses.length >= 2 && (
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={() => setStripAssetClass("all")}
              aria-pressed={effStripClass === "all"}
              className="h-[20px] shrink-0 rounded px-1.5 text-[10px] font-medium transition"
              style={{
                background: effStripClass === "all" ? "var(--selected)" : "var(--bar)",
                color: effStripClass === "all" ? "var(--accent)" : "var(--soft)",
                border: `1px solid ${effStripClass === "all" ? "var(--accent)" : "var(--rule)"}`,
              }}
            >
              {bi(lang, "全部", "All")}
            </button>
            {activeStripClasses.map((ac) => (
              <button
                key={ac}
                type="button"
                onClick={() => setStripAssetClass(ac)}
                aria-pressed={effStripClass === ac}
                className="h-[20px] shrink-0 rounded px-1.5 text-[10px] font-medium transition"
                style={{
                  background: effStripClass === ac ? "var(--selected)" : "var(--bar)",
                  color: effStripClass === ac ? "var(--accent)" : "var(--soft)",
                  border: `1px solid ${effStripClass === ac ? "var(--accent)" : "var(--rule)"}`,
                }}
              >
                {tAssetClass(lang, ac)}
              </button>
            ))}
            <span className="h-3.5 w-px shrink-0" style={{ background: "var(--rule)" }} />
          </div>
        )}

        {stripInstruments.length === 0 ? (
          <span className="truncate text-[11px]" style={{ color: "var(--muted)" }}>
            {bi(lang, "尚無可見直播品種（開播後即時依可見格彙算）", "No active instruments yet (updates live once streams connect)")}
          </span>
        ) : (
          stripInstruments.map((inst) => {
            const isSel = selectedInst === inst.instrument;
            const verdictColor =
              inst.verdict === "LONG"
                ? "var(--up)"
                : inst.verdict === "SHORT"
                ? "var(--down)"
                : inst.verdict === "！"
                ? "var(--conflict)"
                : "var(--warn)";
            const verdictLabel =
              inst.verdict === "LONG"
                ? bi(lang, "偏多", "Bull")
                : inst.verdict === "SHORT"
                ? bi(lang, "偏空", "Bear")
                : inst.verdict === "！"
                ? bi(lang, "！分歧", "! Split")
                : inst.bull_count + inst.bear_count > 0
                ? bi(lang, `${inst.bull_count + inst.bear_count}/${inst.total_traders}有向`, `${inst.bull_count + inst.bear_count}/${inst.total_traders} Active`)
                : bi(lang, "觀望", "Flat");

            const instDisplayName = tInstrumentName(lang, inst.instrument, inst.zh_name, inst.en_name);
            const pillLabel = fmtInstrumentPill(lang, inst.instrument, inst.zh_name, inst.en_name, inst.asset_class);
            const inTradeTip = bi(
              lang,
              `實倉 多${inst.in_trade_bull ?? 0}/空${inst.in_trade_bear ?? 0} · 口頭偏向 多${inst.bias_bull ?? 0}/空${inst.bias_bear ?? 0}`,
              `Held L:${inst.in_trade_bull ?? 0}/S:${inst.in_trade_bear ?? 0} · Verbal Bias L:${inst.bias_bull ?? 0}/S:${inst.bias_bear ?? 0}`
            );

            return (
              <button
                key={inst.instrument}
                type="button"
                onClick={() => setSelectedInst(isSel ? null : inst.instrument)}
                className="flex h-[22px] shrink-0 items-center gap-1.5 rounded px-2 text-[11px] transition"
                style={{
                  background: isSel ? "var(--selected)" : "var(--bg)",
                  border: `1px solid ${isSel ? "var(--accent)" : "var(--line)"}`,
                  color: "var(--ink)",
                }}
                title={bi(
                  lang,
                  `${instDisplayName}（共 ${inst.total_traders} 台）· ${inTradeTip} · 觀望 ${inst.flat_count} · 待核 ${inst.uncertain_count}${inst.verdict_note ? ` · ${inst.verdict_note}` : ""}`,
                  `${instDisplayName} (${inst.total_traders} ${inst.total_traders === 1 ? "desk" : "desks"}) · ${inTradeTip} · Flat ${inst.flat_count} · Uncertain ${inst.uncertain_count}${inst.verdict_note ? ` · ${tServerText(lang, inst.verdict_note)}` : ""}`
                )}
              >
                <span className="font-semibold">{pillLabel}</span>
                <span className="flex h-1.5 w-10 overflow-hidden rounded-full" style={{ background: "var(--track)" }}>
                  {inst.bull_pct > 0 && <span style={{ width: `${inst.bull_pct}%`, background: "var(--up)" }} />}
                  {inst.bear_pct > 0 && <span style={{ width: `${inst.bear_pct}%`, background: "var(--down)" }} />}
                  {inst.flat_pct > 0 && <span style={{ width: `${inst.flat_pct}%`, background: "var(--warn)" }} />}
                </span>
                <span className="pp-mono text-[10.5px]" style={{ color: "var(--up)" }}>
                  ▲{inst.bull_count}
                </span>
                <span className="pp-mono text-[10.5px]" style={{ color: "var(--down)" }}>
                  ▼{inst.bear_count}
                </span>
                {inst.uncertain_count > 0 && (
                  <span className="pp-mono font-bold text-[10.5px]" style={{ color: "var(--conflict)" }}>
                    {lang === "en" ? "!" : "！"}{inst.uncertain_count}
                  </span>
                )}
                <span className="text-[10.5px] font-semibold" style={{ color: verdictColor }}>
                  {verdictLabel}
                </span>
              </button>
            );
          })
        )}

        {consensus.global_uncertain.length > 0 && (
          <span
            className="ml-auto shrink-0 rounded px-1.5 py-0.5 text-[10.5px] font-semibold"
            style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
            title={consensus.global_uncertain.map((u) => `${u.trader}: ${tServerText(lang, u.reason)}`).join("\n")}
          >
            {bi(lang, `！ ${consensus.global_uncertain.length} 台待判定`, `! ${consensus.global_uncertain.length} Uncertain`)}
          </span>
        )}
      </div>

      {/* Expandable Voter Roster Popover */}
      {expandedItem && (
        <div
          className="absolute inset-x-0 top-full z-50 border-b px-3 py-2.5 text-xs"
          style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
        >
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="font-semibold" style={{ color: "var(--ink)" }}>
              {bi(
                lang,
                `${expandedItem.instrument}（${expandedItem.zh_name}）實時分佈 — 共 ${expandedItem.total_traders} 台（實倉 多 ${expandedItem.in_trade_bull ?? 0} / 空 ${expandedItem.in_trade_bear ?? 0} · 口頭偏向 多 ${expandedItem.bias_bull ?? 0} / 空 ${expandedItem.bias_bear ?? 0}）${expandedItem.verdict_note ? ` · ${expandedItem.verdict_note}` : ""}`,
                `${expandedItem.instrument} (${tInstrumentName(lang, expandedItem.instrument, expandedItem.zh_name, expandedItem.en_name)}) Live Breakdown — ${expandedItem.total_traders} desks (Held L:${expandedItem.in_trade_bull ?? 0} / S:${expandedItem.in_trade_bear ?? 0} · Verbal Bias L:${expandedItem.bias_bull ?? 0} / S:${expandedItem.bias_bear ?? 0})${expandedItem.verdict_note ? ` · ${tServerText(lang, expandedItem.verdict_note)}` : ""}`
              )}
            </div>
            <button type="button" onClick={() => setSelectedInst(null)} className="pp-btn h-[22px] text-[11px]">
              {bi(lang, "收合", "Close")}
            </button>
          </div>

          <div className="grid grid-cols-1 gap-2 md:grid-cols-4">
            <div className="rounded-md border p-2" style={{ borderColor: "var(--rule)", background: "var(--up-bg)" }}>
              <div className="mb-1 text-[11px] font-semibold" style={{ color: "var(--up)" }}>
                {bi(lang, `▲ 看升（${expandedItem.bull_count} · ${expandedItem.bull_pct}%）`, `▲ Bullish (${expandedItem.bull_count} · ${expandedItem.bull_pct}%)`)}
              </div>
              {expandedItem.bull_traders.length === 0 ? (
                <div className="text-[11px]" style={{ color: "var(--muted)" }}>{bi(lang, "無", "None")}</div>
              ) : (
                expandedItem.bull_traders.map((t) => (
                  <button
                    key={t.channel_id}
                    type="button"
                    onClick={() => {
                      onHighlightTile(t.channel_id);
                      setSelectedInst(null);
                    }}
                    className="flex w-full items-center justify-between gap-1 rounded px-1 py-0.5 text-left text-[11.5px] transition hover:underline"
                    style={{ color: "var(--ink)" }}
                  >
                    <span className="truncate">{t.name}</span>
                    <span className="pp-mono shrink-0 text-[10px]" style={{ color: "var(--soft)" }}>
                      {fmtTraderTag(t)}
                    </span>
                  </button>
                ))
              )}
            </div>

            <div className="rounded-md border p-2" style={{ borderColor: "var(--rule)", background: "var(--down-bg)" }}>
              <div className="mb-1 text-[11px] font-semibold" style={{ color: "var(--down)" }}>
                {bi(lang, `▼ 看跌（${expandedItem.bear_count} · ${expandedItem.bear_pct}%）`, `▼ Bearish (${expandedItem.bear_count} · ${expandedItem.bear_pct}%)`)}
              </div>
              {expandedItem.bear_traders.length === 0 ? (
                <div className="text-[11px]" style={{ color: "var(--muted)" }}>{bi(lang, "無", "None")}</div>
              ) : (
                expandedItem.bear_traders.map((t) => (
                  <button
                    key={t.channel_id}
                    type="button"
                    onClick={() => {
                      onHighlightTile(t.channel_id);
                      setSelectedInst(null);
                    }}
                    className="flex w-full items-center justify-between gap-1 rounded px-1 py-0.5 text-left text-[11.5px] transition hover:underline"
                    style={{ color: "var(--ink)" }}
                  >
                    <span className="truncate">{t.name}</span>
                    <span className="pp-mono shrink-0 text-[10px]" style={{ color: "var(--soft)" }}>
                      {fmtTraderTag(t)}
                    </span>
                  </button>
                ))
              )}
            </div>

            <div className="rounded-md border p-2" style={{ borderColor: "var(--rule)", background: "var(--warn-bg)" }}>
              <div className="mb-1 text-[11px] font-semibold" style={{ color: "var(--warn)" }}>
                {bi(lang, `─ 觀望/空倉（${expandedItem.flat_count} · ${expandedItem.flat_pct}%）`, `─ Flat / Watching (${expandedItem.flat_count} · ${expandedItem.flat_pct}%)`)}
              </div>
              {expandedItem.flat_traders.length === 0 ? (
                <div className="text-[11px]" style={{ color: "var(--muted)" }}>{bi(lang, "無", "None")}</div>
              ) : (
                expandedItem.flat_traders.map((t) => (
                  <button
                    key={t.channel_id}
                    type="button"
                    onClick={() => {
                      onHighlightTile(t.channel_id);
                      setSelectedInst(null);
                    }}
                    className="flex w-full items-center justify-between rounded px-1 py-0.5 text-left text-[11.5px] transition hover:underline"
                    style={{ color: "var(--ink)" }}
                  >
                    <span className="truncate">{t.name}</span>
                    <span className="pp-mono text-[10.5px]" style={{ color: "var(--soft)" }}>FLAT</span>
                  </button>
                ))
              )}
            </div>

            <div className="rounded-md border p-2" style={{ borderColor: "var(--rule)", background: "var(--conflict-bg)" }}>
              <div className="mb-1 text-[11px] font-semibold" style={{ color: "var(--conflict)" }}>
                {bi(lang, `！ 衝突/無法判定（${expandedItem.uncertain_count}）`, `! Conflict / Uncertain (${expandedItem.uncertain_count})`)}
              </div>
              {expandedItem.uncertain_traders.length === 0 ? (
                <div className="text-[11px]" style={{ color: "var(--muted)" }}>{bi(lang, "無", "None")}</div>
              ) : (
                expandedItem.uncertain_traders.map((t) => (
                  <button
                    key={t.channel_id}
                    type="button"
                    onClick={() => {
                      onHighlightTile(t.channel_id);
                      setSelectedInst(null);
                    }}
                    className="block w-full rounded px-1 py-0.5 text-left text-[11px]"
                    style={{ color: "var(--ink)" }}
                  >
                    <div className="font-semibold">{t.name}</div>
                    <div className="truncate text-[10px]" style={{ color: "var(--conflict)" }}>{t.reason}</div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </header>
  );
};
