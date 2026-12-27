import React, { Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, FlaskConical, Pin, Plus, RefreshCw, Search, Upload, WifiOff } from "lucide-react";
import { api, fmtCountdown, fmtSubs } from "./api";
import {
  bi,
  detectBrowserLocaleTag,
  detectBrowserTimezone,
  hasStoredLang,
  inferPlatformFromUrl,
  readStoredLang,
  saveStoredLang,
  tServerText,
  type UILang,
} from "./i18n";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ScorecardPanel } from "./components/ScorecardPanel";
import { SettingsDrawer, type SettingsTab } from "./components/SettingsDrawer";
import { SpeechFeedPanel, type DockTab } from "./components/SpeechFeedPanel";
import { TopConsensusBar } from "./components/TopConsensusBar";
import { TraderTile } from "./components/TraderTile";
import { useTerminalStore } from "./store/useTerminalStore";
import type { UserSettings } from "./types";

const ThreeScissorHud = lazy(() => import("./components/ThreeScissorHud"));

/**
 * Atomic Zustand tile subscriber:
 * Each tile ONLY re-renders when its own `tilesById[channelId]` or audio/focus state changes,
 * eliminating 12-tile full-tree React re-renders at 4 Hz!
 */
const ConnectedTile = memo(function ConnectedTile({
  channelId,
  lang,
  settings,
  isFocusedHero,
  onReportClientLag,
  onFocusTile,
  onNotifyError,
  registerTileEl,
}: {
  channelId: string;
  lang: UILang;
  settings: UserSettings;
  isFocusedHero: boolean;
  onReportClientLag: (channelId: string, lagSec: number) => void;
  onFocusTile: (channelId: string) => void;
  onNotifyError: (msg: string) => void;
  registerTileEl: (channelId: string, el: HTMLDivElement | null) => void;
}) {
  const tile = useTerminalStore((s) => s.tilesById[channelId]);
  const instrumentMeta = useTerminalStore((s) => {
    const inst = s.tilesById[channelId]?.instrument;
    if (!inst || inst === "—" || inst === "！") return undefined;
    return s.snapshot?.instruments_catalog?.find((i) => i.canonical === inst);
  });
  const highlighted = useTerminalStore((s) => s.highlightedId === channelId);
  const syncSignal = useTerminalStore((s) => s.syncSignal);
  const muted = useTerminalStore((s) => !s.unmutedIds.includes(channelId));
  const isSolo = useTerminalStore((s) => s.unmutedIds.length === 1 && s.unmutedIds[0] === channelId);
  const unmutedCount = useTerminalStore((s) => s.unmutedIds.length);
  const toggleMute = useTerminalStore((s) => s.toggleMute);
  const soloChannel = useTerminalStore((s) => s.soloChannel);

  if (!tile) return null;
  // Automatic RMS gain leveling (`1 / sqrt(N)`) prevents ear-splitting distortion when 2+ streams are unmuted!
  const audioVolume = unmutedCount <= 1 ? 1.0 : Number((1.0 / Math.sqrt(unmutedCount)).toFixed(2));

  return (
    <ErrorBoundary compact label={tile.active_host_name}>
      <TraderTile
        tile={tile}
        lang={lang}
        settings={settings}
        instrumentMeta={instrumentMeta}
        muted={muted}
        isSolo={isSolo}
        audioVolume={audioVolume}
        highlighted={highlighted}
        isFocusedHero={isFocusedHero}
        onToggleMute={toggleMute}
        onSolo={soloChannel}
        onReportClientLag={onReportClientLag}
        onFocusTile={onFocusTile}
        onNotifyError={onNotifyError}
        syncSignal={syncSignal}
        registerTileEl={registerTileEl}
      />
    </ErrorBoundary>
  );
});

function getTargetDateKey(ms: number, tz: string): string {
  try {
    return new Intl.DateTimeFormat("sv-SE", {
      timeZone: tz || detectBrowserTimezone() || "America/New_York",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(new Date(ms));
  } catch {
    return "";
  }
}

function getNextCalendarDateKey(yyyyMmDd: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(yyyyMmDd);
  if (!m) return "";
  const dt = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]) + 1));
  return dt.toISOString().slice(0, 10);
}

function fmtLocalTimeShort(ms: number, tz: string, todayKey: string, tomorrowKey: string, lang: UILang): string {
  try {
    const dk = getTargetDateKey(ms, tz);
    const hm = new Intl.DateTimeFormat("sv-SE", {
      timeZone: tz || detectBrowserTimezone() || "America/New_York",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(new Date(ms));
    if (dk === todayKey) return hm;
    if (dk === tomorrowKey) return bi(lang, `明日 ${hm}`, `Tomorrow ${hm}`);
    return `${dk.slice(5)} ${hm}`;
  } catch {
    return "—";
  }
}

export default function App() {
  const snapshot = useTerminalStore((s) => s.snapshot);
  const visibleIds = useTerminalStore((s) => s.visibleIds);
  const speechItems = useTerminalStore((s) => s.speechItems);
  const judgments = useTerminalStore((s) => s.judgments);
  const wsConnected = useTerminalStore((s) => s.wsConnected);
  const wsHasConnectedOnce = useTerminalStore((s) => s.wsHasConnectedOnce);
  const layoutLocked = useTerminalStore((s) => s.layoutLocked);
  const lockedOrder = useTerminalStore((s) => s.lockedOrder);
  const focusedId = useTerminalStore((s) => s.focusedId);
  const toastMsg = useTerminalStore((s) => s.toastMsg);

  const applySnapshot = useTerminalStore((s) => s.applySnapshot);
  const patchSettingsOptimistic = useTerminalStore((s) => s.patchSettingsOptimistic);
  const beginSettingsUpdate = useTerminalStore((s) => s.beginSettingsUpdate);
  const endSettingsUpdate = useTerminalStore((s) => s.endSettingsUpdate);
  const setInitialFeed = useTerminalStore((s) => s.setInitialFeed);
  const pushUtterance = useTerminalStore((s) => s.pushUtterance);
  const pushJudgment = useTerminalStore((s) => s.pushJudgment);
  const clearSyntheticFeed = useTerminalStore((s) => s.clearSyntheticFeed);
  const setWsConnected = useTerminalStore((s) => s.setWsConnected);
  const bumpSyncSignal = useTerminalStore((s) => s.bumpSyncSignal);
  const setHighlightedId = useTerminalStore((s) => s.setHighlightedId);
  const setFocusedId = useTerminalStore((s) => s.setFocusedId);
  const toggleLayoutLock = useTerminalStore((s) => s.toggleLayoutLock);
  const soloChannel = useTerminalStore((s) => s.soloChannel);
  const muteAll = useTerminalStore((s) => s.muteAll);
  const setToastMsg = useTerminalStore((s) => s.setToastMsg);

  const [bootError, setBootError] = useState<string | null>(null);
  const [lang, setLang] = useState<UILang>(() => readStoredLang());

  useEffect(() => {
    document.documentElement.lang = lang === "en" ? "en" : "zh-Hant-HK";
    document.title = lang === "en" ? "PropPulse · Live Trading Terminal" : "PropPulse · 交易直播";
  }, [lang]);
  const [speechOpen, setSpeechOpen] = useState(false);
  const [dockTab, setDockTab] = useState<DockTab>("judgments");
  const [scorecardOpen, setScorecardOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("system");

  // Quick-add onboarding state (shown when default GitHub channel list is empty)
  const [quickName, setQuickName] = useState("");
  const [quickUrl, setQuickUrl] = useState("");
  const [quickPlatform, setQuickPlatform] = useState<"youtube" | "twitch" | "kick" | "x" | "custom">("youtube");
  const [quickLang, setQuickLang] = useState<"en" | "auto" | "zh" | "yue">("en");
  const [quickInst, setQuickInst] = useState("");
  const [quickBusy, setQuickBusy] = useState(false);
  const [quickPasteOpen, setQuickPasteOpen] = useState(false);
  const [quickPasteText, setQuickPasteText] = useState("");
  const quickImportRef = useRef<HTMLInputElement | null>(null);

  // Standby Schedule Table filters
  const [dayFilter, setDayFilter] = useState<"all" | "today" | "tomorrow">("all");
  const [schedQuery, setSchedQuery] = useState("");
  const [schedPlatform, setSchedPlatform] = useState("all");
  const [schedLang, setSchedLang] = useState("all");
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const wsRef = useRef<WebSocket | null>(null);
  const lastWsMsgRef = useRef<number>(Date.now());
  const toastTimerRef = useRef<number>(0);
  const tileElMap = useRef<Record<string, HTMLDivElement | null>>({});
  const localeSyncDoneRef = useRef(false);
  const settingsQueueTailRef = useRef<Promise<void>>(Promise.resolve());
  const settingsSeqRef = useRef(0);

  const notifyError = useCallback(
    (msg: string) => {
      setToastMsg(msg);
      window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = window.setTimeout(() => setToastMsg(null), 5000);
    },
    [setToastMsg]
  );

  const registerTileEl = useCallback((cid: string, el: HTMLDivElement | null) => {
    tileElMap.current[cid] = el;
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 15_000);
    return () => window.clearInterval(id);
  }, []);

  const loadBootstrap = useCallback(() => {
    setBootError(null);
    return api
      .bootstrap()
      .then((b) => {
        applySnapshot(b.state);
        setInitialFeed(b.speech_feed || [], b.judgments || []);
      })
      .catch((err) => {
        setBootError(err?.message || bi(readStoredLang(), "無法連線至本機 PropPulse 後端（請確認服務已啟動）", "Cannot connect to local PropPulse backend (ensure the server is running)"));
      });
  }, [applySnapshot, setInitialFeed]);

  // Initial bootstrap + WebSocket real-time stream with ping/pong heartbeat watchdog
  useEffect(() => {
    let active = true;
    loadBootstrap();

    let reconnectTimer = 0;
    let heartbeatTimer = 0;

    const connect = () => {
      if (!active) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
      wsRef.current = ws;

      ws.onopen = () => {
        lastWsMsgRef.current = Date.now();
        setWsConnected(true);
        setBootError(null);
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (active) reconnectTimer = window.setTimeout(connect, 2000);
      };
      ws.onerror = () => {
        try {
          ws.close();
        } catch {
          // ignore
        }
      };
      ws.onmessage = (ev) => {
        lastWsMsgRef.current = Date.now();
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state_snapshot") {
            applySnapshot(msg);
          } else if (msg.type === "utterance" && msg.data) {
            pushUtterance(msg.data);
          } else if (msg.type === "judgment" && msg.data) {
            pushJudgment(msg.data);
          } else if (msg.type === "sync_all_client_video") {
            bumpSyncSignal();
          } else if (msg.type === "clear_synthetic_feed") {
            clearSyntheticFeed();
          }
        } catch {
          // ignore
        }
      };
    };

    connect();
    heartbeatTimer = window.setInterval(() => {
      const ws = wsRef.current;
      if (!ws) return;
      if (ws.readyState === WebSocket.OPEN) {
        if (Date.now() - lastWsMsgRef.current > 45_000) {
          try {
            ws.close();
          } catch {
            // ignore
          }
        } else {
          try {
            ws.send(JSON.stringify({ type: "ping" }));
          } catch {
            // ignore
          }
        }
      }
    }, 20_000);

    return () => {
      active = false;
      window.clearTimeout(reconnectTimer);
      window.clearInterval(heartbeatTimer);
      window.clearTimeout(toastTimerRef.current);
      wsRef.current?.close();
    };
  }, [loadBootstrap, applySnapshot, pushUtterance, pushJudgment, clearSyntheticFeed, setWsConnected, bumpSyncSignal]);

  const handleUpdateSettings = useCallback(
    async (patch: Partial<UserSettings>): Promise<boolean> => {
      const merged = patchSettingsOptimistic(patch);
      if (!merged) return false;
      const mySeq = ++settingsSeqRef.current;
      beginSettingsUpdate();

      const runOne = async (): Promise<boolean> => {
        // Always send the latest merged optimistic state so earlier slow PUTs never clobber newer edits!
        const latest = useTerminalStore.getState().snapshot?.settings || merged;
        try {
          const saved = await api.updateSettings(latest);
          if (saved && settingsSeqRef.current === mySeq) {
            patchSettingsOptimistic(saved);
          }
          return true;
        } catch (e: any) {
          if (settingsSeqRef.current === mySeq) {
            api.bootstrap().then((b) => applySnapshot(b.state)).catch(() => {});
          }
          const curLang = readStoredLang();
          notifyError(`${bi(curLang, "更新設定失敗：", "Failed to update settings: ")}${e?.message || bi(curLang, "未知錯誤", "Unknown error")}`);
          return false;
        } finally {
          endSettingsUpdate();
        }
      };

      const chained = settingsQueueTailRef.current.then(runOne, runOne);
      settingsQueueTailRef.current = chained.then(
        () => {},
        () => {}
      );
      return chained;
    },
    [patchSettingsOptimistic, beginSettingsUpdate, endSettingsUpdate, applySnapshot, notifyError]
  );

  // First-visit auto-locale & timezone bootstrap (never overwrites existing saved user settings!)
  useEffect(() => {
    const sInit = snapshot?.settings;
    if (!sInit || localeSyncDoneRef.current) return;
    localeSyncDoneRef.current = true;
    if (sInit.locale_initialized === false) {
      const detectedLang = readStoredLang();
      const detectedTz = detectBrowserTimezone();
      const isEnglishBrowser = /^en\b/i.test(detectBrowserLocaleTag());
      setLang(detectedLang);
      saveStoredLang(detectedLang);
      const patch: Partial<UserSettings> = {
        locale_initialized: true,
        ui_language: detectedLang,
      };
      if (detectedTz) patch.target_timezone = detectedTz;
      if (isEnglishBrowser && sInit.whisper_model === "base") {
        patch.whisper_model = "base.en";
      }
      handleUpdateSettings(patch);
    } else if (!hasStoredLang() && (sInit.ui_language === "en" || sInit.ui_language === "zh")) {
      setLang(sInit.ui_language);
      saveStoredLang(sInit.ui_language);
    }
  }, [snapshot?.settings, handleUpdateSettings]);

  const handleReportClientLag = useCallback(
    (
      channelId: string,
      lagSec: number,
      metrics?: {
        renderedFps: number;
        sourceFps?: number;
        droppedPct: number;
        frameTimeP95Ms: number;
        stallCount: number;
        visible?: boolean;
      }
    ) => {
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(
          JSON.stringify({
            type: "client_lag",
            channel_id: channelId,
            buffer_lag_s: lagSec,
            ...(metrics
              ? {
                  playback_fps: metrics.renderedFps,
                  ...(metrics.sourceFps !== undefined ? { source_fps: metrics.sourceFps } : {}),
                  dropped_pct: metrics.droppedPct,
                  frame_time_p95_ms: metrics.frameTimeP95Ms,
                  stall_count: metrics.stallCount,
                  visible: metrics.visible ?? true,
                }
              : {}),
          })
        );
      }
    },
    []
  );

  const handleSyncAll = useCallback(async () => {
    bumpSyncSignal();
    try {
      await api.syncAllLatency();
    } catch (e: any) {
      const curLang = readStoredLang();
      notifyError(`${bi(curLang, "全域追同步失敗：", "Global sync failed: ")}${e?.message || bi(curLang, "未知錯誤", "Unknown error")}`);
    }
  }, [bumpSyncSignal, notifyError]);

  const handleHighlightTile = useCallback(
    (cid: string) => {
      setHighlightedId(cid);
      setFocusedId(cid);
      const el = tileElMap.current[cid];
      if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
      window.setTimeout(() => {
        if (useTerminalStore.getState().highlightedId === cid) {
          setHighlightedId(null);
        }
      }, 2400);
    },
    [setHighlightedId, setFocusedId]
  );

  const handleOpenDockTab = useCallback(
    (tab: DockTab) => {
      if (speechOpen && dockTab === tab) {
        setSpeechOpen(false);
      } else {
        setDockTab(tab);
        setSpeechOpen(true);
      }
    },
    [speechOpen, dockTab]
  );

  // Global keyboard shortcuts (Esc, M=Mute All, O=Overlay, L=Lock Layout, S=Sync All)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (e.key === "Escape") {
        if (scorecardOpen) setScorecardOpen(false);
        else if (settingsOpen) setSettingsOpen(false);
        else if (speechOpen) setSpeechOpen(false);
        return;
      }
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "m") {
        muteAll();
      } else if (k === "l") {
        toggleLayoutLock();
      } else if (k === "s") {
        handleSyncAll();
      } else if (k === "o") {
        const cur = useTerminalStore.getState().snapshot;
        if (cur) handleUpdateSettings({ global_overlay_enabled: !cur.settings.global_overlay_enabled });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [scorecardOpen, settingsOpen, speechOpen, muteAll, toggleLayoutLock, handleSyncAll, handleUpdateSettings]);

  const handleToggleLang = useCallback(() => {
    setLang((prev) => {
      const next: UILang = prev === "zh" ? "en" : "zh";
      saveStoredLang(next);
      handleUpdateSettings({ ui_language: next });
      return next;
    });
  }, [handleUpdateSettings]);

  const handleQuickAddChannel = async (e: React.FormEvent) => {
    e.preventDefault();
    const n = quickName.trim();
    const u = quickUrl.trim();
    if (!n || !u) {
      notifyError(bi(lang, "請填寫頻道名稱與直播網址", "Please enter a channel name and stream URL"));
      return;
    }
    if (!u.startsWith("https://") && !u.startsWith("http://")) {
      notifyError(bi(lang, "網址必須以 https:// 或 http:// 開頭", "URL must start with https:// or http://"));
      return;
    }
    setQuickBusy(true);
    try {
      const instClean = quickInst.trim().replace(/^\$/, "").toUpperCase();
      await api.addCustomChannel({
        name: n,
        url: u,
        platform: quickPlatform,
        subscribers: 0,
        language: quickLang,
        prop_firms: [],
        default_instruments: instClean ? [instClean] : [],
      });
      setQuickName("");
      setQuickUrl("");
      setQuickInst("");
    } catch (err: any) {
      notifyError(tServerText(lang, err?.message) || bi(lang, "新增頻道失敗", "Failed to add channel"));
    } finally {
      setQuickBusy(false);
    }
  };

  const handleQuickImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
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
          await api.restoreFullBackup(parsed);
        } else {
          const list = Array.isArray(parsed) ? parsed : parsed?.channels;
          if (!Array.isArray(list)) {
            throw new Error(bi(lang, "JSON 結構不符（需為頻道清單或工作區備份）", "Unsupported JSON structure (expected channel list or workspace backup)"));
          }
          await api.importChannels(list);
        }
      } else {
        await api.importChannelsText(raw);
      }
    } catch (err: any) {
      notifyError(`${bi(lang, "匯入檔案失敗：", "Import file failed: ")}${err?.message || "Invalid file"}`);
    } finally {
      if (quickImportRef.current) quickImportRef.current.value = "";
    }
  };

  const handleQuickPasteImport = async () => {
    const txt = quickPasteText.trim();
    if (!txt || quickBusy) return;
    setQuickBusy(true);
    try {
      await api.importChannelsText(txt);
      setQuickPasteText("");
      setQuickPasteOpen(false);
    } catch (err: any) {
      notifyError(`${bi(lang, "批量匯入連結失敗：", "Bulk paste import failed: ")}${err?.message || "Invalid URLs"}`);
    } finally {
      setQuickBusy(false);
    }
  };

  const handleScanNow = async () => {
    if (snapshot?.offline || scanning) return;
    setScanning(true);
    try {
      await api.scanDiscovery();
    } catch (e: any) {
      notifyError(`${bi(lang, "重新掃描失敗：", "Rescan failed: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    } finally {
      setScanning(false);
    }
  };

  const tz = snapshot?.settings.target_timezone || detectBrowserTimezone() || "America/New_York";
  const todayKey = useMemo(() => getTargetDateKey(nowMs, tz), [nowMs, tz]);
  const tomorrowKey = useMemo(() => getNextCalendarDateKey(todayKey), [todayKey]);

  const scheduleRows = useMemo(() => {
    const all = snapshot?.all_channels_summary || [];
    const snapServerMs = snapshot?.server_utc ? Date.parse(snapshot.server_utc) : nowMs;
    const anchorMs = Number.isFinite(snapServerMs) ? snapServerMs : nowMs;
    const q = schedQuery.trim().toLowerCase();

    const enriched = all.map((ch) => {
      let targetMs: number | null = null;
      let sourceKind: "live" | "scheduled" | "estimated" | "pending" | "tbd" = "tbd";
      let priority = 3;

      if (ch.is_live) {
        priority = 0;
        targetMs = ch.stream_start_utc ? Date.parse(ch.stream_start_utc) : nowMs;
        sourceKind = "live";
      } else if (ch.is_upcoming && ch.upcoming_countdown_s !== null) {
        priority = 1;
        targetMs = anchorMs + ch.upcoming_countdown_s * 1000;
        sourceKind = targetMs < nowMs ? "pending" : "scheduled";
      } else if (ch.schedule_next_utc) {
        const parsed = Date.parse(ch.schedule_next_utc);
        if (!Number.isNaN(parsed)) {
          priority = 2;
          targetMs = parsed;
          sourceKind = parsed < nowMs ? "pending" : "estimated";
        }
      }

      const sourceLabel =
        sourceKind === "live"
          ? bi(lang, "直播中", "Live")
          : sourceKind === "scheduled"
          ? bi(lang, "平台排程", "Scheduled")
          : sourceKind === "estimated"
          ? bi(lang, "例行預計", "Estimated")
          : sourceKind === "pending"
          ? bi(lang, "待平台確認", "Pending")
          : bi(lang, "未定時間", "TBD");

      const dateKey = targetMs !== null ? getTargetDateKey(targetMs, tz) : "";
      const countdownSec = targetMs !== null && !ch.is_live ? Math.round((targetMs - nowMs) / 1000) : null;
      return { ch, targetMs, dateKey, countdownSec, sourceKind, sourceLabel, priority };
    });

    return enriched
      .filter(({ ch, dateKey }) => {
        if (dayFilter === "today" && dateKey !== todayKey) return false;
        if (dayFilter === "tomorrow" && dateKey !== tomorrowKey) return false;
        if (schedPlatform !== "all") {
          const plats = ch.platforms && ch.platforms.length > 0 ? ch.platforms : ch.active_platform ? [ch.active_platform] : [];
          if (!plats.includes(schedPlatform)) return false;
        }
        if (schedLang !== "all" && ch.language !== schedLang) return false;
        if (q) {
          const hay = `${ch.channel_name} ${ch.active_host_name} ${ch.live_title || ""} ${ch.schedule_show || ""} ${ch.prop_firms.join(" ")}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        if (a.priority !== b.priority) return a.priority - b.priority;
        if (a.targetMs !== null && b.targetMs !== null && a.targetMs !== b.targetMs) {
          return a.targetMs - b.targetMs;
        }
        return b.ch.subscribers - a.ch.subscribers;
      });
  }, [snapshot?.all_channels_summary, snapshot?.server_utc, schedQuery, dayFilter, schedPlatform, schedLang, todayKey, tomorrowKey, tz, nowMs, lang]);

  const orderedVisibleIds = useMemo(() => {
    if (!layoutLocked || lockedOrder.length === 0) return visibleIds;
    const rank = new Map(lockedOrder.map((id, idx) => [id, idx]));
    return [...visibleIds].sort((a, b) => (rank.get(a) ?? 999) - (rank.get(b) ?? 999));
  }, [visibleIds, layoutLocked, lockedOrder]);

  if (!snapshot) {
    return (
      <div
        className="flex h-screen flex-col items-center justify-center gap-3 p-4 text-center"
        style={{ background: "var(--bg)", color: "var(--soft)" }}
      >
        {bootError ? (
          <>
            <AlertTriangle className="h-6 w-6" style={{ color: "var(--down)" }} />
            <div className="text-xs font-semibold" style={{ color: "var(--ink)" }}>
              {bi(lang, "無法連線至 PropPulse 後端中樞", "Cannot connect to PropPulse backend hub")}
            </div>
            <div className="max-w-md text-[11px]" style={{ color: "var(--muted)" }}>
              {bootError}
            </div>
            <button type="button" onClick={loadBootstrap} className="pp-btn pp-btn-solid">
              <RefreshCw className="h-3.5 w-3.5" />
              {bi(lang, "重新連線", "Reconnect")}
            </button>
          </>
        ) : (
          <>
            <div
              className="h-5 w-5 animate-spin rounded-full border-2 border-t-transparent"
              style={{ borderColor: "var(--accent)", borderTopColor: "transparent" }}
            />
            <div className="text-xs font-medium">{bi(lang, "正在連線 PropPulse 分析中樞...", "Connecting to PropPulse Live Terminal...")}</div>
          </>
        )}
      </div>
    );
  }

  const s = snapshot.settings;
  const legacyAllLangs =
    s.filter_languages.length === 2 &&
    s.filter_languages.includes("en") &&
    s.filter_languages.includes("zh");
  const activeFilterCount =
    (s.min_subscribers > 0 ? 1 : 0) +
    (s.cam_only ? 1 : 0) +
    (s.filter_firms.length > 0 ? 1 : 0) +
    ((s.filter_asset_classes || []).length > 0 ? 1 : 0) +
    (s.filter_instruments.length > 0 ? 1 : 0) +
    (s.filter_lights.length > 0 ? 1 : 0) +
    (s.filter_platforms.length < 5 ? 1 : 0) +
    (s.filter_languages.length > 0 && !legacyAllLangs ? 1 : 0);

  const totalCatalog = snapshot.all_channels_summary.length;
  const liveInCatalog = snapshot.all_channels_summary.filter((c) => c.is_live).length;
  const emptyReason = snapshot.offline
    ? bi(lang, "離線預覽模式（已停用網路掃描，下列時間為目錄例行估算）", "Offline preview mode (live scanning disabled; times below are catalog estimates)")
    : !snapshot.last_discovery_utc
    ? bi(lang, "尚未完成首輪平台掃描（下列時間為目錄例行估算，非平台即時結果）", "Initial discovery scan pending (times below are catalog estimates)")
    : liveInCatalog > 0
    ? bi(lang, `目前有 ${liveInCatalog} 台直播中，但已被目前篩選條件隱藏`, `${liveInCatalog} stream(s) currently live but hidden by active filters`)
    : bi(lang, "目前時段暫無平台回報開播", "No channels currently reported live");

  const activeFocusId =
    s.layout_mode === "focus" && orderedVisibleIds.length > 0
      ? orderedVisibleIds.includes(focusedId || "")
        ? focusedId
        : orderedVisibleIds[0]
      : null;

  return (
    <div className="flex h-screen flex-col overflow-hidden" style={{ background: "var(--bg)", color: "var(--ink)" }}>
      <TopConsensusBar
        consensus={snapshot.consensus}
        settings={s}
        lang={lang}
        onToggleLang={handleToggleLang}
        memory={snapshot.memory}
        aiWarmup={snapshot.ai_warmup}
        visibleTiles={snapshot.visible_tiles}
        demoActive={snapshot.demo_active}
        offlineMode={snapshot.offline}
        speechOpen={speechOpen}
        dockTab={dockTab}
        judgmentCount={judgments.length}
        scorecardOpen={scorecardOpen}
        layoutLocked={layoutLocked}
        activeFilterCount={activeFilterCount}
        onToggleLayoutLock={toggleLayoutLock}
        onMuteAll={muteAll}
        onOpenDockTab={handleOpenDockTab}
        onToggleScorecard={() => setScorecardOpen((v) => !v)}
        onOpenSettings={() => {
          setSettingsTab("system");
          setSettingsOpen(true);
        }}
        onUpdateSettings={handleUpdateSettings}
        onSyncAll={handleSyncAll}
        onHighlightTile={handleHighlightTile}
        onNotifyError={notifyError}
      />

      {wsHasConnectedOnce && !wsConnected && (
        <div
          role="alert"
          className="flex items-center justify-center gap-2 border-b px-3 py-1 text-[11.5px] font-semibold"
          style={{ background: "var(--down-bg)", borderColor: "var(--down)", color: "var(--down)" }}
        >
          <WifiOff className="h-3.5 w-3.5 shrink-0" />
          <span>{bi(lang, "與後端即時遙測連線已中斷 — 畫面方向與倉位可能已過期，正在自動重連…", "Live telemetry WebSocket disconnected — positions and bias may be stale, reconnecting…")}</span>
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <main className="flex-1 overflow-y-auto p-1.5">
          {orderedVisibleIds.length === 0 ? (
            totalCatalog === 0 ? (
              <div className="mx-auto max-w-2xl space-y-3 py-6 px-2">
                <div
                  className="rounded-lg border p-4 space-y-3"
                  style={{ background: "var(--paper)", borderColor: "var(--line)" }}
                >
                  <div className="space-y-1">
                    <h1 className="text-[15px] font-semibold" style={{ color: "var(--ink)" }}>
                      {bi(lang, "歡迎使用 PropPulse · 加入你的第一個交易直播台", "Welcome to PropPulse · Add Your First Trading Livestream")}
                    </h1>
                    <p className="text-[12px]" style={{ color: "var(--muted)" }}>
                      {bi(
                        lang,
                        "預設已清空所有主播連結，由你自行加入想追蹤的 YouTube、Twitch、Kick、X 或自訂串流（上限同屏 12 路，全部獨立進程隔離，支援全市場期貨/美股/港股/外匯/加密貨幣監控、多主持同屏、VTuber 自動偵測，以及「I Told You」預言準確度榜）。",
                        "Default channel links are intentionally empty. Add your own YouTube, Twitch, Kick, X, or custom streams (up to 12 process-isolated tiles covering Futures, US/HK Stocks, FX & Crypto with multi-host tracking, VTuber auto-detection, and the 'I Told You' Prediction Oracle)."
                      )}
                    </p>
                  </div>

                  <form onSubmit={handleQuickAddChannel} className="space-y-2.5 text-xs">
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                      <input
                        value={quickName}
                        onChange={(e) => setQuickName(e.target.value)}
                        placeholder={bi(lang, "交易員／頻道名稱", "Trader / Channel Name")}
                        className="pp-input px-2.5 py-1.5"
                      />
                      <select
                        value={quickPlatform}
                        onChange={(e) => setQuickPlatform(e.target.value as any)}
                        className="pp-input px-2.5 py-1.5"
                      >
                        <option value="youtube">YouTube</option>
                        <option value="twitch">Twitch</option>
                        <option value="kick">Kick</option>
                        <option value="x">X (Twitter)</option>
                        <option value="custom">Custom URL</option>
                      </select>
                      <div className="grid grid-cols-2 gap-1.5">
                        <select
                          value={quickLang}
                          onChange={(e) => setQuickLang(e.target.value as "en" | "auto" | "zh" | "yue")}
                          className="pp-input px-2 py-1.5"
                        >
                          <option value="en">English</option>
                          <option value="auto">{bi(lang, "自動偵測 (Auto)", "Auto-Detect")}</option>
                          <option value="zh">{bi(lang, "中文", "Chinese")}</option>
                          <option value="yue">{bi(lang, "粵語", "Cantonese")}</option>
                        </select>
                        <input
                          value={quickInst}
                          onChange={(e) => setQuickInst(e.target.value.toUpperCase())}
                          placeholder="NVDA / 0700.HK / NQ / BTC"
                          className="pp-input pp-mono px-2 py-1.5"
                        />
                      </div>
                    </div>

                    <div className="flex flex-col gap-2 sm:flex-row">
                      <input
                        value={quickUrl}
                        onChange={(e) => {
                          const v = e.target.value;
                          setQuickUrl(v);
                          const inf = inferPlatformFromUrl(v);
                          if (inf) setQuickPlatform(inf);
                        }}
                        placeholder="https://youtube.com/@ch/live  ·  https://twitch.tv/ch  ·  https://x.com/i/broadcasts/..."
                        className="pp-input flex-1 px-2.5 py-1.5"
                      />
                      <button type="submit" disabled={quickBusy} className="pp-btn pp-btn-solid shrink-0 px-3">
                        <Plus className="h-3.5 w-3.5" />
                        {quickBusy ? bi(lang, "加入中…", "Adding…") : bi(lang, "加入並開始追蹤", "Add & Track")}
                      </button>
                    </div>
                  </form>

                  <div
                    className="flex flex-wrap items-center justify-between gap-2 border-t pt-3 text-xs"
                    style={{ borderColor: "var(--rule)" }}
                  >
                    <div className="flex flex-wrap items-center gap-1.5">
                      <input
                        ref={quickImportRef}
                        type="file"
                        accept=".txt,.csv,.json,text/plain,application/json"
                        onChange={handleQuickImportFile}
                        className="hidden"
                      />
                      <button type="button" onClick={() => quickImportRef.current?.click()} className="pp-btn">
                        <Upload className="h-3.5 w-3.5" />
                        {bi(lang, "匯入文字檔 / JSON 備份", "Import .txt / .json Backup")}
                      </button>
                      <button
                        type="button"
                        onClick={() => setQuickPasteOpen((v) => !v)}
                        aria-pressed={quickPasteOpen}
                        className="pp-btn"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        {bi(lang, "貼上多行連結", "Paste Multiple URLs")}
                      </button>
                      <button
                        type="button"
                        onClick={() => api.startDemo(8).catch((e) => notifyError(e.message))}
                        className="pp-btn"
                      >
                        <FlaskConical className="h-3.5 w-3.5" />
                        {bi(lang, "先試用 8 路模擬測試牆", "Try 8-Channel Offline Demo")}
                      </button>
                    </div>
                    <span className="text-[11px]" style={{ color: "var(--muted)" }}>
                      {bi(lang, "支援每行一條網址的 .txt 或完整備份 .json", "Supports 1-URL-per-line .txt or workspace backup .json")}
                    </span>
                  </div>
                  {quickPasteOpen && (
                    <div className="space-y-2 rounded-md border p-2.5" style={{ background: "var(--bg)", borderColor: "var(--line)" }}>
                      <textarea
                        rows={4}
                        value={quickPasteText}
                        onChange={(e) => setQuickPasteText(e.target.value)}
                        placeholder={bi(
                          lang,
                          "直接貼上多行直播網址（支援「名稱 | 網址 | 品種」或純網址）：\nhttps://www.youtube.com/@ChannelA/live\nDesk B | https://www.twitch.tv/channel_b | NQ",
                          "Paste multiple livestream URLs (one per line, or 'Name | URL | Instrument'):\nhttps://www.youtube.com/@ChannelA/live\nDesk B | https://www.twitch.tv/channel_b | NQ"
                        )}
                        className="pp-input pp-mono w-full px-2.5 py-1.5 text-xs"
                      />
                      <div className="flex justify-end">
                        <button
                          type="button"
                          disabled={quickBusy || !quickPasteText.trim()}
                          onClick={handleQuickPasteImport}
                          className="pp-btn pp-btn-solid px-3"
                        >
                          {quickBusy ? bi(lang, "匯入中…", "Importing…") : bi(lang, "一次匯入全部連結", "Import All Links")}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ) : (
            <div className="mx-auto max-w-6xl space-y-2 p-1">
              <div
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-2"
                style={{ background: "var(--paper)", borderColor: "var(--line)" }}
              >
                <div className="flex flex-wrap items-center gap-1.5">
                  <div className="segments" role="tablist" aria-label={bi(lang, "排程日期篩選", "Schedule date filter")}>
                    <button type="button" aria-pressed={dayFilter === "all"} onClick={() => setDayFilter("all")}>
                      {bi(lang, "全部", "All")} ({totalCatalog})
                    </button>
                    <button type="button" aria-pressed={dayFilter === "today"} onClick={() => setDayFilter("today")}>
                      {bi(lang, "今日", "Today")}
                    </button>
                    <button type="button" aria-pressed={dayFilter === "tomorrow"} onClick={() => setDayFilter("tomorrow")}>
                      {bi(lang, "明日", "Tomorrow")}
                    </button>
                  </div>

                  <div className="relative">
                    <Search
                      className="pointer-events-none absolute left-2 top-1.5 h-3.5 w-3.5"
                      style={{ color: "var(--muted)" }}
                    />
                    <input
                      value={schedQuery}
                      onChange={(e) => setSchedQuery(e.target.value)}
                      placeholder={bi(lang, "搜尋頻道、主持或節目…", "Search channels, hosts or shows…")}
                      className="pp-input h-[26px] w-44 pl-7 pr-2 text-[11.5px] sm:w-56"
                    />
                  </div>

                  <select
                    value={schedPlatform}
                    onChange={(e) => setSchedPlatform(e.target.value)}
                    className="pp-input h-[26px] px-2 text-[11.5px]"
                    aria-label={bi(lang, "平台篩選", "Filter by platform")}
                  >
                    <option value="all">{bi(lang, "全部平台", "All Platforms")}</option>
                    <option value="youtube">YouTube</option>
                    <option value="twitch">Twitch</option>
                    <option value="kick">Kick</option>
                    <option value="x">X (Twitter)</option>
                    <option value="custom">Custom</option>
                  </select>

                  <select
                    value={schedLang}
                    onChange={(e) => setSchedLang(e.target.value)}
                    className="pp-input h-[26px] px-2 text-[11.5px]"
                    aria-label={bi(lang, "語言篩選", "Filter by language")}
                  >
                    <option value="all">{bi(lang, "全部語言", "All Languages")}</option>
                    <option value="en">English</option>
                    <option value="auto">{bi(lang, "自動偵測", "Auto")}</option>
                    <option value="zh">{bi(lang, "中文", "Chinese")}</option>
                    <option value="yue">{bi(lang, "粵語", "Cantonese")}</option>
                  </select>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleScanNow}
                    disabled={scanning || snapshot.offline}
                    className="pp-btn"
                    title={snapshot.offline ? bi(lang, "離線預覽已停用網路掃描", "Network scan disabled in offline mode") : bi(lang, "立即掃描各平台開播狀態", "Scan platforms for live status now")}
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${scanning ? "animate-spin" : ""}`} />
                    {bi(lang, "重新掃描", "Rescan")}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleUpdateSettings({ show_offline_tiles: true })}
                    className="pp-btn"
                  >
                    {bi(lang, "灰燈預覽", "Show Offline")}
                  </button>
                  <button type="button" onClick={() => setSettingsOpen(true)} className="pp-btn">
                    <Plus className="h-3.5 w-3.5" />
                    {bi(lang, "新增頻道", "Add Channel")}
                  </button>
                </div>
              </div>

              <div
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-1.5 text-[11.5px]"
                style={{ background: "var(--bar)", borderColor: "var(--rule)", color: "var(--soft)" }}
              >
                <span>{emptyReason}</span>
                <span className="pp-mono text-[11px]" style={{ color: "var(--muted)" }}>
                  {bi(lang, `目錄 ${totalCatalog} · 直播中 ${liveInCatalog} · 顯示 ${scheduleRows.length} 列`, `Catalog ${totalCatalog} · Live ${liveInCatalog} · Showing ${scheduleRows.length}`)}
                </span>
              </div>

              <div
                className="overflow-x-auto rounded-md border"
                style={{ background: "var(--paper)", borderColor: "var(--line)" }}
              >
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr
                      className="border-b text-[11px]"
                      style={{ background: "var(--bar)", borderColor: "var(--rule)", color: "var(--muted)" }}
                    >
                      <th className="px-2.5 py-1.5 font-semibold">{bi(lang, "本地時間 ↑", "Local Time ↑")}</th>
                      <th className="px-2.5 py-1.5 font-semibold">{bi(lang, "距開播", "Starts In")}</th>
                      <th className="w-full px-2.5 py-1.5 font-semibold sm:w-auto">{bi(lang, "頻道／主持", "Channel / Host")}</th>
                      <th className="hidden px-2.5 py-1.5 font-semibold md:table-cell">{bi(lang, "節目", "Show")}</th>
                      <th className="hidden px-2.5 py-1.5 font-semibold sm:table-cell">{bi(lang, "平台", "Platform")}</th>
                      <th className="hidden px-2.5 py-1.5 font-semibold sm:table-cell">{bi(lang, "時間來源", "Source")}</th>
                      <th className="px-2 py-1.5 text-right font-semibold">{bi(lang, "置頂", "Pin")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {scheduleRows.length === 0 ? (
                      <tr>
                        <td colSpan={7} className="px-4 py-8 text-center text-xs" style={{ color: "var(--muted)" }}>
                          {bi(lang, "沒有符合目前篩選條件的頻道", "No channels match current filters")}
                        </td>
                      </tr>
                    ) : (
                      scheduleRows.map(({ ch, targetMs, countdownSec, sourceKind, sourceLabel }) => {
                        const isExp = expandedRow === ch.channel_id;
                        const localTimeStr = ch.is_live
                          ? bi(lang, "直播中", "LIVE")
                          : targetMs !== null
                          ? fmtLocalTimeShort(targetMs, tz, todayKey, tomorrowKey, lang)
                          : "—";
                        const cdStr = ch.is_live
                          ? "LIVE"
                          : countdownSec === null
                          ? "—"
                          : countdownSec > 0
                          ? fmtCountdown(countdownSec, lang)
                          : bi(lang, "已過時段", "Passed");

                        return (
                          <React.Fragment key={ch.channel_id}>
                            <tr
                              onClick={() => setExpandedRow(isExp ? null : ch.channel_id)}
                              className="cursor-pointer border-b transition"
                              style={{
                                borderColor: "var(--rule)",
                                background: isExp ? "var(--hover)" : "transparent",
                              }}
                            >
                              <td
                                className="pp-mono whitespace-nowrap px-2.5 py-1.5 font-medium"
                                style={{ color: ch.is_live ? "var(--up)" : "var(--ink)" }}
                              >
                                {localTimeStr}
                              </td>
                              <td
                                className="pp-mono whitespace-nowrap px-2.5 py-1.5 text-[11px]"
                                style={{
                                  color: ch.is_live
                                    ? "var(--up)"
                                    : countdownSec !== null && countdownSec > 0
                                    ? "var(--accent)"
                                    : "var(--muted)",
                                }}
                              >
                                {cdStr}
                              </td>
                              <td className="max-w-0 px-2.5 py-1.5 sm:max-w-[240px]">
                                <div className="flex min-w-0 items-center gap-1.5">
                                  <span className="truncate font-semibold" style={{ color: "var(--ink)" }}>
                                    {ch.channel_name}
                                  </span>
                                  <span
                                    className="pp-mono hidden shrink-0 text-[10.5px] sm:inline"
                                    style={{ color: "var(--muted)" }}
                                  >
                                    {fmtSubs(ch.subscribers)}
                                  </span>
                                </div>
                              </td>
                              <td
                                className="hidden max-w-[260px] truncate px-2.5 py-1.5 md:table-cell"
                                style={{ color: "var(--soft)" }}
                              >
                                {tServerText(lang, ch.live_title) || ch.schedule_show || "—"}
                              </td>
                              <td
                                className="hidden whitespace-nowrap px-2.5 py-1.5 text-[11px] uppercase sm:table-cell"
                                style={{ color: "var(--muted)" }}
                              >
                                {(ch.platforms && ch.platforms.length > 0 ? ch.platforms.join(" / ") : ch.active_platform) || "—"}
                              </td>
                              <td className="hidden whitespace-nowrap px-2.5 py-1.5 sm:table-cell">
                                <span
                                  className="rounded px-1.5 py-px text-[10.5px] font-medium"
                                  style={{
                                    background:
                                      sourceKind === "live"
                                        ? "var(--up-bg)"
                                        : sourceKind === "scheduled"
                                        ? "var(--selected)"
                                        : sourceKind === "pending"
                                        ? "var(--warn-bg)"
                                        : "var(--bar)",
                                    color:
                                      sourceKind === "live"
                                        ? "var(--up)"
                                        : sourceKind === "scheduled"
                                        ? "var(--accent)"
                                        : sourceKind === "pending"
                                        ? "var(--warn)"
                                        : "var(--soft)",
                                  }}
                                >
                                  {sourceLabel}
                                </span>
                              </td>
                              <td className="px-2 py-1 text-right">
                                <button
                                  type="button"
                                  aria-pressed={ch.pinned}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    api.pinSlot(ch.channel_id, !ch.pinned).catch((err) => notifyError(err.message));
                                  }}
                                  className="pp-icon-btn"
                                  title={ch.pinned ? bi(lang, "取消置頂", "Unpin") : bi(lang, "置頂優先平鋪", "Pin to top")}
                                >
                                  <Pin className="h-3.5 w-3.5" />
                                </button>
                              </td>
                            </tr>
                            {isExp && (
                              <tr className="border-b" style={{ borderColor: "var(--rule)", background: "var(--bg)" }}>
                                <td colSpan={7} className="px-3 py-2 text-[11px]" style={{ color: "var(--soft)" }}>
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="space-y-0.5">
                                      <div>
                                        {bi(lang, "主持／頻道：", "Host / Channel: ")}
                                        <strong style={{ color: "var(--ink)" }}>{ch.active_host_name}</strong> · {bi(lang, "語言：", "Lang: ")}
                                        {ch.language.toUpperCase()} · Firm: {ch.prop_firms.join(", ") || "—"}
                                      </div>
                                      <div className="pp-mono text-[10.5px]" style={{ color: "var(--muted)" }}>
                                        {bi(lang, "原始排程：", "Schedule: ")}
                                        {ch.schedule_next_local || "—"} ({ch.schedule_next_et || "—"}) · UTC: {ch.schedule_next_utc || "—"}
                                      </div>
                                    </div>
                                    <button
                                      type="button"
                                      onClick={() => api.pinSlot(ch.channel_id, !ch.pinned).catch((err) => notifyError(err.message))}
                                      className="pp-btn"
                                    >
                                      {ch.pinned ? bi(lang, "取消置頂", "Unpin") : bi(lang, "置頂此台", "Pin Channel")}
                                    </button>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
            )
          ) : (
            <div className="grid auto-rows-min grid-flow-dense grid-cols-12 gap-1.5">
              {orderedVisibleIds.map((cid) => (
                <ConnectedTile
                  key={cid}
                  channelId={cid}
                  lang={lang}
                  settings={s}
                  isFocusedHero={activeFocusId === cid}
                  onReportClientLag={handleReportClientLag}
                  onFocusTile={handleHighlightTile}
                  onNotifyError={notifyError}
                  registerTileEl={registerTileEl}
                />
              ))}
            </div>
          )}

          <div
            className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t px-1 pt-1.5 text-[10.5px]"
            style={{ borderColor: "var(--rule)", color: "var(--muted)" }}
          >
            <span className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{ background: wsConnected ? "var(--up)" : "var(--down)" }}
                />
                {wsConnected ? bi(lang, "即時連線", "Live Connected") : bi(lang, "重連中", "Reconnecting")}
              </span>
              <span>·</span>
              <span className="pp-mono">
                {bi(lang, `目錄 ${totalCatalog} / 直播 ${liveInCatalog}`, `Catalog ${totalCatalog} / Live ${liveInCatalog}`)}
              </span>
              <span>·</span>
              <span className="pp-mono">
                Whisper: {snapshot.asr_stats.model}
                {snapshot.asr_stats.active_engine ? ` (${snapshot.asr_stats.active_engine})` : ""}
                {snapshot.asr_stats.fallback_active ? bi(lang, " [已回退]", " [Fallback]") : ""}
                {snapshot.asr_stats.vad_backend === "silero_onnx" ? " + SileroVAD" : ""}
                {typeof snapshot.asr_stats.p95_ms === "number" && snapshot.asr_stats.p95_ms > 0
                  ? ` P95 ${Math.round(snapshot.asr_stats.p95_ms)}ms`
                  : ""}
                {typeof snapshot.asr_stats.pending_chunks === "number" && snapshot.asr_stats.pending_chunks > 0
                  ? ` (${bi(lang, "排隊", "Queued")} ${snapshot.asr_stats.pending_chunks})`
                  : ""}
              </span>
              <span>·</span>
              <span>{bi(lang, "快捷鍵：M 全靜音 · O 追蹤 · L 鎖位 · S 追最新", "Hotkeys: M Mute · O Track · L Lock · S Live Edge")}</span>
            </span>
            <span className="pp-mono">
              {bi(lang, "上次掃描：", "Last scan: ")}
              {snapshot.last_discovery_utc
                ? new Intl.DateTimeFormat("sv-SE", {
                    timeZone: s.target_timezone || tz,
                    hour: "2-digit",
                    minute: "2-digit",
                    second: "2-digit",
                    hour12: false,
                  }).format(new Date(snapshot.last_discovery_utc))
                : bi(lang, "尚未掃描", "Not scanned")}
            </span>
          </div>
        </main>

        {speechOpen && (
          <SpeechFeedPanel
            lang={lang}
            items={speechItems}
            judgments={judgments}
            visibleTiles={snapshot.visible_tiles}
            aiConfig={s.ai}
            aiWarmup={snapshot.ai_warmup}
            serverUtc={snapshot.server_utc}
            activeTab={dockTab}
            targetTimezone={s.target_timezone}
            onChangeTab={setDockTab}
            onClose={() => setSpeechOpen(false)}
            onHighlightTile={handleHighlightTile}
            onSoloChannel={soloChannel}
            onOpenAISettings={() => {
              setSettingsTab("ai");
              setSettingsOpen(true);
            }}
          />
        )}
      </div>

      {s.three_d_hud_enabled && s.global_overlay_enabled && (
        <Suspense fallback={null}>
          <ThreeScissorHud
            tiles={snapshot.visible_tiles}
            enabled={s.three_d_hud_enabled && s.global_overlay_enabled}
            tileElementMap={tileElMap}
          />
        </Suspense>
      )}

      {scorecardOpen && (
        <ScorecardPanel
          lang={lang}
          defaultSourceFilter={snapshot.demo_active ? "all" : "live"}
          onClose={() => setScorecardOpen(false)}
          onHighlightTile={handleHighlightTile}
          onNotifyError={notifyError}
        />
      )}

      {settingsOpen && (
        <SettingsDrawer
          lang={lang}
          initialTab={settingsTab}
          settings={s}
          asrStats={snapshot.asr_stats}
          instrumentsCatalog={snapshot.instruments_catalog}
          aiWarmup={snapshot.ai_warmup}
          serverUtc={snapshot.server_utc}
          allChannels={snapshot.all_channels_summary}
          demoActive={snapshot.demo_active}
          onClose={() => setSettingsOpen(false)}
          onUpdateSettings={handleUpdateSettings}
          onNotifyError={notifyError}
        />
      )}

      {toastMsg && (
        <div
          role="status"
          className="fixed bottom-3 left-1/2 z-50 flex -translate-x-1/2 items-center gap-2 rounded-md border px-3 py-1.5 text-xs font-medium"
          style={{
            background: "var(--paper)",
            borderColor: "var(--down)",
            color: "var(--down)",
            boxShadow: "var(--float)",
          }}
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          <span>{toastMsg}</span>
          <button type="button" onClick={() => setToastMsg(null)} className="pp-btn h-[20px] px-1.5 text-[10px]">
            {bi(lang, "關閉", "Close")}
          </button>
        </div>
      )}
    </div>
  );
}
