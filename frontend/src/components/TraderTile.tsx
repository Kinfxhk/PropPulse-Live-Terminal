import React, { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  Crosshair,
  Eye,
  EyeOff,
  Headphones,
  MoreHorizontal,
  Pin,
  Radio,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Sparkles,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { api, fmtCountdown, fmtSubs } from "../api";
import { bi, detectBrowserTimezone, fmtInstrumentPill, tServerText, type UILang } from "../i18n";
import type { InstrumentCatalogItem, PlaybackMetrics, TileState, UserSettings } from "../types";
import {
  advanceStallState,
  computePresentedPlaybackMetrics,
  enqueueWsFmp4Chunk,
  shouldReportPlaybackHealth,
  type StallTrackerState,
  type WsFmp4QueueState,
} from "../playbackHealth";
import {
  computeTileMenuLayout,
  estimateTileMenuHeight,
  getAnchorClipRect,
  getElementContentWidth,
  intersectRects,
  isAnchorScrollEvent,
  isAnchorVisibleInClip,
  shouldShowHeaderSolo,
  TILE_MENU_DEFAULT_WIDTH,
  type TileMenuLayout,
} from "../tileMenuLayout";
import { FaceScopePanel } from "./FaceScopePanel";
import { TrackingOverlay2D } from "./TrackingOverlay2D";

interface Props {
  tile: TileState;
  lang?: UILang;
  settings: UserSettings;
  instrumentMeta?: InstrumentCatalogItem;
  muted: boolean;
  isSolo: boolean;
  audioVolume?: number;
  highlighted?: boolean;
  isFocusedHero?: boolean;
  onToggleMute: (channelId: string) => void;
  onSolo: (channelId: string) => void;
  onReportClientLag: (channelId: string, lagSec: number, metrics?: PlaybackMetrics) => void;
  onFocusTile: (channelId: string) => void;
  onNotifyError?: (msg: string) => void;
  syncSignal: number;
  registerTileEl: (channelId: string, el: HTMLDivElement | null) => void;
}

const LIGHT_META: Record<
  string,
  { dotColor: string; borderColor: string; badgeBg: string; badgeColor: string; zh: string; en: string }
> = {
  green: {
    dotColor: "var(--up)",
    borderColor: "var(--up)",
    badgeBg: "var(--up-bg)",
    badgeColor: "var(--up)",
    zh: "已進場",
    en: "In Trade",
  },
  yellow: {
    dotColor: "var(--warn)",
    borderColor: "var(--line)",
    badgeBg: "var(--warn-bg)",
    badgeColor: "var(--warn)",
    zh: "觀望/未下單",
    en: "Watching",
  },
  red: {
    dotColor: "var(--down)",
    borderColor: "var(--down)",
    badgeBg: "var(--down-bg)",
    badgeColor: "var(--down)",
    zh: "當日虧損",
    en: "Red Day",
  },
  conflict: {
    dotColor: "var(--conflict)",
    borderColor: "var(--conflict)",
    badgeBg: "var(--conflict-bg)",
    badgeColor: "var(--conflict)",
    zh: "！ 衝突待核",
    en: "! Conflict",
  },
  grey: {
    dotColor: "var(--off)",
    borderColor: "var(--line)",
    badgeBg: "var(--bar)",
    badgeColor: "var(--muted)",
    zh: "未開直播",
    en: "Offline",
  },
};

function pnlColor(text: string): string {
  const s = text.trim();
  if (s.includes("-") || /^\(/.test(s)) return "var(--down)";
  const digits = s.replace(/[^0-9.]/g, "");
  if (digits && Number(digits) === 0) return "var(--muted)";
  return "var(--up)";
}

function getSafeLiveEdgeTime(v: HTMLVideoElement, offset = 0.15): number | null {
  if (!v.buffered || v.buffered.length === 0) return null;
  const lastIdx = v.buffered.length - 1;
  const latestStart = v.buffered.start(lastIdx);
  const end = v.buffered.end(lastIdx);
  return Math.max(latestStart, end - offset);
}

const TraderTileInner: React.FC<Props> = ({
  tile,
  lang = "zh",
  settings,
  instrumentMeta,
  muted,
  isSolo,
  audioVolume = 1.0,
  highlighted,
  isFocusedHero,
  onToggleMute,
  onSolo,
  onReportClientLag,
  onFocusTile,
  onNotifyError,
  syncSignal,
  registerTileEl,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [mseActive, setMseActive] = useState(false);
  const [streamStalled, setStreamStalled] = useState(false);
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);
  const [reconnectEpoch, setReconnectEpoch] = useState(0);
  const [clientLag, setClientLag] = useState(0);
  const [calibratingMode, setCalibratingMode] = useState<null | "webcam" | "dom">(null);
  const [dragRect, setDragRect] = useState<number[] | null>(null);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);
  const videoBoxRef = useRef<HTMLDivElement | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [showFaceScope, setShowFaceScope] = useState(false);
  const [tileMenuOpen, setTileMenuOpen] = useState(false);
  const [tileMenuLayout, setTileMenuLayout] = useState<TileMenuLayout | null>(null);
  const [showInlineSolo, setShowInlineSolo] = useState(true);
  const articleRef = useRef<HTMLElement | null>(null);
  const tileMenuRef = useRef<HTMLDivElement | null>(null);
  const tileMenuPopupRef = useRef<HTMLDivElement | null>(null);

  const setArticleRef = useCallback(
    (el: HTMLElement | null) => {
      articleRef.current = el;
      registerTileEl(tile.channel_id, el as HTMLDivElement | null);
    },
    [registerTileEl, tile.channel_id]
  );
  const [slowMoActive, setSlowMoActive] = useState(false);
  const [playbackMetrics, setPlaybackMetrics] = useState<PlaybackMetrics | undefined>(undefined);
  const [overrideBusy, setOverrideBusy] = useState(false);
  const [vlmBusy, setVlmBusy] = useState(false);

  const autoSoftCatchupRef = useRef<boolean>(settings.auto_soft_catchup);
  autoSoftCatchupRef.current = settings.auto_soft_catchup;
  const slowMoReplayRef = useRef<boolean>(false);
  const slowMoTargetEndRef = useRef<number>(0);
  const tileVisibleRef = useRef<boolean>(true);
  const seekCooldownUntilRef = useRef<number>(0);
  const stallTrackerRef = useRef<StallTrackerState>({
    lastCt: -1,
    lastProgressMs: Date.now(),
    isStalled: false,
    stallCount: 0,
  });
  const frameDeltasRef = useRef<number[]>([]);
  const qualityPrevRef = useRef<{ ts: number; total: number; dropped: number } | null>(null);
  const stuckMetaSinceRef = useRef<number>(0);

  const markSeekOrRateTransition = useCallback((cooldownMs = 2500) => {
    seekCooldownUntilRef.current = Date.now() + cooldownMs;
    qualityPrevRef.current = null;
    frameDeltasRef.current = [];
  }, []);

  const isLive = tile.is_live || tile.is_replay_test;
  const showOverlay = settings.global_overlay_enabled && tile.overlay_enabled && isLive;
  const st = LIGHT_META[tile.status_light] || LIGHT_META.grey;
  const stLabel = bi(lang, st.zh, st.en);

  // Cancel ROI calibration cleanly on Escape (capture phase so parent dock stays open)
  useEffect(() => {
    if (!calibratingMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        setCalibratingMode(null);
        setDragRect(null);
        dragStartRef.current = null;
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [calibratingMode]);

  // Single-source-of-truth tile width observer for the 320px Solo breakpoint (header vs overflow menu never disagree)
  useLayoutEffect(() => {
    const el = articleRef.current;
    if (!el) return;
    const syncInlineSolo = (inlineWidth: number) => {
      if (inlineWidth <= 0) return;
      setShowInlineSolo(shouldShowHeaderSolo(inlineWidth));
    };
    syncInlineSolo(getElementContentWidth(el));
    if (typeof ResizeObserver === "undefined") {
      const onWinResize = () => syncInlineSolo(getElementContentWidth(el));
      window.addEventListener("resize", onWinResize);
      return () => window.removeEventListener("resize", onWinResize);
    }
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const box = Array.isArray(entry.contentBoxSize) ? entry.contentBoxSize[0] : entry.contentBoxSize;
      const width =
        box && typeof box.inlineSize === "number" ? box.inlineSize : entry.contentRect.width;
      syncInlineSolo(width);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Compute viewport-safe fixed coordinates for portaled per-tile actions menu (never clipped by <article overflow-hidden / contain: paint>)
  const updateTileMenuLayout = useCallback(() => {
    const anchor = tileMenuRef.current;
    if (!anchor || !anchor.isConnected) {
      setTileMenuOpen(false);
      return;
    }
    const viewportWidth = document.documentElement.clientWidth || window.innerWidth;
    const viewportHeight = document.documentElement.clientHeight || window.innerHeight;
    const rect = anchor.getBoundingClientRect();
    const clipRect = getAnchorClipRect(anchor, viewportWidth, viewportHeight);
    if (!isAnchorVisibleInClip(rect, clipRect)) {
      setTileMenuOpen(false);
      return;
    }

    const visibleAnchorRect = intersectRects(rect, clipRect);
    const popup = tileMenuPopupRef.current;
    const itemCount = (!showInlineSolo ? 1 : 0) + 2 + (isLive ? 4 : 0);
    const estHeight = estimateTileMenuHeight(itemCount);
    const measuredNaturalHeight = popup
      ? popup.scrollHeight + (popup.offsetHeight - popup.clientHeight)
      : 0;
    const menuHeight = measuredNaturalHeight > 0 ? measuredNaturalHeight : estHeight;
    const menuWidth = popup && popup.offsetWidth > 0 ? popup.offsetWidth : TILE_MENU_DEFAULT_WIDTH;

    const next = computeTileMenuLayout({
      anchorRect: visibleAnchorRect,
      viewportWidth,
      viewportHeight,
      menuHeight,
      menuWidth,
    });

    setTileMenuLayout((prev) =>
      prev &&
      prev.top === next.top &&
      prev.left === next.left &&
      prev.maxHeight === next.maxHeight &&
      prev.maxWidth === next.maxWidth &&
      prev.placement === next.placement
        ? prev
        : next
    );
  }, [isLive, showInlineSolo]);

  useLayoutEffect(() => {
    if (!tileMenuOpen) {
      setTileMenuLayout(null);
      return;
    }
    updateTileMenuLayout();
  }, [tileMenuOpen, updateTileMenuLayout]);

  // Refine layout immediately once the portaled popup mounts so real rendered height/width are clamped before paint
  const tileMenuPopupMounted = tileMenuOpen && tileMenuLayout !== null;
  useLayoutEffect(() => {
    if (!tileMenuPopupMounted) return;
    updateTileMenuLayout();
    const popup = tileMenuPopupRef.current;
    if (!popup || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => updateTileMenuLayout());
    ro.observe(popup);
    return () => ro.disconnect();
  }, [tileMenuPopupMounted, updateTileMenuLayout]);

  // Keep portaled tile menu anchored through grid scroll/reflow, ignore unrelated panel scrolling, close on Escape/outside/off-screen
  useEffect(() => {
    if (!tileMenuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        setTileMenuOpen(false);
      }
    };
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        tileMenuRef.current &&
        !tileMenuRef.current.contains(target) &&
        (!tileMenuPopupRef.current || !tileMenuPopupRef.current.contains(target))
      ) {
        setTileMenuOpen(false);
      }
    };
    const onScroll = (e: Event) => {
      if (!isAnchorScrollEvent(e.target, tileMenuRef.current, tileMenuPopupRef.current)) {
        return;
      }
      updateTileMenuLayout();
    };
    const onResize = () => updateTileMenuLayout();
    window.addEventListener("keydown", onKey, true);
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", onResize);

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => updateTileMenuLayout());
      const articleEl = articleRef.current;
      if (articleEl) {
        ro.observe(articleEl);
        if (articleEl.parentElement) ro.observe(articleEl.parentElement);
        const scrollHost = articleEl.closest("main");
        if (scrollHost && scrollHost !== articleEl.parentElement) {
          ro.observe(scrollHost);
        }
      }
    }

    let rafId = 0;
    let lastPosKey = "";
    const trackAnchorReflow = () => {
      const anchor = tileMenuRef.current;
      if (!anchor || !anchor.isConnected) {
        setTileMenuOpen(false);
        return;
      }
      const r = anchor.getBoundingClientRect();
      const vw = document.documentElement.clientWidth || window.innerWidth;
      const vh = document.documentElement.clientHeight || window.innerHeight;
      const posKey = `${Math.round(r.top * 2)}:${Math.round(r.left * 2)}:${Math.round(r.right * 2)}:${Math.round(r.bottom * 2)}:${vw}x${vh}`;
      if (posKey !== lastPosKey) {
        lastPosKey = posKey;
        updateTileMenuLayout();
      }
      rafId = window.requestAnimationFrame(trackAnchorReflow);
    };
    rafId = window.requestAnimationFrame(trackAnchorReflow);

    return () => {
      window.cancelAnimationFrame(rafId);
      ro?.disconnect();
      window.removeEventListener("keydown", onKey, true);
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", onResize);
    };
  }, [tileMenuOpen, updateTileMenuLayout]);

  // Connect HTML5 <video> via binary WebSocket -> MSE (with ManagedMediaSource, backoff reconnect & clean teardown)
  useEffect(() => {
    if (!isLive || !tile.worker.running) {
      setMseActive(false);
      setStreamStalled(false);
      return;
    }
    const video = videoRef.current;
    const MSCtor: typeof MediaSource | undefined = (window as any).ManagedMediaSource || window.MediaSource;
    if (!video || !MSCtor) return;

    const candidates = [
      'video/mp4; codecs="avc1.640028, mp4a.40.2"',
      'video/mp4; codecs="avc1.4D4028, mp4a.40.2"',
      'video/mp4; codecs="avc1.42E01F, mp4a.40.2"',
      'video/mp4; codecs="avc1.42E01E, mp4a.40.2"',
      'video/mp4; codecs="avc1.640028"',
      'video/mp4; codecs="avc1.42E01F"',
      "video/mp4",
    ];
    const fallbackMime = candidates.find((m) => MSCtor.isTypeSupported(m)) || "";
    if (!fallbackMime) return;

    const extractMimeFromInit = (buf: Uint8Array): string => {
      // Inspect `avcC` (H.264 profile/compat/level) and `mp4a` boxes inside `moov` for exact MSE compliance
      let avcCodec = "";
      let hasMp4a = false;
      for (let i = 0; i + 12 < buf.length; i++) {
        if (buf[i] === 0x61 && buf[i + 1] === 0x76 && buf[i + 2] === 0x63 && buf[i + 3] === 0x43) {
          // `avcC`: [version=1, profile, compat, level]
          const hex = (n: number) => n.toString(16).toUpperCase().padStart(2, "0");
          avcCodec = `avc1.${hex(buf[i + 5])}${hex(buf[i + 6])}${hex(buf[i + 7])}`;
        } else if (buf[i] === 0x6d && buf[i + 1] === 0x70 && buf[i + 2] === 0x34 && buf[i + 3] === 0x61) {
          hasMp4a = true;
        }
      }
      if (avcCodec) {
        const exact = hasMp4a
          ? `video/mp4; codecs="${avcCodec}, mp4a.40.2"`
          : `video/mp4; codecs="${avcCodec}"`;
        if (MSCtor.isTypeSupported(exact)) return exact;
      }
      return fallbackMime;
    };

    const ms = new MSCtor();
    const objUrl = URL.createObjectURL(ms);
    video.src = objUrl;
    let ws: WebSocket | null = null;
    let reconnectTimer = 0;
    let closed = false;
    let attempt = 0;

    const tryPlay = () => {
      if (!video || closed) return;
      if (video.paused && (video.readyState >= 2 || (video.readyState >= 1 && video.buffered.length > 0))) {
        video.play().catch((err) => {
          if (err && err.name === "NotAllowedError" && !video.muted) {
            // Browser blocked unmuted autoplay -> fall back cleanly to muted playback with visible hint
            video.muted = true;
            setAutoplayBlocked(true);
            video.play().catch(() => {});
          }
        });
      }
    };
    const onVideoReady = () => tryPlay();
    video.addEventListener("loadedmetadata", onVideoReady);
    video.addEventListener("canplay", onVideoReady);

    const onSourceOpen = () => {
      if (closed) return;
      let sb: SourceBuffer | null = null;
      const wsQState: WsFmp4QueueState = { queue: [], awaitingKf: false, droppedChunks: 0 };
      let appending = false;

      const pump = () => {
        if (closed || !sb || appending || sb.updating || wsQState.queue.length === 0 || ms.readyState !== "open") return;
        const next = wsQState.queue.shift()!;
        appending = true;
        try {
          sb.appendBuffer(next as unknown as BufferSource);
        } catch (err: any) {
          appending = false;
          if (err?.name === "QuotaExceededError" && video.buffered.length > 0 && !sb.updating) {
            try {
              const s0 = video.buffered.start(0);
              const target = Math.max(s0 + 0.5, video.currentTime - 1.0);
              if (target > s0) sb.remove(s0, target);
            } catch {
              // ignore
            }
          }
        }
      };

      const ensureSourceBuffer = (firstChunk: Uint8Array): boolean => {
        if (sb) return true;
        if (ms.readyState !== "open") return false;
        const chosenMime = extractMimeFromInit(firstChunk);
        try {
          sb = ms.addSourceBuffer(chosenMime);
          sb.mode = "segments";
        } catch {
          try {
            sb = ms.addSourceBuffer(fallbackMime);
            sb.mode = "segments";
          } catch {
            return false;
          }
        }
        sb.addEventListener("updateend", () => {
          appending = false;
          try {
            if (sb && !sb.updating && video.buffered.length > 0) {
              const lastIdx = video.buffered.length - 1;
              const end = video.buffered.end(lastIdx);
              const latestStart = video.buffered.start(lastIdx);
              const start = video.buffered.start(0);
              // Respect user's auto_soft_catchup toggle & active 0.5x slow-mo replay!
              // Before first keyframe decodes (readyState < 2), anchor at latestStart (IDR keyframe) instead of mid-GOP!
              if (video.currentTime < latestStart - 0.05) {
                if (video.readyState < 2) {
                  video.currentTime = Math.min(end, latestStart + 0.02);
                } else {
                  video.currentTime = Math.max(latestStart + 0.02, end - 1.2);
                }
                markSeekOrRateTransition(2500);
                if (slowMoReplayRef.current) {
                  slowMoReplayRef.current = false;
                  setSlowMoActive(false);
                  video.playbackRate = 1.0;
                }
              } else if (
                autoSoftCatchupRef.current &&
                !slowMoReplayRef.current &&
                video.readyState >= 2 &&
                end - video.currentTime > 8.5
              ) {
                video.currentTime = Math.max(latestStart + 0.02, end - 1.2);
                markSeekOrRateTransition(2500);
              }
              // Keep >= 9s tail buffer so 1-click 0.5x 6s Slow-Mo Replay works instantaneously!
              if (!slowMoReplayRef.current && end - start > 24 && video.currentTime - start > 15) {
                sb.remove(start, Math.max(start, video.currentTime - 9));
                return;
              }
            }
            tryPlay();
          } catch {
            // ignore
          }
          pump();
        });
        return true;
      };

      const openWs = () => {
        if (closed) return;
        const proto = window.location.protocol === "https:" ? "wss" : "ws";
        ws = new WebSocket(`${proto}://${window.location.host}/ws/stream/${encodeURIComponent(tile.channel_id)}/fmp4`);
        ws.binaryType = "arraybuffer";
        ws.onopen = () => {
          attempt = 0;
        };
        ws.onmessage = (ev) => {
          if (closed || !(ev.data instanceof ArrayBuffer)) return;
          const chunk = new Uint8Array(ev.data);
          if (chunk.length === 0) return;
          const isInitBox =
            chunk.length >= 8 &&
            ((chunk[4] === 0x66 && chunk[5] === 0x74 && chunk[6] === 0x79 && chunk[7] === 0x70) ||
              (chunk[4] === 0x6d && chunk[5] === 0x6f && chunk[6] === 0x6f && chunk[7] === 0x76));
          if (sb && isInitBox) {
            // Worker restarted with a fresh timeline (t=0) — rebuild MediaSource cleanly so stale
            // high-PTS buffered ranges never freeze video.currentTime into a false >5s stall!
            closed = true;
            try {
              ws?.close();
            } catch {
              // ignore
            }
            setReconnectEpoch((e) => e + 1);
            return;
          }
          if (!ensureSourceBuffer(chunk)) return;
          setMseActive(true);
          enqueueWsFmp4Chunk(wsQState, chunk, 64);
          pump();
        };
        ws.onerror = () => {
          try {
            ws?.close();
          } catch {
            // ignore
          }
        };
        ws.onclose = () => {
          if (closed) return;
          attempt += 1;
          const delayMs = Math.min(8000, 1000 * Math.pow(2, Math.min(attempt - 1, 3)));
          reconnectTimer = window.setTimeout(openWs, delayMs);
        };
      };

      openWs();
    };

    ms.addEventListener("sourceopen", onSourceOpen);

    return () => {
      closed = true;
      window.clearTimeout(reconnectTimer);
      ms.removeEventListener("sourceopen", onSourceOpen);
      video.removeEventListener("loadedmetadata", onVideoReady);
      video.removeEventListener("canplay", onVideoReady);
      try {
        ws?.close();
      } catch {
        // ignore
      }
      try {
        video.pause();
        video.removeAttribute("src");
        video.load();
      } catch {
        // ignore
      }
      URL.revokeObjectURL(objUrl);
    };
  }, [isLive, tile.worker.running, tile.worker.restarts, tile.active_stream_url, tile.channel_id, reconnectEpoch]);

  // Track tile viewport visibility so scrolled-off-screen tiles NEVER trigger false playback shedding!
  useEffect(() => {
    const el = videoBoxRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        const nextVis = Boolean(entries[0]?.isIntersecting);
        const prevVis = tileVisibleRef.current;
        tileVisibleRef.current = nextVis;
        if (prevVis && !nextVis) {
          qualityPrevRef.current = null;
          frameDeltasRef.current = [];
          onReportClientLag(tile.channel_id, 0, {
            renderedFps: 0,
            droppedPct: 0,
            frameTimeP95Ms: 0,
            bufferSec: 0,
            stallCount: stallTrackerRef.current.stallCount,
            visible: false,
          });
        } else if (!prevVis && nextVis) {
          markSeekOrRateTransition(2500);
        }
      },
      { threshold: 0.05 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, [tile.channel_id, onReportClientLag, markSeekOrRateTransition]);

  // Snap to live edge when browser tab returns to foreground (with 2.5s health cooldown!)
  useEffect(() => {
    if (!isLive) return;
    const onVis = () => {
      if (document.hidden) {
        qualityPrevRef.current = null;
        frameDeltasRef.current = [];
        return;
      }
      markSeekOrRateTransition(2500);
      const v = videoRef.current;
      if (!v) return;
      const t = getSafeLiveEdgeTime(v, 0.85);
      if (t !== null) {
        try {
          v.currentTime = t;
          if (!slowMoReplayRef.current) v.playbackRate = 1.0;
          if (v.paused) v.play().catch(() => {});
        } catch {
          // ignore
        }
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [isLive, markSeekOrRateTransition]);

  // In-place live-edge seek on global Sync signal
  useEffect(() => {
    if (!syncSignal || !isLive) return;
    const v = videoRef.current;
    if (!v) return;
    const t = getSafeLiveEdgeTime(v, 0.85);
    if (t !== null) {
      try {
        markSeekOrRateTransition(2500);
        v.currentTime = t;
        if (!slowMoReplayRef.current) v.playbackRate = 1.0;
        if (v.paused) v.play().catch(() => {});
      } catch {
        // ignore
      }
    }
  }, [syncSignal, isLive, markSeekOrRateTransition]);

  // Sync <video> muted & multi-stream soft-limited volume strictly with per-tab local audio state
  useEffect(() => {
    const v = videoRef.current;
    if (v) {
      v.muted = muted;
      v.volume = Math.max(0.15, Math.min(1.0, audioVolume));
      if (!muted) {
        setAutoplayBlocked(false);
        if (v.paused && v.readyState >= 2) {
          v.play().catch(() => {
            v.muted = true;
            setAutoplayBlocked(true);
          });
        }
      }
    }
  }, [muted, audioVolume, isLive, mseActive]);

  // Reset playbackRate immediately if user disables auto_soft_catchup (without breaking active 0.5x replay)
  useEffect(() => {
    const v = videoRef.current;
    if (!settings.auto_soft_catchup && !slowMoReplayRef.current && v && v.playbackRate !== 1.0) {
      v.playbackRate = 1.0;
    }
  }, [settings.auto_soft_catchup]);

  // Collect real inter-frame render times (for P95 frame-time telemetry) via requestVideoFrameCallback
  useEffect(() => {
    if (!isLive || !mseActive) return;
    const v = videoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;
    if (!v || typeof v.requestVideoFrameCallback !== "function") return;
    let active = true;
    let lastNow = 0;
    let rvfcId = 0;
    const onFrame = (now: number) => {
      if (!active) return;
      if (lastNow > 0 && !document.hidden) {
        const dt = now - lastNow;
        if (dt > 1 && dt < 500) {
          const arr = frameDeltasRef.current;
          arr.push(dt);
          if (arr.length > 60) arr.shift();
        }
      }
      lastNow = now;
      rvfcId = v.requestVideoFrameCallback!(onFrame);
    };
    rvfcId = v.requestVideoFrameCallback(onFrame);
    return () => {
      active = false;
      if (rvfcId && typeof v.cancelVideoFrameCallback === "function") {
        v.cancelVideoFrameCallback(rvfcId);
      }
    };
  }, [isLive, mseActive]);

  const exitSlowMoReplay = useCallback(() => {
    slowMoReplayRef.current = false;
    setSlowMoActive(false);
    markSeekOrRateTransition(2500);
    const v = videoRef.current;
    if (v) {
      v.playbackRate = 1.0;
      const t = getSafeLiveEdgeTime(v, 0.85);
      if (t !== null) {
        try {
          v.currentTime = t;
        } catch {
          // ignore
        }
      }
      if (v.paused && v.readyState >= 2) v.play().catch(() => {});
    }
  }, [markSeekOrRateTransition]);

  const triggerSlowMoReplay = useCallback(() => {
    const v = videoRef.current;
    if (!v || !v.buffered || v.buffered.length === 0) return;
    const lastIdx = v.buffered.length - 1;
    const bStart = v.buffered.start(lastIdx);
    const bEnd = v.buffered.end(lastIdx);
    if (bEnd - bStart < 1.2) return;
    const targetStart = Math.max(bStart + 0.08, bEnd - 6.0);
    slowMoTargetEndRef.current = bEnd;
    slowMoReplayRef.current = true;
    setSlowMoActive(true);
    markSeekOrRateTransition(2500);
    try {
      v.currentTime = targetStart;
      v.playbackRate = 0.5;
      if (v.paused && v.readyState >= 2) v.play().catch(() => {});
    } catch {
      slowMoReplayRef.current = false;
      setSlowMoActive(false);
    }
  }, [markSeekOrRateTransition]);

  // Reset stall counter ONLY when switching stream/channel/reconnecting (NEVER on streamStalled state flips!)
  useEffect(() => {
    stallTrackerRef.current = {
      lastCt: -1,
      lastProgressMs: Date.now(),
      isStalled: false,
      stallCount: 0,
    };
    qualityPrevRef.current = null;
    frameDeltasRef.current = [];
    stuckMetaSinceRef.current = 0;
    setStreamStalled(false);
  }, [isLive, tile.channel_id, reconnectEpoch, tile.worker.restarts]);

  // Real frame-progress watchdog + true presented FPS / drop-rate / P95 monitor + gentle Soft-Catchup
  useEffect(() => {
    if (!isLive) return;
    const id = window.setInterval(() => {
      const v = videoRef.current;
      if (!v || v.buffered.length === 0) return;

      const now = Date.now();
      const ct = v.currentTime;
      const lastIdx = v.buffered.length - 1;
      const latestStart = v.buffered.start(lastIdx);
      const end = v.buffered.end(lastIdx);
      const lag = Math.max(0, end - ct);
      setClientLag(Number(lag.toFixed(2)));

      // 1. Isolate 0.5x slow-mo replay BEFORE reporting health metrics so it NEVER sheds other tiles!
      if (slowMoReplayRef.current) {
        qualityPrevRef.current = null;
        frameDeltasRef.current = [];
        onReportClientLag(tile.channel_id, lag, {
          renderedFps: 0,
          droppedPct: 0,
          frameTimeP95Ms: 0,
          bufferSec: Number(lag.toFixed(2)),
          stallCount: stallTrackerRef.current.stallCount,
          visible: false,
        });
        if (ct >= slowMoTargetEndRef.current - 0.15 || ct >= end - 0.35) {
          exitSlowMoReplay();
        }
        return;
      }

      // 1b. Self-heal MSE players stuck at HAVE_METADATA (readyState=1) / paused despite active buffer!
      if (mseActive && !document.hidden && tileVisibleRef.current && (v.readyState < 2 || v.paused)) {
        if (stuckMetaSinceRef.current === 0) {
          stuckMetaSinceRef.current = now;
        }
        const stuckMs = now - stuckMetaSinceRef.current;
        if (stuckMs >= 2000 && stuckMs < 7000) {
          try {
            if (v.currentTime < latestStart || v.currentTime >= end - 0.05) {
              v.currentTime = Math.min(end, latestStart + 0.02);
              markSeekOrRateTransition(2500);
            }
            if (v.paused) v.play().catch(() => {});
          } catch {
            // ignore
          }
        } else if (stuckMs >= 7000 && v.readyState < 2) {
          stuckMetaSinceRef.current = 0;
          setReconnectEpoch((e) => e + 1);
          return;
        }
      } else {
        stuckMetaSinceRef.current = 0;
      }

      // 2. Track stalls strictly via mutable ref (NEVER resets stallCount when streamStalled toggles!)
      const stRes = advanceStallState(stallTrackerRef.current, ct, now, {
        mseActive,
        hidden: document.hidden || !tileVisibleRef.current,
        paused: v.paused,
        slowMoActive: false,
      });
      if (stRes.changed) {
        setStreamStalled(stRes.stalled);
      }

      // 3. Measure true presented FPS (total - dropped) ONLY when visible, playing >=0.95x & outside seek cooldown!
      const reportable = shouldReportPlaybackHealth({
        slowMoActive: false,
        paused: v.paused,
        playbackRate: v.playbackRate,
        tileVisible: tileVisibleRef.current,
        documentHidden: document.hidden,
        nowMs: now,
        seekCooldownUntilMs: seekCooldownUntilRef.current,
      });

      let metrics: PlaybackMetrics | undefined;
      const q = typeof v.getVideoPlaybackQuality === "function" ? v.getVideoPlaybackQuality() : null;
      if (reportable && q) {
        const curSample = { ts: now, total: q.totalVideoFrames, dropped: q.droppedVideoFrames };
        const prev = qualityPrevRef.current;
        if (prev) {
          const computed = computePresentedPlaybackMetrics(
            prev,
            curSample,
            frameDeltasRef.current,
            lag,
            stRes.stallCount
          );
          if (computed) {
            metrics = computed;
            setPlaybackMetrics(computed);
          }
        }
        qualityPrevRef.current = curSample;
      } else {
        qualityPrevRef.current = null;
        frameDeltasRef.current = [];
        if (!tileVisibleRef.current || document.hidden || v.paused || v.playbackRate < 0.95) {
          metrics = {
            renderedFps: 0,
            droppedPct: 0,
            frameTimeP95Ms: 0,
            bufferSec: Number(lag.toFixed(2)),
            stallCount: stRes.stallCount,
            visible: false,
          };
        }
      }

      onReportClientLag(tile.channel_id, lag, metrics);

      // 4. Gentle soft-catchup (respects toggle; keeps healthy 1.2s cushion + marks post-seek cooldown!)
      if (settings.auto_soft_catchup) {
        if (lag > 8.5) {
          v.currentTime = Math.max(latestStart, end - 1.2);
          v.playbackRate = 1.0;
          markSeekOrRateTransition(2500);
        } else if (lag > 2.5) {
          v.playbackRate = 1.06;
        } else if (lag < 1.0 && v.playbackRate !== 1.0) {
          v.playbackRate = 1.0;
        }
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [isLive, mseActive, tile.channel_id, settings.auto_soft_catchup, onReportClientLag, exitSlowMoReplay, markSeekOrRateTransition]);

  const handleInstantSync = async () => {
    const v = videoRef.current;
    if (v) {
      const t = getSafeLiveEdgeTime(v, 0.85);
      if (t !== null) {
        markSeekOrRateTransition(2500);
        v.currentTime = t;
        v.playbackRate = 1.0;
      }
      if (v.paused && v.readyState >= 2) v.play().catch(() => {});
    }
    try {
      await api.resyncSlot(tile.channel_id);
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "同步失敗：", "Sync failed: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  // Compute rendered content box inside `object-contain` <video> (excluding black letterbox bars)
  const getVideoContentRect = useCallback(() => {
    const box = videoBoxRef.current;
    const v = videoRef.current;
    if (!box) return { ox: 0, oy: 0, vw: 1, vh: 1, bw: 1, bh: 1 };
    const r = box.getBoundingClientRect();
    const bw = Math.max(1, r.width);
    const bh = Math.max(1, r.height);
    const natW = v && v.videoWidth > 0 ? v.videoWidth : 16;
    const natH = v && v.videoHeight > 0 ? v.videoHeight : 9;
    const scale = Math.min(bw / natW, bh / natH);
    const vw = natW * scale;
    const vh = natH * scale;
    return { ox: (bw - vw) * 0.5, oy: (bh - vh) * 0.5, vw, vh, bw, bh };
  }, []);

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!calibratingMode || !videoBoxRef.current) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const r = videoBoxRef.current.getBoundingClientRect();
    const { ox, oy, vw, vh } = getVideoContentRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - r.left - ox) / vw));
    const ny = Math.max(0, Math.min(1, (e.clientY - r.top - oy) / vh));
    dragStartRef.current = { x: nx, y: ny };
    setDragRect([nx, ny, 0, 0]);
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!calibratingMode || !dragStartRef.current || !videoBoxRef.current) return;
    const r = videoBoxRef.current.getBoundingClientRect();
    const { ox, oy, vw, vh } = getVideoContentRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - r.left - ox) / vw));
    const ny = Math.max(0, Math.min(1, (e.clientY - r.top - oy) / vh));
    const s = dragStartRef.current;
    setDragRect([Math.min(s.x, nx), Math.min(s.y, ny), Math.abs(nx - s.x), Math.abs(ny - s.y)]);
  };
  const onPointerUp = async (e: React.PointerEvent<HTMLDivElement>) => {
    if (calibratingMode) {
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
    }
    if (!calibratingMode || !dragRect || dragRect[2] < 0.04 || dragRect[3] < 0.04) {
      dragStartRef.current = null;
      setDragRect(null);
      return;
    }
    const mode = calibratingMode;
    const box = dragRect.map((v) => Number(v.toFixed(3)));
    dragStartRef.current = null;
    setDragRect(null);
    setCalibratingMode(null);
    try {
      await api.updateRoi(
        tile.channel_id,
        mode === "webcam" ? box : tile.overlay.webcam_roi,
        mode === "dom" ? box : tile.overlay.dom_roi
      );
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "ROI 儲存失敗：", "Failed to save ROI: ")}${err?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  const handleResetRoi = async () => {
    try {
      await api.updateRoi(tile.channel_id, null, null, { clear_webcam_roi: true, clear_dom_roi: true });
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "重設 ROI 失敗：", "Failed to reset ROI: ")}${err?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  const handleManualOverride = async (direction: "LONG" | "SHORT" | "FLAT") => {
    setOverrideBusy(true);
    try {
      await api.manualOverrideSlot(tile.channel_id, {
        direction,
        clear_conflicts: true,
        note: bi(lang, "直播格手動更正", "Tile manual override"),
      });
    } catch (err: any) {
      onNotifyError?.(`${bi(lang, "手動覆核失敗：", "Manual override failed: ")}${err?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    } finally {
      setOverrideBusy(false);
    }
  };

  const handleVlmInspect = async () => {
    setVlmBusy(true);
    try {
      await api.vlmInspectSlot(tile.channel_id);
      setShowDetails(true);
    } catch (err: any) {
      onNotifyError?.(
        `${bi(lang, "VLM 識圖失敗：", "VLM inspect failed: ")}${
          err?.message || bi(lang, "請先在設定→AI引擎配置視覺模型", "Configure a vision model in Settings → AI Engine first")
        }`
      );
    } finally {
      setVlmBusy(false);
    }
  };

  // Letterbox-compensated preview pixel rect during ROI drag
  const dragPreviewStyle = (() => {
    if (!dragRect) return null;
    const { ox, oy, vw, vh } = getVideoContentRect();
    return {
      left: `${ox + dragRect[0] * vw}px`,
      top: `${oy + dragRect[1] * vh}px`,
      width: `${dragRect[2] * vw}px`,
      height: `${dragRect[3] * vh}px`,
    };
  })();

  const totalLag = tile.latency.total_lag_s;
  const isSimDrift = Boolean(tile.latency.is_simulated_drift);
  const localLagAlert = totalLag === null && clientLag >= settings.latency_alert_s;
  // Never raise red lag alerts while the user intentionally triggered 0.5x slow-mo replay!
  const isLagging = !slowMoActive && (tile.latency.state === "lagging" || localLagAlert);

  const sourceKindTag: "sim" | "replay" | "synthetic" | "live" | null =
    tile.is_sim_or_replay || tile.account_type === "sim"
      ? "sim"
      : tile.source_kind === "replay"
      ? "replay"
      : tile.source_kind === "synthetic"
      ? "synthetic"
      : tile.source_kind === "live"
      ? "live"
      : null;

  const sourceTag =
    sourceKindTag === "sim"
      ? "SIM"
      : sourceKindTag === "replay"
      ? bi(lang, "回放", "Replay")
      : sourceKindTag === "synthetic"
      ? bi(lang, "模擬", "Demo")
      : sourceKindTag === "live"
      ? bi(lang, "直播", "Live")
      : null;

  const evidenceLabel =
    tile.evidence_source === "matched"
      ? bi(lang, "兩者相符", "Matched")
      : tile.evidence_source === "ocr"
      ? bi(lang, "畫面顯示", "Screen OCR")
      : tile.evidence_source === "verbal"
      ? bi(lang, "自述持倉", "Verbal")
      : tile.evidence_source === "manual"
      ? bi(lang, "手動覆核", "Manual")
      : tile.evidence_source === "conflict"
      ? bi(lang, "！ 衝突", "! Conflict")
      : null;

  // Honest broadcast wall-clock (NEVER fabricate -2.0s when upstream clock is unknown!)
  const streamDateTimeText = (() => {
    if (!isLive) return bi(lang, "未開台", "Offline");
    if (!tile.latency.stream_wall_utc) return bi(lang, "上游未對時", "No Clock");
    const baseMs = Date.parse(tile.latency.stream_wall_utc) - clientLag * 1000;
    if (!Number.isFinite(baseMs)) return bi(lang, "對時中", "Syncing");
    try {
      return new Intl.DateTimeFormat("sv-SE", {
        timeZone: settings.target_timezone || detectBrowserTimezone() || "America/New_York",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }).format(new Date(baseMs));
    } catch {
      return bi(lang, "對時中", "Syncing");
    }
  })();

  const streamShortTimeText = (() => {
    const m = /\b(\d{2}:\d{2}:\d{2})$/.exec(streamDateTimeText);
    return m ? m[1] : streamDateTimeText;
  })();

  const dirColor =
    tile.direction === "LONG"
      ? "var(--up)"
      : tile.direction === "SHORT"
      ? "var(--down)"
      : tile.direction === "！"
      ? "var(--conflict)"
      : tile.direction_bias === "LONG"
      ? "var(--up)"
      : tile.direction_bias === "SHORT"
      ? "var(--down)"
      : "var(--muted)";

  const isCompact = tile.size_tier === "compact" && !isFocusedHero;

  const dirText =
    tile.direction === "LONG"
      ? bi(lang, "▲ 做多", "▲ LONG")
      : tile.direction === "SHORT"
      ? bi(lang, "▼ 做空", "▼ SHORT")
      : tile.direction === "！"
      ? isCompact
        ? bi(lang, "！待核", "! Check")
        : bi(lang, "！ 無法判定", "! Uncertain")
      : tile.direction_bias === "LONG"
      ? bi(lang, "△ 偏多", "△ Bull")
      : tile.direction_bias === "SHORT"
      ? bi(lang, "▽ 偏空", "▽ Bear")
      : bi(lang, "─ 觀望", "─ Flat");

  const bentoSpan =
    settings.layout_mode === "focus"
      ? isFocusedHero
        ? "col-span-12 lg:col-span-9 row-span-3"
        : "col-span-12 sm:col-span-6 lg:col-span-3"
      : settings.layout_mode === "bento"
      ? tile.size_tier === "hero"
        ? "col-span-12 lg:col-span-6 row-span-2"
        : tile.size_tier === "medium"
        ? "col-span-12 sm:col-span-6 lg:col-span-4"
        : "col-span-12 sm:col-span-6 lg:col-span-3"
      : "col-span-12 sm:col-span-6 lg:col-span-4 xl:col-span-3";

  const congColor =
    tile.congruence.level === "HIGH"
      ? "var(--up)"
      : tile.congruence.level === "MEDIUM"
      ? "var(--warn)"
      : tile.congruence.level === "LOW"
      ? "var(--down)"
      : "var(--conflict)";

  // Red outer border when in_trade_while_red (honors `red_overrides_green=false` dual-warning spec!)
  const tileBorderColor = highlighted
    ? "var(--accent)"
    : tile.in_trade_while_red && tile.status_light === "green"
    ? "var(--down)"
    : st.borderColor;

  const displayInstrument =
    tile.instrument === "！"
      ? "！"
      : tile.asset_class === "hk_stock" || tile.instrument.endsWith(".HK")
      ? fmtInstrumentPill(lang, tile.instrument, instrumentMeta?.zh_name, instrumentMeta?.name, "hk_stock")
      : tile.raw_contract && tile.raw_contract !== tile.instrument
      ? tile.raw_contract
      : tile.instrument;

  return (
    <article
      ref={setArticleRef}
      className={`${bentoSpan} @container relative flex flex-col overflow-hidden rounded-md border transition-shadow`}
      style={{
        background: "var(--paper)",
        borderColor: tileBorderColor,
        boxShadow: highlighted ? "0 0 0 2px var(--accent)" : undefined,
        contain: "layout paint style",
      }}
    >
      {/* Clean 32px Tile Header (strong host hierarchy, legible >=11px controls, overflow for secondary tools) */}
      <div
        className="flex h-8 items-center justify-between gap-1 border-b px-2 @[420px]:gap-1.5 @[420px]:px-2.5"
        style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
      >
        <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: st.dotColor }}
            title={stLabel}
          />
          <button
            type="button"
            onClick={() => onFocusTile(tile.channel_id)}
            className="min-w-[72px] flex-1 truncate text-left text-[12.5px] font-semibold tracking-tight hover:underline @[360px]:text-[13px]"
            style={{ color: "var(--ink)" }}
            title={`${tile.channel_name} · ${fmtSubs(tile.subscribers)} · ${tServerText(lang, tile.live_title) || ""}`}
          >
            {tile.active_host_name}
          </button>
          {!isCompact && (
            <span
              className="pp-mono hidden shrink-0 text-[11px] @[520px]:inline"
              style={{ color: "var(--muted)" }}
            >
              {fmtSubs(tile.subscribers)}
            </span>
          )}
          {sourceTag && (sourceKindTag === "sim" || !isCompact) && (
            <span
              className={`shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium leading-none ${
                sourceKindTag === "sim" ? "inline" : "hidden @[560px]:inline"
              }`}
              style={{
                background:
                  sourceKindTag === "sim"
                    ? "var(--conflict-bg)"
                    : sourceKindTag === "live"
                    ? "var(--up-bg)"
                    : "var(--warn-bg)",
                color:
                  sourceKindTag === "sim"
                    ? "var(--conflict)"
                    : sourceKindTag === "live"
                    ? "var(--up)"
                    : "var(--warn)",
              }}
              title={sourceKindTag === "sim" ? bi(lang, "模擬/練習帳戶或回放，不計入實盤共識", "SIM/practice or replay feed — excluded from live consensus") : undefined}
            >
              {sourceTag}
            </span>
          )}
          {!isCompact && tile.active_platform && (
            <span
              className="hidden shrink-0 text-[11px] font-medium uppercase @[560px]:inline"
              style={{ color: "var(--muted)" }}
            >
              {tile.active_platform === "youtube" ? "YT" : tile.active_platform === "x" ? "X" : tile.active_platform}
            </span>
          )}
          {!isCompact && isLive && (
            <span
              className="hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium leading-none @[600px]:inline"
              style={{
                background:
                  tile.cam_kind === "avatar_2d_vtuber" || tile.cam_kind === "static_logo"
                    ? "var(--warn-bg)"
                    : tile.overlay.face_detected || tile.cam_kind === "human_real"
                    ? "var(--up-bg)"
                    : "var(--paper)",
                color:
                  tile.cam_kind === "avatar_2d_vtuber" || tile.cam_kind === "static_logo"
                    ? "var(--warn)"
                    : tile.overlay.face_detected || tile.cam_kind === "human_real"
                    ? "var(--up)"
                    : "var(--muted)",
              }}
              title={
                tile.cam_kind === "avatar_2d_vtuber"
                  ? bi(lang, "2D/卡通/VTuber 皮套：自動停用臉部微表情，改以真人聲線韻律＋OCR核對", "2D/VTuber avatar: facial scoring auto-disabled, using human voice prosody + OCR")
                  : tile.cam_kind === "static_logo"
                  ? bi(lang, "靜態圖案/Logo：停用臉部追蹤，改以聲線＋OCR監察", "Static logo/image: face tracking disabled, using voice + OCR")
                  : tile.overlay.face_detected || tile.cam_kind === "human_real"
                  ? bi(lang, "已鎖定真實人臉鏡頭 (Face+Pose)", "Live human face cam locked (Face+Pose)")
                  : bi(lang, "尚未偵測人臉鏡頭", "No webcam face detected yet")
              }
            >
              {tile.cam_kind === "avatar_2d_vtuber"
                ? "VTuber"
                : tile.cam_kind === "static_logo"
                ? bi(lang, "靜態圖", "Static")
                : tile.overlay.face_detected || tile.cam_kind === "human_real"
                ? "CAM"
                : bi(lang, "無Cam", "NoCam")}
            </span>
          )}
          {!isCompact && ((tile.i_told_you_verified || 0) > 0 || (tile.i_told_you_unverified || 0) > 0) && (
            <span
              className="pp-mono hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold leading-none @[660px]:inline"
              style={{
                background: (tile.i_told_you_verified || 0) >= (tile.i_told_you_unverified || 0) ? "var(--up-bg)" : "var(--conflict-bg)",
                color: (tile.i_told_you_verified || 0) >= (tile.i_told_you_unverified || 0) ? "var(--up)" : "var(--conflict)",
              }}
              title={bi(
                lang,
                `"I Told You" 核實：實錘 ${tile.i_told_you_verified || 0} · 事後/改口 ${tile.i_told_you_unverified || 0}`,
                `"I Told You" Fact-Check: Verified ${tile.i_told_you_verified || 0} · Unverified/Post-hoc ${tile.i_told_you_unverified || 0}`
              )}
            >
              {bi(lang, "預言✓", "Calls✓")}{tile.i_told_you_verified || 0}
              {(tile.i_told_you_unverified || 0) > 0 ? `/${bi(lang, "！", "!")}${tile.i_told_you_unverified}` : ""}
            </span>
          )}
          {tile.in_trade_while_red && tile.status_light === "green" && (
            <span
              className="hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold leading-none @[440px]:inline"
              style={{ background: "var(--down-bg)", color: "var(--down)" }}
              title={bi(lang, "當日累計虧損但目前仍在持倉", "Red on the day while currently in an active trade")}
            >
              {isCompact ? bi(lang, "日負", "Red") : bi(lang, "當日負數", "Red Day")}
            </span>
          )}
          {isLive && tile.worker.degraded_level > 0 && (
            <span
              className="pp-mono hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold leading-none @[600px]:inline"
              style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
              title={bi(lang, `保護降載等級 L${tile.worker.degraded_level}`, `Protection degraded level L${tile.worker.degraded_level}`)}
            >
              L{tile.worker.degraded_level}
            </span>
          )}
        </div>

        {/* Per-Tile Primary Controls + Compact Overflow Menu */}
        <div className="flex shrink-0 items-center gap-0.5">
          {isLive && (
            <button
              type="button"
              onClick={handleInstantSync}
              className={`pp-mono flex h-[22px] items-center gap-1 rounded px-1.5 text-[11px] font-semibold ${
                isLagging ? "pp-lag-alert-btn" : ""
              }`}
              style={
                isLagging
                  ? undefined
                  : {
                      background: tile.latency.state === "warn" ? "var(--warn-bg)" : "var(--paper)",
                      color: tile.latency.state === "warn" ? "var(--warn)" : "var(--up)",
                      border: "1px solid var(--rule)",
                    }
              }
              title={
                totalLag !== null
                  ? bi(
                      lang,
                      `廣播時間 ${streamDateTimeText}${isSimDrift ? "（模擬漂移）" : ""} · 上游 ${tile.latency.upstream_lag_s?.toFixed(1)}s + 本機緩衝 ${clientLag.toFixed(1)}s`,
                      `Broadcast ${streamDateTimeText}${isSimDrift ? " (sim drift)" : ""} · Upstream ${tile.latency.upstream_lag_s?.toFixed(1)}s + Local buffer ${clientLag.toFixed(1)}s`
                    )
                  : bi(
                      lang,
                      `上游延遲未知 · 本機緩衝 ${clientLag.toFixed(1)}s（點擊跳轉最新緩衝）`,
                      `Upstream lag unknown · Local buffer ${clientLag.toFixed(1)}s (click to snap live edge)`
                    )
              }
            >
              <Zap className="h-3 w-3 shrink-0" />
              <span className="hidden @[340px]:inline">
                {totalLag !== null
                  ? `${totalLag.toFixed(1)}s${isSimDrift ? bi(lang, " 模", " sim") : ""}`
                  : `${bi(lang, "緩", "Buf ")}${clientLag.toFixed(1)}s`}
              </span>
            </button>
          )}

          <button
            type="button"
            onClick={() => onToggleMute(tile.channel_id)}
            aria-pressed={!muted}
            className="pp-icon-btn"
            title={
              muted
                ? bi(lang, "開啟此台聲音（本分頁獨立控制，靜音時 AI 仍持續聽寫）", "Unmute this stream (local tab only; AI still transcribes while muted)")
                : bi(lang, "靜音此台", "Mute this stream")
            }
          >
            {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
          </button>

          {showInlineSolo && (
            <button
              type="button"
              onClick={() => onSolo(tile.channel_id)}
              aria-pressed={isSolo}
              aria-label={isSolo ? bi(lang, "取消獨聽", "Exit Solo") : bi(lang, "獨聽此台", "Solo Audio")}
              className="pp-icon-btn"
              title={
                isSolo
                  ? bi(lang, "取消獨聽（全部靜音）", "Exit solo (mute all)")
                  : bi(lang, "獨聽此台 (Solo Audio，其餘靜音但 AI 仍聽全部 12 台)", "Solo audio (mute others; AI keeps transcribing all tiles)")
              }
            >
              <Headphones className="h-3.5 w-3.5" />
            </button>
          )}

          {isLive && (
            <>
              <button
                type="button"
                onClick={(e) => {
                  const nextVal = e.altKey || e.shiftKey ? null : !(tile.asr_active ?? true);
                  api
                    .setSlotModules(tile.channel_id, { asr_enabled: nextVal })
                    .catch((err) => onNotifyError?.(err?.message || bi(lang, "切換語音失敗", "Toggle ASR failed")));
                }}
                aria-pressed={tile.asr_active ?? true}
                className="flex h-[22px] items-center rounded border px-1 text-[11px] font-semibold leading-none transition-colors @[320px]:px-1.5"
                style={{
                  borderColor: (tile.asr_active ?? true) ? "var(--up)" : "var(--line)",
                  color: (tile.asr_active ?? true) ? "var(--up)" : "var(--muted)",
                  background: (tile.asr_active ?? true) ? "var(--up-bg)" : "transparent",
                  opacity: (tile.asr_active ?? true) ? 1 : 0.55,
                  textDecoration: (tile.asr_active ?? true) ? "none" : "line-through",
                }}
                title={bi(
                  lang,
                  `此台 Whisper 語音轉錄：${(tile.asr_active ?? true) ? "開啟中" : "已暫停"}${tile.asr_override !== null && tile.asr_override !== undefined ? "（單台覆寫）" : "（跟隨全局）"} · 點擊開關，Shift+點擊恢復全局`,
                  `Tile Whisper ASR: ${(tile.asr_active ?? true) ? "ON" : "PAUSED"}${tile.asr_override !== null && tile.asr_override !== undefined ? " (override)" : " (global)"} · Click to toggle, Shift+click to follow global`
                )}
              >
                ASR
              </button>
              <button
                type="button"
                onClick={(e) => {
                  const nextVal = e.altKey || e.shiftKey ? null : !(tile.ocr_active ?? true);
                  api
                    .setSlotModules(tile.channel_id, { ocr_enabled: nextVal })
                    .catch((err) => onNotifyError?.(err?.message || bi(lang, "切換 OCR 失敗", "Toggle OCR failed")));
                }}
                aria-pressed={tile.ocr_active ?? true}
                className="flex h-[22px] items-center rounded border px-1 text-[11px] font-semibold leading-none transition-colors @[320px]:px-1.5"
                style={{
                  borderColor: (tile.ocr_active ?? true) ? "var(--accent)" : "var(--line)",
                  color: (tile.ocr_active ?? true) ? "var(--accent)" : "var(--muted)",
                  background: (tile.ocr_active ?? true) ? "var(--selected)" : "transparent",
                  opacity: (tile.ocr_active ?? true) ? 1 : 0.55,
                  textDecoration: (tile.ocr_active ?? true) ? "none" : "line-through",
                }}
                title={bi(
                  lang,
                  `此台畫面倉位/PnL OCR：${(tile.ocr_active ?? true) ? "開啟中" : "已暫停"}${tile.ocr_override !== null && tile.ocr_override !== undefined ? "（單台覆寫）" : "（跟隨全局）"} · 點擊開關，Shift+點擊恢復全局`,
                  `Tile Screen OCR: ${(tile.ocr_active ?? true) ? "ON" : "PAUSED"}${tile.ocr_override !== null && tile.ocr_override !== undefined ? " (override)" : " (global)"} · Click to toggle, Shift+click to follow global`
                )}
              >
                OCR
              </button>
            </>
          )}

          <button
            type="button"
            onClick={() => api.toggleTileOverlay(tile.channel_id, !tile.overlay_enabled).catch((e) => onNotifyError?.(e.message))}
            aria-pressed={showOverlay}
            className="pp-icon-btn hidden @[380px]:inline-flex"
            title={bi(lang, "一鍵開/關此格 AI 追蹤評估疊加畫面", "Toggle AI tracking HUD overlay for this tile")}
          >
            {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          </button>

          {isLive && (
            <button
              type="button"
              onClick={() => setShowFaceScope((v) => !v)}
              aria-pressed={showFaceScope}
              className="pp-icon-btn hidden @[460px]:inline-flex"
              title={bi(lang, "開/關 3× 主播人臉放大鏡＋音高/改口聲學面板", "Toggle 3× Face-Cam Magnifier & Voice Pitch/Disfluency Scope")}
            >
              <ScanFace className="h-3.5 w-3.5" />
            </button>
          )}

          {isLive && (
            <button
              type="button"
              onClick={slowMoActive ? exitSlowMoReplay : triggerSlowMoReplay}
              aria-pressed={slowMoActive}
              className="pp-icon-btn hidden @[500px]:inline-flex"
              title={
                slowMoActive
                  ? bi(lang, "結束慢鏡並返回即時直播", "Exit 0.5× replay and return to live edge")
                  : bi(lang, "0.5× 慢鏡即時重播剛才 6 秒畫面（零磁碟錄影）", "0.5× slow-motion instant replay of last 6s MSE buffer")
              }
            >
              {slowMoActive ? <Radio className="h-3.5 w-3.5" /> : <RotateCcw className="h-3.5 w-3.5" />}
            </button>
          )}

          {/* Compact Tile Actions Overflow Menu (keeps tile header uncluttered while exposing ROI / Pin / Restart on all tile sizes) */}
          <div ref={tileMenuRef} className="relative">
            <button
              type="button"
              onClick={() => setTileMenuOpen((v) => !v)}
              aria-pressed={tileMenuOpen}
              aria-expanded={tileMenuOpen}
              aria-label={bi(lang, "更多直播格操作", "More tile actions")}
              className="pp-icon-btn"
              title={bi(lang, "更多操作（放大鏡、慢鏡、ROI 校準、釘選、重啟）", "More actions (Face Scope, Slow-Mo, ROI, Pin, Restart)")}
            >
              <MoreHorizontal className="h-3.5 w-3.5" />
            </button>

            {tileMenuOpen &&
              tileMenuLayout &&
              typeof document !== "undefined" &&
              createPortal(
                <div
                  ref={tileMenuPopupRef}
                  role="menu"
                  aria-label={bi(lang, "直播格操作選單", "Tile actions menu")}
                  className="fixed z-[60] flex w-48 flex-col gap-1 overflow-y-auto rounded-md border p-1.5 text-[12px]"
                  style={{
                    top: tileMenuLayout.top,
                    left: tileMenuLayout.left,
                    maxHeight: tileMenuLayout.maxHeight,
                    maxWidth: tileMenuLayout.maxWidth,
                    background: "var(--paper)",
                    borderColor: "var(--line)",
                    boxShadow: "var(--float)",
                  }}
                >
                  {!showInlineSolo && (
                    <button
                      type="button"
                      onClick={() => {
                        onSolo(tile.channel_id);
                        setTileMenuOpen(false);
                      }}
                      aria-pressed={isSolo}
                      className="pp-btn w-full justify-start"
                    >
                      <Headphones className="h-3.5 w-3.5" />
                      {isSolo ? bi(lang, "取消獨聽", "Exit Solo") : bi(lang, "獨聽此台", "Solo Audio")}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      api.toggleTileOverlay(tile.channel_id, !tile.overlay_enabled).catch((e) => onNotifyError?.(e.message));
                      setTileMenuOpen(false);
                    }}
                    aria-pressed={showOverlay}
                    className="pp-btn w-full justify-start"
                  >
                    {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                    {bi(lang, `追蹤疊加：${showOverlay ? "開" : "關"}`, `Tracking HUD: ${showOverlay ? "ON" : "OFF"}`)}
                  </button>
                  {isLive && (
                    <button
                      type="button"
                      onClick={() => {
                        setShowFaceScope((v) => !v);
                        setTileMenuOpen(false);
                      }}
                      aria-pressed={showFaceScope}
                      className="pp-btn w-full justify-start"
                    >
                      <ScanFace className="h-3.5 w-3.5" />
                      {bi(lang, "3× 人臉放大鏡", "3× Face Scope")}
                    </button>
                  )}
                  {isLive && (
                    <button
                      type="button"
                      onClick={() => {
                        if (slowMoActive) exitSlowMoReplay();
                        else triggerSlowMoReplay();
                        setTileMenuOpen(false);
                      }}
                      aria-pressed={slowMoActive}
                      className="pp-btn w-full justify-start"
                    >
                      {slowMoActive ? <Radio className="h-3.5 w-3.5" /> : <RotateCcw className="h-3.5 w-3.5" />}
                      {slowMoActive ? bi(lang, "返回即時直播", "Back to Live") : bi(lang, "0.5× 慢鏡重播 6s", "0.5× Replay 6s")}
                    </button>
                  )}
                  {isLive && (
                    <button
                      type="button"
                      onClick={() => {
                        setCalibratingMode((m) => (m === null ? "webcam" : m === "webcam" ? "dom" : null));
                        setTileMenuOpen(false);
                      }}
                      aria-pressed={calibratingMode !== null}
                      className="pp-btn w-full justify-start"
                    >
                      <Crosshair className="h-3.5 w-3.5" />
                      {bi(lang, "校準鏡頭 / DOM", "Calibrate ROI")}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      api.pinSlot(tile.channel_id, !tile.pinned).catch((e) => onNotifyError?.(e.message));
                      setTileMenuOpen(false);
                    }}
                    aria-pressed={tile.pinned}
                    className="pp-btn w-full justify-start"
                  >
                    <Pin className="h-3.5 w-3.5" />
                    {tile.pinned ? bi(lang, "取消置頂大框", "Unpin Hero") : bi(lang, "釘選置頂大框", "Pin to Hero")}
                  </button>
                  {isLive && (
                    <button
                      type="button"
                      onClick={() => {
                        api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message));
                        setTileMenuOpen(false);
                      }}
                      className="pp-btn w-full justify-start"
                      title={`PID ${tile.worker.pid || "-"} · ${tile.worker.rss_mb}MB`}
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      {bi(lang, "獨立重啟 Worker", "Restart Worker")}
                    </button>
                  )}
                </div>,
                document.body
              )}
          </div>
        </div>
      </div>

      {/* Main Video + 2D HUD Canvas */}
      <div
        ref={videoBoxRef}
        data-video-box="1"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        className={`relative w-full flex-1 bg-black ${
          isFocusedHero ? "min-h-[340px]" : tile.size_tier === "hero" ? "min-h-[250px]" : "min-h-[158px]"
        } ${calibratingMode ? "cursor-crosshair select-none" : ""}`}
      >
        {isLive ? (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted={muted}
              className="h-full w-full object-contain"
              style={{ transform: "translateZ(0)", willChange: "transform" }}
            />
            {!mseActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/85 text-xs text-neutral-300">
                <div className="mb-1.5 h-4 w-4 animate-spin rounded-full border-2 border-neutral-400 border-t-transparent" />
                <span>{bi(lang, "連接獨立隔離串流中...", "Connecting isolated stream...")}</span>
                {tile.worker.error && (
                  <span className="mt-1 max-w-[90%] truncate text-[11px] text-red-400">
                    {tServerText(lang, tile.worker.error)}
                  </span>
                )}
              </div>
            )}
            <TrackingOverlay2D tile={tile} lang={lang} enabled={showOverlay} videoRef={videoRef} />

            {/* Clean Broadcast Timecode + True Playback FPS Pill (avoids overlapping red lag strip on narrow tiles) */}
            <div className="pp-mono pointer-events-none absolute left-2 top-2 z-20 flex items-center gap-1.5 rounded bg-black/75 px-2 py-0.5 text-[11px] font-medium text-neutral-100 ring-1 ring-white/15">
              <span className="hidden @[500px]:inline">{streamDateTimeText}</span>
              <span className="@[500px]:hidden">{streamShortTimeText}</span>
              {slowMoActive ? (
                <span style={{ color: "#67e8f9" }}>0.5×</span>
              ) : totalLag !== null ? (
                <span
                  className={isLagging ? "hidden @[380px]:inline" : undefined}
                  style={{
                    color:
                      tile.latency.state === "lagging"
                        ? "#ff827a"
                        : tile.latency.state === "warn"
                        ? "#ffc267"
                        : "#56d79b",
                  }}
                >
                  -{totalLag.toFixed(1)}s{isSimDrift ? bi(lang, "(模)", "(sim)") : ""}
                </span>
              ) : (
                <span className={isLagging ? "hidden text-neutral-300 @[380px]:inline" : "text-neutral-300"}>
                  {bi(lang, `緩${clientLag.toFixed(1)}s`, `Buf ${clientLag.toFixed(1)}s`)}
                </span>
              )}
              {!slowMoActive && playbackMetrics && playbackMetrics.renderedFps > 0 && (
                <span
                  className={isLagging ? "hidden @[420px]:inline" : undefined}
                  style={{
                    color:
                      playbackMetrics.droppedPct >= 6 || playbackMetrics.renderedFps < 22
                        ? "#ff827a"
                        : playbackMetrics.droppedPct >= 2 || playbackMetrics.renderedFps < 27
                        ? "#ffc267"
                        : "#56d79b",
                  }}
                >
                  {playbackMetrics.renderedFps.toFixed(0)}fps
                  {playbackMetrics.droppedPct >= 1 ? ` · ${playbackMetrics.droppedPct.toFixed(0)}%d` : ""}
                </span>
              )}
            </div>

            {/* Active 0.5x Slow-Mo Instant Replay Banner */}
            {slowMoActive && (
              <div className="pp-mono absolute bottom-2 left-2 z-20 flex items-center gap-1.5 rounded bg-cyan-950/95 px-2.5 py-1 text-[11px] font-semibold text-cyan-100 ring-1 ring-cyan-400/60">
                <span>0.5× {bi(lang, "慢鏡回放中", "SLOW-MO REPLAY")} · -{clientLag.toFixed(1)}s</span>
                <button
                  type="button"
                  onClick={exitSlowMoReplay}
                  className="rounded bg-cyan-300 px-2 py-0.5 text-[11px] font-bold text-cyan-950 hover:bg-white"
                >
                  {bi(lang, "返回直播", "Back to Live")}
                </button>
              </div>
            )}

            {/* Frozen Frame / Stalled Video Watchdog Pill */}
            {streamStalled && !tile.worker.circuit_open && (
              <div className="absolute bottom-2 left-1/2 z-20 flex -translate-x-1/2 items-center gap-1.5 rounded bg-amber-900/95 px-2.5 py-1 text-[11.5px] font-semibold text-amber-100 ring-1 ring-amber-400/50">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>{bi(lang, "影格停滯 >5s", "Frame stalled >5s")}</span>
                <button
                  type="button"
                  onClick={() => setReconnectEpoch((e) => e + 1)}
                  className="rounded bg-white px-2 py-0.5 text-[11px] font-semibold text-amber-950"
                >
                  {bi(lang, "重連播放器", "Reconnect")}
                </button>
              </div>
            )}

            {/* Autoplay-Blocked Unmute Hint */}
            {autoplayBlocked && (
              <button
                type="button"
                onClick={() => {
                  const v = videoRef.current;
                  if (v) {
                    v.muted = false;
                    v.play().catch(() => {});
                  }
                  setAutoplayBlocked(false);
                }}
                className="absolute bottom-2 right-2 z-20 rounded bg-black/80 px-2.5 py-1 text-[11px] font-semibold text-white ring-1 ring-white/25"
              >
                {bi(lang, "瀏覽器限制自動出聲 · 點此解除靜音", "Browser blocked autoplay audio · Click to unmute")}
              </button>
            )}

            {/* Ad Break Pause Pill (Twitch/HLS stitched commercial detected) */}
            {tile.ad_break && (
              <div className="pointer-events-none absolute left-1/2 top-2 z-20 -translate-x-1/2 rounded bg-amber-900/90 px-2.5 py-0.5 text-[11px] font-semibold text-amber-100 ring-1 ring-amber-400/50">
                {bi(lang, "廣告插播中 · 暫停 AI 追蹤", "Ad break · AI tracking paused")}
              </div>
            )}

            {/* Lagging Alert Strip */}
            {isLagging && (
              <div className="absolute right-2 top-2 z-20 flex items-center gap-1.5 rounded bg-red-900/95 px-2 py-0.5 text-[11px] font-semibold text-white ring-1 ring-red-400/50">
                <AlertTriangle className="h-3 w-3 shrink-0" />
                <span>{bi(lang, "落後", "Lag")} {(totalLag ?? clientLag).toFixed(1)}s</span>
                <button
                  type="button"
                  onClick={handleInstantSync}
                  className="ml-0.5 rounded bg-white px-1.5 py-0.5 text-[11px] font-semibold text-red-900 hover:bg-neutral-100"
                >
                  {bi(lang, "追上", "Sync")}
                </button>
              </div>
            )}

            {/* Isolated Worker Circuit Breaker */}
            {tile.worker.circuit_open && (
              <div className="absolute inset-0 z-30 flex flex-col items-center justify-center gap-2 bg-black/90 p-3 text-center text-white">
                <AlertTriangle className="h-5 w-5 text-red-400" />
                <div className="text-[13px] font-semibold">
                  {bi(lang, "此台已觸發隔離保護（其餘頻道不受影響）", "Isolated worker faulted (other channels unaffected)")}
                </div>
                <div className="text-[11.5px] text-neutral-300">{tServerText(lang, tile.worker.error)}</div>
                <button
                  type="button"
                  onClick={() => api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message))}
                  className="pp-btn pp-btn-solid"
                >
                  {bi(lang, "獨立重啟此台", "Restart This Tile")}
                </button>
              </div>
            )}

            {/* ROI Calibration Guide */}
            {calibratingMode && (
              <div className="absolute inset-x-2 top-2 z-30 flex items-center justify-between gap-2 rounded bg-amber-700/95 px-2.5 py-1 text-[11.5px] font-semibold text-white">
                <span>
                  {bi(
                    lang,
                    `拖曳框選「${calibratingMode === "webcam" ? "主播人臉鏡頭 (Webcam)" : "下單面板 / DOM"}」（Esc 取消）`,
                    `Drag to select ${calibratingMode === "webcam" ? "Host Webcam" : "Order Panel / DOM"} (Esc to cancel)`
                  )}
                </span>
                <button
                  type="button"
                  onClick={() => setCalibratingMode(null)}
                  className="rounded bg-black/30 px-2 py-0.5 text-[11px]"
                >
                  {bi(lang, "取消", "Cancel")}
                </button>
              </div>
            )}
            {dragPreviewStyle && (
              <div
                className="pointer-events-none absolute z-30 border-2 border-amber-400 bg-amber-400/20"
                style={dragPreviewStyle}
              />
            )}
          </>
        ) : (
          <div
            className="flex h-full flex-col items-center justify-center gap-1.5 p-3 text-center"
            style={{ background: "var(--bg)" }}
          >
            <span
              className="rounded px-2.5 py-0.5 text-[12px] font-medium"
              style={{ background: "var(--bar)", color: "var(--muted)", border: "1px solid var(--rule)" }}
            >
              {bi(lang, "未開直播", "Offline")}
            </span>
            {tile.is_upcoming && tile.upcoming_countdown_s !== null ? (
              <div className="pp-mono text-[12px] font-semibold" style={{ color: "var(--accent)" }}>
                {bi(lang, `已建房 · 倒數 ${fmtCountdown(tile.upcoming_countdown_s, lang)}`, `Scheduled · Starts in ${fmtCountdown(tile.upcoming_countdown_s, lang)}`)}
              </div>
            ) : tile.schedule_next_local ? (
              <div className="pp-mono text-[11.5px]" style={{ color: "var(--soft)" }}>
                {bi(lang, "預計", "Est.")} {tile.schedule_next_local} ({tile.schedule_next_et})
              </div>
            ) : null}
            {tile.live_title && (
              <div className="max-w-[90%] truncate text-[11.5px]" style={{ color: "var(--muted)" }}>
                {tServerText(lang, tile.live_title)}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Structured Telemetry Footer (Clear 3-Tier Hierarchy: Position/P&L -> AI Observation -> Quote) */}
      <div
        className="flex flex-col gap-1.5 border-t px-2 py-2 text-[12px] @[360px]:px-2.5"
        style={{ background: "var(--paper)", borderColor: "var(--rule)" }}
      >
        {/* Tier 1: Primary Instrument, Direction, Size & P&L (flex-wrap prevents silent mid-digit P&L clipping on compact tiles) */}
        <div className="flex items-center justify-between gap-1 @[380px]:gap-2">
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-1 gap-y-1 @[360px]:gap-x-1.5 @[420px]:gap-x-2">
            <span
              className="pp-mono max-w-[116px] shrink-0 truncate rounded px-1.5 py-0.5 text-[12px] font-bold leading-none @[420px]:max-w-none"
              style={{
                background: tile.instrument === "！" ? "var(--conflict-bg)" : "var(--bar)",
                color: tile.instrument === "！" ? "var(--conflict)" : "var(--ink)",
                border: `1px solid ${tile.instrument === "！" ? "var(--conflict)" : "var(--rule)"}`,
              }}
              title={
                tile.raw_contract && tile.raw_contract !== tile.instrument
                  ? bi(lang, `原始合約 ${tile.raw_contract}（歸類 ${tile.instrument}）`, `Contract ${tile.raw_contract} (grouped as ${tile.instrument})`)
                  : instrumentMeta
                  ? bi(lang, `${instrumentMeta.canonical} · ${instrumentMeta.zh_name}`, `${instrumentMeta.canonical} · ${instrumentMeta.name}`)
                  : undefined
              }
            >
              {displayInstrument === "！" && lang === "en" ? "!" : displayInstrument}
            </span>
            <span className="shrink-0 whitespace-nowrap text-[12.5px] font-bold" style={{ color: dirColor }}>
              {dirText}
            </span>
            {!(tile.direction === "！" && tile.position_size === "！") && (
              <span
                className={
                  tile.position_size === "FLAT"
                    ? "pp-mono hidden shrink-0 whitespace-nowrap text-[12px] font-medium @[340px]:inline"
                    : "pp-mono shrink-0 whitespace-nowrap text-[12px] font-medium"
                }
                style={{ color: tile.position_size === "！" ? "var(--conflict)" : "var(--ink)" }}
              >
                {!isCompact && (
                  <span className="hidden text-[11px] font-normal @[360px]:inline" style={{ color: "var(--muted)" }}>
                    {bi(lang, "倉位 ", "Size ")}
                  </span>
                )}
                {tile.position_size === "！" && lang === "en" ? "!" : tile.position_size}
              </span>
            )}
            {tile.daily_pnl_text && (
              <span
                className="pp-mono shrink-0 whitespace-nowrap text-[12.5px] font-bold"
                style={{ color: pnlColor(tile.daily_pnl_text) }}
                title={bi(lang, "當日盈虧", "Daily P&L")}
              >
                {tile.daily_pnl_text}
              </span>
            )}
            {!isCompact && tile.unrealized_pnl_text && tile.unrealized_pnl_text !== tile.daily_pnl_text && (
              <span
                className="pp-mono hidden shrink-0 text-[11.5px] @[380px]:inline"
                style={{ color: pnlColor(tile.unrealized_pnl_text) }}
                title={bi(lang, "未實現浮動盈虧", "Unrealized open P&L")}
              >
                {bi(lang, "浮 ", "Open ")}{tile.unrealized_pnl_text}
              </span>
            )}
            {tile.positions &&
              Object.entries(tile.positions)
                .filter(([sym]) => sym !== tile.instrument)
                .slice(0, 2)
                .map(([sym, pos]) => (
                  <span
                    key={sym}
                    className="pp-mono hidden shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium leading-none @[440px]:inline"
                    style={{
                      background: pos.direction === "LONG" ? "var(--up-bg)" : "var(--down-bg)",
                      color: pos.direction === "LONG" ? "var(--up)" : "var(--down)",
                    }}
                    title={bi(lang, `同時持有第二品種 ${sym} ${pos.direction} ${pos.size}`, `Secondary position: ${sym} ${pos.direction} ${pos.size}`)}
                  >
                    +{sym} {pos.size}
                  </span>
                ))}
          </div>

          <button
            type="button"
            onClick={() => setShowDetails((v) => !v)}
            aria-expanded={showDetails}
            className="shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold leading-snug @[360px]:px-2"
            style={{ background: st.badgeBg, color: st.badgeColor }}
            title={bi(lang, "展開/收合追蹤依據、OCR 與手動更正", "Toggle tracking evidence, OCR & manual override")}
          >
            {tile.status === "IN_TRADE" && evidenceLabel ? evidenceLabel : stLabel}
          </button>
        </div>

        {/* Tier 2a: Key Chart Levels (Entry / SL / TP / Timeframe) */}
        {isLive && (tile.entry_price != null || tile.stop_loss != null || tile.take_profit != null || tile.chart_timeframe || tile.chart_visual_bias) && (
          <div className="pp-mono flex flex-wrap items-center gap-2 text-[11.5px]" style={{ color: "var(--soft)" }}>
            {tile.chart_timeframe && (
              <span className="rounded px-1.5 py-0.5 text-[11px] leading-none" style={{ background: "var(--bar)", border: "1px solid var(--rule)" }}>
                {tile.chart_timeframe}
              </span>
            )}
            {tile.entry_price != null && (
              <span className="font-semibold" style={{ color: "var(--ink)" }} title={bi(lang, "圖表進場價 Entry Price", "Chart Entry Price")}>
                @{tile.entry_price}
              </span>
            )}
            {tile.stop_loss != null && (
              <span style={{ color: "var(--down)" }} title={bi(lang, "止損 Stop Loss", "Stop Loss")}>
                SL {tile.stop_loss}
              </span>
            )}
            {tile.take_profit != null && (
              <span style={{ color: "var(--up)" }} title={bi(lang, "止盈 Take Profit", "Take Profit")}>
                TP {tile.take_profit}
              </span>
            )}
            {tile.entry_time_utc && (
              <span style={{ color: "var(--muted)" }} title={`${bi(lang, "進場時間 ", "Entry time ")}${tile.entry_time_utc}`}>
                {tile.entry_time_utc.slice(11, 19)}Z
              </span>
            )}
            {tile.chart_visual_bias && tile.status === "WATCHING" && (
              <span
                className="rounded px-1.5 py-0.5 text-[11px] leading-none"
                style={{
                  background: tile.chart_visual_bias === "LONG" ? "var(--up-bg)" : "var(--down-bg)",
                  color: tile.chart_visual_bias === "LONG" ? "var(--up)" : "var(--down)",
                }}
                title={bi(lang, "圖表 RR 框 / 視覺結構方向", "Chart RR box / visual bias")}
              >
                {bi(lang, "圖表", "Chart ")}{tile.chart_visual_bias === "LONG" ? bi(lang, "偏多", "Bull") : bi(lang, "偏空", "Bear")}
              </span>
            )}
          </div>
        )}

        {/* Tier 2b: Congruence & Action Observation */}
        {isLive && (
          <div className="flex items-center justify-between gap-2 text-[11.5px] leading-snug">
            <span
              className="truncate font-medium"
              style={{ color: congColor }}
              title={tile.congruence.evidence_chips.map((c) => tServerText(lang, c)).join(" · ")}
            >
              {tServerText(lang, tile.congruence.display_text)}
            </span>
            <span
              className="shrink-0 truncate font-medium"
              style={{
                color:
                  tile.action.state === "ORDER_CLICK"
                    ? "var(--conflict)"
                    : tile.action.state === "STALKING_ENTRY"
                    ? "var(--warn)"
                    : tile.action.state === "！"
                    ? "var(--conflict)"
                    : "var(--muted)",
              }}
              title={tile.action.signals.map((s) => tServerText(lang, s)).join(" · ")}
            >
              {tServerText(lang, tile.action.display_text)}
            </span>
          </div>
        )}

        {/* Tier 2c: Multi-Host Bar */}
        {isLive && tile.sub_hosts && tile.sub_hosts.length >= 2 && (
          <div className="flex flex-wrap items-center gap-1.5 border-t pt-1.5 text-[11px]" style={{ borderColor: "var(--rule)" }}>
            <span className="font-semibold" style={{ color: "var(--muted)" }}>
              {bi(lang, "同屏主持", "Hosts")} ({tile.sub_hosts.length})
            </span>
            {tile.sub_hosts.map((sh) => {
              const inPos = sh.direction === "LONG" || sh.direction === "SHORT";
              const posSym = sh.raw_contract || sh.instrument || "";
              const sizeShort =
                sh.position_size && sh.position_size !== "FLAT" && sh.position_size !== "LONG" && sh.position_size !== "SHORT"
                  ? sh.position_size
                  : sh.direction === "LONG"
                  ? "▲"
                  : sh.direction === "SHORT"
                  ? "▼"
                  : "";
              return (
                <span
                  key={sh.slot_id}
                  className="pp-mono inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px]"
                  style={{
                    background: inPos
                      ? sh.direction === "LONG"
                        ? "var(--up-bg)"
                        : "var(--down-bg)"
                      : sh.speaking
                      ? "var(--selected)"
                      : "var(--bg)",
                    color: inPos
                      ? sh.direction === "LONG"
                        ? "var(--up)"
                        : "var(--down)"
                      : sh.speaking
                      ? "var(--accent)"
                      : "var(--soft)",
                    border: `1px solid ${
                      inPos
                        ? sh.direction === "LONG"
                          ? "var(--up)"
                          : "var(--down)"
                        : sh.is_active_screen || sh.speaking
                        ? "var(--accent)"
                        : "var(--rule)"
                    }`,
                  }}
                  title={`${sh.label}${sh.is_active_screen ? bi(lang, " (主畫面)", " (Active Screen)") : ""} · ${sh.cam_kind}${
                    inPos ? ` · ${posSym} ${sh.direction}${sh.entry_price != null ? ` @${sh.entry_price}` : ""}` : sh.pnl_text ? ` · P&L ${sh.pnl_text}` : ""
                  }${sh.last_quote ? (lang === "en" ? ` · "${sh.last_quote}"` : ` · 「${sh.last_quote}」`) : ""}`}
                >
                  {sh.speaking && <span className="h-1.5 w-1.5 rounded-full" style={{ background: "var(--accent)" }} />}
                  <span className="font-semibold" style={{ color: "var(--ink)" }}>
                    {sh.label}
                  </span>
                  {sh.speaking && sh.speaker_source === "av_lipsync" && (sh.lip_sync_score ?? 0) >= 0.2 && (
                    <span
                      className="rounded px-1 text-[11px] font-semibold"
                      style={{ background: "var(--up-bg)", color: "var(--up)" }}
                      title={bi(lang, "影音唇同步驗證發言中", "Audio-Visual Lip-Sync Verified Speaker")}
                    >
                      AV {Math.round((sh.lip_sync_score ?? 0) * 100)}%
                    </span>
                  )}
                  {sh.speaking && sh.speaker_source === "voiceprint" && (
                    <span
                      className="rounded px-1 text-[11px] font-semibold"
                      style={{ background: "var(--selected)", color: "var(--accent)" }}
                      title={bi(lang, "聲紋識別發言中", "Voiceprint Matched Speaker")}
                    >
                      VP
                    </span>
                  )}
                  {sh.cam_kind === "avatar_2d_vtuber" && <span style={{ color: "var(--warn)" }}>VT</span>}
                  {inPos ? (
                    <span className="font-semibold" style={{ color: sh.direction === "LONG" ? "var(--up)" : "var(--down)" }}>
                      {posSym} {sizeShort}
                      {sh.entry_price != null ? ` @${sh.entry_price}` : ""}
                    </span>
                  ) : sh.pnl_text ? (
                    <span style={{ color: pnlColor(sh.pnl_text) }}>{sh.pnl_text}</span>
                  ) : null}
                </span>
              );
            })}
          </div>
        )}

        {/* Tier 3: Latest Host Utterance */}
        {isLive && tile.last_utterance && (
          <div
            className="truncate border-t pt-1.5 text-[12px] leading-snug"
            style={{ borderColor: "var(--rule)", color: "var(--soft)" }}
            title={lang === "en" ? tile.last_utterance.replace(/^\[旁白\/來賓\]/, "[Guest/VO]") : tile.last_utterance}
          >
            {lang === "en" ? tile.last_utterance.replace(/^\[旁白\/來賓\]/, "[Guest/VO]") : tile.last_utterance}
          </div>
        )}

        {isLive && (showFaceScope || (showDetails && tile.overlay.face_detected)) && (
          <FaceScopePanel
            tile={tile}
            lang={lang}
            videoRef={videoRef}
            playback={playbackMetrics}
            slowMoActive={slowMoActive}
            onTriggerSlowMo={triggerSlowMoReplay}
            onExitSlowMo={exitSlowMoReplay}
          />
        )}

        {showDetails && (
          <div
            className="mt-1 space-y-2 rounded-md border p-2.5 text-[12px] leading-relaxed"
            style={{ background: "var(--bg)", borderColor: "var(--line)", color: "var(--soft)" }}
          >
            {tile.conflicts.length > 0 && (
              <div
                className="rounded p-2"
                style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
              >
                <div className="font-semibold">
                  {bi(lang, "！ 系統偵測衝突（不猜測）：", "! Conflict detected (no guessing):")}
                </div>
                {tile.conflicts.map((c, i) => (
                  <div key={i}>
                    • [{c.field}] {tServerText(lang, c.reason)}
                  </div>
                ))}
              </div>
            )}
            <div>
              <span className="font-semibold" style={{ color: "var(--ink)" }}>
                {bi(lang, "臉部/聲學觀察：", "Face / Voice Signals: ")}
              </span>
              {tile.congruence.evidence_chips.map((c) => tServerText(lang, c)).join(" · ") || "—"}
            </div>
            <div>
              <span className="font-semibold" style={{ color: "var(--ink)" }}>
                {bi(lang, "動作依據：", "Action Evidence: ")}
              </span>
              {tile.action.signals.map((s) => tServerText(lang, s)).join(" · ") || "—"}
            </div>
            {((tile.overlay.facs_aus && tile.overlay.facs_aus.length > 0) ||
              (tile.overlay.motion_metrics && Object.keys(tile.overlay.motion_metrics).length > 0)) && (
              <div className="pp-mono flex flex-wrap items-center gap-2 text-[11.5px]">
                {tile.overlay.facs_aus && tile.overlay.facs_aus.length > 0 && (
                  <span
                    className="rounded px-1.5 py-0.5"
                    style={{ background: "var(--bar)", color: "var(--warn)", border: "1px solid var(--rule)" }}
                    title={bi(lang, "標準 FACS 臉部動作單元", "Standardized FACS Action Units")}
                  >
                    FACS {tile.overlay.facs_aus.join(" · ")}
                  </span>
                )}
                {typeof tile.overlay.motion_metrics?.lean_pct === "number" && (
                  <span style={{ color: "var(--soft)" }}>
                    {bi(lang, "前傾", "Lean")} {tile.overlay.motion_metrics.lean_pct > 0 ? "+" : ""}
                    {Math.round(tile.overlay.motion_metrics.lean_pct)}%
                  </span>
                )}
                {typeof tile.overlay.motion_metrics?.wrist_speed === "number" &&
                  tile.overlay.motion_metrics.wrist_speed > 0.01 && (
                    <span style={{ color: "var(--soft)" }}>
                      {bi(lang, "手腕速率", "Wrist")} {tile.overlay.motion_metrics.wrist_speed.toFixed(2)}
                    </span>
                  )}
                {tile.overlay.motion_metrics?.recoil_back && (
                  <span className="font-semibold" style={{ color: "var(--conflict)" }}>
                    {bi(lang, "後仰退縮", "RECOIL")}
                  </span>
                )}
                {tile.overlay.motion_metrics?.hands_up && (
                  <span className="font-semibold" style={{ color: "var(--conflict)" }}>
                    {bi(lang, "雙手舉高", "HANDS UP")}
                  </span>
                )}
                {tile.overlay.motion_metrics?.hand_gesture && !tile.overlay.motion_metrics.hands_up && (
                  <span style={{ color: "var(--accent)" }}>
                    {tile.overlay.motion_metrics.hand_gesture.replace("_", " ").toUpperCase()}
                  </span>
                )}
              </div>
            )}
            {tile.overlay.ocr_snippet && (
              <div className="pp-mono truncate text-[11.5px]" title={tile.overlay.ocr_snippet}>
                {bi(lang, "OCR 原文：", "OCR Snippet: ")}{tile.overlay.ocr_snippet}
              </div>
            )}
            {tile.vlm_last_summary && (
              <div
                className="rounded border px-2 py-1.5 text-[11.5px]"
                style={{ background: "var(--paper)", borderColor: "var(--rule)", color: "var(--ink)" }}
              >
                <span className="font-semibold" style={{ color: "var(--accent)" }}>
                  {bi(lang, "VLM 識圖：", "VLM Inspect: ")}
                </span>
                {tServerText(lang, tile.vlm_last_summary)}
              </div>
            )}

            {/* 1-Click Live Manual Override + Cam Kind Override */}
            {isLive && (
              <div className="flex flex-wrap items-center gap-1.5 border-t pt-2" style={{ borderColor: "var(--rule)" }}>
                <span className="text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
                  {bi(lang, "鏡頭模式：", "Cam Mode:")}
                </span>
                {(
                  [
                    ["auto", bi(lang, "自動", "Auto")],
                    ["human_real", bi(lang, "真人", "Human")],
                    ["avatar_2d_vtuber", bi(lang, "VTuber皮套", "VTuber")],
                    ["static_logo", bi(lang, "靜態圖", "Static")],
                    ["no_cam", bi(lang, "無Cam", "No Cam")],
                  ] as const
                ).map(([k, lbl]) => {
                  const active = (tile.cam_kind_override || "auto") === k;
                  return (
                    <button
                      key={k}
                      type="button"
                      aria-pressed={active}
                      onClick={() => api.setSlotCamKind(tile.channel_id, k).catch((e) => onNotifyError?.(e.message))}
                      className="pp-btn h-[24px] px-2 text-[11px]"
                    >
                      {lbl}
                    </button>
                  );
                })}
              </div>
            )}

            {isLive && (
              <div className="flex flex-wrap items-center gap-1.5 border-t pt-2" style={{ borderColor: "var(--rule)" }}>
                <span className="text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
                  {bi(lang, "手動更正：", "Override:")}
                </span>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("LONG")}
                  className="pp-btn h-[24px] px-2 text-[11px]"
                  style={{ color: "var(--up)" }}
                >
                  {bi(lang, "標做多", "Set LONG")}
                </button>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("SHORT")}
                  className="pp-btn h-[24px] px-2 text-[11px]"
                  style={{ color: "var(--down)" }}
                >
                  {bi(lang, "標做空", "Set SHORT")}
                </button>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("FLAT")}
                  className="pp-btn h-[24px] px-2 text-[11px]"
                >
                  {bi(lang, "標空倉/清！", "Set FLAT / Clear !")}
                </button>
              </div>
            )}

            <div className="pp-mono flex flex-wrap items-center justify-between gap-2 border-t pt-2 text-[11px]" style={{ borderColor: "var(--rule)", color: "var(--muted)" }}>
              <span>
                PID {tile.worker.pid || "-"} · {tile.worker.rss_mb} MB · {tile.worker.cv_fps} fps
                {tile.ingest_engine && tile.ingest_engine !== "init"
                  ? ` · ${tile.ingest_engine === "pyav_copy" ? bi(lang, "PyAV零轉碼", "PyAV Copy") : tile.ingest_engine === "ffmpeg_fallback" ? "FFmpeg" : "Demo"}`
                  : ""}
                {tile.platform_detected && tile.platform_detected !== "unknown" ? ` · ${tile.platform_detected}` : ""}
              </span>
              <span className="flex flex-wrap items-center gap-1.5">
                {isLive && (
                  <button
                    type="button"
                    disabled={
                      vlmBusy ||
                      (settings.ai?.provider === "cli" &&
                        (settings.ai.cli_tool === "grok" || settings.ai.cli_tool === "llama-cli"))
                    }
                    onClick={handleVlmInspect}
                    className="pp-btn h-[24px] px-2 text-[11px]"
                    title={
                      settings.ai?.provider === "cli" &&
                      (settings.ai.cli_tool === "grok" || settings.ai.cli_tool === "llama-cli")
                        ? bi(lang, `${settings.ai.cli_tool} 僅支援文字，不支援圖表識圖`, `${settings.ai.cli_tool} is text-only and cannot inspect chart images`)
                        : bi(lang, "送出目前畫面給視覺 AI 模型深度識別進場價/SL/TP/手數", "Send current video frame to vision AI to read Entry / SL / TP / Size")
                    }
                  >
                    <Sparkles className="h-3 w-3" />
                    {vlmBusy ? bi(lang, "識圖中…", "Scanning…") : bi(lang, "AI識圖", "VLM Scan")}
                  </button>
                )}
                {isLive && (
                  <button
                    type="button"
                    onClick={() => setCalibratingMode((m) => (m === null ? "webcam" : m === "webcam" ? "dom" : null))}
                    className="pp-btn h-[24px] px-2 text-[11px]"
                  >
                    {bi(lang, "校準ROI", "ROI")}
                  </button>
                )}
                {isLive && (tile.overlay.webcam_roi || tile.overlay.dom_roi) && (
                  <button
                    type="button"
                    onClick={handleResetRoi}
                    className="pp-btn h-[24px] px-2 text-[11px]"
                  >
                    {bi(lang, "重設ROI", "Reset ROI")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => api.pinSlot(tile.channel_id, !tile.pinned).catch((e) => onNotifyError?.(e.message))}
                  className="pp-btn h-[24px] px-2 text-[11px]"
                >
                  {tile.pinned ? bi(lang, "取消釘選", "Unpin") : bi(lang, "釘選", "Pin")}
                </button>
                {isLive && (
                  <button
                    type="button"
                    onClick={() => api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message))}
                    className="pp-btn h-[24px] px-2 text-[11px]"
                  >
                    {bi(lang, "重啟", "Restart")}
                  </button>
                )}
              </span>
            </div>
          </div>
        )}
      </div>
    </article>
  );
};

export const TraderTile = memo(TraderTileInner);
