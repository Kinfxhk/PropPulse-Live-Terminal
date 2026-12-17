import React, { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Crosshair,
  Eye,
  EyeOff,
  Headphones,
  Pin,
  RefreshCw,
  Sparkles,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { api, fmtCountdown, fmtSubs } from "../api";
import type { TileState, UserSettings } from "../types";
import { TrackingOverlay2D } from "./TrackingOverlay2D";

interface Props {
  tile: TileState;
  settings: UserSettings;
  muted: boolean;
  isSolo: boolean;
  audioVolume?: number;
  highlighted?: boolean;
  isFocusedHero?: boolean;
  onToggleMute: (channelId: string) => void;
  onSolo: (channelId: string) => void;
  onReportClientLag: (channelId: string, lagSec: number) => void;
  onFocusTile: (channelId: string) => void;
  onNotifyError?: (msg: string) => void;
  syncSignal: number;
  registerTileEl: (channelId: string, el: HTMLDivElement | null) => void;
}

const LIGHT_META: Record<
  string,
  { dotColor: string; borderColor: string; badgeBg: string; badgeColor: string; label: string }
> = {
  green: {
    dotColor: "var(--up)",
    borderColor: "var(--up)",
    badgeBg: "var(--up-bg)",
    badgeColor: "var(--up)",
    label: "已進場",
  },
  yellow: {
    dotColor: "var(--warn)",
    borderColor: "var(--line)",
    badgeBg: "var(--warn-bg)",
    badgeColor: "var(--warn)",
    label: "觀望/未下單",
  },
  red: {
    dotColor: "var(--down)",
    borderColor: "var(--down)",
    badgeBg: "var(--down-bg)",
    badgeColor: "var(--down)",
    label: "當日虧損",
  },
  conflict: {
    dotColor: "var(--conflict)",
    borderColor: "var(--conflict)",
    badgeBg: "var(--conflict-bg)",
    badgeColor: "var(--conflict)",
    label: "！ 衝突待核",
  },
  grey: {
    dotColor: "var(--off)",
    borderColor: "var(--line)",
    badgeBg: "var(--bar)",
    badgeColor: "var(--muted)",
    label: "未開直播",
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
  settings,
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
  const [overrideBusy, setOverrideBusy] = useState(false);
  const [vlmBusy, setVlmBusy] = useState(false);

  const lastProgressRef = useRef<{ ct: number; ts: number }>({ ct: -1, ts: Date.now() });

  const isLive = tile.is_live || tile.is_replay_test;
  const showOverlay = settings.global_overlay_enabled && tile.overlay_enabled && isLive;
  const st = LIGHT_META[tile.status_light] || LIGHT_META.grey;

  // Cancel ROI calibration cleanly on Escape
  useEffect(() => {
    if (!calibratingMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setCalibratingMode(null);
        setDragRect(null);
        dragStartRef.current = null;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [calibratingMode]);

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
      if (video.paused && video.readyState >= 2) {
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

    const onSourceOpen = () => {
      if (closed) return;
      let sb: SourceBuffer | null = null;
      const queue: Uint8Array[] = [];
      let appending = false;

      const pump = () => {
        if (closed || !sb || appending || sb.updating || queue.length === 0 || ms.readyState !== "open") return;
        const next = queue.shift()!;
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
              if (video.currentTime < latestStart - 0.05 || end - video.currentTime > 3.5) {
                video.currentTime = Math.max(latestStart, end - 0.15);
              }
              if (end - start > 14 && video.currentTime - start > 8) {
                sb.remove(start, Math.max(start, video.currentTime - 3));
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
          if (!ensureSourceBuffer(chunk)) return;
          if (chunk.length === 0) return;
          setMseActive(true);
          setStreamStalled(false);
          if (queue.length > 64) {
            // Preserve index 0 if it is the ftyp/moov init segment; drop oldest excess media fragment
            const first = queue[0];
            const isInit = first && first.length >= 8 && first[4] === 0x66 && first[5] === 0x74 && first[6] === 0x79 && first[7] === 0x70;
            queue.splice(isInit ? 1 : 0, 1);
          }
          queue.push(chunk);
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

  // Snap to live edge when browser tab returns to foreground
  useEffect(() => {
    if (!isLive) return;
    const onVis = () => {
      if (document.hidden) return;
      const v = videoRef.current;
      if (!v) return;
      const t = getSafeLiveEdgeTime(v, 0.12);
      if (t !== null) {
        try {
          v.currentTime = t;
          v.playbackRate = 1.0;
          if (v.paused) v.play().catch(() => {});
        } catch {
          // ignore
        }
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [isLive]);

  // In-place live-edge seek on global Sync signal
  useEffect(() => {
    if (!syncSignal || !isLive) return;
    const v = videoRef.current;
    if (!v) return;
    const t = getSafeLiveEdgeTime(v, 0.12);
    if (t !== null) {
      try {
        v.currentTime = t;
        v.playbackRate = 1.0;
        if (v.paused) v.play().catch(() => {});
      } catch {
        // ignore
      }
    }
  }, [syncSignal, isLive]);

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

  // Reset playbackRate immediately if user disables auto_soft_catchup
  useEffect(() => {
    const v = videoRef.current;
    if (!settings.auto_soft_catchup && v && v.playbackRate !== 1.0) {
      v.playbackRate = 1.0;
    }
  }, [settings.auto_soft_catchup]);

  // Real frame-progress watchdog + client MSE buffer lag + Level 1 Auto Soft-Catchup
  useEffect(() => {
    if (!isLive) return;
    lastProgressRef.current = { ct: -1, ts: Date.now() };
    const id = window.setInterval(() => {
      const v = videoRef.current;
      if (!v || v.buffered.length === 0) return;

      const now = Date.now();
      const ct = v.currentTime;
      if (Math.abs(ct - lastProgressRef.current.ct) > 0.04) {
        lastProgressRef.current = { ct, ts: now };
        setStreamStalled(false);
      } else if (!document.hidden && mseActive && now - lastProgressRef.current.ts > 5500) {
        setStreamStalled(true);
      }

      const lastIdx = v.buffered.length - 1;
      const latestStart = v.buffered.start(lastIdx);
      const end = v.buffered.end(lastIdx);
      const lag = Math.max(0, end - ct);
      setClientLag(Number(lag.toFixed(2)));
      onReportClientLag(tile.channel_id, lag);

      if (settings.auto_soft_catchup) {
        if (lag > 4.5) {
          v.currentTime = Math.max(latestStart, end - 0.15);
          v.playbackRate = 1.0;
        } else if (lag > 1.5) {
          v.playbackRate = 1.25;
        } else if (lag < 0.4 && v.playbackRate !== 1.0) {
          v.playbackRate = 1.0;
        }
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [isLive, mseActive, tile.channel_id, settings.auto_soft_catchup, onReportClientLag]);

  const handleInstantSync = async () => {
    const v = videoRef.current;
    if (v) {
      const t = getSafeLiveEdgeTime(v, 0.12);
      if (t !== null) {
        v.currentTime = t;
        v.playbackRate = 1.0;
      }
      if (v.paused && v.readyState >= 2) v.play().catch(() => {});
    }
    try {
      await api.resyncSlot(tile.channel_id);
    } catch (e: any) {
      onNotifyError?.(`同步失敗：${e?.message || "未知錯誤"}`);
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
      onNotifyError?.(`ROI 儲存失敗：${err?.message || "未知錯誤"}`);
    }
  };

  const handleResetRoi = async () => {
    try {
      await api.updateRoi(tile.channel_id, null, null, { clear_webcam_roi: true, clear_dom_roi: true });
    } catch (err: any) {
      onNotifyError?.(`重設 ROI 失敗：${err?.message || "未知錯誤"}`);
    }
  };

  const handleManualOverride = async (direction: "LONG" | "SHORT" | "FLAT") => {
    setOverrideBusy(true);
    try {
      await api.manualOverrideSlot(tile.channel_id, {
        direction,
        clear_conflicts: true,
        note: "直播格手動更正",
      });
    } catch (err: any) {
      onNotifyError?.(`手動覆核失敗：${err?.message || "未知錯誤"}`);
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
      onNotifyError?.(`VLM 識圖失敗：${err?.message || "請先在設定→AI引擎配置視覺模型"}`);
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
  const isLagging = tile.latency.state === "lagging" || localLagAlert;

  const sourceTag =
    tile.is_sim_or_replay || tile.account_type === "sim"
      ? "SIM"
      : tile.source_kind === "replay"
      ? "回放"
      : tile.source_kind === "synthetic"
      ? "模擬"
      : tile.source_kind === "live"
      ? "直播"
      : null;

  const evidenceLabel =
    tile.evidence_source === "matched"
      ? "兩者相符"
      : tile.evidence_source === "ocr"
      ? "畫面顯示"
      : tile.evidence_source === "verbal"
      ? "自述持倉"
      : tile.evidence_source === "manual"
      ? "手動覆核"
      : tile.evidence_source === "conflict"
      ? "！ 衝突"
      : null;

  // Honest broadcast wall-clock (NEVER fabricate -2.0s when upstream clock is unknown!)
  const streamDateTimeText = (() => {
    if (!isLive) return "未開台";
    if (!tile.latency.stream_wall_utc) return "上游未對時";
    const baseMs = Date.parse(tile.latency.stream_wall_utc) - clientLag * 1000;
    if (!Number.isFinite(baseMs)) return "對時中";
    try {
      return new Intl.DateTimeFormat("sv-SE", {
        timeZone: settings.target_timezone || "Asia/Hong_Kong",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }).format(new Date(baseMs));
    } catch {
      return "對時中";
    }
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
      ? "▲ 做多"
      : tile.direction === "SHORT"
      ? "▼ 做空"
      : tile.direction === "！"
      ? isCompact
        ? "！待核"
        : "！ 無法判定"
      : tile.direction_bias === "LONG"
      ? "△ 偏多"
      : tile.direction_bias === "SHORT"
      ? "▽ 偏空"
      : "─ 觀望";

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
      : tile.raw_contract && tile.raw_contract !== tile.instrument
      ? tile.raw_contract
      : tile.instrument;

  return (
    <article
      ref={(el) => registerTileEl(tile.channel_id, el as HTMLDivElement | null)}
      className={`${bentoSpan} relative flex flex-col overflow-hidden rounded-md border transition-shadow`}
      style={{
        background: "var(--paper)",
        borderColor: tileBorderColor,
        boxShadow: highlighted ? "0 0 0 2px var(--accent)" : undefined,
      }}
    >
      {/* Ultra-Tight 28px Tile Header */}
      <div
        className="flex h-7 items-center justify-between gap-1 overflow-hidden border-b px-2"
        style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
      >
        <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: st.dotColor }}
            title={st.label}
          />
          <button
            type="button"
            onClick={() => onFocusTile(tile.channel_id)}
            className="min-w-0 truncate text-left text-[11.5px] font-semibold hover:underline"
            style={{ color: "var(--ink)" }}
            title={`${tile.channel_name} · ${fmtSubs(tile.subscribers)} · ${tile.live_title || ""}`}
          >
            {tile.active_host_name}
          </button>
          {!isCompact && (
            <span
              className="pp-mono shrink-0 rounded px-1 py-px text-[10px]"
              style={{ background: "var(--paper)", color: "var(--soft)", border: "1px solid var(--rule)" }}
            >
              {fmtSubs(tile.subscribers)}
            </span>
          )}
          {sourceTag && (sourceTag === "SIM" || !isCompact) && (
            <span
              className="shrink-0 rounded px-1 py-px text-[9.5px] font-semibold"
              style={{
                background:
                  sourceTag === "SIM"
                    ? "var(--conflict-bg)"
                    : sourceTag === "直播"
                    ? "var(--up-bg)"
                    : "var(--warn-bg)",
                color:
                  sourceTag === "SIM"
                    ? "var(--conflict)"
                    : sourceTag === "直播"
                    ? "var(--up)"
                    : "var(--warn)",
              }}
              title={sourceTag === "SIM" ? "模擬/練習帳戶或回放，不計入實盤共識" : undefined}
            >
              {sourceTag}
            </span>
          )}
          {!isCompact && tile.active_platform && (
            <span
              className="hidden shrink-0 text-[9.5px] font-medium uppercase sm:inline"
              style={{ color: "var(--muted)" }}
            >
              {tile.active_platform === "youtube" ? "YT" : tile.active_platform}
            </span>
          )}
          {!isCompact && isLive && (
            <span
              className="hidden shrink-0 rounded px-1 py-px text-[9.5px] font-semibold sm:inline"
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
                  ? "2D/卡通/VTuber 皮套：自動停用臉部微表情，改以真人聲線韻律＋OCR核對"
                  : tile.cam_kind === "static_logo"
                  ? "靜態圖案/Logo：停用臉部追蹤，改以聲線＋OCR監察"
                  : tile.overlay.face_detected || tile.cam_kind === "human_real"
                  ? "已鎖定真實人臉鏡頭 (Face+Pose)"
                  : "尚未偵測人臉鏡頭"
              }
            >
              {tile.cam_kind === "avatar_2d_vtuber"
                ? "VTuber"
                : tile.cam_kind === "static_logo"
                ? "靜態圖"
                : tile.overlay.face_detected || tile.cam_kind === "human_real"
                ? "CAM"
                : "無Cam"}
            </span>
          )}
          {!isCompact && ((tile.i_told_you_verified || 0) > 0 || (tile.i_told_you_unverified || 0) > 0) && (
            <span
              className="pp-mono hidden shrink-0 rounded px-1 py-px text-[9.5px] font-semibold sm:inline"
              style={{
                background: (tile.i_told_you_verified || 0) >= (tile.i_told_you_unverified || 0) ? "var(--up-bg)" : "var(--conflict-bg)",
                color: (tile.i_told_you_verified || 0) >= (tile.i_told_you_unverified || 0) ? "var(--up)" : "var(--conflict)",
              }}
              title={`"I Told You" 核實：實錘 ${tile.i_told_you_verified || 0} · 事後/改口 ${tile.i_told_you_unverified || 0}`}
            >
              預言✓{tile.i_told_you_verified || 0}
              {(tile.i_told_you_unverified || 0) > 0 ? `/！${tile.i_told_you_unverified}` : ""}
            </span>
          )}
          {tile.in_trade_while_red && tile.status_light === "green" && (
            <span
              className="shrink-0 rounded px-1 py-px text-[9.5px] font-semibold"
              style={{ background: "var(--down-bg)", color: "var(--down)" }}
              title="當日累計虧損但目前仍在持倉"
            >
              {isCompact ? "日負" : "當日負數"}
            </span>
          )}
          {isLive && tile.worker.degraded_level > 0 && (
            <span
              className="pp-mono shrink-0 rounded px-1 py-px text-[9px] font-semibold"
              style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
              title={`記憶體保護降載等級 L${tile.worker.degraded_level}`}
            >
              L{tile.worker.degraded_level}
            </span>
          )}
        </div>

        {/* Per-Tile Controls */}
        <div className="flex shrink-0 items-center gap-0.5">
          {isLive && (
            <button
              type="button"
              onClick={handleInstantSync}
              className={`pp-mono flex h-[20px] items-center gap-0.5 rounded px-1 text-[10px] font-semibold ${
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
                  ? `廣播時間 ${streamDateTimeText}${isSimDrift ? "（模擬漂移）" : ""} · 上游 ${tile.latency.upstream_lag_s?.toFixed(1)}s + 本機緩衝 ${clientLag.toFixed(1)}s`
                  : `上游延遲未知 · 本機緩衝 ${clientLag.toFixed(1)}s（點擊跳轉最新緩衝）`
              }
            >
              <Zap className="h-2.5 w-2.5 shrink-0" />
              <span>
                {totalLag !== null ? `${totalLag.toFixed(1)}s${isSimDrift ? "模" : ""}` : `緩${clientLag.toFixed(1)}s`}
              </span>
            </button>
          )}

          <button
            type="button"
            onClick={() => onToggleMute(tile.channel_id)}
            aria-pressed={!muted}
            className="pp-icon-btn"
            title={muted ? "開啟此台聲音（本分頁獨立控制，靜音時 AI 仍持續聽寫）" : "靜音此台"}
          >
            {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
          </button>

          <button
            type="button"
            onClick={() => onSolo(tile.channel_id)}
            aria-pressed={isSolo}
            className="pp-icon-btn"
            title={isSolo ? "取消獨聽（全部靜音）" : "獨聽此台 (Solo Audio，其餘靜音但 AI 仍聽全部 12 台)"}
          >
            <Headphones className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => api.toggleTileOverlay(tile.channel_id, !tile.overlay_enabled).catch((e) => onNotifyError?.(e.message))}
            aria-pressed={showOverlay}
            className="pp-icon-btn"
            title="一鍵開/關此格 AI 追蹤評估疊加畫面"
          >
            {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          </button>

          {!isCompact && isLive && (
            <button
              type="button"
              onClick={() => setCalibratingMode((m) => (m === null ? "webcam" : m === "webcam" ? "dom" : null))}
              aria-pressed={calibratingMode !== null}
              className="pp-icon-btn"
              title="手動拖曳校準鏡頭/DOM區域（Esc 取消）"
            >
              <Crosshair className="h-3.5 w-3.5" />
            </button>
          )}

          {!isCompact && (
            <button
              type="button"
              onClick={() => api.pinSlot(tile.channel_id, !tile.pinned).catch((e) => onNotifyError?.(e.message))}
              aria-pressed={tile.pinned}
              className="pp-icon-btn"
              title="釘選置頂大框"
            >
              <Pin className="h-3.5 w-3.5" />
            </button>
          )}

          {!isCompact && isLive && (
            <button
              type="button"
              onClick={() => api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message))}
              className="pp-icon-btn"
              title={`獨立重啟此格 Worker (PID ${tile.worker.pid || "-"} · ${tile.worker.rss_mb}MB)`}
            >
              <RefreshCw className="h-3 w-3" />
            </button>
          )}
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
            />
            {!mseActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/85 text-xs text-neutral-300">
                <div className="mb-1.5 h-4 w-4 animate-spin rounded-full border-2 border-neutral-400 border-t-transparent" />
                <span>連接獨立隔離串流中...</span>
                {tile.worker.error && (
                  <span className="mt-1 max-w-[90%] truncate text-[10px] text-red-400">{tile.worker.error}</span>
                )}
              </div>
            )}
            <TrackingOverlay2D tile={tile} enabled={showOverlay} videoRef={videoRef} />

            {/* Clean Broadcast Timecode Pill */}
            <div className="pp-mono pointer-events-none absolute left-1.5 top-1.5 z-20 flex items-center gap-1.5 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-neutral-100 ring-1 ring-white/15">
              <span>{streamDateTimeText}</span>
              {totalLag !== null ? (
                <span
                  style={{
                    color:
                      tile.latency.state === "lagging"
                        ? "#ff827a"
                        : tile.latency.state === "warn"
                        ? "#ffc267"
                        : "#56d79b",
                  }}
                >
                  -{totalLag.toFixed(1)}s{isSimDrift ? "(模擬)" : ""}
                </span>
              ) : (
                <span className="text-neutral-400">緩{clientLag.toFixed(1)}s·上游未知</span>
              )}
            </div>

            {/* Frozen Frame / Stalled Video Watchdog Pill */}
            {streamStalled && !tile.worker.circuit_open && (
              <div className="absolute bottom-2 left-1/2 z-20 flex -translate-x-1/2 items-center gap-1.5 rounded bg-amber-900/95 px-2.5 py-1 text-[10.5px] font-semibold text-amber-100 ring-1 ring-amber-400/50">
                <AlertTriangle className="h-3 w-3 shrink-0" />
                <span>影格停滯 &gt;5s</span>
                <button
                  type="button"
                  onClick={() => setReconnectEpoch((e) => e + 1)}
                  className="rounded bg-white px-1.5 py-px text-[10px] font-semibold text-amber-950"
                >
                  重連播放器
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
                className="absolute bottom-2 right-2 z-20 rounded bg-black/80 px-2 py-0.5 text-[10px] font-semibold text-white ring-1 ring-white/25"
              >
                瀏覽器限制自動出聲 · 點此解除靜音
              </button>
            )}

            {/* Ad Break Pause Pill (Twitch/HLS stitched commercial detected) */}
            {tile.ad_break && (
              <div className="pointer-events-none absolute left-1/2 top-1.5 z-20 -translate-x-1/2 rounded bg-amber-900/90 px-2 py-0.5 text-[10px] font-semibold text-amber-100 ring-1 ring-amber-400/50">
                廣告插播中 · 暫停 AI 追蹤
              </div>
            )}

            {/* Lagging Alert Strip */}
            {isLagging && (
              <div className="absolute right-1.5 top-1.5 z-20 flex items-center gap-1.5 rounded bg-red-900/95 px-2 py-0.5 text-[10.5px] font-semibold text-white ring-1 ring-red-400/50">
                <AlertTriangle className="h-3 w-3 shrink-0" />
                <span>落後 {(totalLag ?? clientLag).toFixed(1)}s</span>
                <button
                  type="button"
                  onClick={handleInstantSync}
                  className="ml-0.5 rounded bg-white px-1.5 py-px text-[10px] font-semibold text-red-900 hover:bg-neutral-100"
                >
                  追上
                </button>
              </div>
            )}

            {/* Isolated Worker Circuit Breaker */}
            {tile.worker.circuit_open && (
              <div className="absolute inset-0 z-30 flex flex-col items-center justify-center gap-2 bg-black/90 p-3 text-center text-white">
                <AlertTriangle className="h-5 w-5 text-red-400" />
                <div className="text-xs font-semibold">此台已觸發隔離保護（其餘頻道不受影響）</div>
                <div className="text-[10.5px] text-neutral-400">{tile.worker.error}</div>
                <button
                  type="button"
                  onClick={() => api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message))}
                  className="pp-btn pp-btn-solid"
                >
                  獨立重啟此台
                </button>
              </div>
            )}

            {/* ROI Calibration Guide */}
            {calibratingMode && (
              <div className="absolute inset-x-2 top-2 z-30 flex items-center justify-between gap-2 rounded bg-amber-700/95 px-2 py-1 text-[11px] font-semibold text-white">
                <span>
                  拖曳框選「{calibratingMode === "webcam" ? "主播人臉鏡頭 (Webcam)" : "下單面板 / DOM"}」（Esc 取消）
                </span>
                <button
                  type="button"
                  onClick={() => setCalibratingMode(null)}
                  className="rounded bg-black/30 px-1.5 py-px text-[10px]"
                >
                  取消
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
            className="flex h-full flex-col items-center justify-center gap-1 p-3 text-center"
            style={{ background: "var(--bg)" }}
          >
            <span
              className="rounded px-2 py-0.5 text-[11px] font-medium"
              style={{ background: "var(--bar)", color: "var(--muted)", border: "1px solid var(--rule)" }}
            >
              未開直播
            </span>
            {tile.is_upcoming && tile.upcoming_countdown_s !== null ? (
              <div className="pp-mono text-[11px] font-semibold" style={{ color: "var(--accent)" }}>
                已建房 · 倒數 {fmtCountdown(tile.upcoming_countdown_s)}
              </div>
            ) : tile.schedule_next_local ? (
              <div className="pp-mono text-[10.5px]" style={{ color: "var(--soft)" }}>
                預計 {tile.schedule_next_local} ({tile.schedule_next_et})
              </div>
            ) : null}
            {tile.live_title && (
              <div className="max-w-[90%] truncate text-[10px]" style={{ color: "var(--muted)" }}>
                {tile.live_title}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom Tight 2-Line Telemetry Bar */}
      <div
        className="flex flex-col gap-1 border-t px-2 py-1.5 text-[11.5px]"
        style={{ background: "var(--paper)", borderColor: "var(--rule)" }}
      >
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className="pp-mono shrink-0 rounded px-1.5 py-px text-[11px] font-semibold"
              style={{
                background: tile.instrument === "！" ? "var(--conflict-bg)" : "var(--bar)",
                color: tile.instrument === "！" ? "var(--conflict)" : "var(--ink)",
                border: `1px solid ${tile.instrument === "！" ? "var(--conflict)" : "var(--rule)"}`,
              }}
              title={
                tile.raw_contract && tile.raw_contract !== tile.instrument
                  ? `原始合約 ${tile.raw_contract}（歸類 ${tile.instrument}）`
                  : undefined
              }
            >
              {displayInstrument}
            </span>
            <span className="shrink-0 font-semibold" style={{ color: dirColor }}>
              {dirText}
            </span>
            <span
              className="pp-mono shrink-0 text-[10.5px]"
              style={{ color: tile.position_size === "！" ? "var(--conflict)" : "var(--soft)" }}
            >
              {isCompact ? tile.position_size : `倉位 ${tile.position_size}`}
            </span>
            {tile.daily_pnl_text && (
              <span
                className="pp-mono shrink-0 text-[10.5px] font-semibold"
                style={{ color: pnlColor(tile.daily_pnl_text) }}
                title="當日盈虧"
              >
                {tile.daily_pnl_text}
              </span>
            )}
            {!isCompact && tile.unrealized_pnl_text && tile.unrealized_pnl_text !== tile.daily_pnl_text && (
              <span
                className="pp-mono hidden shrink-0 text-[10px] sm:inline"
                style={{ color: pnlColor(tile.unrealized_pnl_text) }}
                title="未實現浮動盈虧"
              >
                浮{tile.unrealized_pnl_text}
              </span>
            )}
            {tile.positions &&
              Object.entries(tile.positions)
                .filter(([sym]) => sym !== tile.instrument)
                .slice(0, 2)
                .map(([sym, pos]) => (
                  <span
                    key={sym}
                    className="pp-mono hidden shrink-0 rounded px-1 py-px text-[9.5px] font-medium sm:inline"
                    style={{
                      background: pos.direction === "LONG" ? "var(--up-bg)" : "var(--down-bg)",
                      color: pos.direction === "LONG" ? "var(--up)" : "var(--down)",
                    }}
                    title={`同時持有第二品種 ${sym} ${pos.direction} ${pos.size}`}
                  >
                    +{sym} {pos.size}
                  </span>
                ))}
          </div>

          <button
            type="button"
            onClick={() => setShowDetails((v) => !v)}
            className="shrink-0 rounded px-1.5 py-px text-[10px] font-semibold"
            style={{ background: st.badgeBg, color: st.badgeColor }}
            title="展開/收合追蹤依據、OCR 與手動更正"
          >
            {tile.status === "IN_TRADE" && evidenceLabel ? evidenceLabel : st.label}
          </button>
        </div>

        {isLive && (tile.entry_price != null || tile.stop_loss != null || tile.take_profit != null || tile.chart_timeframe || tile.chart_visual_bias) && (
          <div className="pp-mono flex flex-wrap items-center gap-1.5 text-[10px]" style={{ color: "var(--soft)" }}>
            {tile.chart_timeframe && (
              <span className="rounded px-1 py-px" style={{ background: "var(--bar)", border: "1px solid var(--rule)" }}>
                {tile.chart_timeframe}
              </span>
            )}
            {tile.entry_price != null && (
              <span style={{ color: "var(--ink)" }} title="圖表進場價 Entry Price">
                @{tile.entry_price}
              </span>
            )}
            {tile.stop_loss != null && (
              <span style={{ color: "var(--down)" }} title="止損 Stop Loss">
                SL {tile.stop_loss}
              </span>
            )}
            {tile.take_profit != null && (
              <span style={{ color: "var(--up)" }} title="止盈 Take Profit">
                TP {tile.take_profit}
              </span>
            )}
            {tile.entry_time_utc && (
              <span style={{ color: "var(--muted)" }} title={`進場時間 ${tile.entry_time_utc}`}>
                {tile.entry_time_utc.slice(11, 19)}Z
              </span>
            )}
            {tile.chart_visual_bias && tile.status === "WATCHING" && (
              <span
                className="rounded px-1 py-px"
                style={{
                  background: tile.chart_visual_bias === "LONG" ? "var(--up-bg)" : "var(--down-bg)",
                  color: tile.chart_visual_bias === "LONG" ? "var(--up)" : "var(--down)",
                }}
                title="圖表 RR 框 / 視覺結構方向"
              >
                圖表{tile.chart_visual_bias === "LONG" ? "偏多" : "偏空"}
              </span>
            )}
          </div>
        )}

        {isLive && (
          <div className="flex items-center justify-between gap-1.5 text-[10.5px]">
            <span
              className="truncate font-medium"
              style={{ color: congColor }}
              title={tile.congruence.evidence_chips.join(" · ")}
            >
              {tile.congruence.display_text}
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
                    : "var(--soft)",
              }}
              title={tile.action.signals.join(" · ")}
            >
              {tile.action.display_text}
            </span>
          </div>
        )}

        {isLive && tile.sub_hosts && tile.sub_hosts.length >= 2 && (
          <div className="flex flex-wrap items-center gap-1 border-t pt-1 text-[10px]" style={{ borderColor: "var(--rule)" }}>
            <span className="font-semibold" style={{ color: "var(--muted)" }}>
              同屏主持 ({tile.sub_hosts.length})
            </span>
            {tile.sub_hosts.map((sh) => (
              <span
                key={sh.slot_id}
                className="pp-mono inline-flex items-center gap-1 rounded px-1.5 py-px"
                style={{
                  background: sh.speaking ? "var(--selected)" : "var(--bg)",
                  color: sh.speaking ? "var(--accent)" : "var(--soft)",
                  border: `1px solid ${sh.speaking ? "var(--accent)" : "var(--rule)"}`,
                }}
                title={`${sh.label} · ${sh.cam_kind}${sh.last_quote ? ` · 「${sh.last_quote}」` : ""}`}
              >
                {sh.speaking && <span className="h-1.5 w-1.5 rounded-full" style={{ background: "var(--accent)" }} />}
                <span className="font-semibold">{sh.label}</span>
                {sh.cam_kind === "avatar_2d_vtuber" && <span style={{ color: "var(--warn)" }}>VT</span>}
                {sh.instrument && sh.direction !== "FLAT" && (
                  <span style={{ color: sh.direction === "LONG" ? "var(--up)" : "var(--down)" }}>
                    {sh.instrument} {sh.position_size}
                  </span>
                )}
              </span>
            ))}
          </div>
        )}

        {isLive && tile.last_utterance && (
          <div
            className="truncate border-t pt-1 text-[10.5px]"
            style={{ borderColor: "var(--rule)", color: "var(--soft)" }}
            title={tile.last_utterance}
          >
            {tile.last_utterance}
          </div>
        )}

        {showDetails && (
          <div
            className="mt-0.5 space-y-1.5 rounded border p-1.5 text-[10.5px]"
            style={{ background: "var(--bg)", borderColor: "var(--line)", color: "var(--soft)" }}
          >
            {tile.conflicts.length > 0 && (
              <div
                className="rounded p-1.5"
                style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
              >
                <div className="font-semibold">！ 系統偵測衝突（不猜測）：</div>
                {tile.conflicts.map((c, i) => (
                  <div key={i}>
                    • [{c.field}] {c.reason}
                  </div>
                ))}
              </div>
            )}
            <div>臉部/聲學觀察：{tile.congruence.evidence_chips.join(" · ") || "—"}</div>
            <div>動作依據：{tile.action.signals.join(" · ") || "—"}</div>
            {tile.overlay.ocr_snippet && (
              <div className="pp-mono truncate text-[10px]" title={tile.overlay.ocr_snippet}>
                OCR 原文：{tile.overlay.ocr_snippet}
              </div>
            )}
            {tile.vlm_last_summary && (
              <div
                className="rounded border px-1.5 py-1 text-[10px]"
                style={{ background: "var(--paper)", borderColor: "var(--rule)", color: "var(--ink)" }}
              >
                <span className="font-semibold" style={{ color: "var(--accent)" }}>
                  VLM 識圖：
                </span>
                {tile.vlm_last_summary}
              </div>
            )}

            {/* 1-Click Live Manual Override + Cam Kind Override */}
            {isLive && (
              <div className="flex flex-wrap items-center gap-1 border-t pt-1.5" style={{ borderColor: "var(--rule)" }}>
                <span className="text-[10px] font-semibold" style={{ color: "var(--muted)" }}>
                  鏡頭模式：
                </span>
                {(
                  [
                    ["auto", "自動"],
                    ["human_real", "真人"],
                    ["avatar_2d_vtuber", "VTuber皮套"],
                    ["static_logo", "靜態圖"],
                    ["no_cam", "無Cam"],
                  ] as const
                ).map(([k, lbl]) => {
                  const active = (tile.cam_kind_override || "auto") === k;
                  return (
                    <button
                      key={k}
                      type="button"
                      aria-pressed={active}
                      onClick={() => api.setSlotCamKind(tile.channel_id, k).catch((e) => onNotifyError?.(e.message))}
                      className="pp-btn h-[19px] px-1.5 text-[10px]"
                    >
                      {lbl}
                    </button>
                  );
                })}
              </div>
            )}

            {isLive && (
              <div className="flex flex-wrap items-center gap-1 border-t pt-1.5" style={{ borderColor: "var(--rule)" }}>
                <span className="text-[10px] font-semibold" style={{ color: "var(--muted)" }}>
                  手動更正：
                </span>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("LONG")}
                  className="pp-btn h-[19px] px-1.5 text-[10px]"
                  style={{ color: "var(--up)" }}
                >
                  標做多
                </button>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("SHORT")}
                  className="pp-btn h-[19px] px-1.5 text-[10px]"
                  style={{ color: "var(--down)" }}
                >
                  標做空
                </button>
                <button
                  type="button"
                  disabled={overrideBusy}
                  onClick={() => handleManualOverride("FLAT")}
                  className="pp-btn h-[19px] px-1.5 text-[10px]"
                >
                  標空倉/清！
                </button>
              </div>
            )}

            <div className="pp-mono flex flex-wrap items-center justify-between gap-2 text-[10px]" style={{ color: "var(--muted)" }}>
              <span>
                PID {tile.worker.pid || "-"} · {tile.worker.rss_mb} MB · {tile.worker.cv_fps} fps
                {tile.ingest_engine && tile.ingest_engine !== "init"
                  ? ` · ${tile.ingest_engine === "pyav_copy" ? "PyAV零轉碼" : tile.ingest_engine === "ffmpeg_fallback" ? "FFmpeg" : "Demo"}`
                  : ""}
                {tile.platform_detected && tile.platform_detected !== "unknown" ? ` · ${tile.platform_detected}` : ""}
              </span>
              <span className="flex flex-wrap items-center gap-1">
                {isLive && (
                  <button
                    type="button"
                    disabled={
                      vlmBusy ||
                      (settings.ai?.provider === "cli" &&
                        (settings.ai.cli_tool === "grok" || settings.ai.cli_tool === "llama-cli"))
                    }
                    onClick={handleVlmInspect}
                    className="pp-btn h-[18px] px-1.5 text-[10px]"
                    title={
                      settings.ai?.provider === "cli" &&
                      (settings.ai.cli_tool === "grok" || settings.ai.cli_tool === "llama-cli")
                        ? `${settings.ai.cli_tool} 僅支援文字，不支援圖表識圖`
                        : "送出目前畫面給視覺 AI 模型深度識別進場價/SL/TP/手數"
                    }
                  >
                    <Sparkles className="h-2.5 w-2.5" />
                    {vlmBusy ? "識圖中…" : "AI識圖"}
                  </button>
                )}
                {isLive && (
                  <button
                    type="button"
                    onClick={() => setCalibratingMode((m) => (m === null ? "webcam" : m === "webcam" ? "dom" : null))}
                    className="pp-btn h-[18px] px-1.5 text-[10px]"
                  >
                    校準ROI
                  </button>
                )}
                {isLive && (tile.overlay.webcam_roi || tile.overlay.dom_roi) && (
                  <button
                    type="button"
                    onClick={handleResetRoi}
                    className="pp-btn h-[18px] px-1.5 text-[10px]"
                  >
                    重設ROI
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => api.pinSlot(tile.channel_id, !tile.pinned).catch((e) => onNotifyError?.(e.message))}
                  className="pp-btn h-[18px] px-1.5 text-[10px]"
                >
                  {tile.pinned ? "取消釘選" : "釘選"}
                </button>
                {isLive && (
                  <button
                    type="button"
                    onClick={() => api.restartSlot(tile.channel_id).catch((e) => onNotifyError?.(e.message))}
                    className="pp-btn h-[18px] px-1.5 text-[10px]"
                  >
                    重啟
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
