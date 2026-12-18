import React, { useEffect, useRef } from "react";
import { RotateCcw, Radio } from "lucide-react";
import { bi, type UILang } from "../i18n";
import type { PlaybackMetrics, TileState } from "../types";

interface Props {
  tile: TileState;
  lang?: UILang;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  playback?: PlaybackMetrics;
  slowMoActive: boolean;
  onTriggerSlowMo: () => void;
  onExitSlowMo: () => void;
}

function drawSmoothCurve(
  ctx: CanvasRenderingContext2D,
  pts: number[][],
  mapX: (nx: number) => number,
  mapY: (ny: number) => number,
  closed = false
) {
  if (!pts || pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(mapX(pts[0][0]), mapY(pts[0][1]));
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(mapX(pts[i][0]), mapY(pts[i][1]));
  }
  if (closed) ctx.closePath();
  ctx.stroke();
}

/**
 * Zero-Backend-Cost Broadcast 3.2x Face-Cam Magnifier + Acoustic/Speech Disfluency Inspector.
 * Directly crops the already-decoded browser `<video>` element via GPU-backed `ctx.drawImage()`
 * and overlays Brow (cyan) / Eye+Iris (white+amber) / Lip (coral) semantic contours alongside
 * live Pitch-vs-Baseline, dBFS VU meter, Speech Rate, Quiet Pauses, Self-Corrections & Restarts.
 */
export const FaceScopePanel: React.FC<Props> = ({
  tile,
  lang = "zh",
  videoRef,
  playback,
  slowMoActive,
  onTriggerSlowMo,
  onExitSlowMo,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const tileRef = useRef(tile);
  tileRef.current = tile;
  const visibleRef = useRef(true);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let io: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== "undefined") {
      io = new IntersectionObserver(
        (entries) => {
          visibleRef.current = Boolean(entries[0]?.isIntersecting);
        },
        { threshold: 0.05 }
      );
      io.observe(canvas);
    }

    const v = videoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;

    let active = true;
    let rvfcId = 0;
    let lastDraw = 0;

    const renderCrop = () => {
      if (!active || !visibleRef.current || document.hidden) return;
      const now = performance.now();
      if (now - lastDraw < 42) return; // Cap Scope magnifier cleanly at ~24fps to spare GPU/CPU
      lastDraw = now;

      const c = canvasRef.current;
      const vid = videoRef.current;
      if (!c || !vid || vid.videoWidth < 16 || vid.videoHeight < 16) return;
      const ctx = c.getContext("2d");
      if (!ctx) return;

      const cw = 216;
      const ch = 136;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (c.width !== cw * dpr || c.height !== ch * dpr) {
        c.width = cw * dpr;
        c.height = ch * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#0b0d10";
      ctx.fillRect(0, 0, cw, ch);

      const cur = tileRef.current;
      const ov = cur.overlay;
      const box = ov.face_bbox || ov.webcam_roi;
      if (!box || box.length !== 4) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText(bi(lang, "等待鎖定人臉鏡頭…", "Waiting for face cam…"), 18, ch / 2);
        return;
      }

      const [fx, fy, fw, fh] = box;
      // Pad around face box while matching canvas aspect ratio (cw / ch) cleanly
      const aspect = cw / ch;
      const cx = fx + fw * 0.5;
      const cy = fy + fh * 0.48;
      let cropH = Math.max(0.12, Math.min(0.95, fh * 2.15));
      let cropW = cropH * aspect * (vid.videoHeight / vid.videoWidth);
      if (cropW < fw * 2.0) {
        cropW = Math.min(0.95, fw * 2.0);
        cropH = cropW / aspect * (vid.videoWidth / vid.videoHeight);
      }
      const sxNorm = Math.max(0, Math.min(1 - cropW, cx - cropW * 0.5));
      const syNorm = Math.max(0, Math.min(1 - cropH, cy - cropH * 0.5));
      const sx = sxNorm * vid.videoWidth;
      const sy = syNorm * vid.videoHeight;
      const sw = Math.max(8, cropW * vid.videoWidth);
      const sh = Math.max(8, cropH * vid.videoHeight);

      try {
        ctx.drawImage(vid, sx, sy, sw, sh, 0, 0, cw, ch);
      } catch {
        return;
      }

      const mapX = (nx: number) => ((nx - sxNorm) / cropW) * cw;
      const mapY = (ny: number) => ((ny - syNorm) / cropH) * ch;

      // Semantic Brow (cyan) / Eye (white + orange iris) / Lip (coral-pink) overlays
      const fc = ov.face_contours;
      if (ov.face_detected && fc) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        // Cyan brows
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.8;
        if (fc.left_brow) drawSmoothCurve(ctx, fc.left_brow, mapX, mapY, false);
        if (fc.right_brow) drawSmoothCurve(ctx, fc.right_brow, mapX, mapY, false);

        // White eye loops
        ctx.strokeStyle = "rgba(248, 250, 252, 0.92)";
        ctx.lineWidth = 1.3;
        if (fc.left_eye) drawSmoothCurve(ctx, fc.left_eye, mapX, mapY, true);
        if (fc.right_eye) drawSmoothCurve(ctx, fc.right_eye, mapX, mapY, true);

        // Eye-line tilt axis + orange iris centers
        if (fc.left_iris && fc.left_iris.length >= 2 && fc.right_iris && fc.right_iris.length >= 2) {
          const lx = mapX(fc.left_iris[0]);
          const ly = mapY(fc.left_iris[1]);
          const rx = mapX(fc.right_iris[0]);
          const ry = mapY(fc.right_iris[1]);
          ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(lx, ly);
          ctx.lineTo(rx, ry);
          ctx.stroke();
          ctx.fillStyle = "#fbbf24";
          for (const [ix, iy] of [
            [lx, ly],
            [rx, ry],
          ]) {
            ctx.beginPath();
            ctx.arc(ix, iy, 2.3, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // Coral-pink outer lip contour
        if (fc.outer_lip) {
          ctx.strokeStyle = "#fb7185";
          ctx.lineWidth = 1.6;
          drawSmoothCurve(ctx, fc.outer_lip, mapX, mapY, true);
        }
        ctx.restore();
      }

      // Corner HUD tags inside magnifier
      ctx.save();
      ctx.font = "700 8.5px ui-monospace, SFMono-Regular, monospace";
      const zoomFactor = Math.max(1.5, Math.min(5.0, 1 / Math.max(0.2, cropH)));
      const topTag = `FACE CAM ${zoomFactor.toFixed(1)}×`;
      ctx.fillStyle = "rgba(10, 12, 16, 0.80)";
      ctx.fillRect(4, 4, ctx.measureText(topTag).width + 8, 13);
      ctx.fillStyle = "#fbbf24";
      ctx.fillText(topTag, 8, 13);

      if (ov.brow_raise || ov.eye_wide) {
        const cue = ov.brow_raise && ov.eye_wide ? "BROWS UP · EYES WIDE" : ov.brow_raise ? "BROWS UP ▲" : "EYES WIDE";
        const wCue = ctx.measureText(cue).width + 8;
        ctx.fillStyle = "rgba(14, 116, 144, 0.90)";
        ctx.fillRect(4, ch - 18, wCue, 14);
        ctx.fillStyle = "#ecfeff";
        ctx.fillText(cue, 8, ch - 8.5);
      } else if (typeof ov.eye_tilt_deg === "number" && Math.abs(ov.eye_tilt_deg) >= 2.5) {
        const tilt = `TILT ${ov.eye_tilt_deg > 0 ? "+" : ""}${ov.eye_tilt_deg.toFixed(1)}°`;
        const wT = ctx.measureText(tilt).width + 8;
        ctx.fillStyle = "rgba(10, 12, 16, 0.82)";
        ctx.fillRect(4, ch - 18, wT, 14);
        ctx.fillStyle = "#38bdf8";
        ctx.fillText(tilt, 8, ch - 8.5);
      }

      if (ov.facs_aus && ov.facs_aus.length > 0) {
        const auStr = ov.facs_aus.slice(0, 3).join(" ");
        const wA = ctx.measureText(auStr).width + 8;
        ctx.fillStyle = "rgba(10, 12, 16, 0.84)";
        ctx.fillRect(cw - wA - 4, ch - 18, wA, 14);
        ctx.fillStyle = "#fbbf24";
        ctx.fillText(auStr, cw - wA, ch - 8.5);
      }
      ctx.restore();
    };

    if (v && typeof v.requestVideoFrameCallback === "function") {
      const tick = () => {
        if (!active) return;
        renderCrop();
        rvfcId = v.requestVideoFrameCallback!(tick);
      };
      rvfcId = v.requestVideoFrameCallback(tick);
    } else {
      const id = window.setInterval(renderCrop, 80);
      return () => {
        active = false;
        io?.disconnect();
        window.clearInterval(id);
      };
    }

    return () => {
      active = false;
      io?.disconnect();
      if (v && rvfcId && typeof v.cancelVideoFrameCallback === "function") {
        v.cancelVideoFrameCallback(rvfcId);
      }
    };
  }, [videoRef, lang]);

  const ov = tile.overlay;
  const listening = Boolean(ov.speaker_listening_mode);
  const f0 = ov.voice_f0_hz;
  const baseF0 = ov.voice_baseline_f0_hz;
  const deltaPct = ov.voice_pitch_delta_pct;
  const dbfs = ov.voice_dbfs;
  // Convert dBFS [-60..0] to 16 LED bars
  const activeBars = typeof dbfs === "number" ? Math.max(0, Math.min(16, Math.round(((dbfs + 54) / 50) * 16))) : 0;

  return (
    <div className="@container mt-1">
      <div
        className="grid grid-cols-1 gap-2 rounded border p-1.5 @[440px]:grid-cols-[216px_1fr]"
        style={{ background: "var(--bg)", borderColor: "var(--line)" }}
      >
        {/* Left / Top: 3.2x Zero-Cost Face-Cam Magnifier */}
        <div className="flex flex-col gap-1">
          <canvas
            ref={canvasRef}
            className="mx-auto aspect-[216/136] w-full max-w-[216px] rounded border object-cover @[440px]:mx-0 @[440px]:h-[136px] @[440px]:w-[216px]"
            style={{ borderColor: "var(--rule)", background: "#0b0d10" }}
          />
        <div className="flex items-center justify-between gap-1 text-[9.5px]">
          <span
            className="pp-mono truncate rounded px-1 py-px font-semibold"
            style={{
              background: listening ? "var(--warn-bg)" : "var(--up-bg)",
              color: listening ? "var(--warn)" : "var(--up)",
            }}
          >
            {listening
              ? bi(lang, `聆聽中 · ${ov.active_speaker_label || "他人發言"}`, `LISTENING · ${ov.active_speaker_label === "[旁白/來賓]" ? "Guest/VO" : ov.active_speaker_label || "Other"}`)
              : bi(lang, "主播畫面追蹤", "HOST ON CAM")}
          </span>
          {slowMoActive ? (
            <button
              type="button"
              onClick={onExitSlowMo}
              className="pp-mono inline-flex items-center gap-0.5 rounded px-1.5 py-px font-semibold"
              style={{ background: "var(--up-bg)", color: "var(--up)" }}
            >
              <Radio className="h-2.5 w-2.5" />
              {bi(lang, "回直播", "Live")}
            </button>
          ) : (
            <button
              type="button"
              onClick={onTriggerSlowMo}
              className="pp-mono inline-flex items-center gap-0.5 rounded px-1.5 py-px font-semibold"
              style={{ background: "var(--bar)", color: "var(--ink)", border: "1px solid var(--rule)" }}
              title={bi(lang, "0.5× 慢鏡重播剛才 6 秒緩衝畫面", "0.5× slow-motion replay of the last 6s MSE buffer")}
            >
              <RotateCcw className="h-2.5 w-2.5" />
              0.5× 6s
            </button>
          )}
        </div>
      </div>

      {/* Right: Broadcast Voice Pitch, dBFS VU, Cadence & Disfluency Inspector */}
      <div className="flex min-w-0 flex-col justify-between gap-1 text-[10px]">
        <div className="flex items-baseline justify-between gap-2 border-b pb-1" style={{ borderColor: "var(--rule)" }}>
          <div>
            <div className="text-[9px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
              {bi(lang, "聲線音高 / 基線", "Voice Pitch vs. Baseline")}
            </div>
            {listening ? (
              <div className="pp-mono text-[13px] font-bold" style={{ color: "var(--warn)" }}>
                {bi(lang, "聆聽中（保護基線）", "LISTENING")}
                {baseF0 != null && (
                  <span className="ml-1.5 text-[10px] font-normal" style={{ color: "var(--muted)" }}>
                    {bi(lang, `中位 ${baseF0} Hz`, `med ${baseF0} Hz`)}
                  </span>
                )}
              </div>
            ) : (
              <div className="pp-mono flex items-baseline gap-1.5">
                <span className="text-[14px] font-bold" style={{ color: "var(--ink)" }}>
                  {f0 != null ? `${Math.round(f0)} Hz` : "— Hz"}
                </span>
                {deltaPct != null && baseF0 != null && (
                  <span
                    className="text-[10px] font-semibold"
                    style={{
                      color: Math.abs(deltaPct) >= 15 ? "var(--warn)" : "var(--soft)",
                    }}
                  >
                    {deltaPct > 0 ? "+" : ""}
                    {Math.round(deltaPct)}% {bi(lang, `對比 ${Math.round(baseF0)}Hz`, `vs ${Math.round(baseF0)}Hz`)}
                  </span>
                )}
              </div>
            )}
          </div>
          <div className="text-right">
            <div className="pp-mono text-[9.5px]" style={{ color: "var(--muted)" }}>
              {typeof dbfs === "number" ? `${dbfs.toFixed(0)} dBFS` : "— dBFS"}
            </div>
            <div className="mt-0.5 flex items-center gap-[2px]">
              {Array.from({ length: 16 }).map((_, idx) => (
                <span
                  key={idx}
                  className="h-2 w-[4px] rounded-[1px]"
                  style={{
                    background:
                      idx < activeBars
                        ? idx >= 13
                          ? "var(--down)"
                          : idx >= 10
                          ? "var(--warn)"
                          : "var(--up)"
                        : "var(--bar)",
                  }}
                />
              ))}
            </div>
          </div>
        </div>

        {/* Cadence & Disfluency Grid */}
        <div className="pp-mono grid grid-cols-2 gap-x-2.5 gap-y-1 text-[10px]">
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--muted)" }}>{bi(lang, "語速", "Speech Rate")}</span>
            <span className="font-semibold" style={{ color: "var(--ink)" }}>
              {listening
                ? bi(lang, "等待", "waiting")
                : ov.speech_rate_wps != null
                ? `${ov.speech_rate_wps.toFixed(1)} w/s`
                : "—"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--muted)" }}>{bi(lang, "靜默停頓(30s)", "Quiet Pauses")}</span>
            <span
              className="font-semibold"
              style={{ color: (ov.quiet_pauses_30s ?? 0) >= 3 ? "var(--warn)" : "var(--ink)" }}
            >
              {ov.quiet_pauses_30s ?? 0}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--muted)" }}>{bi(lang, "口頭改口(60s)", "Self-Correct")}</span>
            <span
              className="font-semibold"
              style={{ color: (ov.self_corrections_60s ?? 0) > 0 ? "var(--conflict)" : "var(--ink)" }}
            >
              {ov.self_corrections_60s ?? 0}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--muted)" }}>{bi(lang, "重複口窒(60s)", "Restarts")}</span>
            <span
              className="font-semibold"
              style={{ color: (ov.restarts_60s ?? 0) >= 2 ? "var(--warn)" : "var(--ink)" }}
            >
              {ov.restarts_60s ?? 0}
            </span>
          </div>
        </div>

        {/* Real Playback Health + Honest Non-Lie-Proof Disclaimer */}
        <div
          className="flex flex-wrap items-center justify-between gap-1 border-t pt-1 text-[9.5px]"
          style={{ borderColor: "var(--rule)", color: "var(--muted)" }}
        >
          <span className="pp-mono">
            {playback
              ? `${playback.renderedFps.toFixed(0)} fps · ${playback.droppedPct.toFixed(1)}% ${bi(lang, "掉幀", "drop")} · P95 ${Math.round(playback.frameTimeP95Ms)}ms`
              : `${tile.ingest_engine || "pyav_copy"}`}
          </span>
          <span className="truncate">
            {bi(lang, "客觀行為遙測，不構成測謊斷言", "Objective cues only — not lie proof")}
          </span>
        </div>
      </div>
      </div>
    </div>
  );
};
