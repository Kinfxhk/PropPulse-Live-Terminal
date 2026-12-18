import React, { useCallback, useEffect, useRef } from "react";
import { bi, tServerText, type UILang } from "../i18n";
import type { OverlayTelemetry, TileState } from "../types";

interface Props {
  tile: TileState;
  enabled: boolean;
  lang?: UILang;
  videoRef?: React.RefObject<HTMLVideoElement | null>;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const rad = Math.min(r, w / 2, h / 2);
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, rad);
    return;
  }
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function fitTextToWidth(ctx: CanvasRenderingContext2D, text: string, maxW: number): string {
  if (ctx.measureText(text).width <= maxW) return text;
  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(`${text.slice(0, mid)}…`).width <= maxW) lo = mid;
    else hi = mid - 1;
  }
  return lo > 0 ? `${text.slice(0, lo)}…` : "…";
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  arm: number
) {
  const a = Math.max(5, Math.min(arm, w * 0.28, h * 0.28));
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + a);
  ctx.lineTo(x, y);
  ctx.lineTo(x + a, y);
  // Top-right
  ctx.moveTo(x + w - a, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + a);
  // Bottom-right
  ctx.moveTo(x + w, y + h - a);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - a, y + h);
  // Bottom-left
  ctx.moveTo(x + a, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - a);
  ctx.stroke();
}

function drawPolyNorm(ctx: CanvasRenderingContext2D, pts: number[][], w: number, h: number, closed = false) {
  if (!pts || pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(pts[0][0] * w, pts[0][1] * h);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i][0] * w, pts[i][1] * h);
  }
  if (closed) ctx.closePath();
  ctx.stroke();
}

/** Adaptive 1€-style exponential smoothing for normalized 2D coordinates (snaps cleanly on camera cuts >0.16). */
function smoothNumArr(prev: number[] | null | undefined, target: number[] | null | undefined, alpha: number): number[] | null {
  if (!target || target.length === 0) return null;
  if (!prev || prev.length !== target.length) return target.slice();
  let maxD = 0;
  for (let i = 0; i < target.length; i++) {
    const d = Math.abs(target[i] - prev[i]);
    if (d > maxD) maxD = d;
  }
  if (maxD > 0.16) return target.slice();
  // Adaptive gain: faster response on intentional motion, rock-steady on micro jitter
  const effA = Math.min(0.85, Math.max(alpha, maxD * 6.5));
  return target.map((v, i) => prev[i] + (v - prev[i]) * effA);
}

function smoothPoly(prev: number[][] | undefined, target: number[][] | undefined, alpha: number): number[][] | undefined {
  if (!target || target.length === 0) return target;
  if (!prev || prev.length !== target.length) return target.map((p) => p.slice());
  const out: number[][] = new Array(target.length);
  for (let i = 0; i < target.length; i++) {
    const tp = target[i];
    const pp = prev[i];
    if (!pp || pp.length < 2 || Math.hypot(tp[0] - pp[0], tp[1] - pp[1]) > 0.16) {
      out[i] = tp.slice();
    } else {
      const d = Math.hypot(tp[0] - pp[0], tp[1] - pp[1]);
      const effA = Math.min(0.85, Math.max(alpha, d * 7.0));
      const row = tp.slice();
      row[0] = pp[0] + (tp[0] - pp[0]) * effA;
      row[1] = pp[1] + (tp[1] - pp[1]) * effA;
      out[i] = row;
    }
  }
  return out;
}

/**
 * DPR-scaled, PTS-Synchronized 2D Canvas Broadcast Telemetry HUD (Phase 2):
 * - Maintains a 30-frame PTS ring buffer of `OverlayTelemetry`
 * - Uses `video.requestVideoFrameCallback` to pick the exact overlay frame closest
 *   to the displayed video frame's presentation timestamp (zero box/face drift!)
 * - Strictly clipped inside the rendered `object-contain` video rect
 */
export const TrackingOverlay2D: React.FC<Props> = ({ tile, enabled, lang = "zh", videoRef }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const ptsRingRef = useRef<OverlayTelemetry[]>([]);
  const tileRef = useRef<TileState>(tile);
  tileRef.current = tile;
  const visibleRef = useRef(true);
  const smoothRef = useRef<{
    faceBox: number[] | null;
    leftBrow?: number[][];
    rightBrow?: number[][];
    leftEye?: number[][];
    rightEye?: number[][];
    leftIris?: number[] | null;
    rightIris?: number[] | null;
    outerLip?: number[][];
    posePts?: number[][];
  }>({ faceBox: null });

  // Record incoming overlay telemetry snapshots into a bounded 30-frame PTS ring
  useEffect(() => {
    const ov = tile.overlay;
    if (!ov) return;
    const ring = ptsRingRef.current;
    if (ring.length === 0 || ring[ring.length - 1].pts_ms !== ov.pts_ms) {
      ring.push(ov);
      if (ring.length > 30) ring.shift();
    }
  }, [tile.overlay]);

  const pickSyncedOverlay = useCallback((videoTimeMs: number | null): OverlayTelemetry => {
    const ring = ptsRingRef.current;
    const latest = tileRef.current.overlay;
    if (!videoTimeMs || videoTimeMs <= 0 || ring.length < 2) return latest;
    let best = latest;
    let bestDiff = Math.abs(latest.pts_ms - videoTimeMs);
    for (let i = ring.length - 1; i >= 0; i--) {
      const d = Math.abs(ring[i].pts_ms - videoTimeMs);
      if (d < bestDiff) {
        bestDiff = d;
        best = ring[i];
      }
    }
    return bestDiff <= 2500 ? best : latest;
  }, []);

  const draw = useCallback(
    (videoTimeMs: number | null = null) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      if (enabled && (!visibleRef.current || document.hidden)) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const parent = canvas.parentElement;
      const cw = Math.max(1, parent ? parent.clientWidth : 480);
      const ch = Math.max(1, parent ? parent.clientHeight : 270);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const bw = Math.round(cw * dpr);
      const bh = Math.round(ch * dpr);

      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);
      if (!enabled) return;

      const v = videoRef?.current;
      const natW = v && v.videoWidth > 0 ? v.videoWidth : 16;
      const natH = v && v.videoHeight > 0 ? v.videoHeight : 9;
      const scale = Math.min(cw / natW, ch / natH);
      const w = natW * scale;
      const h = natH * scale;
      const ox = (cw - w) * 0.5;
      const oy = (ch - h) * 0.5;

      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, w, h);
      ctx.clip();
      ctx.translate(ox, oy);

      const curTile = tileRef.current;
      const ov = pickSyncedOverlay(videoTimeMs ?? (v ? v.currentTime * 1000 : null));

      // 1. Webcam ROI
      if (ov.webcam_roi && ov.webcam_roi.length === 4) {
        const [rx, ry, rw, rh] = ov.webcam_roi;
        ctx.save();
        ctx.strokeStyle = "rgba(186, 230, 253, 0.55)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(rx * w, ry * h, rw * w, rh * h);
        ctx.fillStyle = "rgba(224, 242, 254, 0.85)";
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText("CAM", rx * w + 3, Math.max(10, ry * h - 3));
        ctx.restore();
      }

      // 2. DOM / Order-Panel ROI
      if (ov.dom_roi && ov.dom_roi.length === 4) {
        const [dx, dy, dw, dh] = ov.dom_roi;
        const isOrder = curTile.action.state === "ORDER_CLICK";
        const isStalk = curTile.action.state === "STALKING_ENTRY";
        ctx.save();
        ctx.strokeStyle = isOrder
          ? "rgba(251, 146, 60, 0.95)"
          : isStalk
          ? "rgba(251, 191, 36, 0.70)"
          : "rgba(203, 213, 225, 0.30)";
        ctx.lineWidth = isOrder ? 1.8 : 1;
        ctx.setLineDash(isOrder ? [] : [4, 4]);
        ctx.strokeRect(dx * w, dy * h, dw * w, dh * h);
        ctx.fillStyle = isOrder ? "rgba(251, 146, 60, 0.95)" : "rgba(203, 213, 225, 0.75)";
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText(isOrder ? "DOM ORDER" : "DOM", dx * w + 4, dy * h + 11);
        ctx.restore();
      }

      // 3. Broadcast Corner-Bracket Face Reticle + Semantic Brow/Eye/Iris/Lip Contours + Eye-Tilt Vector
      const sm = smoothRef.current;
      if (ov.face_detected && ov.face_bbox && ov.face_bbox.length === 4) {
        const sBox = smoothNumArr(sm.faceBox, ov.face_bbox, 0.28) || ov.face_bbox;
        sm.faceBox = sBox;
        const [fx, fy, fw, fh] = sBox;
        const congColor =
          curTile.congruence.level === "HIGH"
            ? "#56d79b"
            : curTile.congruence.level === "MEDIUM"
            ? "#ffc267"
            : curTile.congruence.level === "LOW"
            ? "#ff827a"
            : "#ffb37b";

        ctx.save();
        ctx.strokeStyle = congColor;
        ctx.lineWidth = 1.6;
        drawCornerBrackets(ctx, fx * w, fy * h, fw * w, fh * h, Math.max(9, Math.min(20, fw * w * 0.22)));

        const fc = ov.face_contours;
        const hasSemantic = Boolean(fc && (fc.left_brow?.length || fc.left_eye?.length || fc.outer_lip?.length));
        if (hasSemantic && fc) {
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          sm.leftBrow = smoothPoly(sm.leftBrow, fc.left_brow, 0.30);
          sm.rightBrow = smoothPoly(sm.rightBrow, fc.right_brow, 0.30);
          sm.leftEye = smoothPoly(sm.leftEye, fc.left_eye, 0.32);
          sm.rightEye = smoothPoly(sm.rightEye, fc.right_eye, 0.32);
          sm.outerLip = smoothPoly(sm.outerLip, fc.outer_lip, 0.35);
          sm.leftIris = smoothNumArr(sm.leftIris, fc.left_iris, 0.34);
          sm.rightIris = smoothNumArr(sm.rightIris, fc.right_iris, 0.34);

          // Cyan brow arches
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.6;
          if (sm.leftBrow) drawPolyNorm(ctx, sm.leftBrow, w, h, false);
          if (sm.rightBrow) drawPolyNorm(ctx, sm.rightBrow, w, h, false);

          // Crisp white eye rings
          ctx.strokeStyle = "rgba(248, 250, 252, 0.90)";
          ctx.lineWidth = 1.15;
          if (sm.leftEye) drawPolyNorm(ctx, sm.leftEye, w, h, true);
          if (sm.rightEye) drawPolyNorm(ctx, sm.rightEye, w, h, true);

          // Eye-line tilt axis + warm amber iris pupils + angle callout leader
          if (sm.leftIris && sm.leftIris.length >= 2 && sm.rightIris && sm.rightIris.length >= 2) {
            const lx = sm.leftIris[0] * w;
            const ly = sm.leftIris[1] * h;
            const rx = sm.rightIris[0] * w;
            const ry = sm.rightIris[1] * h;
            ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.moveTo(lx, ly);
            ctx.lineTo(rx, ry);
            ctx.stroke();

            ctx.fillStyle = "#fbbf24";
            ctx.beginPath();
            ctx.arc(lx, ly, 2.0, 0, Math.PI * 2);
            ctx.arc(rx, ry, 2.0, 0, Math.PI * 2);
            ctx.fill();

            if (typeof ov.eye_tilt_deg === "number" && Math.abs(ov.eye_tilt_deg) >= 3.0) {
              const tiltLabel = `${ov.eye_tilt_deg > 0 ? "+" : ""}${ov.eye_tilt_deg.toFixed(0)}°`;
              ctx.font = "700 8.5px ui-monospace, SFMono-Regular, monospace";
              const tlw = ctx.measureText(tiltLabel).width;
              const anchorX = Math.max(4, lx - tlw - 14);
              const anchorY = Math.max(14, ly - 8);
              ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
              ctx.lineWidth = 0.9;
              ctx.beginPath();
              ctx.moveTo(lx, ly);
              ctx.lineTo(anchorX + tlw + 4, anchorY - 2);
              ctx.stroke();
              ctx.fillStyle = "rgba(10, 12, 16, 0.84)";
              ctx.fillRect(anchorX - 2, anchorY - 9, tlw + 6, 11);
              ctx.fillStyle = "#38bdf8";
              ctx.fillText(tiltLabel, anchorX + 1, anchorY - 0.5);
            }
          }

          // Coral-pink closed lip contour
          if (sm.outerLip) {
            ctx.strokeStyle = "#fb7185";
            ctx.lineWidth = 1.45;
            drawPolyNorm(ctx, sm.outerLip, w, h, true);
          }

          // Brow-raise / eyes-wide callout pill right above brows
          if (ov.brow_raise || ov.eye_wide) {
            const cueTxt = ov.brow_raise && ov.eye_wide ? "▲ BROWS UP · WIDE" : ov.brow_raise ? "▲ BROWS UP" : "EYES WIDE";
            ctx.font = "700 8.5px ui-monospace, SFMono-Regular, monospace";
            const cwCue = ctx.measureText(cueTxt).width + 8;
            const cxCue = Math.min(w - cwCue - 4, Math.max(4, fx * w));
            const cyCue = Math.max(14, fy * h - 18);
            ctx.fillStyle = "rgba(14, 116, 144, 0.90)";
            ctx.fillRect(cxCue, cyCue - 9, cwCue, 11.5);
            ctx.fillStyle = "#ecfeff";
            ctx.fillText(cueTxt, cxCue + 4, cyCue - 0.5);
          }
        } else {
          // Graceful fallback to dot contour when running against older telemetry snapshot
          ctx.fillStyle = congColor;
          for (const pt of ov.face_points_2d || []) {
            if (pt.length >= 2) {
              ctx.fillRect(pt[0] * w - 0.8, pt[1] * h - 0.8, 1.8, 1.8);
            }
          }
        }

        if (ov.gaze_vec && ov.gaze_vec.length >= 2) {
          const cx = (fx + fw * 0.5) * w;
          const cy = (fy + fh * 0.42) * h;
          const gx = cx + ov.gaze_vec[0] * Math.max(24, fw * w * 0.8);
          const gy = cy + ov.gaze_vec[1] * Math.max(24, fh * h * 0.8);
          ctx.strokeStyle = "rgba(107, 181, 255, 0.85)";
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(gx, gy);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(gx, gy, 2.0, 0, Math.PI * 2);
          ctx.fillStyle = "#6bb5ff";
          ctx.fill();
        }

        const metrics: string[] = [];
        if (ov.blink_rate_pm !== null) metrics.push(`BLK ${ov.blink_rate_pm.toFixed(0)}/m`);
        if (ov.lip_tension !== null) metrics.push(`LIP ${Math.round(ov.lip_tension * 100)}%`);
        if (ov.cheek_flush_delta !== null && Math.abs(ov.cheek_flush_delta) > 0.25) {
          metrics.push(`FLSH ${ov.cheek_flush_delta > 0 ? "+" : ""}${ov.cheek_flush_delta.toFixed(1)}`);
        }
        if (ov.speaker_listening_mode) {
          metrics.push("LISTENING");
        } else if (ov.voice_f0_hz !== null) {
          const dStr =
            typeof ov.voice_pitch_delta_pct === "number" && Math.abs(ov.voice_pitch_delta_pct) >= 8
              ? ` (${ov.voice_pitch_delta_pct > 0 ? "+" : ""}${Math.round(ov.voice_pitch_delta_pct)}%)`
              : "";
          metrics.push(`${Math.round(ov.voice_f0_hz)}Hz${dStr}`);
        } else if (ov.voice_stress_pct !== null && ov.voice_stress_pct > 0) {
          metrics.push(`VOX +${Math.round(ov.voice_stress_pct)}%`);
        }
        if (ov.facs_aus && ov.facs_aus.length > 0) {
          metrics.push(ov.facs_aus.slice(0, 3).join("/"));
        }
        if (ov.head_nod) {
          metrics.push("NOD");
        }
        if (metrics.length > 0) {
          const label = metrics.join(" · ");
          ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
          const tw = ctx.measureText(label).width;
          const tx = Math.min(w - tw - 8, Math.max(4, fx * w));
          const ty = Math.max(24, fy * h - 5);
          ctx.fillStyle = "rgba(12, 12, 14, 0.82)";
          ctx.fillRect(tx - 2, ty - 9, tw + 6, 12);
          ctx.fillStyle = congColor;
          ctx.fillText(label, tx + 1, ty);
        }
        ctx.restore();
      } else {
        sm.faceBox = null;
      }

      // 3b. Additional Co-Host Face BBoxes + Labels on Multi-Host Studio Streams
      if (curTile.sub_hosts && curTile.sub_hosts.length >= 2) {
        const pBox = ov.face_bbox;
        ctx.save();
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        for (const sh of curTile.sub_hosts) {
          if (!sh.bbox || sh.bbox.length !== 4) continue;
          const [sx, sy, sw, shh] = sh.bbox;
          const isPrimary =
            pBox && pBox.length === 4 && Math.hypot(sx - pBox[0], sy - pBox[1]) < 0.035;
          const col =
            sh.direction === "LONG"
              ? "#56d79b"
              : sh.direction === "SHORT"
              ? "#ff827a"
              : sh.speaking
              ? "#6bb5ff"
              : "rgba(226, 232, 240, 0.85)";
          if (!isPrimary || sh.speaking) {
            ctx.strokeStyle = sh.speaking ? "#38bdf8" : col;
            ctx.lineWidth = sh.speaking ? 2.0 : sh.direction !== "FLAT" ? 1.5 : 1.0;
            ctx.strokeRect(sx * w, sy * h, sw * w, shh * h);
          }
          const lsPct = sh.lip_sync_score && sh.lip_sync_score >= 0.2 ? Math.round(sh.lip_sync_score * 100) : 0;
          const spkTag = sh.speaking
            ? sh.speaker_source === "av_lipsync" && lsPct > 0
              ? ` ●AV ${lsPct}%`
              : sh.speaker_source === "voiceprint"
              ? " ●VP"
              : " ●MIC"
            : "";
          const tag =
            (sh.direction === "LONG" || sh.direction === "SHORT"
              ? `${sh.label} ${sh.raw_contract || sh.instrument || ""} ${sh.direction === "LONG" ? "▲" : "▼"}`.trim()
              : sh.label) + spkTag;
          const tw = ctx.measureText(tag).width;
          const lx = Math.min(w - tw - 6, Math.max(3, sx * w));
          const ly = Math.min(h - 4, (sy + shh) * h + 10);
          ctx.fillStyle = "rgba(12, 12, 14, 0.82)";
          ctx.fillRect(lx - 2, ly - 8.5, tw + 5, 11);
          ctx.fillStyle = sh.speaking ? "#38bdf8" : col;
          ctx.fillText(tag, lx + 0.5, ly);
          // Miniature AV lip-sync confidence bar right below speaking host box
          if (sh.speaking && lsPct > 0) {
            const barW = Math.max(24, sw * w);
            const barY = Math.min(h - 2, (sy + shh) * h + 12.5);
            ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
            ctx.fillRect(sx * w, barY, barW, 2.5);
            ctx.fillStyle = "#38bdf8";
            ctx.fillRect(sx * w, barY, barW * Math.min(1, lsPct / 100), 2.5);
          }
        }
        ctx.restore();
      }

      // 4. Upper-body Pose Skeleton Joints (60 FPS smoothed + color-coded by live motion/action state)
      const mm = ov.motion_metrics || {};
      if (ov.pose_points_2d && ov.pose_points_2d.length >= 2) {
        const sPose = smoothPoly(sm.posePts, ov.pose_points_2d, 0.30) || ov.pose_points_2d;
        sm.posePts = sPose;
        ctx.save();
        const byIdx: Record<number, [number, number]> = {};
        for (const p of sPose) {
          if (p.length >= 3) byIdx[p[2]] = [p[0] * w, p[1] * h];
        }
        const pairs: [number, number][] = [
          [11, 12],
          [11, 13],
          [13, 15],
          [12, 14],
          [14, 16],
        ];
        const isHighAction =
          curTile.action.state === "ORDER_CLICK" || Boolean(mm.recoil_back) || Boolean(mm.hands_up);
        const isStalking = curTile.action.state === "STALKING_ENTRY";
        const skelStroke = isHighAction
          ? "rgba(251, 146, 60, 0.90)"
          : isStalking
          ? "rgba(255, 194, 103, 0.88)"
          : "rgba(86, 215, 155, 0.78)";
        const skelJoint = isHighAction ? "#fb923c" : isStalking ? "#ffc267" : "#56d79b";
        ctx.strokeStyle = skelStroke;
        ctx.lineWidth = isHighAction ? 2.0 : 1.5;
        for (const [a, b] of pairs) {
          if (byIdx[a] && byIdx[b]) {
            ctx.beginPath();
            ctx.moveTo(byIdx[a][0], byIdx[a][1]);
            ctx.lineTo(byIdx[b][0], byIdx[b][1]);
            ctx.stroke();
          }
        }
        ctx.fillStyle = skelJoint;
        for (const [px, py] of Object.values(byIdx)) {
          ctx.beginPath();
          ctx.arc(px, py, isHighAction ? 2.8 : 2.3, 0, Math.PI * 2);
          ctx.fill();
        }
        // Motion gesture badge near shoulders when recoil / hands_up / chin_rest / face_touch active
        const gestureBadge = mm.hands_up
          ? "HANDS UP"
          : mm.recoil_back
          ? "RECOIL"
          : mm.hand_gesture === "chin_rest"
          ? "CHIN REST"
          : mm.hand_gesture === "face_touch"
          ? "FACE TOUCH"
          : null;
        const anchorPt = byIdx[11] || byIdx[12];
        if (gestureBadge && anchorPt) {
          ctx.font = "700 9px ui-monospace, SFMono-Regular, monospace";
          const gw = ctx.measureText(gestureBadge).width;
          const gx = Math.min(w - gw - 8, Math.max(4, anchorPt[0] - gw * 0.5));
          const gy = Math.max(14, anchorPt[1] - 10);
          ctx.fillStyle = "rgba(12, 12, 14, 0.85)";
          ctx.fillRect(gx - 3, gy - 8.5, gw + 6, 11);
          ctx.fillStyle = skelJoint;
          ctx.fillText(gestureBadge, gx, gy);
        }
        ctx.restore();
      }

      // 5. Hand BBoxes + Articulated Palm/Fingertip Spokes
      for (const hb of ov.hand_bboxes || []) {
        if (hb.length === 4) {
          ctx.save();
          ctx.strokeStyle = "#ffc267";
          ctx.lineWidth = 1.3;
          ctx.strokeRect(hb[0] * w, hb[1] * h, hb[2] * w, hb[3] * h);
          ctx.restore();
        }
      }
      if (ov.hand_points_2d && ov.hand_points_2d.length > 0) {
        ctx.save();
        ctx.strokeStyle = "rgba(255, 194, 103, 0.85)";
        ctx.fillStyle = "#ffe0a3";
        ctx.lineWidth = 1.1;
        for (const hand of ov.hand_points_2d) {
          if (!hand || hand.length < 2) continue;
          const wrist = hand[0];
          const wx = wrist[0] * w;
          const wy = wrist[1] * h;
          for (let i = 1; i < hand.length; i++) {
            const pt = hand[i];
            if (!pt || pt.length < 2) continue;
            const px = pt[0] * w;
            const py = pt[1] * h;
            ctx.beginPath();
            ctx.moveTo(wx, wy);
            ctx.lineTo(px, py);
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(px, py, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(wx, wy, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 6. Explicit `！` Contradiction Callout Banner
      if (curTile.conflicts && curTile.conflicts.length > 0 && w > 80) {
        ctx.save();
        const rawMsg = `${bi(lang, "！ 衝突：", "! Conflict: ")}${tServerText(lang, curTile.conflicts[0].reason)}`;
        ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const maxBoxW = Math.max(64, w - 16);
        const fitted = fitTextToWidth(ctx, rawMsg, maxBoxW - 14);
        const tw = Math.min(maxBoxW, ctx.measureText(fitted).width + 14);
        ctx.fillStyle = "rgba(124, 45, 18, 0.92)";
        ctx.strokeStyle = "rgba(251, 146, 60, 0.9)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        drawRoundedRect(ctx, 8, 28, tw, 22, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#ffedd5";
        ctx.fillText(fitted, 15, 42.5);
        ctx.restore();
      }
      ctx.restore();
    },
    [enabled, lang, videoRef, pickSyncedOverlay]
  );

  useEffect(() => {
    draw();
  }, [tile, enabled, draw]);

  // Sync canvas strictly to actual decoded video frames via requestVideoFrameCallback + ResizeObserver
  useEffect(() => {
    const canvas = canvasRef.current;
    const parent = canvas?.parentElement;
    const v = videoRef?.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;

    let ro: ResizeObserver | null = null;
    if (parent && typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => draw());
      ro.observe(parent);
    }
    let io: IntersectionObserver | null = null;
    if (canvas && typeof IntersectionObserver !== "undefined") {
      io = new IntersectionObserver(
        (entries) => {
          visibleRef.current = Boolean(entries[0]?.isIntersecting);
          if (visibleRef.current) draw();
        },
        { threshold: 0.05 }
      );
      io.observe(canvas);
    }
    const onMeta = () => draw();
    if (v) v.addEventListener("loadedmetadata", onMeta);

    let rvfcId = 0;
    let active = true;
    if (enabled && v && typeof v.requestVideoFrameCallback === "function") {
      const step = (_now: number, meta: { mediaTime: number }) => {
        if (!active) return;
        draw(meta.mediaTime * 1000);
        rvfcId = v.requestVideoFrameCallback!(step);
      };
      rvfcId = v.requestVideoFrameCallback(step);
    }

    return () => {
      active = false;
      ro?.disconnect();
      io?.disconnect();
      if (v) {
        v.removeEventListener("loadedmetadata", onMeta);
        if (rvfcId && typeof v.cancelVideoFrameCallback === "function") {
          v.cancelVideoFrameCallback(rvfcId);
        }
      }
    };
  }, [enabled, draw, videoRef]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none absolute inset-0 z-10 h-full w-full"
    />
  );
};
