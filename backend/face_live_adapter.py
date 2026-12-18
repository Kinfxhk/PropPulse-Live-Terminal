"""
Real-time live facial micro-expression, multi-host simultaneous tracking, and
Cartoon / 2D / VTuber / Static-Logo auto-detection engine (V2.5).

Key capabilities:
- MediaPipe `RunningMode.VIDEO` (`detect_for_video`) with `num_faces=4`
- Simultaneous independent tracking of up to 4 on-screen hosts (`PersonFaceSlot` `slot_0..slot_3`),
  each with isolated EAR/MAR/lip/brow/cheek/gaze baselines + mouth-motion Active Speaker Detection (`jawOpen`/MAR)!
- Pure-OpenCV (<2ms, 0 MB extra models) `classify_cam_kind()`:
  distinguishes `human_real` vs `avatar_2d_vtuber` vs `static_logo` vs `no_cam`.
  - Automatically prioritizes `human_real` over cartoon avatars on hybrid streams (e.g. human + VTuber co-hosts)
  - Honestly disables facial micro-expression scoring (`micro_expression_applicable=False`) on avatars/static logos
    so the fusion layer cleanly pivots to 100% real Voice Prosody + OCR + DOM click signals!
- 60-second Multi-Monitor Gaze Clustering (`GazeClusterCalibrator`)
- Frozen calm P25 personal baselines, forehead-referenced Lab a* flush, speech/smile gating, side-profile guard
"""
from __future__ import annotations

import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TASK_CANDIDATES = (
    ROOT / "models" / "mediapipe" / "face_landmarker.task",
    ROOT / "models" / "face_landmarker.task",
)
FACE_TASK_PATH = next((p for p in _DEFAULT_TASK_CANDIDATES if p.exists()), _DEFAULT_TASK_CANDIDATES[0])

# Standard trading-stream PiP webcam zones (4 corners + stacked middle left/right + center strips)
_PIP_SCAN_ZONES: tuple[list[float], ...] = (
    [0.0, 0.06, 0.28, 0.34],    # Top-left webcam (covers 3-host stacked column top!)
    [0.0, 0.31, 0.28, 0.34],    # Mid-left webcam (prevents slicing middle host in 3-host studio stack!)
    [0.0, 0.54, 0.28, 0.38],    # Bottom-left webcam
    [0.72, 0.06, 0.28, 0.34],   # Top-right webcam
    [0.72, 0.31, 0.28, 0.34],   # Mid-right webcam
    [0.72, 0.54, 0.28, 0.38],   # Bottom-right webcam
    [0.26, 0.52, 0.48, 0.48],   # Bottom-center multi-host strip (e.g. 3-panel arena)
    [0.30, 0.0, 0.40, 0.42],    # Top-center PiP
)

L_EYE_H = (33, 133)
L_EYE_V = [(160, 144), (158, 153)]
R_EYE_H = (362, 263)
R_EYE_V = [(385, 380), (387, 373)]
MOUTH_H = (61, 291)
MOUTH_V = [(13, 14), (82, 87), (312, 317)]
LEFT_CHEEK_IDX = [117, 118, 119, 100, 126, 209, 129, 203, 206, 205, 50]
RIGHT_CHEEK_IDX = [346, 347, 348, 329, 355, 429, 358, 423, 426, 425, 280]
FOREHEAD_REF_IDX = [10, 338, 297, 151, 108, 67, 109]
HUD_CONTOUR_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    33, 133, 362, 263, 1, 61, 291, 13, 14, 70, 105, 336, 296,
]
# Structured semantic contours for broadcast-grade Brow / Eye / Iris / Lip rendering (0 ms extra CV cost!)
CONTOUR_LEFT_BROW = (70, 63, 105, 66, 107)
CONTOUR_RIGHT_BROW = (336, 296, 334, 293, 300)
CONTOUR_LEFT_EYE = (33, 160, 158, 133, 153, 144)
CONTOUR_RIGHT_EYE = (362, 385, 387, 263, 373, 380)
CONTOUR_OUTER_LIP = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def _euler_from_matrix(mat: np.ndarray) -> tuple[float, float, float]:
    """Extract (pitch, yaw, roll) in degrees from 4x4 facial transform matrix."""
    r = mat[:3, :3]
    sy = math.sqrt(float(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0]))
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
        yaw = math.degrees(math.atan2(float(-r[2, 0]), sy))
        roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    else:
        pitch = math.degrees(math.atan2(float(-r[1, 2]), float(r[1, 1])))
        yaw = math.degrees(math.atan2(float(-r[2, 0]), sy))
        roll = 0.0
    return (round(pitch, 1), round(yaw, 1), round(roll, 1))


def _compute_ear_mar(pts: np.ndarray) -> tuple[float, float]:
    lw = max(_dist(pts, *L_EYE_H), 1e-5)
    lv = (_dist(pts, *L_EYE_V[0]) + _dist(pts, *L_EYE_V[1])) * 0.5
    rw = max(_dist(pts, *R_EYE_H), 1e-5)
    rv = (_dist(pts, *R_EYE_V[0]) + _dist(pts, *R_EYE_V[1])) * 0.5
    ear = (lv / lw + rv / rw) * 0.5

    mw = max(_dist(pts, *MOUTH_H), 1e-5)
    mv = sum(_dist(pts, a, b) for a, b in MOUTH_V) / len(MOUTH_V)
    mar = mv / mw
    return (round(ear, 4), round(mar, 4))


def compute_av_lipsync(
    mouth_hist: list[tuple[int, float]] | deque[tuple[int, float]],
    audio_env: list[tuple[int, float]] | None,
) -> tuple[float, bool]:
    """
    Audio-Visual Lip-Sync Cross-Correlation (pure NumPy, <0.2ms).
    Correlates a face slot's mouth-opening envelope `(pts_ms, mouth_sig)` with the stream's
    8 Hz speech-gated audio envelope across lag shifts (-200..+200 ms) to tolerate HLS/DASH mux jitter.
    Returns `(lip_sync_score in [0, 1], audio_is_active)`.
    """
    if not audio_env or len(audio_env) < 5:
        return (0.0, False)
    a_pts = np.array([p[0] for p in audio_env], dtype=np.float64)
    a_val = np.array([p[1] for p in audio_env], dtype=np.float32)
    a_order = np.argsort(a_pts)
    a_pts = a_pts[a_order]
    a_val = a_val[a_order]

    audio_active = bool(float(np.max(a_val)) >= 0.10 and float(np.mean(a_val)) >= 0.03)
    if not audio_active or not mouth_hist or len(mouth_hist) < 4:
        return (0.0, audio_active)

    m_pts = np.array([p[0] for p in mouth_hist], dtype=np.float64)
    m_val = np.array([p[1] for p in mouth_hist], dtype=np.float32)
    m_order = np.argsort(m_pts)
    m_pts = m_pts[m_order]
    m_val = m_val[m_order]

    # Common overlapping PTS window on a 100ms grid
    t0 = max(float(m_pts[0]), float(a_pts[0]))
    t1 = min(float(m_pts[-1]), float(a_pts[-1]))
    if (t1 - t0) < 600.0:
        return (0.0, audio_active)

    grid = np.arange(t0, t1 + 1.0, 100.0, dtype=np.float64)
    if grid.size < 6:
        return (0.0, audio_active)

    m_seq = np.interp(grid, m_pts, m_val).astype(np.float32)
    if float(np.max(m_seq)) < 0.10:
        return (0.0, True)

    best_score = 0.0
    m_std = float(np.std(m_seq))
    m_z = (m_seq - float(np.mean(m_seq))) / (m_std + 1e-5)

    for lag_ms in (-200.0, -100.0, 0.0, 100.0, 200.0):
        a_seq = np.interp(grid + lag_ms, a_pts, a_val, left=0.0, right=0.0).astype(np.float32)
        a_std = float(np.std(a_seq))
        if m_std >= 0.02 and a_std >= 0.02:
            a_z = (a_seq - float(np.mean(a_seq))) / (a_std + 1e-5)
            corr = max(0.0, float(np.mean(m_z * a_z)))
        else:
            corr = 0.0
        # Co-activity gate prevents noise on a barely moving mouth from scoring high
        co_act = float(np.mean(np.minimum(m_seq, a_seq)))
        peak_gate = min(1.0, float(np.max(m_seq)) / 0.25)
        score = (corr * 0.65 + min(1.0, co_act * 2.1) * 0.35) * peak_gate
        if score > best_score:
            best_score = score

    return (round(min(1.0, max(0.0, best_score)), 3), True)


def _extract_facs_aus(
    bs: dict[str, float],
    *,
    blinks_last_5s: int,
    is_celebration_smile: bool,
    micro_applicable: bool,
    side_profile: bool,
) -> list[str]:
    """Map MediaPipe ARKit blendshapes to standardized FACS Action Units (zero extra compute)."""
    if not micro_applicable or side_profile:
        return []
    aus: list[str] = []
    brow_down = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) * 0.5
    if brow_down >= 0.34:
        aus.append("AU4")
    smile_l = bs.get("mouthSmileLeft", 0.0)
    smile_r = bs.get("mouthSmileRight", 0.0)
    if (not is_celebration_smile) and abs(smile_l - smile_r) >= 0.22:
        aus.append("AU12a")
    frown = (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0)) * 0.5
    if frown >= 0.32:
        aus.append("AU15")
    stretch = (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0)) * 0.5
    if stretch >= 0.30:
        aus.append("AU20")
    press = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) * 0.5
    if press >= 0.32 or bs.get("mouthRollLower", 0.0) >= 0.36:
        aus.append("AU24")
    if blinks_last_5s >= 3:
        aus.append("AU45")
    return aus


def _measure_region_a_star(bgr: np.ndarray, pts_px: np.ndarray, idxs: list[int], min_luma: int = 20) -> float | None:
    h, w = bgr.shape[:2]
    poly = np.clip(pts_px[idxs].astype(np.int32), [0, 0], [w - 1, h - 1])
    x, y, rw, rh = cv2.boundingRect(poly)
    if rw < 6 or rh < 6:
        return None
    crop = bgr[y : y + rh, x : x + rw]
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly - np.array([x, y]), 255)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    valid = (mask > 0) & (lab[:, :, 0] < 240) & (lab[:, :, 0] > min_luma)
    if int(valid.sum()) >= 14:
        return float(np.median(lab[:, :, 1][valid]))
    return None


def _measure_cheek_a_star(bgr: np.ndarray, pts_px: np.ndarray) -> float | None:
    """Monitor-glare-invariant relative cheek redness (returns None if forehead occluded)."""
    forehead_a = _measure_region_a_star(bgr, pts_px, FOREHEAD_REF_IDX)
    if forehead_a is None:
        return None
    cheeks = [
        v for v in (
            _measure_region_a_star(bgr, pts_px, LEFT_CHEEK_IDX),
            _measure_region_a_star(bgr, pts_px, RIGHT_CHEEK_IDX),
        )
        if v is not None
    ]
    if not cheeks:
        return None
    return round(float(np.mean(cheeks)) - forehead_a, 2)


def classify_cam_kind(
    face_bgr: np.ndarray,
    *,
    static_duration_s: float = 0.0,
    eye_to_face_h: float | None = None,
    blink_intervals: list[float] | None = None,
    has_face: bool = True,
) -> tuple[str, dict[str, Any]]:
    """
    Pure-OpenCV (<2ms) classifier distinguishing:
    - `static_logo`: unchanged graphic/PNG/logo for >= 4.0s
    - `avatar_2d_vtuber`: 2D cartoon / Live2D / stylized VTuber avatar
    - `human_real`: natural human webcam feed
    - `no_cam`: empty / chart-only
    """
    if face_bgr is None or face_bgr.size == 0 or face_bgr.shape[0] < 16 or face_bgr.shape[1] < 16:
        return ("no_cam", {})

    if static_duration_s >= 4.0:
        return ("static_logo", {"static_s": round(static_duration_s, 1)})

    small = cv2.resize(face_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # 1. Cell-shaded flat-color block ratio (8x8 blocks with very low internal std) + sharp Canny outlines
    blocks = gray.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
    block_stds = np.std(blocks.astype(np.float32), axis=1)
    flat_ratio = float(np.mean(block_stds < 4.2))
    edges = cv2.Canny(gray, 90, 200)
    edge_ratio = float(np.mean(edges > 0))

    # 2. YCrCb natural human skin chroma vs ultra-saturated cartoon paint
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 131) & (cr <= 176) & (cb >= 75) & (cb <= 130)
    skin_ratio = float(np.mean(skin_mask))

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    high_sat_ratio = float(np.mean(hsv[:, :, 1] > 175))

    # 3. Color quantization compactness (cartoons use few dominant flat palette bins)
    q_bgr = (small // 32).astype(np.uint16)
    packed = q_bgr[:, :, 0] * 64 + q_bgr[:, :, 1] * 8 + q_bgr[:, :, 2]
    uniq_bins = int(np.unique(packed).size)

    cues = 0
    reasons: list[str] = []
    if flat_ratio >= 0.42 and edge_ratio >= 0.08:
        cues += 1
        reasons.append("cell_shaded_outline")
    if flat_ratio >= 0.65 and uniq_bins <= 26:
        cues += 2
        reasons.append("flat_vector_palette")
    if high_sat_ratio >= 0.28 and skin_ratio < 0.16:
        cues += 1
        reasons.append("non_human_chroma")
    if eye_to_face_h is not None and eye_to_face_h >= 0.145:
        cues += 1
        reasons.append("anime_eye_ratio")
    if blink_intervals and len(blink_intervals) >= 4:
        arr_b = np.array(blink_intervals[-8:], dtype=np.float32)
        if float(np.mean(arr_b)) >= 2.0 and float(np.std(arr_b)) <= 0.14:
            cues += 1
            reasons.append("periodic_auto_blink")

    diag = {
        "flat_ratio": round(flat_ratio, 3),
        "edge_ratio": round(edge_ratio, 3),
        "skin_ratio": round(skin_ratio, 3),
        "high_sat_ratio": round(high_sat_ratio, 3),
        "uniq_bins": uniq_bins,
        "cues": cues,
        "reasons": reasons,
    }

    if cues >= 2:
        return ("avatar_2d_vtuber", diag)
    if not has_face:
        return ("no_cam", diag)
    return ("human_real", diag)


class GazeClusterCalibrator:
    """
    60-second Multi-Monitor Gaze Calibrator.
    Learns up to 3 natural gaze centers (e.g. main DOM monitor, side chart monitor, webcam)
    via pure-NumPy k-means so glancing at a secondary screen is never penalized as aversion.
    """

    def __init__(self, max_clusters: int = 3, min_samples: int = 35, max_samples: int = 180) -> None:
        self.max_clusters = max_clusters
        self.min_samples = min_samples
        self.max_samples = max_samples
        self._samples: list[tuple[float, float]] = []
        self.centers: list[tuple[float, float]] = []

    def reset(self) -> None:
        self._samples.clear()
        self.centers.clear()

    def update_and_score(self, gx: float, gy: float, is_calm: bool) -> float:
        if is_calm and len(self._samples) < self.max_samples:
            self._samples.append((gx, gy))
            if len(self._samples) in (self.min_samples, 75, 120, self.max_samples):
                self._fit()
        if not self.centers:
            return round(min(1.0, math.hypot(gx, gy)), 3)
        min_d = min(math.hypot(gx - cx, gy - cy) for cx, cy in self.centers)
        return round(min(1.0, min_d), 3)

    def _fit(self) -> None:
        pts = np.array(self._samples, dtype=np.float32)
        if len(pts) < self.min_samples:
            return
        k = min(self.max_clusters, max(2, len(pts) // 18))
        order = np.argsort(pts[:, 0])
        idxs = [int(order[int((i + 0.5) * len(pts) / k)]) for i in range(k)]
        centers = pts[idxs].copy()
        for _ in range(8):
            dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_c = centers.copy()
            for ci in range(k):
                mask = labels == ci
                if int(mask.sum()) >= 5:
                    new_c[ci] = np.mean(pts[mask], axis=0)
            if float(np.max(np.abs(new_c - centers))) < 1e-3:
                break
            centers = new_c
        merged: list[tuple[float, float]] = []
        for c in centers:
            cx, cy = round(float(c[0]), 3), round(float(c[1]), 3)
            if all(math.hypot(cx - mx, cy - my) >= 0.14 for mx, my in merged):
                merged.append((cx, cy))
        self.centers = merged or [(round(float(centers[0][0]), 3), round(float(centers[0][1]), 3))]


class PersonFaceSlot:
    """Isolated per-host state tracker for simultaneous multi-host streams (up to 4 faces per stream)."""

    def __init__(self, slot_id: str) -> None:
        self.slot_id = slot_id
        self.center: tuple[float, float, float] | None = None  # (cx, cy, area)
        self.last_seen_s: float = -100.0
        self._gaze_cal = GazeClusterCalibrator()
        self._cheek_hist: deque[float] = deque(maxlen=240)
        self._lip_hist: deque[float] = deque(maxlen=240)
        self._brow_hist: deque[float] = deque(maxlen=240)
        self._ear_hist: deque[float] = deque(maxlen=180)
        self._yaw_hist: deque[tuple[float, float]] = deque(maxlen=36)
        self._pitch_hist: deque[tuple[float, float]] = deque(maxlen=36)
        self._mar_hist: deque[tuple[float, float]] = deque(maxlen=18)
        self._mouth_env_hist: deque[tuple[int, float]] = deque(maxlen=40)
        self._blink_times: deque[float] = deque(maxlen=60)
        self._blink_state: str = "open"
        self._blink_start_s: float = 0.0
        self._last_t_s: float = -1.0
        self._visible_face_s: float = 0.0
        self._frames_seen: int = 0
        self._cam_kind_hist: deque[str] = deque(maxlen=9)
        self._prev_gray_32: np.ndarray | None = None
        self._static_since_s: float | None = None
        self.last_result: dict[str, Any] = {}

    def update(
        self,
        *,
        crop_bgr: np.ndarray,
        pts_crop: np.ndarray,
        pts_full_norm: np.ndarray,
        bs: dict[str, float],
        euler: tuple[float, float, float],
        frame_w: int,
        frame_h: int,
        t_s: float,
        pts_ms: int | None = None,
        cam_kind_override: str | None = None,
    ) -> dict[str, Any]:
        xs = pts_full_norm[:, 0]
        ys = pts_full_norm[:, 1]
        bx0, by0, bx1, by1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        face_bbox = [round(bx0, 4), round(by0, 4), round(bx1 - bx0, 4), round(by1 - by0, 4)]
        self.center = ((bx0 + bx1) * 0.5, (by0 + by1) * 0.5, (bx1 - bx0) * (by1 - by0))
        self.last_seen_s = t_s

        face_w_px = (bx1 - bx0) * frame_w
        face_h_px = (by1 - by0) * frame_h
        face_too_small = face_w_px < 32.0 or face_h_px < 36.0

        ear, mar = _compute_ear_mar(pts_crop)
        pitch, yaw, roll = euler

        dt_frame = (t_s - self._last_t_s) if (self._last_t_s >= 0 and t_s >= self._last_t_s) else 0.25
        if t_s < self._last_t_s:
            self._blink_times.clear()
            self._yaw_hist.clear()
            self._pitch_hist.clear()
            self._mar_hist.clear()
            self._mouth_env_hist.clear()
            self._blink_state = "open"
            self._static_since_s = None
            dt_frame = 0.25
        self._last_t_s = t_s
        if dt_frame < 5.0:
            self._visible_face_s += dt_frame
        fps_est = (1.0 / max(0.05, dt_frame)) if dt_frame < 5.0 else 0.0

        # Static logo vs animated pixel diff on cropped face box
        ch, cw = crop_bgr.shape[:2]
        fx0 = max(0, min(cw - 8, int(float(pts_crop[:, 0].min()))))
        fy0 = max(0, min(ch - 8, int(float(pts_crop[:, 1].min()))))
        fx1 = max(fx0 + 8, min(cw, int(float(pts_crop[:, 0].max()))))
        fy1 = max(fy0 + 8, min(ch, int(float(pts_crop[:, 1].max()))))
        face_patch = crop_bgr[fy0:fy1, fx0:fx1]
        static_dur_s = 0.0
        if face_patch.size > 0:
            g32 = cv2.resize(cv2.cvtColor(face_patch, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
            if self._prev_gray_32 is not None:
                mad = float(np.mean(np.abs(g32.astype(np.float32) - self._prev_gray_32.astype(np.float32))))
                if mad < 1.6:
                    if self._static_since_s is None:
                        self._static_since_s = t_s
                    static_dur_s = max(0.0, t_s - self._static_since_s)
                else:
                    self._static_since_s = None
            self._prev_gray_32 = g32

        # Eye-to-face height proportion for anime/cartoon detection
        lv_px = (_dist(pts_crop, *L_EYE_V[0]) + _dist(pts_crop, *L_EYE_V[1])) * 0.5
        rv_px = (_dist(pts_crop, *R_EYE_V[0]) + _dist(pts_crop, *R_EYE_V[1])) * 0.5
        eye_to_face_h = ((lv_px + rv_px) * 0.5) / max(10.0, float(fy1 - fy0))

        blink_intervals = [
            self._blink_times[i] - self._blink_times[i - 1]
            for i in range(1, len(self._blink_times))
            if self._blink_times[i] > self._blink_times[i - 1]
        ]

        if cam_kind_override and cam_kind_override != "unknown":
            cam_kind = cam_kind_override
            cam_diag: dict[str, Any] = {"override": True}
        else:
            raw_kind, cam_diag = classify_cam_kind(
                face_patch,
                static_duration_s=static_dur_s,
                eye_to_face_h=eye_to_face_h,
                blink_intervals=blink_intervals,
                has_face=True,
            )
            self._cam_kind_hist.append(raw_kind)
            cam_kind = Counter(self._cam_kind_hist).most_common(1)[0][0]

        micro_applicable = cam_kind == "human_real"
        side_profile = abs(yaw) > 40.0 or abs(pitch) > 25.0 or face_too_small

        # Active Speaker Detection mouth energy (works for BOTH real humans AND lip-synced 2D VTubers!)
        jaw_open = bs.get("jawOpen", 0.0)
        self._mar_hist.append((t_s, max(mar, jaw_open * 0.65)))
        recent_mar = [m for ts, m in self._mar_hist if 0.0 <= (t_s - ts) <= 1.6]
        mar_std = float(np.std(recent_mar)) if len(recent_mar) >= 3 else 0.0
        mouth_activity = round(min(1.0, mar_std * 4.2 + max(0.0, (mar - 0.17) * 1.4) + jaw_open * 0.45), 3)
        eff_pts_ms = int(pts_ms) if pts_ms is not None else int(max(0.0, t_s) * 1000.0)
        mouth_env_sig = min(1.0, max(0.0, (mar - 0.08) * 2.2) * 0.55 + jaw_open * 0.90)
        self._mouth_env_hist.append((eff_pts_ms, round(mouth_env_sig, 3)))

        if not side_profile and micro_applicable and ear > 0.12 and bs.get("eyeBlinkLeft", 0.0) < 0.25:
            self._ear_hist.append(ear)
        ear_base = float(np.percentile(self._ear_hist, 70)) if len(self._ear_hist) >= 15 else 0.24
        ear_close_thr = max(0.105, min(0.155, ear_base * 0.64))
        ear_open_thr = min(0.20, ear_close_thr + 0.022)

        smile_l = bs.get("mouthSmileLeft", 0.0)
        smile_r = bs.get("mouthSmileRight", 0.0)
        is_celebration_smile = ((smile_l + smile_r) * 0.5) > 0.45
        is_speaking_mouth = mar > 0.26

        blink_valid = fps_est >= 4.2 and not side_profile and not is_celebration_smile and micro_applicable
        max_blink_dur = max(0.45, min(0.65, dt_frame * 2.0))
        blink_bs = (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) * 0.5
        if blink_valid:
            if self._blink_state == "open":
                if ear < ear_close_thr or blink_bs > 0.52:
                    self._blink_state = "closed"
                    self._blink_start_s = t_s
            else:
                if ear > ear_open_thr and blink_bs < 0.34:
                    if 0.04 <= (t_s - self._blink_start_s) <= max_blink_dur:
                        self._blink_times.append(t_s)
                    self._blink_state = "open"
                elif (t_s - self._blink_start_s) > max_blink_dur + 0.25:
                    self._blink_state = "open"
        else:
            self._blink_state = "open"

        while self._blink_times and (t_s - self._blink_times[0]) > 60.0:
            self._blink_times.popleft()
        window_s = max(10.0, min(60.0, self._visible_face_s))
        blink_rate_pm = round(len(self._blink_times) * (60.0 / window_s), 1) if micro_applicable else None
        blinks_last_5s = sum(1 for bt in self._blink_times if (t_s - bt) <= 5.0) if blink_valid else 0

        if micro_applicable:
            lip_press = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) * 0.5
            lip_roll = bs.get("mouthRollLower", 0.0)
            lip_stretch = (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0)) * 0.5
            raw_lip_tension = min(1.0, lip_press * 0.65 + lip_roll * 0.55 + lip_stretch * 0.2)
            lip_tension = round(raw_lip_tension * 0.35 if (is_speaking_mouth or is_celebration_smile) else raw_lip_tension, 3)
            brow_tension = round(min(1.0, (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) * 0.45 + bs.get("browInnerUp", 0.0) * 0.40), 3)
            smile_asym = round(0.0 if (is_speaking_mouth or is_celebration_smile) else abs(smile_l - smile_r), 3)
            cheek_a = _measure_cheek_a_star(crop_bgr, pts_crop)
        else:
            lip_tension = 0.0
            brow_tension = 0.0
            smile_asym = 0.0
            cheek_a = None

        gaze_x = round((bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0) - bs.get("eyeLookOutLeft", 0.0) - bs.get("eyeLookInRight", 0.0)) * 0.5, 3)
        gaze_y = round((bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0) - bs.get("eyeLookUpLeft", 0.0) - bs.get("eyeLookUpRight", 0.0)) * 0.5, 3)
        gaze_aversion = self._gaze_cal.update_and_score(gaze_x, gaze_y, not side_profile and micro_applicable) if micro_applicable else 0.0

        lip_base_cur = float(np.percentile(self._lip_hist, 25)) if len(self._lip_hist) >= 15 else 0.15
        brow_base_cur = float(np.percentile(self._brow_hist, 25)) if len(self._brow_hist) >= 15 else 0.15
        is_calm_frame = (len(self._lip_hist) < 40) or (
            (lip_tension - lip_base_cur) < 0.18 and (brow_tension - brow_base_cur) < 0.18
        )
        if not side_profile and micro_applicable:
            self._frames_seen += 1
            if is_calm_frame:
                self._lip_hist.append(lip_tension)
                self._brow_hist.append(brow_tension)
                if cheek_a is not None:
                    self._cheek_hist.append(cheek_a)
        self._yaw_hist.append((t_s, yaw))
        self._pitch_hist.append((t_s, pitch))

        calibrated = self._frames_seen >= 30 and not face_too_small and micro_applicable
        lip_base = float(np.percentile(self._lip_hist, 25)) if len(self._lip_hist) >= 15 else 0.15
        brow_base = float(np.percentile(self._brow_hist, 25)) if len(self._brow_hist) >= 15 else 0.15
        cheek_base = float(np.percentile(self._cheek_hist, 25)) if len(self._cheek_hist) >= 15 else None
        cheek_flush_delta = round((cheek_a - cheek_base), 2) if (micro_applicable and cheek_a is not None and cheek_base is not None) else 0.0

        recent = [(ts, y) for ts, y in self._yaw_hist if 0.0 <= (t_s - ts) <= 2.2]
        head_shake = False
        if micro_applicable and len(recent) >= 5 and fps_est >= 3.5:
            ang_vels = []
            for i in range(1, len(recent)):
                dt_y = recent[i][0] - recent[i - 1][0]
                if 0.03 <= dt_y <= 0.6:
                    ang_vels.append((recent[i][1] - recent[i - 1][1]) / dt_y)
            sign_flips = 0
            for i in range(1, len(ang_vels)):
                if ang_vels[i - 1] * ang_vels[i] < -(22.0 * 22.0):
                    sign_flips += 1
            yaws_only = [y for _, y in recent]
            if sign_flips >= 2 and (max(yaws_only) - min(yaws_only)) >= 9.0:
                head_shake = True

        recent_p = [(ts, p) for ts, p in self._pitch_hist if 0.0 <= (t_s - ts) <= 2.2]
        head_nod = False
        if micro_applicable and len(recent_p) >= 5 and fps_est >= 3.0:
            p_vels = []
            for i in range(1, len(recent_p)):
                dt_p = recent_p[i][0] - recent_p[i - 1][0]
                if 0.03 <= dt_p <= 0.6:
                    p_vels.append((recent_p[i][1] - recent_p[i - 1][1]) / dt_p)
            p_flips = 0
            for i in range(1, len(p_vels)):
                if p_vels[i - 1] * p_vels[i] < -(18.0 * 18.0):
                    p_flips += 1
            pitches_only = [p for _, p in recent_p]
            if p_flips >= 2 and (max(pitches_only) - min(pitches_only)) >= 7.5:
                head_nod = True

        facs_aus = _extract_facs_aus(
            bs,
            blinks_last_5s=blinks_last_5s,
            is_celebration_smile=is_celebration_smile,
            micro_applicable=micro_applicable,
            side_profile=side_profile,
        )

        hud_pts = [[round(float(pts_full_norm[i, 0]), 4), round(float(pts_full_norm[i, 1]), 4)] for i in HUD_CONTOUR_IDX if i < len(pts_full_norm)]

        # Structured Brow / Eye / Iris / Lip contours + exact eye-line tilt angle for broadcast reticle & 3x Face Scope
        def _extract_poly(idxs: tuple[int, ...]) -> list[list[float]]:
            return [[round(float(pts_full_norm[i, 0]), 4), round(float(pts_full_norm[i, 1]), 4)] for i in idxs if i < len(pts_full_norm)]

        n_lm = len(pts_full_norm)
        if n_lm > 473:
            l_iris = [round(float(pts_full_norm[468, 0]), 4), round(float(pts_full_norm[468, 1]), 4)]
            r_iris = [round(float(pts_full_norm[473, 0]), 4), round(float(pts_full_norm[473, 1]), 4)]
        elif n_lm > 362:
            l_iris = [round(float((pts_full_norm[33, 0] + pts_full_norm[133, 0]) * 0.5), 4), round(float((pts_full_norm[33, 1] + pts_full_norm[133, 1]) * 0.5), 4)]
            r_iris = [round(float((pts_full_norm[362, 0] + pts_full_norm[263, 0]) * 0.5), 4), round(float((pts_full_norm[362, 1] + pts_full_norm[263, 1]) * 0.5), 4)]
        else:
            l_iris, r_iris = [], []

        eye_tilt_deg = 0.0
        if l_iris and r_iris:
            dx_e = (r_iris[0] - l_iris[0]) * float(frame_w)
            dy_e = (r_iris[1] - l_iris[1]) * float(frame_h)
            if abs(dx_e) > 2.0:
                eye_tilt_deg = round(math.degrees(math.atan2(dy_e, dx_e)), 1)

        brow_raise = bool(
            micro_applicable
            and not side_profile
            and ((bs.get("browInnerUp", 0.0) + bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0)) / 3.0 >= 0.34)
        )
        eye_wide = bool(
            micro_applicable
            and not side_profile
            and ((bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0)) * 0.5 >= 0.28)
        )

        face_contours = {
            "left_brow": _extract_poly(CONTOUR_LEFT_BROW),
            "right_brow": _extract_poly(CONTOUR_RIGHT_BROW),
            "left_eye": _extract_poly(CONTOUR_LEFT_EYE),
            "right_eye": _extract_poly(CONTOUR_RIGHT_EYE),
            "left_iris": l_iris,
            "right_iris": r_iris,
            "outer_lip": _extract_poly(CONTOUR_OUTER_LIP),
        }

        self.last_result = {
            "slot_id": self.slot_id,
            "face_detected": True,
            "cam_kind": cam_kind,
            "cam_diag": cam_diag,
            "micro_expression_applicable": micro_applicable,
            "calibrated": calibrated,
            "face_bbox": face_bbox,
            "face_points_2d": hud_pts,
            "face_contours": face_contours,
            "eye_tilt_deg": eye_tilt_deg,
            "brow_raise": brow_raise,
            "eye_wide": eye_wide,
            "head_euler_deg": [pitch, yaw, roll],
            "gaze_vec": [gaze_x, gaze_y],
            "ear": ear,
            "mar": mar,
            "mouth_activity": mouth_activity,
            "lip_sync_score": 0.0,
            "speaker_source": None,
            "facs_aus": facs_aus,
            "blink_rate_pm": blink_rate_pm,
            "blinks_last_5s": blinks_last_5s,
            "cheek_flush_delta": cheek_flush_delta if micro_applicable else None,
            "lip_tension": lip_tension if micro_applicable else None,
            "lip_delta": round(max(0.0, lip_tension - lip_base), 3) if micro_applicable else 0.0,
            "brow_tension": brow_tension if micro_applicable else None,
            "brow_delta": round(max(0.0, brow_tension - brow_base), 3) if micro_applicable else 0.0,
            "smile_asymmetry": smile_asym if micro_applicable else 0.0,
            "gaze_aversion": gaze_aversion,
            "head_shake": head_shake,
            "head_nod": head_nod,
            "side_profile": side_profile,
            "face_too_small": face_too_small,
        }
        return self.last_result


class FaceLiveAdapter:
    """
    Stateful per-stream multi-host real-time facial micro-expression & avatar classifier.
    Tracks up to 4 concurrent hosts in a single broadcast while automatically distinguishing
    `human_real` vs `avatar_2d_vtuber` vs `static_logo` vs `no_cam`.
    """

    def __init__(self, model_path: Path | None = None):
        resolved_path = model_path if model_path is not None else next(
            (p for p in _DEFAULT_TASK_CANDIDATES if p.exists()),
            FACE_TASK_PATH,
        )
        self._resolved_model_path: Path = resolved_path
        self.landmarker = None
        self._pip_landmarker = None
        self._pip_init_attempted = False
        self._video_mode = False
        if HAS_MEDIAPIPE and resolved_path.exists():
            try:
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(resolved_path)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                    num_faces=4,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                self._video_mode = True
            except Exception:
                try:
                    opts_img = mp_vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(resolved_path)),
                        output_face_blendshapes=True,
                        output_facial_transformation_matrixes=True,
                        num_faces=4,
                    )
                    self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts_img)
                except Exception:
                    self.landmarker = None

        self._last_mp_ts_ms: int = 0
        self._primary_center: tuple[float, float, float] | None = None
        self.cam_kind_override: str | None = None
        self._init_state()

    def _ensure_pip_landmarker(self) -> Any:
        """Lazily create IMAGE-mode PiP corner landmarker only on streams that actually need corner discovery (H2)."""
        if self._pip_landmarker is not None or self._pip_init_attempted:
            return self._pip_landmarker
        self._pip_init_attempted = True
        if HAS_MEDIAPIPE and self._resolved_model_path.exists():
            try:
                opts_pip = mp_vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(self._resolved_model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                    num_faces=2,
                    min_face_detection_confidence=0.40,
                    min_face_presence_confidence=0.40,
                )
                self._pip_landmarker = mp_vision.FaceLandmarker.create_from_options(opts_pip)
            except Exception:
                self._pip_landmarker = None
        return self._pip_landmarker

    def _init_state(self) -> None:
        self._slots: dict[str, PersonFaceSlot] = {}
        self._next_slot_idx: int = 0
        self.auto_webcam_roi: list[float] | None = None
        self._auto_pip_rois: list[list[float]] = []
        self._last_full_scan_s: float = -999.0
        self._last_pip_scan_s: float = -999.0
        self._roi_prev_gray: np.ndarray | None = None
        self._roi_static_since_s: float | None = None

    def reset_baseline(self) -> None:
        self._primary_center = None
        self._init_state()

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
        if self._pip_landmarker is not None:
            try:
                self._pip_landmarker.close()
            except Exception:
                pass
            self._pip_landmarker = None

    def _detect_on_crop(self, bgr: np.ndarray, roi_norm: list[float] | None, t_s: float) -> tuple[Any, int, int, int, int]:
        h, w = bgr.shape[:2]
        if roi_norm and len(roi_norm) == 4:
            rx, ry, rw, rh = roi_norm
            x0 = max(0, min(w - 16, int(rx * w)))
            y0 = max(0, min(h - 16, int(ry * h)))
            cw = max(16, min(w - x0, int(rw * w)))
            ch = max(16, min(h - y0, int(rh * h)))
            crop = bgr[y0 : y0 + ch, x0 : x0 + cw]
        else:
            x0, y0, cw, ch = 0, 0, w, h
            crop = bgr
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video_mode:
            ts_ms = max(self._last_mp_ts_ms + 1, int(max(0.0, t_s) * 1000))
            self._last_mp_ts_ms = ts_ms
            res = self.landmarker.detect_for_video(mp_img, ts_ms)
        else:
            res = self.landmarker.detect(mp_img)
        return res, x0, y0, cw, ch

    def _match_or_create_slot(self, cx: float, cy: float, used_ids: set[str]) -> PersonFaceSlot:
        best_slot: PersonFaceSlot | None = None
        best_dist = 0.20
        for sid, slot in self._slots.items():
            if sid in used_ids or slot.center is None:
                continue
            d = math.hypot(cx - slot.center[0], cy - slot.center[1])
            if d < best_dist:
                best_dist = d
                best_slot = slot
        if best_slot is not None:
            return best_slot
        if len(self._slots) < 4:
            sid = f"slot_{self._next_slot_idx}"
            self._next_slot_idx += 1
            slot = PersonFaceSlot(sid)
            self._slots[sid] = slot
            return slot
        # Reuse the oldest unseen slot cleanly
        oldest = min(
            (s for sid, s in self._slots.items() if sid not in used_ids),
            key=lambda s: s.last_seen_s,
            default=next(iter(self._slots.values())),
        )
        return oldest

    def _detect_pip_crops(
        self,
        bgr: np.ndarray,
        zones: list[list[float]],
        existing_centers: list[tuple[float, float]] | None = None,
        max_new: int = 4,
    ) -> list[tuple[Any, int, int, int, int, int]]:
        """Detect small PiP corner/strip webcam faces using lazily-loaded IMAGE-mode landmarker (deduplicated)."""
        pip_lm = self._ensure_pip_landmarker()
        if pip_lm is None or max_new <= 0:
            return []
        h, w = bgr.shape[:2]
        hits: list[tuple[Any, int, int, int, int, int]] = []
        seen_centers: list[tuple[float, float]] = list(existing_centers or [])
        for roi_norm in zones:
            rx, ry, rw, rh = roi_norm
            x0 = max(0, min(w - 16, int(rx * w)))
            y0 = max(0, min(h - 16, int(ry * h)))
            cw = max(16, min(w - x0, int(rw * w)))
            ch = max(16, min(h - y0, int(rh * h)))
            crop = bgr[y0 : y0 + ch, x0 : x0 + cw]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            try:
                res = pip_lm.detect(mp_img)
            except Exception:
                continue
            if not res or not res.face_landmarks:
                continue
            for idx, lm in enumerate(res.face_landmarks[:2]):
                cx = sum((x0 + p.x * cw) / w for p in lm) / max(1, len(lm))
                cy = sum((y0 + p.y * ch) / h for p in lm) / max(1, len(lm))
                if any(math.hypot(cx - sx, cy - sy) < 0.08 for sx, sy in seen_centers):
                    continue
                seen_centers.append((cx, cy))
                hits.append((res, idx, x0, y0, cw, ch))
                if len(hits) >= max_new:
                    return hits
        return hits

    def _build_pip_rois_from_hits(self, hits: list[tuple[Any, int, int, int, int, int]], w: int, h: int) -> list[list[float]]:
        rois: list[list[float]] = []
        for dres, didx, dx0, dy0, dcw, dch in hits:
            dlm = dres.face_landmarks[didx]
            xs = [(dx0 + p.x * dcw) / w for p in dlm]
            ys = [(dy0 + p.y * dch) / h for p in dlm]
            bx0, bx1 = min(xs), max(xs)
            by0, by1 = min(ys), max(ys)
            bw, bh = bx1 - bx0, by1 - by0
            px, py = max(0.06, bw * 1.4), max(0.08, bh * 1.4)
            rx0, ry0 = max(0.0, bx0 - px), max(0.0, by0 - py * 0.9)
            rx1, ry1 = min(1.0, bx1 + px), min(1.0, by1 + py * 1.1)
            rois.append([round(rx0, 3), round(ry0, 3), round(rx1 - rx0, 3), round(ry1 - ry0, 3)])
        return rois[:4]

    def process_frame(
        self,
        bgr: np.ndarray,
        t_s: float,
        user_webcam_roi: list[float] | None = None,
        audio_env: list[tuple[int, float]] | None = None,
        pts_ms: int | None = None,
    ) -> dict[str, Any]:
        if self.landmarker is None or bgr is None or bgr.size == 0:
            return {
                "face_detected": False,
                "calibrated": False,
                "cam_kind": self.cam_kind_override or "no_cam",
                "micro_expression_applicable": False,
                "sub_hosts": [],
                "reason": "mediapipe_unavailable",
            }

        h, w = bgr.shape[:2]
        # Periodically scan full frame (every 5s) when no manual single-webcam ROI is locked so multi-host cams are discovered!
        if user_webcam_roi is not None:
            roi = user_webcam_roi
        elif (t_s - self._last_full_scan_s) >= 5.0 or len(self._slots) > 1 or self.auto_webcam_roi is None:
            self._last_full_scan_s = t_s
            roi = None
        else:
            roi = self.auto_webcam_roi

        res, x0, y0, cw, ch = self._detect_on_crop(bgr, roi, t_s)
        if (not res.face_landmarks) and (roi is not None) and (user_webcam_roi is None) and (t_s - self._last_full_scan_s > 4.0):
            self._last_full_scan_s = t_s
            res, x0, y0, cw, ch = self._detect_on_crop(bgr, None, t_s)

        # Build unified list of detected face tuples: (mp_res, lm_idx, x0, y0, cw, ch)
        detections: list[tuple[Any, int, int, int, int, int]] = []
        existing_centers: list[tuple[float, float]] = []
        if res.face_landmarks:
            for idx in range(min(4, len(res.face_landmarks))):
                detections.append((res, idx, x0, y0, cw, ch))
                lm = res.face_landmarks[idx]
                existing_centers.append((
                    sum((x0 + p.x * cw) / w for p in lm) / max(1, len(lm)),
                    sum((y0 + p.y * ch) / h for p in lm) / max(1, len(lm)),
                ))
            if roi is None and len(detections) >= 4:
                self._auto_pip_rois = []

        # H2 & L11: Run PiP corner/column discovery BOTH on 0 full-frame faces AND on partial multi-host hits (< 4)!
        if user_webcam_roi is None and len(detections) < 4:
            need_more = 4 - len(detections)
            pip_hits: list[tuple[Any, int, int, int, int, int]] = []
            rescan_interval = 1.5 if not detections else 5.0
            full_pip_due = (t_s - self._last_pip_scan_s) >= rescan_interval
            if self._auto_pip_rois and not full_pip_due:
                pip_hits = self._detect_pip_crops(bgr, self._auto_pip_rois, existing_centers=existing_centers, max_new=need_more)
                if not pip_hits and not detections:
                    # L11: Host moved/left cached PiP box -> allow faster full corner rescan
                    self._auto_pip_rois = []
                    full_pip_due = True
            if full_pip_due:
                # Periodically scan ALL PiP zones (not just cached 1-host box!) so 2nd/3rd stacked hosts are discovered!
                self._last_pip_scan_s = t_s
                pip_hits = self._detect_pip_crops(bgr, list(_PIP_SCAN_ZONES), existing_centers=existing_centers, max_new=need_more)
                if pip_hits:
                    self._auto_pip_rois = self._build_pip_rois_from_hits(pip_hits, w, h)
                elif not detections:
                    self._auto_pip_rois = []
            if pip_hits:
                detections.extend(pip_hits)

        if not detections:
            # Inspect manual webcam ROI (if provided) to distinguish static PNG logo vs non-human 2D avatar vs no_cam
            fallback_kind = self.cam_kind_override or "no_cam"
            if self.cam_kind_override is None and user_webcam_roi and len(user_webcam_roi) == 4:
                rx, ry, rw, rh = user_webcam_roi
                px0 = max(0, min(w - 16, int(rx * w)))
                py0 = max(0, min(h - 16, int(ry * h)))
                pw = max(16, min(w - px0, int(rw * w)))
                ph = max(16, min(h - py0, int(rh * h)))
                patch = bgr[py0 : py0 + ph, px0 : px0 + pw]
                g32 = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
                static_s = 0.0
                if self._roi_prev_gray is not None:
                    mad = float(np.mean(np.abs(g32.astype(np.float32) - self._roi_prev_gray.astype(np.float32))))
                    if mad < 1.6:
                        if self._roi_static_since_s is None:
                            self._roi_static_since_s = t_s
                        static_s = max(0.0, t_s - self._roi_static_since_s)
                    else:
                        self._roi_static_since_s = None
                self._roi_prev_gray = g32
                fallback_kind, _ = classify_cam_kind(patch, static_duration_s=static_s, has_face=False)

            return {
                "face_detected": False,
                "calibrated": False,
                "cam_kind": fallback_kind,
                "micro_expression_applicable": False,
                "webcam_roi": user_webcam_roi or self.auto_webcam_roi,
                "sub_hosts": [],
            }

        used_ids: set[str] = set()
        slot_results: list[dict[str, Any]] = []

        for dres, idx, dx0, dy0, dcw, dch in detections[:4]:
            lm = dres.face_landmarks[idx]
            crop_bgr = bgr[dy0 : dy0 + dch, dx0 : dx0 + dcw]
            pts_crop = np.array([[p.x * dcw, p.y * dch] for p in lm], dtype=np.float32)
            pts_full_norm = np.array([[(dx0 + p.x * dcw) / w, (dy0 + p.y * dch) / h] for p in lm], dtype=np.float32)
            cx = float(pts_full_norm[:, 0].mean())
            cy = float(pts_full_norm[:, 1].mean())
            slot = self._match_or_create_slot(cx, cy, used_ids)
            used_ids.add(slot.slot_id)

            bs = {}
            if dres.face_blendshapes and idx < len(dres.face_blendshapes):
                bs = {b.category_name: float(b.score) for b in dres.face_blendshapes[idx]}
            euler = (0.0, 0.0, 0.0)
            if dres.facial_transformation_matrixes and idx < len(dres.facial_transformation_matrixes):
                euler = _euler_from_matrix(np.array(dres.facial_transformation_matrixes[idx]))

            sres = slot.update(
                crop_bgr=crop_bgr,
                pts_crop=pts_crop,
                pts_full_norm=pts_full_norm,
                bs=bs,
                euler=euler,
                frame_w=w,
                frame_h=h,
                t_s=t_s,
                pts_ms=pts_ms,
                cam_kind_override=self.cam_kind_override,
            )
            ls_score, _ = compute_av_lipsync(slot._mouth_env_hist, audio_env)
            sres["lip_sync_score"] = ls_score
            slot_results.append(sres)

        # Prune stale slots unseen for > 18 seconds
        for sid in list(self._slots.keys()):
            if (t_s - self._slots[sid].last_seen_s) > 18.0:
                self._slots.pop(sid, None)

        # Hybrid Real + VTuber Priority: prefer `human_real` over cartoon avatars when selecting primary face!
        def _primary_rank(r: dict[str, Any]) -> float:
            bx0, by0, bw, bh = r["face_bbox"]
            cx, cy, area = bx0 + bw * 0.5, by0 + bh * 0.5, bw * bh
            human_bonus = 10.0 if r["cam_kind"] == "human_real" else (1.0 if r["cam_kind"] == "avatar_2d_vtuber" else 0.0)
            if self._primary_center is not None:
                pcx, pcy, parea = self._primary_center
                dist = math.hypot(cx - pcx, cy - pcy)
                scale_diff = abs(area - parea) / max(1e-4, parea)
                return human_bonus - dist * 3.0 - scale_diff * 0.5 + area * 0.6
            return human_bonus + area

        primary = max(slot_results, key=_primary_rank)
        pbx0, pby0, pbw, pbh = primary["face_bbox"]
        self._primary_center = (pbx0 + pbw * 0.5, pby0 + pbh * 0.5, pbw * pbh)

        if user_webcam_roi is None and len(slot_results) == 1 and not primary.get("face_too_small"):
            pad_x = max(0.08, pbw * 1.1)
            pad_y = max(0.10, pbh * 1.1)
            rx0 = max(0.0, pbx0 - pad_x)
            ry0 = max(0.0, pby0 - pad_y * 0.7)
            rx1 = min(1.0, pbx0 + pbw + pad_x)
            ry1 = min(1.0, pby0 + pbh + pad_y * 1.3)
            self.auto_webcam_roi = [round(rx0, 3), round(ry0, 3), round(rx1 - rx0, 3), round(ry1 - ry0, 3)]

        # Identify active speaker slot using Audio-Visual Lip-Sync first, then mouth-energy fallback!
        sorted_slots = sorted(slot_results, key=lambda r: (round(r["face_bbox"][1], 1), r["face_bbox"][0]))
        _, audio_active = compute_av_lipsync([], audio_env)
        active_speaker_slot_id: str | None = None
        speaker_source: str | None = None

        if audio_active:
            ranked_ls = sorted(sorted_slots, key=lambda r: float(r.get("lip_sync_score", 0.0)), reverse=True)
            best_ls = float(ranked_ls[0].get("lip_sync_score", 0.0))
            second_ls = float(ranked_ls[1].get("lip_sync_score", 0.0)) if len(ranked_ls) >= 2 else 0.0
            if best_ls >= 0.32 and (len(ranked_ls) == 1 or (best_ls - second_ls) >= 0.05 or second_ls < 0.28):
                active_speaker_slot_id = ranked_ls[0]["slot_id"]
                speaker_source = "av_lipsync"
            elif all(float(r.get("lip_sync_score", 0.0)) < 0.20 and float(r.get("mouth_activity", 0.0)) < 0.14 for r in sorted_slots):
                active_speaker_slot_id = None
                speaker_source = "offcam_guest"
            else:
                top_mouth = max(sorted_slots, key=lambda r: r["mouth_activity"])
                if top_mouth["mouth_activity"] >= 0.11:
                    active_speaker_slot_id = top_mouth["slot_id"]
                    speaker_source = "mouth_only"
        else:
            top_mouth = max(sorted_slots, key=lambda r: r["mouth_activity"])
            if top_mouth["mouth_activity"] >= 0.085:
                active_speaker_slot_id = top_mouth["slot_id"]
                speaker_source = "mouth_only"

        sub_hosts_compact = []
        for idx, sr in enumerate(sorted_slots):
            is_spk = sr["slot_id"] == active_speaker_slot_id
            sub_hosts_compact.append({
                "slot_id": sr["slot_id"],
                "label": f"Host #{idx + 1}",
                "cam_kind": sr["cam_kind"],
                "bbox": sr["face_bbox"],
                "speaking": is_spk,
                "mouth_activity": sr["mouth_activity"],
                "lip_sync_score": float(sr.get("lip_sync_score", 0.0)),
                "speaker_source": speaker_source if is_spk else None,
                "facs_aus": list(sr.get("facs_aus") or []),
                "face_detected": True,
                "calibrated": sr["calibrated"],
                "head_euler_deg": sr["head_euler_deg"],
                "gaze_vec": sr["gaze_vec"],
                "ear": sr["ear"],
                "mar": sr["mar"],
                "blink_rate_pm": sr["blink_rate_pm"],
                "cheek_flush_delta": sr["cheek_flush_delta"],
                "lip_tension": sr["lip_tension"],
            })

        out = dict(primary)
        out["webcam_roi"] = user_webcam_roi or self.auto_webcam_roi
        out["sub_hosts"] = sub_hosts_compact
        out["active_speaker_slot_id"] = active_speaker_slot_id
        out["speaker_source"] = speaker_source
        return out
