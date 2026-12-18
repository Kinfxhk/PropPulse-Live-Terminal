"""
4-Signal Action & Order-Execution Detector (Phase-1 Hardened):
Distinguishes `IDLE_CHAT` vs `PLAYING_MOUSE` vs `STALKING_ENTRY` vs `ORDER_CLICK`
— and strictly emits `！` whenever evidence conflicts or is insufficient (no guessing!).

Phase-1 Fixes:
- Thread-safe `threading.Lock()` guarding `_click_timestamps` (eliminates RuntimeError crash!)
- Excludes `webcam_roi` overlap from `dom_crop` (nodding head in bottom-right PiP never triggers DOM flash!)
- Full-frame coordinate kinematics for shoulder width & BOTH shoulders (`plm[11]` + `plm[12]`)
  normalized by `dt` (FPS-invariant, handles left-handed & mirrored webcams, decoupled from `auto_webcam_roi`!)
- Persistent `hand_near_face` across odd/even frames (eliminates 50% HUD strobe!)
- Consistent `order_modalities` vs `order_score` (zero-click ticking DOM alone cannot fake ORDER_CLICK!)
- `reset_baseline()` for shared-network host handoffs
"""
from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision as mp_vision
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False

ROOT = Path(__file__).resolve().parent.parent
POSE_TASK_PATH = ROOT / "models" / "mediapipe" / "pose_landmarker_lite.task"
HAND_TASK_PATH = ROOT / "models" / "mediapipe" / "hand_landmarker.task"

UPPER_BODY_IDX = [0, 11, 12, 13, 14, 15, 16]


class ActionOrderDetector:
    def __init__(
        self,
        pose_path: Path = POSE_TASK_PATH,
        hand_path: Path = HAND_TASK_PATH,
        enable_hands: bool = True,
    ):
        self.pose = None
        self.hand = None
        self._pose_video_mode = False
        self._hand_video_mode = False
        self._last_pose_ts_ms = 0
        self._last_hand_ts_ms = 0
        self.enable_hands = enable_hands
        self._click_lock = threading.Lock()

        if HAS_MEDIAPIPE and pose_path.exists():
            try:
                self.pose = mp_vision.PoseLandmarker.create_from_options(
                    mp_vision.PoseLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(pose_path)),
                        running_mode=mp_vision.RunningMode.VIDEO,
                        num_poses=1,
                        min_pose_detection_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
                )
                self._pose_video_mode = True
            except Exception:
                try:
                    self.pose = mp_vision.PoseLandmarker.create_from_options(
                        mp_vision.PoseLandmarkerOptions(
                            base_options=BaseOptions(model_asset_path=str(pose_path)),
                            num_poses=1,
                        )
                    )
                except Exception:
                    self.pose = None

        if HAS_MEDIAPIPE and enable_hands and hand_path.exists():
            try:
                self.hand = mp_vision.HandLandmarker.create_from_options(
                    mp_vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(hand_path)),
                        running_mode=mp_vision.RunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
                )
                self._hand_video_mode = True
            except Exception:
                try:
                    self.hand = mp_vision.HandLandmarker.create_from_options(
                        mp_vision.HandLandmarkerOptions(
                            base_options=BaseOptions(model_asset_path=str(hand_path)),
                            num_hands=2,
                        )
                    )
                except Exception:
                    self.hand = None

        self._init_state()

    def _init_state(self) -> None:
        self._shoulder_width_hist: deque[float] = deque(maxlen=160)
        self._l_shoulder_hist: deque[tuple[float, float, float]] = deque(maxlen=25)
        self._r_shoulder_hist: deque[tuple[float, float, float]] = deque(maxlen=25)
        self._l_wrist_hist: deque[tuple[float, float, float]] = deque(maxlen=25)
        self._r_wrist_hist: deque[tuple[float, float, float]] = deque(maxlen=25)
        self._sw_recent: deque[tuple[float, float]] = deque(maxlen=12)
        self._prev_chart_gray: np.ndarray | None = None
        self._prev_dom_gray: np.ndarray | None = None
        with self._click_lock:
            self._click_timestamps: deque[float] = deque(maxlen=40)
        self._frame_idx: int = 0
        self._last_hand_near_face: bool = False
        self._last_hand_bboxes: list[list[float]] = []
        self._last_hand_points: list[list[list[float]]] = []
        self._last_hand_gesture: str | None = None

    def reset_baseline(self) -> None:
        self._init_state()

    def close(self) -> None:
        for eng in (self.pose, self.hand):
            if eng is not None:
                try:
                    eng.close()
                except Exception:
                    pass
        self.pose = None
        self.hand = None

    def register_audio_clicks(self, t_s: float, click_count: int) -> None:
        with self._click_lock:
            for _ in range(max(0, click_count)):
                self._click_timestamps.append(t_s)
            while self._click_timestamps and (t_s - self._click_timestamps[0]) > 10.0:
                self._click_timestamps.popleft()

    @staticmethod
    def _shoulder_speed_stats(hist: deque[tuple[float, float, float]]) -> tuple[float, float]:
        """Compute FPS-invariant (avg_speed, last_speed) in normalized full-frame units/sec."""
        items = list(hist)[-8:]
        if len(items) < 4:
            return (0.0, 0.0)
        speeds = []
        for i in range(1, len(items)):
            dt = items[i][0] - items[i - 1][0]
            if 0.03 <= dt <= 1.2:
                d = float(np.hypot(items[i][1] - items[i - 1][1], items[i][2] - items[i - 1][2]))
                speeds.append(d / dt)
        if not speeds:
            return (0.0, 0.0)
        return (float(np.mean(speeds)), float(speeds[-1]))

    def process_frame(
        self,
        bgr: np.ndarray,
        t_s: float,
        webcam_roi: list[float] | None,
        dom_roi: list[float] | None,
        face_info: dict[str, Any],
        degraded_level: int = 0,
    ) -> dict[str, Any]:
        self._frame_idx += 1
        h, w = bgr.shape[:2]

        # Thread-safe audio click snapshot
        with self._click_lock:
            while self._click_timestamps and (t_s - self._click_timestamps[0]) > 10.0:
                self._click_timestamps.popleft()
            clicks_10s = len(self._click_timestamps)
            clicks_2s = sum(1 for ct in self._click_timestamps if (t_s - ct) <= 2.2)

        # ---- 1. Screen DOM & Main Chart Diff (masking out webcam_roi overlap!) ----
        eff_dom = dom_roi or [0.72, 0.10, 0.27, 0.78]
        dx0, dy0 = max(0, int(eff_dom[0] * w)), max(0, int(eff_dom[1] * h))
        dx1, dy1 = min(w, int((eff_dom[0] + eff_dom[2]) * w)), min(h, int((eff_dom[1] + eff_dom[3]) * h))
        dom_flash = 0.0
        chart_motion = 0.0

        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if dx1 - dx0 > 16 and dy1 - dy0 > 16:
            dom_region = gray_full[dy0:dy1, dx0:dx1].copy()
            # Zero out any overlap with webcam PiP so nodding heads NEVER trigger DOM flash!
            if webcam_roi and len(webcam_roi) == 4:
                wx0 = max(dx0, int(webcam_roi[0] * w)) - dx0
                wy0 = max(dy0, int(webcam_roi[1] * h)) - dy0
                wx1 = min(dx1, int((webcam_roi[0] + webcam_roi[2]) * w)) - dx0
                wy1 = min(dy1, int((webcam_roi[1] + webcam_roi[3]) * h)) - dy0
                if wx1 > wx0 and wy1 > wy0:
                    dom_region[wy0:wy1, wx0:wx1] = 0
            dom_gray = cv2.resize(dom_region, (96, 128))
            if self._prev_dom_gray is not None:
                diff_dom = cv2.absdiff(dom_gray, self._prev_dom_gray)
                dom_flash = float(np.mean(diff_dom > 24))
            self._prev_dom_gray = dom_gray

        chart_small = cv2.resize(gray_full, (160, 90))
        if self._prev_chart_gray is not None:
            diff_ch = cv2.absdiff(chart_small, self._prev_chart_gray)
            chart_motion = float(np.mean(diff_ch > 18))
        self._prev_chart_gray = chart_small

        # ---- 2. Webcam Upper-Body Pose & Hand Tracking (Full-Frame Coordinates!) ----
        pose_points: list[list[float]] = []
        hand_bboxes: list[list[float]] = list(self._last_hand_bboxes)
        hand_points_2d: list[list[list[float]]] = list(self._last_hand_points)
        hand_near_face: bool = self._last_hand_near_face
        hand_gesture: str | None = self._last_hand_gesture
        forward_lean = False
        recoil_back = False
        hands_up = False
        posture_freeze = False
        arm_impulse = False
        wrist_impulse = False
        wide_arm_motion = False
        lean_pct = 0.0
        peak_wrist_speed = 0.0
        motion_energy = 0.0

        if webcam_roi and self.pose is not None and degraded_level < 2:
            rx0, ry0 = max(0, int(webcam_roi[0] * w)), max(0, int(webcam_roi[1] * h))
            rw = max(16, min(w - rx0, int(webcam_roi[2] * w)))
            rh = max(16, min(h - ry0, int(webcam_roi[3] * h)))
            crop = bgr[ry0 : ry0 + rh, rx0 : rx0 + rw]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            if self._pose_video_mode:
                p_ts = max(self._last_pose_ts_ms + 1, int(max(0.0, t_s) * 1000))
                self._last_pose_ts_ms = p_ts
                pres = self.pose.detect_for_video(mp_img, p_ts)
            else:
                pres = self.pose.detect(mp_img)
            if pres.pose_landmarks:
                plm = pres.pose_landmarks[0]
                for idx in UPPER_BODY_IDX:
                    if idx < len(plm) and plm[idx].visibility > 0.35:
                        nx = (rx0 + plm[idx].x * rw) / w
                        ny = (ry0 + plm[idx].y * rh) / h
                        pose_points.append([round(nx, 4), round(ny, 4), idx])

                # Measure shoulder width, lean-in / recoil-back, & BOTH shoulder + wrist kinematics
                ls, rs = plm[11], plm[12]
                shoulder_y_ref: float | None = None
                if ls.visibility > 0.4 and rs.visibility > 0.4:
                    ls_fx = (rx0 + float(ls.x) * rw) / w
                    ls_fy = (ry0 + float(ls.y) * rh) / h
                    rs_fx = (rx0 + float(rs.x) * rw) / w
                    rs_fy = (ry0 + float(rs.y) * rh) / h
                    shoulder_y_ref = (ls_fy + rs_fy) * 0.5

                    sw_full = abs(ls_fx - rs_fx)
                    self._sw_recent.append((t_s, sw_full))
                    if len(self._shoulder_width_hist) < 35 or sw_full <= float(np.median(self._shoulder_width_hist)) * 1.09:
                        self._shoulder_width_hist.append(sw_full)
                    if len(self._shoulder_width_hist) >= 20:
                        base_sw = max(1e-4, float(np.median(self._shoulder_width_hist)))
                        lean_pct = round(((sw_full - base_sw) / base_sw) * 100.0, 1)
                        if sw_full > base_sw * 1.11:
                            forward_lean = True
                        elif sw_full < base_sw * 0.89:
                            recoil_back = True
                        # Sudden fast pull-back recoil (e.g. flinching back on stop-out)
                        if len(self._sw_recent) >= 3:
                            t_prev, sw_prev = self._sw_recent[-3]
                            dt_sw = t_s - t_prev
                            if 0.15 <= dt_sw <= 1.2 and ((sw_full - sw_prev) / base_sw) <= -0.10:
                                recoil_back = True

                    self._l_shoulder_hist.append((t_s, ls_fx, ls_fy))
                    self._r_shoulder_hist.append((t_s, rs_fx, rs_fy))
                    l_avg, l_last = self._shoulder_speed_stats(self._l_shoulder_hist)
                    r_avg, r_last = self._shoulder_speed_stats(self._r_shoulder_hist)
                    avg_v = max(l_avg, r_avg)
                    last_v = max(l_last, r_last)
                    if avg_v > 0.0:
                        if avg_v < 0.015:
                            posture_freeze = True
                        elif avg_v > 0.075:
                            wide_arm_motion = True
                        if last_v > max(0.035, avg_v * 2.5) and avg_v < 0.060:
                            arm_impulse = True
                    motion_energy = round(min(1.0, max(avg_v, last_v * 0.5) * 9.0), 3)

                # Wrist kinematics (`plm[15]` left wrist, `plm[16]` right wrist): catches hotkey/mouse strikes & hands-up!
                lw_lm, rw_lm = plm[15], plm[16]
                raised_wrists = 0
                if lw_lm.visibility > 0.35:
                    lwx = (rx0 + float(lw_lm.x) * rw) / w
                    lwy = (ry0 + float(lw_lm.y) * rh) / h
                    self._l_wrist_hist.append((t_s, lwx, lwy))
                    if shoulder_y_ref is not None and lwy < shoulder_y_ref - 0.015:
                        raised_wrists += 1
                if rw_lm.visibility > 0.35:
                    rwx = (rx0 + float(rw_lm.x) * rw) / w
                    rwy = (ry0 + float(rw_lm.y) * rh) / h
                    self._r_wrist_hist.append((t_s, rwx, rwy))
                    if shoulder_y_ref is not None and rwy < shoulder_y_ref - 0.015:
                        raised_wrists += 1
                if raised_wrists >= 2:
                    hands_up = True

                lw_avg, lw_last = self._shoulder_speed_stats(self._l_wrist_hist)
                rw_avg, rw_last = self._shoulder_speed_stats(self._r_wrist_hist)
                w_avg = max(lw_avg, rw_avg)
                w_last = max(lw_last, rw_last)
                peak_wrist_speed = round(max(w_avg, w_last), 4)
                if w_last > max(0.065, w_avg * 2.4) and w_avg < 0.14 and not wide_arm_motion:
                    wrist_impulse = True
                    arm_impulse = True
                if peak_wrist_speed > 0.0:
                    motion_energy = round(min(1.0, max(motion_energy, peak_wrist_speed * 5.0)), 3)

            # Hand detection every 2nd frame; persist result across odd frames (no 50% strobe!)
            if self.hand is not None and degraded_level == 0 and (self._frame_idx % 2 == 0):
                if self._hand_video_mode:
                    h_ts = max(self._last_hand_ts_ms + 1, int(max(0.0, t_s) * 1000))
                    self._last_hand_ts_ms = h_ts
                    hres = self.hand.detect_for_video(mp_img, h_ts)
                else:
                    hres = self.hand.detect(mp_img)
                fb = face_info.get("face_bbox")
                new_hbs: list[list[float]] = []
                new_hpts: list[list[list[float]]] = []
                new_near = False
                new_gesture: str | None = "hands_up" if hands_up else None
                # Key articulated hand landmarks: wrist(0), thumb(4), index(5,8), middle(12), ring(16), pinky(17,20)
                _KEY_HAND_IDX = (0, 4, 5, 8, 12, 16, 17, 20)
                for hlm in (hres.hand_landmarks or []):
                    hxs = [(rx0 + p.x * rw) / w for p in hlm]
                    hys = [(ry0 + p.y * rh) / h for p in hlm]
                    hb = [round(min(hxs), 4), round(min(hys), 4), round(max(hxs) - min(hxs), 4), round(max(hys) - min(hys), 4)]
                    new_hbs.append(hb)
                    pts_compact = [
                        [round(hxs[k], 4), round(hys[k], 4)]
                        for k in _KEY_HAND_IDX
                        if k < len(hxs)
                    ]
                    new_hpts.append(pts_compact)
                    if fb:
                        cx, cy = hb[0] + hb[2] * 0.5, hb[1] + hb[3] * 0.5
                        if (fb[0] - 0.025 <= cx <= fb[0] + fb[2] + 0.025) and (fb[1] - 0.025 <= cy <= fb[1] + fb[3] + 0.045):
                            new_near = True
                            # Distinguish chin/mouth rest vs upper-face touch
                            if cy >= fb[1] + fb[3] * 0.62:
                                new_gesture = "chin_rest"
                            else:
                                new_gesture = "face_touch"
                hand_bboxes = new_hbs
                hand_points_2d = new_hpts
                hand_near_face = new_near
                hand_gesture = new_gesture
                self._last_hand_bboxes = new_hbs
                self._last_hand_points = new_hpts
                self._last_hand_near_face = new_near
                self._last_hand_gesture = new_gesture
        else:
            hand_bboxes = []
            hand_points_2d = []
            hand_near_face = False
            hand_gesture = None
            self._last_hand_bboxes = []
            self._last_hand_points = []
            self._last_hand_near_face = False
            self._last_hand_gesture = None

        # ---- 3. 4-Signal Action Decision with Strict `！` No-Guessing Guard ----
        dom_specificity = dom_flash / (chart_motion + 0.015)
        localized_dom_flash = (dom_flash > 0.042) and (dom_specificity >= 1.85 or dom_flash > 0.11)

        signals: list[str] = []
        if forward_lean:
            signals.append("身體前傾盯盤")
        if recoil_back:
            signals.append("突然後仰/退縮")
        if hands_up:
            signals.append("雙手舉高/抱頭反應")
        if posture_freeze:
            signals.append("姿態定格鎖定")
        if wrist_impulse:
            signals.append("手腕微點擊衝量")
        elif arm_impulse:
            signals.append("肩臂微點擊動作")
        if wide_arm_motion:
            signals.append("大幅滑鼠/手勢擺動")
        if hand_near_face:
            signals.append("手部觸臉(安撫/緊張)")
        if face_info.get("head_nod"):
            signals.append("點頭確認動作")
        if localized_dom_flash:
            signals.append("DOM/下單區局部變動")
        if clicks_2s >= 1:
            signals.append(f"偵測點擊/熱鍵聲({clicks_2s})")

        face_ok = bool(face_info.get("face_detected"))
        gaze_locked = face_ok and float(face_info.get("gaze_aversion", 1.0)) < 0.32
        if gaze_locked and posture_freeze:
            signals.append("視線緊鎖圖表")

        motion_metrics = {
            "lean_pct": lean_pct,
            "motion_energy": motion_energy,
            "wrist_speed": peak_wrist_speed,
            "recoil_back": recoil_back,
            "hands_up": hands_up,
            "hand_gesture": hand_gesture,
        }

        if not face_ok and not pose_points and not localized_dom_flash and clicks_10s == 0:
            return {
                "state": "！",
                "confidence": 0.0,
                "display_text": "！ 無法判斷動作(無鏡頭/無變化)",
                "signals": ["鏡頭與下單區皆無有效訊號"],
                "click_events_10s": clicks_10s,
                "cursor_in_dom": False,
                "hand_near_face": False,
                "pose_points_2d": pose_points,
                "hand_bboxes": hand_bboxes,
                "hand_points_2d": hand_points_2d,
                "motion_metrics": motion_metrics,
                "dom_roi": eff_dom,
            }

        # Require >= 2 independent corroborating modalities AND at least 1 active execution cue
        # (clicking sound OR arm impulse) — ticking DOM + static posture alone can NEVER fake ORDER_CLICK!
        stalk_lock = forward_lean and posture_freeze
        order_modalities = (
            int(localized_dom_flash)
            + int(clicks_2s >= 1)
            + int(arm_impulse)
            + int(stalk_lock)
        )
        has_active_input = (clicks_2s >= 1) or arm_impulse
        order_score = (
            (0.38 if localized_dom_flash else 0.0)
            + (0.34 if clicks_2s >= 1 else 0.0)
            + (0.24 if arm_impulse else 0.0)
            + (0.14 if stalk_lock else 0.0)
        )
        stalk_score = (
            (0.35 if forward_lean else 0.0)
            + (0.35 if posture_freeze else 0.0)
            + (0.25 if gaze_locked else 0.0)
            + (0.15 if 0.015 <= dom_flash <= 0.042 else 0.0)
        )
        mouse_play_score = (
            (0.42 if wide_arm_motion else 0.0)
            + (0.38 if (chart_motion > 0.045 and not localized_dom_flash) else 0.0)
            + (0.25 if (clicks_10s >= 3 and not localized_dom_flash) else 0.0)
        )

        if order_score >= 0.58 and order_modalities >= 2 and has_active_input and wide_arm_motion and not gaze_locked:
            state = "！"
            conf = 0.0
            display = "！ 動作訊號矛盾(點擊聲vs分心大動作)"
        elif order_score >= 0.58 and order_modalities >= 2 and has_active_input:
            state = "ORDER_CLICK"
            conf = min(0.95, round(order_score, 2))
            display = "疑似正在下單/平倉"
        elif mouse_play_score >= 0.45 and mouse_play_score >= stalk_score:
            state = "PLAYING_MOUSE"
            conf = min(0.85, round(mouse_play_score, 2))
            display = "滑鼠操作/畫圖/翻頁"
        elif stalk_score >= 0.55:
            state = "STALKING_ENTRY"
            conf = min(0.90, round(stalk_score, 2))
            display = "緊盯盤面準備下單"
        elif mouse_play_score >= 0.45:
            state = "PLAYING_MOUSE"
            conf = min(0.85, round(mouse_play_score, 2))
            display = "滑鼠操作/畫圖/翻頁"
        elif face_ok or pose_points:
            state = "IDLE_CHAT"
            conf = 0.65
            display = "解說/口頭互動中"
        else:
            state = "！"
            conf = 0.0
            display = "！ 動作證據不足"

        return {
            "state": state,
            "confidence": conf,
            "display_text": display,
            "signals": signals[:5],
            "click_events_10s": clicks_10s,
            "cursor_in_dom": localized_dom_flash,
            "hand_near_face": hand_near_face,
            "recoil_back": recoil_back,
            "hands_up": hands_up,
            "hand_gesture": hand_gesture,
            "pose_points_2d": pose_points,
            "hand_bboxes": hand_bboxes,
            "hand_points_2d": hand_points_2d,
            "motion_metrics": motion_metrics,
            "dom_roi": eff_dom,
        }
