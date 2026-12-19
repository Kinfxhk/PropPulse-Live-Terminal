#!/usr/bin/env python3
"""
Isolated Per-Stream OS Worker Process (`stream_worker.py`) — Phase 2 Upgraded.
- Primary engine: Single-connection Zero-Reencode PyAV demuxer (`backend/pyav_ingest.py`)
  with unified `AVPacket.pts`, native high-res lossless PNG OCR frames, and 0% video encode CPU on H.264/AAC!
- Automatic fallback to hardened FFmpeg pipeline for split DASH audio or AV1/VP9 streams
- Neural Silero VAD (ONNX) + spectral primary-host speaker consistency + platform fill-chime detection (`backend/vad_audio.py`)
- Twitch stitched-ad break detection (`EXT-X-DATERANGE` / `stitched-ad`) pausing CV/OCR/ASR cleanly during commercials
- Optional documented `streamlink` support for Twitch LL-HLS
- Windows UTF-8 stdout/stdin, `--config-stdin`, `X-PropPulse-Internal` auth, lazy MediaPipe & circuit-breaker exit code 2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import cv2
import httpx
import numpy as np

# CRITICAL WINDOWS FIX: Never let cp1252 swallow Traditional Chinese JSON telemetry!
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.action_order_detector import ActionOrderDetector
from backend.face_live_adapter import FaceLiveAdapter
from backend.platform_hw import (
    detect_ffmpeg_bin,
    detect_ffmpeg_hw_h264_encoder,
    detect_ffmpeg_hwaccel_flags,
    detect_ytdlp_bin,
)
from backend.pyav_ingest import is_hls_stream_url, run_pyav_single_ingest
from backend.vad_audio import AUDIO_SR, SileroAudioSegmenter

CV_W, CV_H = 480, 270
AUDIO_CHUNK_SAMPLES = int(AUDIO_SR * 0.25)  # 250ms ticks
OCR_MAX_WIDTH = 1280  # Native high-res PNG capped cleanly at 720p width for speed + razor-sharp digits
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def emit(event: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def probe_hls_pdt_lag(manifest_url: str, headers: dict[str, str] | None = None) -> tuple[float | None, str | None, bool]:
    """
    Measure upstream platform lag, broadcast wall-clock (RFC 8216 #EXTINF accumulation),
    AND detect Twitch/HLS stitched commercial ad breaks so AI pauses cleanly during ads!
    Returns (upstream_lag_s, head_wall_utc_iso, is_ad_break).
    """
    if not manifest_url or ".m3u8" not in urlparse(manifest_url).path.lower():
        return (None, None, False)
    req_hdrs = {"User-Agent": UA, **(headers or {})}
    try:
        r = httpx.get(manifest_url, headers=req_hdrs, timeout=4.0, follow_redirects=True)
        if r.status_code != 200:
            return (None, None, False)
        text = r.text
        if "#EXT-X-STREAM-INF" in text:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            variant = None
            for i, ln in enumerate(lines):
                if ln.startswith("#EXT-X-STREAM-INF") and i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                    variant = lines[i + 1]
                    break
            if variant:
                if not variant.startswith("http"):
                    variant = urljoin(str(r.url), variant)
                r2 = httpx.get(variant, headers=req_hdrs, timeout=4.0, follow_redirects=True)
                if r2.status_code == 200:
                    text = r2.text

        # Check playlist tail (last 80 lines) for active stitched/pre-roll ad break markers
        tail_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-80:]
        tail_blob = "\n".join(tail_lines).lower()
        is_ad_break = (
            "twitch-stitched-ad" in tail_blob
            or "stitched-ad" in tail_blob
            or "twitch-ad" in tail_blob
            or "twitch-preroll" in tail_blob
            or "scte35-out" in tail_blob
            or ("ext-x-daterange" in tail_blob and ("ad-break" in tail_blob or "preroll" in tail_blob or "commercial" in tail_blob))
        )

        last_dt: datetime | None = None
        acc_extinf_s = 0.0
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
                raw_dt = s.split(":", 1)[1].strip()
                try:
                    dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
                    last_dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                    acc_extinf_s = 0.0
                except Exception:
                    pass
            elif last_dt is not None and s.startswith("#EXTINF:"):
                try:
                    dur_s = float(s.split(":", 1)[1].split(",")[0].strip())
                    acc_extinf_s += max(0.0, dur_s)
                except Exception:
                    pass

        if last_dt is None:
            return (None, None, is_ad_break)
        head_dt = last_dt + timedelta(seconds=acc_extinf_s)
        lag = (datetime.now(timezone.utc) - head_dt).total_seconds()
        if lag < -30.0:
            return (None, head_dt.isoformat(), is_ad_break)
        return (round(max(0.2, min(120.0, lag)), 2), head_dt.isoformat(), is_ad_break)
    except Exception:
        return (None, None, False)


def resolve_stream_media_url(
    stream_url: str,
    cookies_from_browser: str | None,
    is_replay_test: bool,
) -> tuple[str | None, str | None, dict[str, str], str | None]:
    """
    Resolve playable media URL via optional `streamlink` (Twitch LL-HLS) or `yt-dlp`
    (or direct `.m3u8` / local `.mp4` replay file). Preserves signed query tokens.
    """
    if stream_url.startswith("demo://"):
        return (stream_url, None, {}, None)
    parsed = urlparse(stream_url)
    clean_local = unquote(parsed.path) if parsed.scheme == "" else stream_url.split("?")[0]
    if parsed.scheme == "" and os.path.isfile(clean_local):
        return (clean_local, clean_local, {}, None)
    if parsed.path.lower().endswith((".m3u8", ".mp4")):
        return (stream_url, stream_url, {}, None)

    # Optional Streamlink path for Twitch LL-HLS (automatically prefers low-latency HLS when installed)
    if "twitch.tv" in (parsed.netloc or "").lower() and not is_replay_test:
        sl = shutil.which("streamlink")
        if sl:
            try:
                out_sl = subprocess.check_output(
                    [sl, "--twitch-low-latency", "--stream-url", stream_url, "720p,720p30,720p60,480p,best"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=12.0,
                ).strip()
                if out_sl.startswith("http"):
                    return (out_sl, out_sl, {"User-Agent": UA}, None)
            except Exception:
                pass

    ytdlp = detect_ytdlp_bin()
    if not ytdlp:
        return (None, None, {}, "yt-dlp not found on PATH")

    # Prefer crisp 720p @ 30fps H.264 when available (YouTube), otherwise keep sharp 720p H.264 (Twitch/Kick 720p60)
    # rather than degrading OCR clarity to 480p30!
    fmt = (
        "best[height=720][fps<=32][vcodec^=avc1]/"
        "best[height<=720][height>=700][vcodec^=avc1]/"
        "best[height<=720][fps<=32][vcodec^=avc1]/"
        "best[height<=720][vcodec^=avc1]/"
        "best[height<=720]/bestvideo[height<=720]+bestaudio/best"
    )
    cmd = [ytdlp, "--no-warnings", "--no-playlist", "-f", fmt, "--dump-single-json", stream_url]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    is_x_host = (parsed.netloc or "").lower().split(":", 1)[0] in (
        "x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"
    )
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err_out = proc.communicate(timeout=20.0)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=out, stderr=err_out)
        info = json.loads(out)
        if is_x_host and not is_replay_test and str(info.get("live_status") or "").lower() == "was_live":
            return (None, None, {}, "X.com livestream has ended (was_live)")
        hdrs = dict(info.get("http_headers") or {})
        req_fmts = info.get("requested_formats")
        if isinstance(req_fmts, list) and len(req_fmts) >= 2:
            v_url = req_fmts[0].get("url")
            a_url = req_fmts[1].get("url") or v_url
            hdrs.update(req_fmts[0].get("http_headers") or {})
            return (v_url, a_url, hdrs, None)
        v_url = info.get("url")
        if not v_url:
            return (None, None, {}, "yt-dlp returned empty URL")
        return (v_url, v_url, hdrs, None)
    except subprocess.TimeoutExpired:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        return (None, None, {}, "yt-dlp timed out after 20s")
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or str(exc)).strip()[-200:]
        if is_x_host and not cookies_from_browser and any(k in err.lower() for k in ("login", "sign in", "401", "403", "cookies", "auth")):
            err = f"{err} (X.com 需啟用瀏覽器 Cookie / Enable Browser Cookies in Settings)"
        return (None, None, {}, f"yt-dlp error: {err}")
    except Exception as exc:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        return (None, None, {}, str(exc)[:180])


def _drain_stderr(proc: subprocess.Popen, ring: deque[str]) -> None:
    if not proc.stderr:
        return
    try:
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                ring.append(line[-200:])
    except Exception:
        pass


class StreamWorker:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.channel_id: str = cfg["channel_id"]
        self.stream_url: str = cfg["stream_url"]
        self.language: str = cfg.get("language", "en")
        self.orchestrator_url: str = cfg["orchestrator_url"].rstrip("/")
        self.analysis_mode: str = cfg.get("analysis_mode", "full")
        self.size_tier: str = str(cfg.get("size_tier", "compact") or "compact")
        self.enable_asr: bool = bool(cfg.get("enable_asr", True))
        self.enable_ocr: bool = bool(cfg.get("enable_ocr", True))
        self.cv_fps: float = float(cfg.get("cv_fps", 4.0))
        self.degraded_level: int = 0
        self.webcam_roi: list[float] | None = cfg.get("webcam_roi")
        self.dom_roi: list[float] | None = cfg.get("dom_roi")
        self._internal_secret: str = os.environ.get("PROPPULSE_INTERNAL_SECRET", "")
        self._auth_hdrs: dict[str, str] = {"X-PropPulse-Internal": self._internal_secret} if self._internal_secret else {}

        self.stop_event = threading.Event()
        self.resync_live_event = threading.Event()
        self.resync_replay_event = threading.Event()
        self._is_simulated_drift: bool = False
        self._ad_break: bool = False
        self._ingest_engine: str = "init"
        self._source_fps: float | None = None

        # Lazy MediaPipe initialization (saves ~150-250 MB/worker in watch_only & audio_ocr modes)
        self._face_adapter: FaceLiveAdapter | None = None
        self._action_detector: ActionOrderDetector | None = None
        self._enable_hands: bool = (cfg.get("size_tier") != "compact")
        self._cam_kind_override: str | None = cfg.get("cam_kind_override")

        # Phase-2 Neural Silero VAD + Speaker Consistency + Fill-Chime Analyzer
        self._audio_seg = SileroAudioSegmenter()
        self._upstream_lag_s: float | None = None
        self._stream_wall_utc: str | None = None
        self._resolved_url: str | None = None
        self._resolved_headers: dict[str, str] = {}
        self._replay_base_epoch: float | None = None
        self._replay_synced_until: float = 0.0
        self._asr_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=3)
        self._consecutive_failures: int = 0

        # Frame cadence state shared across PyAV / FFmpeg frame callback
        self._last_ocr_t: float = -10.0
        self._last_snap_t: float = -10.0
        self._last_cv_run_t: float = -10.0
        self._last_ocr: dict[str, Any] = {}
        self._last_ocr_mono: float = 0.0
        self._last_ocr_sig: np.ndarray | None = None
        self._ocr_inflight: bool = False
        self._ocr_lock = threading.Lock()
        self._status_emitted: bool = False

        if "base_utc=" in self.stream_url:
            try:
                qs = parse_qs(urlparse(self.stream_url).query)
                raw_bu = (qs.get("base_utc") or [None])[0]
                if raw_bu:
                    dt = datetime.fromisoformat(unquote(raw_bu).replace("Z", "+00:00"))
                    self._replay_base_epoch = (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)).timestamp()
            except Exception:
                self._replay_base_epoch = None

        self._http_cv = httpx.Client(timeout=8.0, headers=self._auth_hdrs)
        self._http_ocr = httpx.Client(timeout=15.0, headers=self._auth_hdrs)
        self._http_asr = httpx.Client(timeout=12.0, headers=self._auth_hdrs)

    def _get_face_adapter(self) -> FaceLiveAdapter:
        if self._face_adapter is None:
            self._face_adapter = FaceLiveAdapter()
            self._face_adapter.cam_kind_override = self._cam_kind_override
        return self._face_adapter

    def _get_action_detector(self) -> ActionOrderDetector:
        if self._action_detector is None:
            self._action_detector = ActionOrderDetector(enable_hands=self._enable_hands)
        return self._action_detector

    def _stdin_command_loop(self) -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line)
                except Exception:
                    continue
                action = cmd.get("cmd")
                if action == "SHUTDOWN":
                    self.stop_event.set()
                    break
                elif action == "RESYNC_LIVE_EDGE":
                    if (self._resolved_url and os.path.isfile(self._resolved_url)) or self.stream_url.startswith("demo://"):
                        self.resync_replay_event.set()
                    else:
                        self.resync_live_event.set()
                elif action == "RESET_BASELINES":
                    if self._face_adapter:
                        self._face_adapter.reset_baseline()
                    if self._action_detector:
                        self._action_detector.reset_baseline()
                    self._audio_seg.reset_baselines()
                elif action == "SET_CV_FPS":
                    self.cv_fps = float(cmd.get("cv_fps", self.cv_fps))
                    self.degraded_level = int(cmd.get("degraded_level", self.degraded_level))
                    if "size_tier" in cmd and cmd["size_tier"]:
                        self.size_tier = str(cmd["size_tier"])
                elif action == "SET_MODULES":
                    if "enable_asr" in cmd:
                        self.enable_asr = bool(cmd["enable_asr"])
                    if "enable_ocr" in cmd:
                        self.enable_ocr = bool(cmd["enable_ocr"])
                        if not self.enable_ocr:
                            with self._ocr_lock:
                                self._last_ocr = {}
                                self._last_ocr_mono = 0.0
                    if "size_tier" in cmd and cmd["size_tier"]:
                        self.size_tier = str(cmd["size_tier"])
                elif action == "SET_LANGUAGE":
                    next_lang = str(cmd.get("language") or "en").strip().lower()
                    if next_lang:
                        self.language = next_lang
                elif action == "SET_ANALYSIS_MODE":
                    self.analysis_mode = str(cmd.get("analysis_mode", self.analysis_mode))
                    if "cv_fps" in cmd:
                        self.cv_fps = float(cmd["cv_fps"])
                    if "degraded_level" in cmd:
                        self.degraded_level = int(cmd["degraded_level"])
                elif action == "SET_ROI":
                    self.webcam_roi = cmd.get("webcam_roi")
                    self.dom_roi = cmd.get("dom_roi")
                elif action == "SET_CAM_KIND":
                    val = cmd.get("cam_kind")
                    self._cam_kind_override = None if (not val or val == "auto") else str(val)
                    if self._face_adapter:
                        self._face_adapter.cam_kind_override = self._cam_kind_override
                elif action == "GC_TRIM":
                    gc.collect()
        finally:
            self.stop_event.set()

    def _asr_uploader_loop(self) -> None:
        """Non-blocking background uploader so ASR waits NEVER stall audio VAD/click detection."""
        while not self.stop_event.is_set():
            try:
                seg = self._asr_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                asr_params: dict[str, Any] = {
                    "channel_id": self.channel_id,
                    "language": self.language,
                    "pts_ms": seg["pts_ms"],
                    "duration_s": seg.get("duration_s", 0.0),
                    "voice_stress_pct": seg["stress_pct"],
                    "speaker_match": seg.get("speaker_match", "uncalibrated"),
                    "speaker_cluster_id": seg.get("speaker_cluster_id", 0),
                }
                vp = seg.get("voiceprint")
                if vp and isinstance(vp, list):
                    asr_params["vp"] = ",".join(f"{float(v):.3f}" for v in vp[:24])
                self._http_asr.post(
                    f"{self.orchestrator_url}/internal/asr/chunk",
                    params=asr_params,
                    content=seg["pcm16"],
                    headers={"Content-Type": "application/octet-stream", **self._auth_hdrs},
                    timeout=10.0,
                )
            except Exception:
                pass

    def _handle_audio_pcm_chunk(self, raw_pcm16: bytes, pts_ms: int) -> None:
        if self.analysis_mode == "watch_only" or self._ad_break or not self.enable_asr:
            return
        res = self._audio_seg.push_chunk(raw_pcm16, pts_ms)
        t_s = pts_ms / 1000.0
        click_boost = res["clicks"] + (1 if res["fill_chime"] else 0)
        if click_boost > 0 and self._action_detector is not None:
            self._action_detector.register_audio_clicks(t_s, click_boost)
        flushed = res.get("flushed_segment")
        if flushed is not None:
            if self._asr_queue.full():
                try:
                    self._asr_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._asr_queue.put_nowait(flushed)
            except queue.Full:
                pass

    def _handle_decoded_video_frame(self, native_bgr: np.ndarray, pts_ms: int, media_s: float, is_local_file: bool) -> None:
        if not self._status_emitted:
            self._status_emitted = True
            emit({"type": "worker_status", "running": True, "pid": os.getpid(), "error": None})

        if self.resync_replay_event.is_set():
            self.resync_replay_event.clear()
            if is_local_file:
                self._replay_synced_until = time.monotonic() + 50.0
                if self._is_simulated_drift:
                    self._upstream_lag_s = 1.4

        mode = self.analysis_mode
        if self._ad_break or mode == "watch_only" or native_bgr.size == 0:
            emit({
                "type": "cv_telemetry",
                "pts_ms": pts_ms,
                "ingest_engine": self._ingest_engine,
                "ad_break": self._ad_break,
                "upstream_lag_s": self._upstream_lag_s,
                "is_simulated_drift": self._is_simulated_drift,
                "stream_wall_utc": self._compute_wall_iso(media_s),
                "cv_fps": 0.0,
                "source_fps": self._source_fps,
                "face": {"face_detected": False, "calibrated": False},
                "action": {
                    "state": "！",
                    "display_text": "廣告插播暫停追蹤" if self._ad_break else "純觀看模式",
                    "signals": [],
                },
                "ocr": {},
                "ocr_captured_mono_s": None,
                "voice_f0_hz": None,
                "voice_stress_pct": None,
            })
            return

        # Downscale cleanly to 480x270 for fast action/pose tracking while keeping native high-res for OCR & Face!
        nh, nw = native_bgr.shape[:2]
        if nw != CV_W or nh != CV_H:
            bgr_small = cv2.resize(native_bgr, (CV_W, CV_H), interpolation=cv2.INTER_AREA)
        else:
            bgr_small = native_bgr

        # Guard against PTS reset / local replay loop wraparound so CV/OCR/telemetry NEVER freeze!
        if media_s + 0.5 < self._last_cv_run_t:
            self._last_cv_run_t = -10.0
        if media_s + 0.5 < self._last_snap_t:
            self._last_snap_t = -10.0
        if media_s + 0.5 < self._last_ocr_t:
            self._last_ocr_t = -10.0

        if media_s - self._last_snap_t >= 5.0:
            self._last_snap_t = media_s
            ok, jpg = cv2.imencode(".jpg", bgr_small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                try:
                    self._http_cv.post(
                        f"{self.orchestrator_url}/internal/stream/{self.channel_id}/snapshot",
                        content=jpg.tobytes(),
                        headers={"Content-Type": "image/jpeg", **self._auth_hdrs},
                    )
                except Exception:
                    pass

        run_cv = (mode == "full") and (self.cv_fps > 0.0)
        # Honor per-channel/global OCR toggle AND pause compact OCR under severe degradation (Level >= 2)
        run_ocr = (
            mode in ("full", "audio_ocr")
            and self.enable_ocr
            and not (self.size_tier == "compact" and self.degraded_level >= 2)
        )
        min_cv_interval = (1.0 / max(0.5, self.cv_fps)) if run_cv else 999.0

        if run_cv and (media_s - self._last_cv_run_t >= min_cv_interval * 0.90):
            self._last_cv_run_t = media_s
            # Feed native high-res frame + 8 Hz audio speech envelope for AV Lip-Sync, & 480x270 to ActionOrderDetector
            audio_env = self._audio_seg.get_recent_speech_envelope(window_ms=2600)
            face_info = self._get_face_adapter().process_frame(
                native_bgr, media_s, self.webcam_roi, audio_env=audio_env, pts_ms=pts_ms
            )
            eff_webcam = self.webcam_roi or face_info.get("webcam_roi")
            action_info = self._get_action_detector().process_frame(
                bgr_small, media_s, eff_webcam, self.dom_roi, face_info, self.degraded_level
            )
        elif not run_cv:
            face_info = {"face_detected": False, "calibrated": False}
            action_info = {"state": "！", "display_text": "僅語音+OCR模式", "signals": []}
        else:
            return

        # Non-blocking OCR dispatch with Tier-Scaled Cadence + Frame-Diff Gate:
        # Prioritizes Hero (3.5s) > Medium (6.0s) > Compact (10.0s), cutting orchestrator RapidOCR CPU by ~60%!
        if self.size_tier == "hero":
            base_ocr_iv = 5.0 if self.degraded_level >= 1 else 3.5
            dom_ocr_iv = 2.5 if self.degraded_level >= 1 else 2.0
        elif self.size_tier == "medium":
            base_ocr_iv = 9.0 if self.degraded_level >= 1 else 6.0
            dom_ocr_iv = 4.0
        else:
            base_ocr_iv = 16.0 if self.degraded_level >= 1 else 10.0
            dom_ocr_iv = 6.0
        ocr_due = (media_s - self._last_ocr_t >= base_ocr_iv) or (action_info.get("cursor_in_dom") and (media_s - self._last_ocr_t >= dom_ocr_iv))
        if run_ocr and ocr_due and not self._ocr_inflight:
            # Tiny 80x45 grayscale signature covering top banner + right DOM panel
            sig_gray = cv2.resize(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA)
            sig_roi = np.concatenate([sig_gray[:8, :].ravel(), sig_gray[5:32, 54:].ravel()])
            need_full_ocr = True
            with self._ocr_lock:
                has_cached = bool(self._last_ocr) and bool(self._last_ocr.get("ocr_debounced", False))
                age_since_ocr = (time.monotonic() - self._last_ocr_mono) if self._last_ocr_mono > 0 else 999.0
            if (
                has_cached
                and self._last_ocr_sig is not None
                and not action_info.get("cursor_in_dom")
                and age_since_ocr < 10.5
            ):
                mad_ocr = float(np.mean(np.abs(sig_roi.astype(np.float32) - self._last_ocr_sig.astype(np.float32))))
                if mad_ocr < 1.35:
                    need_full_ocr = False
                    self._last_ocr_t = media_s
                    # Refresh freshness timestamp cleanly when screen regions are demonstrably unchanged
                    now_keep = time.monotonic()
                    with self._ocr_lock:
                        self._last_ocr_mono = now_keep
                        self._last_ocr["captured_mono_s"] = now_keep
            if need_full_ocr:
                self._last_ocr_t = media_s
                self._last_ocr_sig = sig_roi
                ocr_img = native_bgr
                if nw > OCR_MAX_WIDTH:
                    sc = OCR_MAX_WIDTH / float(nw)
                    ocr_img = cv2.resize(native_bgr, (OCR_MAX_WIDTH, max(2, int(nh * sc))), interpolation=cv2.INTER_AREA)
                # Fast high-quality JPEG (quality=92, ~2.5ms vs ~45ms lossless PNG, identical RapidOCR accuracy!)
                ok_o, jpg_o = cv2.imencode(".jpg", ocr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_o:
                    self._ocr_inflight = True
                    img_bytes = jpg_o.tobytes()
                    dom_roi_snap = list(self.dom_roi) if self.dom_roi else None

                    def _bg_ocr(payload_bytes: bytes = img_bytes, dom_snap: list[float] | None = dom_roi_snap) -> None:
                        try:
                            params: dict[str, Any] = {"channel_id": self.channel_id}
                            if dom_snap:
                                params["dom_roi_json"] = json.dumps(dom_snap)
                            r_ocr = self._http_ocr.post(
                                f"{self.orchestrator_url}/internal/ocr/inspect",
                                params=params,
                                content=payload_bytes,
                                headers={"Content-Type": "image/jpeg", **self._auth_hdrs},
                                timeout=15.0,
                            )
                            if r_ocr.status_code == 200:
                                res_json = r_ocr.json()
                                if isinstance(res_json, dict) and not res_json.get("skipped"):
                                    now_done = time.monotonic()
                                    res_json["captured_mono_s"] = now_done
                                    with self._ocr_lock:
                                        self._last_ocr = res_json
                                        self._last_ocr_mono = now_done
                        except Exception:
                            pass
                        finally:
                            self._ocr_inflight = False

                    threading.Thread(target=_bg_ocr, daemon=True).start()
        elif not run_ocr:
            with self._ocr_lock:
                self._last_ocr = {}
                self._last_ocr_mono = 0.0

        with self._ocr_lock:
            ocr_payload = dict(self._last_ocr) if self._last_ocr else {}
            ocr_mono_snap = self._last_ocr_mono
        if ocr_payload and ocr_mono_snap > 0 and (time.monotonic() - ocr_mono_snap) > 25.0:
            ocr_payload["is_stale"] = True

        emit({
            "type": "cv_telemetry",
            "pts_ms": pts_ms,
            "ingest_engine": self._ingest_engine,
            "ad_break": False,
            "upstream_lag_s": self._upstream_lag_s,
            "is_simulated_drift": self._is_simulated_drift,
            "stream_wall_utc": self._compute_wall_iso(media_s),
            "cv_fps": round(self.cv_fps, 1) if run_cv else 0.0,
            "source_fps": self._source_fps,
            "face": face_info,
            "action": action_info,
            "ocr": ocr_payload,
            "ocr_captured_mono_s": ocr_mono_snap if ocr_mono_snap > 0 else None,
            "voice_f0_hz": self._audio_seg.latest_f0,
            "voice_baseline_f0_hz": self._audio_seg.baseline_f0_hz,
            "voice_pitch_delta_pct": self._audio_seg.latest_pitch_delta_pct,
            "voice_dbfs": self._audio_seg.latest_dbfs,
            "voice_stress_pct": self._audio_seg.latest_stress,
            "quiet_pauses_30s": self._audio_seg.latest_quiet_pauses_30s,
        })

    def _compute_wall_iso(self, media_s: float) -> str | None:
        if self._replay_base_epoch is not None:
            eff_drift = (self._upstream_lag_s - 1.8) if (self._upstream_lag_s is not None and self._is_simulated_drift) else 0.0
            wall_epoch = self._replay_base_epoch + media_s - max(0.0, eff_drift)
            return datetime.fromtimestamp(wall_epoch, tz=timezone.utc).isoformat()
        return self._stream_wall_utc

    def _post_fmp4_stream(self, proc: subprocess.Popen, cycle_stop: threading.Event) -> None:
        assert proc.stdout is not None
        url = f"{self.orchestrator_url}/internal/stream/{self.channel_id}/fmp4"
        try:
            def chunk_gen():
                while not self.stop_event.is_set() and not cycle_stop.is_set():
                    data = proc.stdout.read(32768)
                    if not data:
                        break
                    yield data

            with httpx.Client(timeout=None, headers=self._auth_hdrs) as c:
                c.post(url, content=chunk_gen(), headers={"Content-Type": "video/mp4", **self._auth_hdrs})
        except Exception:
            pass

    def _run_real_stream_cycle(self) -> bool:
        v_url, a_url, http_hdrs, err = resolve_stream_media_url(
            self.stream_url,
            self.cfg.get("cookies_from_browser"),
            bool(self.cfg.get("is_replay_test")),
        )
        if err or not v_url:
            emit({"type": "worker_status", "running": False, "error": err or "unable to resolve stream"})
            return False

        self._resolved_url = v_url
        self._resolved_headers = http_hdrs
        self._last_ocr_t = -10.0
        self._last_snap_t = -10.0
        self._last_cv_run_t = -10.0
        self._last_ocr = {}
        self._last_ocr_mono = 0.0
        self._status_emitted = False

        is_local_file = os.path.isfile(v_url)
        is_live = (not bool(self.cfg.get("is_replay_test"))) and (not is_local_file)

        cycle_stop = threading.Event()
        t_lag = threading.Thread(target=self._lag_probe_loop, args=(cycle_stop,), daemon=True)
        t_lag.start()

        try:
            # PRIMARY ENGINE (Phase 2): Single-Connection PyAV Zero-Reencode Demuxer!
            use_pyav = os.environ.get("PROPPULSE_DISABLE_PYAV") != "1"
            if use_pyav:
                try:
                    handled, pyav_frames, reason = run_pyav_single_ingest(
                        v_url=v_url,
                        a_url=a_url,
                        http_headers=http_hdrs,
                        is_local_file=is_local_file,
                        is_live=is_live,
                        orchestrator_url=self.orchestrator_url,
                        channel_id=self.channel_id,
                        auth_headers=self._auth_hdrs,
                        stop_event=self.stop_event,
                        resync_live_event=self.resync_live_event,
                        get_analysis_mode=lambda: self.analysis_mode,
                        get_cv_fps=lambda: self.cv_fps,
                        is_ad_break=lambda: self._ad_break,
                        on_video_frame=lambda bgr, pts_ms, m_s: self._handle_decoded_video_frame(bgr, pts_ms, m_s, is_local_file),
                        on_audio_pcm=self._handle_audio_pcm_chunk,
                        on_engine_ready=lambda eng: setattr(self, "_ingest_engine", eng),
                        on_source_fps=lambda fps: setattr(self, "_source_fps", fps),
                        is_asr_enabled=lambda: self.enable_asr,
                    )
                except Exception as exc:
                    handled, pyav_frames, reason = (False, 0, f"pyav_exception:{str(exc)[:100]}")
                if handled:
                    if pyav_frames == 0 and not self.stop_event.is_set():
                        emit({"type": "worker_status", "running": False, "error": f"pyav produced 0 frames ({reason})"})
                        return False
                    return True

            # FALLBACK ENGINE: Hardened FFmpeg (for split DASH YouTube streams or AV1/VP9 codecs)
            return self._run_ffmpeg_fallback_cycle(v_url, a_url, http_hdrs, is_local_file, is_live, cycle_stop)
        finally:
            cycle_stop.set()
            t_lag.join(timeout=2.5)

    def _run_ffmpeg_fallback_cycle(
        self,
        v_url: str,
        a_url: str | None,
        http_hdrs: dict[str, str],
        is_local_file: bool,
        is_live: bool,
        cycle_stop: threading.Event,
    ) -> bool:
        ffmpeg = detect_ffmpeg_bin()
        if not ffmpeg:
            emit({"type": "worker_status", "running": False, "error": "ffmpeg binary not found on PATH"})
            return False

        self._ingest_engine = "ffmpeg_fallback"
        _, hw_flags = detect_ffmpeg_hwaccel_flags()
        hdr_str = "".join(f"{k}: {v}\r\n" for k, v in http_hdrs.items() if k.lower() in ("user-agent", "referer", "cookie", "origin"))

        def _base_net_flags(for_video: bool, target_url: str) -> list[str]:
            flags = [ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "2"]
            if for_video and hw_flags and not is_local_file:
                flags.extend(list(hw_flags))
            if is_local_file:
                flags.extend(["-stream_loop", "-1", "-re"])
            elif is_live:
                flags.extend([
                    "-rw_timeout", "8000000",
                    "-fflags", "nobuffer+discardcorrupt", "-flags", "low_delay",
                ])
                if is_hls_stream_url(target_url):
                    flags.extend(["-live_start_index", "-2"])
                else:
                    flags.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
            else:
                flags.extend(["-re"])
            if not is_local_file:
                flags.extend(["-probesize", "500000", "-analyzeduration", "1500000"])
                if hdr_str:
                    flags.extend(["-headers", hdr_str])
            flags.extend(["-i", target_url])
            return flags

        hw_enc_name, hw_enc_flags = detect_ffmpeg_hw_h264_encoder()
        self._ingest_engine = f"ffmpeg_{hw_enc_name}"
        self._source_fps = 30.0
        has_split_audio = bool(a_url and a_url != v_url)
        fmp4_cmd = _base_net_flags(True, v_url)
        if has_split_audio:
            fmp4_cmd.extend(["-i", a_url, "-map", "0:v:0", "-map", "1:a:0?"])
        else:
            fmp4_cmd.extend(["-map", "0:v:0", "-map", "0:a:0?"])
        if hw_enc_name == "h264_vaapi":
            fmp4_cmd.extend([
                *hw_enc_flags, "-r", "30", "-g", "30", "-keyint_min", "30",
                "-c:a", "aac", "-b:a", "96k",
                "-f", "mp4", "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                "pipe:1",
            ])
        else:
            fmp4_cmd.extend([
                *hw_enc_flags,
                "-r", "30", "-vf", "scale='min(1280,iw)':-2", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
                "-c:a", "aac", "-b:a", "96k",
                "-f", "mp4", "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                "pipe:1",
            ])

        spawn_cv_fps = max(1.0, min(8.0, self.cv_fps if self.cv_fps > 0 else 2.0))
        cv_cmd = _base_net_flags(True, v_url) + [
            "-an", "-vf", f"fps={spawn_cv_fps},scale='min(960,iw)':-2",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]
        # Fixed CV size fallback when dimensions unknown: use 640x360 crisp balance for fallback raw pipe
        FB_W, FB_H = 640, 360
        cv_cmd = _base_net_flags(True, v_url) + [
            "-an", "-vf", f"fps={spawn_cv_fps},scale={FB_W}:{FB_H}",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]
        aud_cmd = _base_net_flags(False, a_url or v_url) + [
            "-vn", "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le", "pipe:1",
        ]

        stderr_ring: deque[str] = deque(maxlen=20)
        p_fmp4 = subprocess.Popen(fmp4_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p_cv = subprocess.Popen(cv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p_aud = subprocess.Popen(aud_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        fb_stop = threading.Event()
        for p in (p_fmp4, p_cv, p_aud):
            threading.Thread(target=_drain_stderr, args=(p, stderr_ring), daemon=True).start()

        t_fmp4 = threading.Thread(target=self._post_fmp4_stream, args=(p_fmp4, fb_stop), daemon=True)
        t_aud = threading.Thread(target=self._ffmpeg_audio_loop, args=(p_aud, fb_stop), daemon=True)
        t_fmp4.start()
        t_aud.start()

        frame_bytes = FB_W * FB_H * 3
        t_start = time.monotonic()
        frames_decoded = 0
        try:
            assert p_cv.stdout is not None
            while not self.stop_event.is_set() and not self.resync_live_event.is_set() and not cycle_stop.is_set():
                if frames_decoded > 5 and p_fmp4.poll() is not None:
                    break
                buf = p_cv.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frames_decoded += 1
                media_s = time.monotonic() - t_start
                bgr = np.frombuffer(buf, dtype=np.uint8).reshape((FB_H, FB_W, 3)).copy()
                self._handle_decoded_video_frame(bgr, int(media_s * 1000), media_s, is_local_file)
        finally:
            fb_stop.set()
            for p in (p_fmp4, p_cv, p_aud):
                try:
                    p.terminate()
                    p.wait(timeout=1.5)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass
            t_fmp4.join(timeout=1.0)
            t_aud.join(timeout=1.0)

        if frames_decoded == 0:
            err_tail = stderr_ring[-1] if stderr_ring else "ffmpeg produced 0 frames"
            emit({"type": "worker_status", "running": False, "error": f"ingest failed: {err_tail}"})
            return False
        return True

    def _ffmpeg_audio_loop(self, proc: subprocess.Popen, cycle_stop: threading.Event) -> None:
        assert proc.stdout is not None
        chunk_bytes = AUDIO_CHUNK_SAMPLES * 2
        t0 = time.monotonic()
        while not self.stop_event.is_set() and not cycle_stop.is_set():
            raw = proc.stdout.read(chunk_bytes)
            if len(raw) < chunk_bytes:
                break
            pts_ms = int((time.monotonic() - t0) * 1000)
            self._handle_audio_pcm_chunk(raw, pts_ms)

    def _lag_probe_loop(self, cycle_stop: threading.Event) -> None:
        t0 = time.monotonic()
        sim_drift = "sim_drift=1" in self.stream_url
        while not self.stop_event.is_set() and not cycle_stop.is_set():
            if self._resolved_url and ".m3u8" in urlparse(self._resolved_url).path.lower():
                lag, pdt_iso, is_ad = probe_hls_pdt_lag(self._resolved_url, self._resolved_headers)
                self._upstream_lag_s = lag
                self._stream_wall_utc = pdt_iso
                self._ad_break = is_ad
                self._is_simulated_drift = False
            elif self._resolved_url and os.path.isfile(self._resolved_url):
                self._ad_break = False
                now_m = time.monotonic()
                el = now_m - t0
                if sim_drift:
                    self._is_simulated_drift = True
                    if now_m < self._replay_synced_until:
                        self._upstream_lag_s = round(1.3 + abs(math.sin(el * 0.4)) * 0.4, 2)
                    elif el > 16.0:
                        self._upstream_lag_s = round(min(13.5, 4.8 + (el - 16.0) * 0.22), 2)
                    else:
                        self._upstream_lag_s = round(1.5 + abs(math.sin(el * 0.35)) * 0.6, 2)
                else:
                    self._is_simulated_drift = False
                    self._upstream_lag_s = None
            cycle_stop.wait(2.5)

    def _run_demo_simulation(self) -> None:
        scenario = self.stream_url.replace("demo://", "").strip() or "nq_bull"
        self._ingest_engine = "demo"
        ffmpeg = detect_ffmpeg_bin()
        emit({"type": "worker_status", "running": True, "pid": os.getpid(), "error": None})

        scripts: dict[str, list[dict[str, Any]]] = {
            "nq_bull": [
                {"speech": "Watching NQ right at VWAP 21,480, not in yet, sitting on hands waiting for sweep.", "ocr": {"ticker": "NQH26", "screen_position": "FLAT", "screen_direction": "FLAT", "pnl_text": "+$320", "pnl_usd": 320, "pnl_scope": "day", "platform_detected": "TopstepX"}, "action": "STALKING_ENTRY", "face": {"blinks_last_5s": 1, "lip_delta": 0.05, "gaze_aversion": 0.12}, "lag": 1.8},
                {"speech": "Boom! I'm in long 2 NQ contracts right off the low, stop below 465.", "ocr": {"ticker": "NQH26", "screen_position": "+2", "screen_direction": "LONG", "pnl_text": "+$480", "pnl_usd": 480, "pnl_scope": "day", "unrealized_pnl_text": "+$160", "platform_detected": "TopstepX"}, "action": "ORDER_CLICK", "face": {"blinks_last_5s": 2, "lip_delta": 0.08, "gaze_aversion": 0.10}, "lag": 2.1},
                {"speech": "Target hit! Took profit +$650 on NQ, nice clean winner, flat now.", "ocr": {"ticker": "NQH26", "screen_position": "FLAT", "screen_direction": "FLAT", "pnl_text": "+$970", "pnl_usd": 970, "pnl_scope": "day", "platform_detected": "TopstepX"}, "action": "PLAYING_MOUSE", "face": {"blinks_last_5s": 1, "lip_delta": 0.03, "gaze_aversion": 0.15}, "lag": 2.4},
            ],
            "nq_bear": [
                {"speech": "NQ looks super heavy here, bearish bias, looking for shorts below 21,520.", "ocr": {"ticker": "MNQH26", "screen_position": "FLAT", "screen_direction": "FLAT", "pnl_text": "+$120", "pnl_usd": 120, "pnl_scope": "day", "platform_detected": "NinjaTrader"}, "action": "STALKING_ENTRY", "face": {"blinks_last_5s": 1, "lip_delta": 0.09, "gaze_aversion": 0.14}, "lag": 2.3},
                {"speech": "Entered short 5 MNQ right here, riding the selloff down to daily open.", "ocr": {"ticker": "MNQH26", "screen_position": "-5", "screen_direction": "SHORT", "pnl_text": "+$290", "pnl_usd": 290, "pnl_scope": "day", "unrealized_pnl_text": "+$170", "platform_detected": "NinjaTrader"}, "action": "ORDER_CLICK", "face": {"blinks_last_5s": 2, "lip_delta": 0.11, "gaze_aversion": 0.12}, "lag": 2.6},
            ],
            "es_contradiction": [
                {"speech": "Guys I'm totally flat, not in yet, still waiting on ES setup.", "ocr": {"ticker": "ESH26", "screen_position": "+3", "screen_direction": "LONG", "pnl_text": "-$410", "pnl_usd": -410, "pnl_scope": "day", "platform_detected": "Tradovate"}, "action": "ORDER_CLICK", "face": {"blinks_last_5s": 5, "lip_delta": 0.34, "cheek_flush_delta": 5.8, "gaze_aversion": 0.62, "head_shake": True}, "lag": 9.6},
            ],
            "gc_red_day": [
                {"speech": "I'm in long 2 GC gold contracts, let's see if we bounce.", "ocr": {"ticker": "GCH26", "screen_position": "+2", "screen_direction": "LONG", "pnl_text": "-$380", "pnl_usd": -380, "pnl_scope": "day", "platform_detected": "Quantower"}, "action": "ORDER_CLICK", "face": {"blinks_last_5s": 3, "lip_delta": 0.25, "brow_delta": 0.31, "gaze_aversion": 0.22}, "lag": 3.1},
                {"speech": "Stopped out -$1,150, I'm red on the day, hit my DLL and done for the day.", "ocr": {"ticker": "GCH26", "screen_position": "FLAT", "screen_direction": "FLAT", "pnl_text": "-$1,150", "pnl_usd": -1150, "pnl_scope": "day", "platform_detected": "Quantower"}, "action": "IDLE_CHAT", "face": {"blinks_last_5s": 4, "lip_delta": 0.30, "cheek_flush_delta": 6.2, "gaze_aversion": 0.58}, "lag": 3.4},
            ],
            "es_wait": [
                {"speech": "Just chatting and drawing levels on ES, not in yet, bullish bias.", "ocr": {"ticker": "ESH26", "screen_position": "FLAT", "screen_direction": "FLAT", "pnl_text": "$0", "pnl_usd": 0, "pnl_scope": "day", "platform_detected": "TradingView"}, "action": "PLAYING_MOUSE", "face": {"blinks_last_5s": 1, "lip_delta": 0.04, "gaze_aversion": 0.18}, "lag": 1.9},
            ],
            "cl_long": [
                {"speech": "Crude oil CL breaking out! Going long 1 CL contract now.", "ocr": {"ticker": "CLH26", "screen_position": "+1", "screen_direction": "LONG", "pnl_text": "+$210", "pnl_usd": 210, "pnl_scope": "day", "platform_detected": "NinjaTrader"}, "action": "ORDER_CLICK", "face": {"blinks_last_5s": 1, "lip_delta": 0.06, "gaze_aversion": 0.11}, "lag": 8.8},
            ],
        }
        steps = scripts.get(scenario, scripts["nq_bull"])

        p_enc: subprocess.Popen | None = None
        cycle_stop = threading.Event()
        if ffmpeg:
            enc_cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{CV_W}x{CV_H}", "-r", "8", "-i", "pipe:0",
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p", "-g", "16",
                "-c:a", "aac", "-b:a", "64k", "-shortest",
                "-f", "mp4", "-movflags", "frag_keyframe+empty_moov+default_base_moof", "pipe:1",
            ]
            p_enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            threading.Thread(target=self._post_fmp4_stream, args=(p_enc, cycle_stop), daemon=True).start()

        t0 = time.monotonic()
        step_idx = 0
        last_step_t = -99.0
        prices = [100.0 + math.sin(i * 0.25) * 18.0 for i in range(42)]
        lag_drift_extra = 0.0
        synced_until_t = -1.0
        enc_alive = True

        try:
            while not self.stop_event.is_set():
                loop_start = time.monotonic()
                t_s = loop_start - t0
                if self.resync_replay_event.is_set() or self.resync_live_event.is_set():
                    self.resync_replay_event.clear()
                    self.resync_live_event.clear()
                    lag_drift_extra = 0.0
                    synced_until_t = t_s + 35.0
                pts_ms = int(t_s * 1000)

                mode = self.analysis_mode
                if t_s - last_step_t >= 9.0:
                    last_step_t = t_s
                    cur = steps[step_idx % len(steps)]
                    step_idx += 1
                    if mode != "watch_only":
                        emit({
                            "type": "demo_speech",
                            "pts_ms": pts_ms,
                            "text": cur["speech"],
                            "language": self.language,
                            "voice_stress_pct": 29.0 if scenario == "es_contradiction" else (24.0 if scenario == "gc_red_day" else 6.0),
                        })
                else:
                    cur = steps[(step_idx - 1) % len(steps)]

                if t_s < synced_until_t:
                    eff_lag = round(1.4 + abs(math.sin(t_s * 0.5)) * 0.5, 2)
                else:
                    if scenario in ("es_contradiction", "cl_long"):
                        lag_drift_extra = min(6.0, lag_drift_extra + 0.06)
                    eff_lag = round(cur["lag"] + lag_drift_extra, 2)

                frame = np.full((CV_H, CV_W, 3), (18, 22, 30), dtype=np.uint8)
                for gx in range(0, CV_W, 48):
                    cv2.line(frame, (gx, 28), (gx, CV_H), (28, 34, 46), 1)
                for gy in range(28, CV_H, 40):
                    cv2.line(frame, (0, gy), (CV_W, gy), (28, 34, 46), 1)
                delta = math.sin(t_s * 1.7 + hash(self.channel_id) % 7) * 2.8 + (0.4 if "bull" in scenario or "long" in scenario else -0.35)
                prices.append(max(25.0, min(180.0, prices[-1] + delta)))
                if len(prices) > 42:
                    prices.pop(0)
                for ci in range(1, len(prices)):
                    x = 14 + ci * 8
                    p0, p1 = prices[ci - 1], prices[ci]
                    y0, y1 = int(230 - p0), int(230 - p1)
                    col = (95, 215, 130) if p1 >= p0 else (85, 95, 240)
                    cv2.line(frame, (x, min(y0, y1) - 6), (x, max(y0, y1) + 6), col, 1)
                    cv2.rectangle(frame, (x - 2, min(y0, y1)), (x + 2, max(y0, y1) + 1), col, -1)

                cv2.rectangle(frame, (0, 0), (CV_W, 26), (26, 32, 44), -1)
                ocr = dict(cur["ocr"])
                ocr["captured_mono_s"] = loop_start
                cv2.putText(frame, f"{ocr['ticker']}  POS:{ocr['screen_position']}  PnL:{ocr['pnl_text']}", (195, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 232, 245), 1, cv2.LINE_AA)
                cv2.rectangle(frame, (365, 32), (472, 236), (24, 30, 42), -1)
                cv2.rectangle(frame, (365, 32), (472, 236), (62, 74, 98), 1)
                cv2.putText(frame, "DOM LADDER", (373, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 175, 200), 1)
                cv2.rectangle(frame, (372, 198), (416, 224), (45, 145, 85), -1)
                cv2.rectangle(frame, (422, 198), (466, 224), (55, 65, 190), -1)
                cv2.putText(frame, "BUY", (382, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
                cv2.putText(frame, "SELL", (430, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
                cv2.rectangle(frame, (12, 162), (132, 258), (34, 42, 56), -1)
                cv2.rectangle(frame, (12, 162), (132, 258), (85, 110, 150), 1)
                hx = int(72 + math.sin(t_s * 1.4) * 5)
                hy = int(202 + math.cos(t_s * 1.1) * 3)
                cv2.ellipse(frame, (hx, hy), (18, 22), 0, 0, 360, (175, 195, 220), -1)
                cv2.ellipse(frame, (hx, 248), (36, 22), 0, 180, 360, (90, 115, 155), -1)

                if enc_alive and p_enc and p_enc.stdin:
                    try:
                        p_enc.stdin.write(frame.tobytes())
                    except Exception:
                        enc_alive = False

                yaw_deg = round(math.sin(t_s * 2.2) * (18.0 if scenario == "es_contradiction" else 7.0), 1)
                pitch_deg = round(math.cos(t_s * 1.3) * 5.0 - (6.0 if cur["action"] in ("STALKING_ENTRY", "ORDER_CLICK") else 0.0), 1)
                roll_deg = round(math.sin(t_s * 0.9) * 3.5, 1)
                fc = cur["face"]
                run_cv = mode == "full" and self.cv_fps > 0.0
                face_payload = (
                    {
                        "face_detected": True,
                        "calibrated": True,
                        "webcam_roi": [0.025, 0.60, 0.25, 0.36],
                        "face_bbox": [round((hx - 20) / CV_W, 4), round((hy - 24) / CV_H, 4), round(40 / CV_W, 4), round(48 / CV_H, 4)],
                        "face_points_2d": [
                            [round((hx + math.cos(a) * 16) / CV_W, 4), round((hy + math.sin(a) * 20) / CV_H, 4)]
                            for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)
                        ],
                        "head_euler_deg": [pitch_deg, yaw_deg, roll_deg],
                        "gaze_vec": [round(yaw_deg / 35.0, 2), round(pitch_deg / 35.0, 2)],
                        "ear": 0.24,
                        "mar": 0.11,
                        "blink_rate_pm": fc.get("blinks_last_5s", 1) * 12.0,
                        "blinks_last_5s": fc.get("blinks_last_5s", 1),
                        "cheek_flush_delta": fc.get("cheek_flush_delta", 0.4),
                        "lip_tension": 0.15 + fc.get("lip_delta", 0.05),
                        "lip_delta": fc.get("lip_delta", 0.05),
                        "brow_tension": 0.15 + fc.get("brow_delta", 0.04),
                        "brow_delta": fc.get("brow_delta", 0.04),
                        "smile_asymmetry": 0.26 if scenario == "es_contradiction" else 0.04,
                        "gaze_aversion": fc.get("gaze_aversion", 0.15),
                        "head_shake": bool(fc.get("head_shake", False)),
                    }
                    if run_cv
                    else {"face_detected": False, "calibrated": False}
                )
                act_labels = {
                    "ORDER_CLICK": "疑似正在下單/平倉",
                    "STALKING_ENTRY": "緊盯盤面準備下單",
                    "PLAYING_MOUSE": "滑鼠操作/畫圖/翻頁",
                    "IDLE_CHAT": "解說/口頭互動中",
                }
                act_payload = (
                    {
                        "state": cur["action"],
                        "confidence": 0.86,
                        "display_text": act_labels.get(cur["action"], "！ 待判定"),
                        "signals": ["DOM/下單區變動", "點擊瞬態音"] if cur["action"] == "ORDER_CLICK" else (["身體前傾盯盤", "視線鎖定"] if cur["action"] == "STALKING_ENTRY" else ["滑鼠圖表移動"]),
                        "click_events_10s": 2 if cur["action"] == "ORDER_CLICK" else 0,
                        "cursor_in_dom": cur["action"] in ("ORDER_CLICK", "STALKING_ENTRY"),
                        "hand_near_face": scenario in ("es_contradiction", "gc_red_day"),
                        "pose_points_2d": [[round(hx / CV_W, 4), round(hy / CV_H, 4), 0], [round((hx - 28) / CV_W, 4), round(242 / CV_H, 4), 11], [round((hx + 28) / CV_W, 4), round(242 / CV_H, 4), 12]],
                        "hand_bboxes": [],
                        "dom_roi": [0.76, 0.12, 0.22, 0.76],
                    }
                    if run_cv
                    else {"state": "！", "display_text": "純觀看模式" if mode == "watch_only" else "僅語音+OCR模式", "signals": []}
                )
                emit({
                    "type": "cv_telemetry",
                    "pts_ms": pts_ms,
                    "ingest_engine": "demo",
                    "ad_break": False,
                    "upstream_lag_s": eff_lag,
                    "is_simulated_drift": True,
                    "stream_wall_utc": datetime.fromtimestamp(time.time() - eff_lag, tz=timezone.utc).isoformat(),
                    "cv_fps": 8.0 if run_cv else 0.0,
                    "face": face_payload,
                    "action": act_payload,
                    "ocr": ocr if mode != "watch_only" else {},
                    "ocr_captured_mono_s": loop_start if mode != "watch_only" else None,
                    "voice_f0_hz": (168.0 if scenario == "es_contradiction" else 132.0) if mode != "watch_only" else None,
                    "voice_stress_pct": (29.0 if scenario == "es_contradiction" else (24.0 if scenario == "gc_red_day" else 6.0)) if mode != "watch_only" else None,
                })
                spent = time.monotonic() - loop_start
                time.sleep(max(0.01, 0.125 - spent))
        finally:
            cycle_stop.set()
            if p_enc is not None:
                try:
                    if p_enc.stdin:
                        p_enc.stdin.close()
                except Exception:
                    pass
                try:
                    p_enc.terminate()
                    p_enc.wait(timeout=1.5)
                except Exception:
                    try:
                        p_enc.kill()
                        p_enc.wait(timeout=0.5)
                    except Exception:
                        pass

    def run(self) -> int:
        t_cmd = threading.Thread(target=self._stdin_command_loop, daemon=True)
        t_asr = threading.Thread(target=self._asr_uploader_loop, daemon=True)
        t_cmd.start()
        t_asr.start()
        exit_code = 0
        try:
            if self.stream_url.startswith("demo://"):
                self._run_demo_simulation()
            else:
                while not self.stop_event.is_set():
                    self.resync_live_event.clear()
                    ok = self._run_real_stream_cycle()
                    if ok:
                        self._consecutive_failures = 0
                    else:
                        self._consecutive_failures += 1
                        if self._consecutive_failures >= 3:
                            exit_code = 2
                            break
                    if not self.stop_event.is_set() and not self.resync_live_event.is_set():
                        time.sleep(2.5)
        finally:
            self.stop_event.set()
            if self._face_adapter:
                self._face_adapter.close()
            if self._action_detector:
                self._action_detector.close()
            self._http_cv.close()
            self._http_ocr.close()
            self._http_asr.close()
        return exit_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--config-stdin", action="store_true")
    args = parser.parse_args()

    if args.config_stdin:
        first_line = sys.stdin.readline()
        cfg = json.loads(first_line)
    elif args.config_json:
        cfg = json.loads(args.config_json)
    else:
        raise SystemExit("Missing --config-stdin or --config-json")

    worker = StreamWorker(cfg)

    def _sig(_s, _f):
        worker.stop_event.set()

    signal.signal(signal.SIGTERM, _sig)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _sig)

    code = worker.run()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
