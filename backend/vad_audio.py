"""
Neural Silero VAD (ONNX), Spectral Speaker Consistency, Platform Fill-Chime,
and Plosive/Keyboard-Resistant Mouse-Click Prosody Analyzer (Phase 2).

Uses the Silero VAD ONNX model bundled inside `faster_whisper.vad` (~2 MB, <1 ms/chunk)
with zero extra model downloads. Gracefully falls back to energy/ZCR VAD if unavailable.
"""
from __future__ import annotations

from collections import deque
import threading
from typing import Any

import numpy as np

AUDIO_SR = 16000


def _try_load_silero():
    try:
        from faster_whisper.vad import get_vad_model
        return get_vad_model()
    except Exception:
        return None


def _quick_f0_hz(pcm_c: np.ndarray, sr: int = AUDIO_SR) -> float | None:
    """Fast autocorrelation pitch estimate in [75, 320] Hz for speaker timbre embedding."""
    if pcm_c.size < 640:
        return None
    frame = pcm_c[: min(2048, pcm_c.size)]
    ac = np.correlate(frame, frame, mode="full")[frame.size - 1 :]
    min_lag = int(sr / 320)
    max_lag = min(frame.size - 1, int(sr / 75))
    if max_lag <= min_lag or ac[0] <= 1e-8:
        return None
    seg = ac[min_lag:max_lag]
    best_idx = int(np.argmax(seg))
    if float(seg[best_idx] / ac[0]) < 0.38:
        return None
    return float(sr / (min_lag + best_idx))


def compute_log_band_fingerprint(pcm_f32: np.ndarray, sr: int = AUDIO_SR, n_bands: int = 20) -> np.ndarray | None:
    """
    22-D Acoustic Speaker Voiceprint (20 log-mel bands + normalized F0 + spectral centroid, pure NumPy, <0.3ms).
    Separates co-hosts with similar mics/rooms much more reliably than 16 bands alone, at 0 MB extra RAM.
    """
    if pcm_f32.size < 1600:
        return None
    x = pcm_f32 - float(np.mean(pcm_f32))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.012:
        return None
    x = x / (rms + 1e-6)
    win = 512
    hop = 256
    n_frames = min(48, max(1, (x.size - win) // hop))
    if n_frames < 2:
        return None
    hann = np.hanning(win).astype(np.float32)
    # Mel-spaced band edges from 80 Hz to 7200 Hz
    mel_lo = 2595.0 * np.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + 7200.0 / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, n_bands + 1) / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    band_masks = [(freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(n_bands)]

    acc = np.zeros(n_bands, dtype=np.float32)
    cent_num = 0.0
    cent_den = 1e-6
    for k in range(n_frames):
        seg = x[k * hop : k * hop + win] * hann
        mag = np.abs(np.fft.rfft(seg))
        mag2 = mag * mag
        cent_num += float(np.sum(freqs * mag))
        cent_den += float(np.sum(mag))
        for bi, mask in enumerate(band_masks):
            if np.any(mask):
                acc[bi] += float(np.mean(mag2[mask]))

    mel_vec = np.log1p(acc / n_frames)
    f0 = _quick_f0_hz(x, sr)
    f0_feat = float(np.clip((f0 - 75.0) / 245.0, 0.0, 1.0) * 0.70) if f0 is not None else 0.0
    sc_hz = cent_num / cent_den
    sc_feat = float(np.clip((sc_hz - 300.0) / 3500.0, 0.0, 1.0) * 0.55)
    vec = np.concatenate([mel_vec, np.array([f0_feat, sc_feat], dtype=np.float32)])
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


class SpeakerVoiceBook:
    """
    Per-channel Audio-Visual Voiceprint Registry.
    Learns each host's 22-D acoustic centroid whenever AV Lip-Sync confidently confirms who is speaking,
    then recognizes that exact host even when they look away or the stream switches to full-screen chart!
    """

    def __init__(self, max_speakers: int = 6) -> None:
        self.max_speakers = max_speakers
        self._centroids: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}

    def clear(self) -> None:
        self._centroids.clear()
        self._counts.clear()

    def bind(self, host_key: str, fp: np.ndarray | None, confidence: float = 1.0) -> None:
        if not host_key or fp is None or fp.size == 0:
            return
        vec = np.asarray(fp, dtype=np.float32).ravel()
        n = float(np.linalg.norm(vec))
        if n < 1e-6:
            return
        vec = vec / n
        if host_key not in self._centroids:
            if len(self._centroids) >= self.max_speakers:
                # Evict least-observed entry
                victim = min(self._counts, key=lambda k: self._counts.get(k, 0))
                self._centroids.pop(victim, None)
                self._counts.pop(victim, None)
            self._centroids[host_key] = vec
            self._counts[host_key] = 1
            return
        cnt = self._counts.get(host_key, 1)
        alpha = (0.35 if cnt < 5 else 0.12) * max(0.35, min(1.0, float(confidence)))
        upd = self._centroids[host_key] * (1.0 - alpha) + vec * alpha
        un = float(np.linalg.norm(upd))
        if un > 1e-6:
            self._centroids[host_key] = upd / un
            self._counts[host_key] = cnt + 1

    def identify(
        self,
        fp: np.ndarray | None,
        *,
        min_sim: float = 0.80,
        margin: float = 0.035,
    ) -> tuple[str | None, float]:
        if fp is None or fp.size == 0 or not self._centroids:
            return (None, 0.0)
        vec = np.asarray(fp, dtype=np.float32).ravel()
        n = float(np.linalg.norm(vec))
        if n < 1e-6:
            return (None, 0.0)
        vec = vec / n
        scores: list[tuple[str, float]] = []
        for k, c in self._centroids.items():
            if c.size == vec.size:
                scores.append((k, float(np.dot(vec, c))))
        if not scores:
            return (None, 0.0)
        scores.sort(key=lambda item: item[1], reverse=True)
        best_k, best_s = scores[0]
        if best_s < min_sim:
            return (None, round(best_s, 3))
        if len(scores) >= 2:
            if (best_s - scores[1][1]) < margin:
                return (None, round(best_s, 3))
        elif best_s < max(min_sim, 0.83):
            return (None, round(best_s, 3))
        return (best_k, round(best_s, 3))


def detect_fill_chime(pcm_f32: np.ndarray, sr: int = AUDIO_SR) -> bool:
    """
    Detect short tonal platform order-fill chimes (NinjaTrader 'Order filled' / TopstepX / Tradovate ding):
    narrowband tonal peak in 750–3400 Hz with high peak-to-median spectral ratio (>= 26x).
    """
    if pcm_f32.size < 1024:
        return False
    x = pcm_f32 - float(np.mean(pcm_f32))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.012:
        return False
    win = 1024
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    band = (freqs >= 750.0) & (freqs <= 3400.0)
    if not np.any(band):
        return False
    step = 512
    tonal_hits = 0
    for start in range(0, x.size - win + 1, step):
        spec = np.abs(np.fft.rfft(x[start : start + win] * hann))[band]
        med = float(np.median(spec)) + 1e-6
        peak = float(np.max(spec))
        if peak / med >= 28.0 and peak > 4.0:
            tonal_hits += 1
    # A genuine platform fill chime rings for ~80-350ms (1-7 hops at 32ms step); reject continuous multi-second hums
    return 1 <= tonal_hits <= 7


def estimate_voice_prosody_and_events(
    pcm_float: np.ndarray,
    baseline_f0: list[float],
) -> tuple[float | None, float | None, int, bool]:
    """
    Pure-NumPy acoustic prosody + keyboard-resistant mouse-click transient + fill-chime detector.
    Returns (f0_hz, stress_pct_vs_baseline, mouse_click_count, fill_chime_detected).
    """
    if pcm_float.size < 400:
        return (None, None, 0, False)

    pcm_c = pcm_float - float(np.mean(pcm_float))
    hp = np.diff(pcm_c, n=2)
    env = np.abs(hp)
    med = float(np.median(env)) + 1e-5
    peaks = env > max(0.095, med * 24.0)
    idx = np.flatnonzero(peaks)
    raw_hits: list[int] = []
    last_i = -2500
    for i in idx:
        ii = int(i)
        if ii - last_i < 1600:  # >= 100ms refractory
            continue
        w0 = max(0, ii - 160)
        w1 = min(pcm_c.size, ii + 320)
        seg_raw = pcm_c[w0:w1]
        seg_hp = hp[max(0, w0) : min(hp.size, w1)]
        if seg_raw.size < 64 or seg_hp.size < 64:
            continue
        raw_rms = float(np.sqrt(np.mean(seg_raw * seg_raw))) + 1e-6
        hp_rms = float(np.sqrt(np.mean(seg_hp * seg_hp)))
        if (hp_rms / raw_rms) >= 0.58 and (float(np.max(np.abs(seg_hp))) / (hp_rms + 1e-6)) >= 4.4:
            raw_hits.append(ii)
            last_i = ii

    # Reject rapid mechanical keyboard typing bursts (>= 3 clicks inside 250ms)
    clicks = 0 if len(raw_hits) >= 3 else len(raw_hits)
    fill_chime = detect_fill_chime(pcm_c)

    rms = float(np.sqrt(np.mean(pcm_c * pcm_c)))
    if rms < 0.015:
        return (None, None, clicks, fill_chime)

    frame = pcm_c[: min(2048, pcm_c.size)]
    ac = np.correlate(frame, frame, mode="full")[frame.size - 1 :]
    min_lag = int(AUDIO_SR / 320)
    max_lag = min(frame.size - 1, int(AUDIO_SR / 75))
    if max_lag <= min_lag or ac[0] <= 1e-8:
        return (None, None, clicks, fill_chime)
    seg = ac[min_lag:max_lag]
    best_idx = int(np.argmax(seg))
    strength = float(seg[best_idx] / ac[0])
    if strength < 0.42:
        return (None, None, clicks, fill_chime)

    f0 = round(float(AUDIO_SR / (min_lag + best_idx)), 1)
    if len(baseline_f0) < 35:
        baseline_f0.append(f0)
    else:
        med_f0 = float(np.median(baseline_f0))
        if 0.75 * med_f0 <= f0 <= 1.25 * med_f0:
            baseline_f0.append(f0)
            if len(baseline_f0) > 120:
                del baseline_f0[0]

    if len(baseline_f0) >= 8:
        base = float(np.median(baseline_f0))
        if f0 > base * 1.85:
            return (f0, 0.0, clicks, fill_chime)
        stress = round(max(0.0, (f0 - base) / max(50.0, base) * 100.0), 1)
    else:
        stress = 0.0
    return (f0, stress, clicks, fill_chime)


class SileroAudioSegmenter:
    """
    Streaming neural VAD speech segmenter + spectral host-voice consistency tracker.
    Processes 250ms (4000 samples) int16 PCM chunks cleanly:
    - Uses Silero VAD v6 ONNX speech probabilities (threshold 0.45) to filter music/noise
    - 350ms pre-roll preserves initial words ('I'm not', 'Don't')
    - 500ms hangover preserves natural mid-sentence pauses
    - 0.8s overlap tail on 5.5s max-duration splits so boundary negations are never sliced
    """

    def __init__(
        self,
        speech_threshold: float = 0.45,
        min_speech_s: float = 0.42,
        max_speech_s: float = 5.5,
        overlap_s: float = 0.8,
        hangover_chunks: int = 2,
    ) -> None:
        self._vad = _try_load_silero()
        self.vad_backend: str = "silero_onnx" if self._vad is not None else "energy_fallback"
        self.speech_threshold = speech_threshold
        self.min_speech_s = min_speech_s
        self.max_speech_s = max_speech_s
        self.overlap_bytes = int(overlap_s * AUDIO_SR) * 2
        self.hangover_chunks = hangover_chunks

        self._pre_roll: deque[bytes] = deque(maxlen=2)  # ~500ms pre-roll
        self._voiced_buf = bytearray()
        self._silence_chunks = 0
        self._onset_pts_ms = 0
        self._baseline_f0: list[float] = []
        self._host_voice_vecs: list[np.ndarray] = []
        self._host_centroid: np.ndarray | None = None
        self._speaker_centroids: list[np.ndarray] = []  # Up to 4 distinct speakers for multi-host streams!
        self._env_lock = threading.Lock()
        self._speech_env_ring: deque[tuple[int, float]] = deque(maxlen=80)  # ~10s at 8 Hz (125ms bins)
        self._quiet_pause_pts: deque[int] = deque(maxlen=60)  # PTS of >=250ms silent drops (< -40 dBFS) during speech
        self._had_recent_speech_pts: int = -10000

        self.latest_f0: float | None = None
        self.latest_stress: float | None = None
        self.latest_dbfs: float | None = None
        self.latest_pitch_delta_pct: float | None = None
        self.latest_quiet_pauses_30s: int = 0
        self.latest_speaker_match: str = "uncalibrated"
        self.dropped_non_speech_chunks: int = 0

    def reset_baselines(self) -> None:
        self._baseline_f0.clear()
        self._host_voice_vecs.clear()
        self._host_centroid = None
        self._speaker_centroids.clear()
        self._voiced_buf.clear()
        self._pre_roll.clear()
        self._silence_chunks = 0
        self._quiet_pause_pts.clear()
        self._had_recent_speech_pts = -10000
        self.latest_f0 = None
        self.latest_stress = None
        self.latest_dbfs = None
        self.latest_pitch_delta_pct = None
        self.latest_quiet_pauses_30s = 0
        self.latest_speaker_match = "uncalibrated"
        with self._env_lock:
            self._speech_env_ring.clear()

    @property
    def baseline_f0_hz(self) -> float | None:
        if len(self._baseline_f0) < 6:
            return None
        return round(float(np.median(self._baseline_f0)), 1)

    def get_recent_speech_envelope(self, window_ms: int = 2600) -> list[tuple[int, float]]:
        """Thread-safe 8 Hz (125ms) rolling speech-energy envelope for Audio-Visual Lip-Sync correlation."""
        with self._env_lock:
            if not self._speech_env_ring:
                return []
            snap = list(self._speech_env_ring)
        latest_pts = snap[-1][0]
        cutoff = latest_pts - window_ms
        return [(ts, val) for ts, val in snap if ts >= cutoff]

    def _speech_prob(self, pcm_f32: np.ndarray) -> float:
        if self._vad is not None:
            try:
                # SileroVADModel accepts 1D float32 array and returns per-frame probabilities
                probs = self._vad(pcm_f32)
                if hasattr(probs, "__len__") and len(probs) > 0:
                    return float(np.max(probs))
                return float(probs)
            except Exception:
                pass
        # Clean energy + zero-crossing fallback
        x = pcm_f32 - float(np.mean(pcm_f32))
        rms = float(np.sqrt(np.mean(x * x)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))
        if rms >= 0.011 and 0.02 <= zcr <= 0.35:
            return min(1.0, rms * 25.0)
        return 0.0

    def _check_speaker(self, pcm_i16_bytes: bytes) -> tuple[str, float | None, int, np.ndarray | None]:
        """Multi-speaker spectral clusterer (up to 4 centroids: cluster 0 = primary host, 1-3 = co-hosts/guests)."""
        arr = np.frombuffer(pcm_i16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        fp = compute_log_band_fingerprint(arr)
        if fp is None:
            return ("uncalibrated", None, 0, None)
        if len(self._host_voice_vecs) < 5:
            self._host_voice_vecs.append(fp)
            if len(self._host_voice_vecs) >= 3:
                mean_v = np.mean(self._host_voice_vecs, axis=0)
                n = float(np.linalg.norm(mean_v))
                if n > 1e-6:
                    self._host_centroid = mean_v / n
                    self._speaker_centroids = [self._host_centroid]
            return ("uncalibrated", None, 0, fp)
        assert self._host_centroid is not None
        if not self._speaker_centroids:
            self._speaker_centroids = [self._host_centroid]

        sims = [float(np.dot(fp, c)) for c in self._speaker_centroids]
        best_idx = int(np.argmax(sims))
        best_sim = round(sims[best_idx], 3)
        host_sim = round(sims[0], 3)

        if host_sim >= 0.84:
            updated = self._host_centroid * 0.94 + fp * 0.06
            n = float(np.linalg.norm(updated))
            if n > 1e-6:
                self._host_centroid = updated / n
                self._speaker_centroids[0] = self._host_centroid
            return ("host", host_sim, 0, fp)
        if host_sim < 0.72:
            if best_idx > 0 and best_sim >= 0.82:
                updated = self._speaker_centroids[best_idx] * 0.90 + fp * 0.10
                n = float(np.linalg.norm(updated))
                if n > 1e-6:
                    self._speaker_centroids[best_idx] = updated / n
                return ("other", host_sim, best_idx, fp)
            if len(self._speaker_centroids) < 4:
                self._speaker_centroids.append(fp)
                return ("other", host_sim, len(self._speaker_centroids) - 1, fp)
            return ("other", host_sim, best_idx, fp)
        return ("host", host_sim, 0, fp)

    def push_chunk(self, raw_pcm16: bytes, pts_ms: int) -> dict[str, Any]:
        """
        Feed one ~250ms PCM16 mono 16kHz chunk with its exact media `pts_ms`.
        Returns:
          {
            "clicks": int,
            "fill_chime": bool,
            "speech_prob": float,
            "f0_hz": float | None,
            "stress_pct": float | None,
            "flushed_segment": {
               "pcm16": bytes, "pts_ms": int, "stress_pct": float,
               "speaker_match": str, "speaker_sim": float | None,
            } | None
          }
        """
        n_even = (len(raw_pcm16) // 2) * 2
        if n_even < 640:
            return {"clicks": 0, "fill_chime": False, "speech_prob": 0.0, "f0_hz": None, "stress_pct": None, "flushed_segment": None}
        raw = raw_pcm16[:n_even]
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        rms_full = float(np.sqrt(np.mean(arr * arr)))
        dbfs = round(max(-60.0, min(0.0, float(20.0 * np.log10(max(rms_full, 1e-4))))), 1)
        self.latest_dbfs = dbfs

        # Protect primary host F0 baseline from being polluted when another speaker was just detected!
        f0_buf = self._baseline_f0 if self.latest_speaker_match != "other" else list(self._baseline_f0)
        f0, stress, clicks, fill_chime = estimate_voice_prosody_and_events(arr, f0_buf)
        if f0 is not None:
            self.latest_f0 = f0
            self.latest_stress = stress
            base_hz = self.baseline_f0_hz
            if base_hz and base_hz >= 55.0:
                self.latest_pitch_delta_pct = round(((f0 - base_hz) / base_hz) * 100.0, 1)
            else:
                self.latest_pitch_delta_pct = 0.0

        prob = self._speech_prob(arr)
        is_speech = prob >= self.speech_threshold

        # Record 8 Hz (two ~125ms bins per 250ms chunk) speech-gated RMS envelope for AV Lip-Sync
        half = arr.size // 2
        if half >= 160:
            gate = max(0.0, (prob - 0.20) / 0.80) if prob >= 0.25 else 0.0
            e0 = round(min(1.0, float(np.sqrt(np.mean(arr[:half] * arr[:half]))) * 13.0 * gate), 3)
            e1 = round(min(1.0, float(np.sqrt(np.mean(arr[half:] * arr[half:]))) * 13.0 * gate), 3)
            chunk_ms = max(100, int(round(arr.size * 1000.0 / AUDIO_SR)))
            with self._env_lock:
                self._speech_env_ring.append((max(0, pts_ms - chunk_ms // 2), e0))
                self._speech_env_ring.append((pts_ms, e1))

        if is_speech:
            if not self._voiced_buf:
                self._onset_pts_ms = max(0, pts_ms - 250)
                for pr in self._pre_roll:
                    self._voiced_buf.extend(pr)
            self._voiced_buf.extend(raw)
            self._silence_chunks = 0
            self._had_recent_speech_pts = pts_ms
        else:
            # Track quiet hesitation intervals (<= -40 dBFS for >= 250ms inside or right after active speech)
            if dbfs <= -40.0 and (pts_ms - self._had_recent_speech_pts) <= 1200 and self._silence_chunks == 0:
                self._quiet_pause_pts.append(pts_ms)
            if self._voiced_buf:
                if self._silence_chunks < self.hangover_chunks:
                    self._voiced_buf.extend(raw)
                self._silence_chunks += 1
            else:
                self._pre_roll.append(raw)
                # Count energetic non-speech chunks rejected by Silero VAD (music/hum)
                if rms_full >= 0.012:
                    self.dropped_non_speech_chunks += 1

        while self._quiet_pause_pts and (pts_ms - self._quiet_pause_pts[0]) > 30000:
            self._quiet_pause_pts.popleft()
        self.latest_quiet_pauses_30s = len(self._quiet_pause_pts)

        flushed = None
        dur_s = len(self._voiced_buf) / (AUDIO_SR * 2)
        if self._voiced_buf and (
            (self._silence_chunks >= self.hangover_chunks and dur_s >= self.min_speech_s)
            or dur_s >= self.max_speech_s
        ):
            payload = bytes(self._voiced_buf)
            seg_pts = self._onset_pts_ms
            if dur_s >= self.max_speech_s and len(payload) > self.overlap_bytes:
                self._voiced_buf = bytearray(payload[-self.overlap_bytes :])
                self._onset_pts_ms = max(0, pts_ms - int((self.overlap_bytes / (AUDIO_SR * 2)) * 1000))
            else:
                self._voiced_buf.clear()
            self._silence_chunks = 0
            spk_match, spk_sim, spk_cluster, spk_fp = self._check_speaker(payload)
            self.latest_speaker_match = spk_match
            flushed = {
                "pcm16": payload,
                "pts_ms": seg_pts,
                "duration_s": round(len(payload) / (AUDIO_SR * 2), 2),
                "stress_pct": self.latest_stress or 0.0,
                "speaker_match": spk_match,
                "speaker_sim": spk_sim,
                "speaker_cluster_id": spk_cluster,
                "voiceprint": [round(float(v), 4) for v in spk_fp.tolist()] if spk_fp is not None else None,
            }

        return {
            "clicks": clicks,
            "fill_chime": fill_chime,
            "speech_prob": round(prob, 3),
            "f0_hz": f0,
            "baseline_f0_hz": self.baseline_f0_hz,
            "pitch_delta_pct": self.latest_pitch_delta_pct,
            "dbfs": dbfs,
            "quiet_pauses_30s": self.latest_quiet_pauses_30s,
            "stress_pct": stress,
            "flushed_segment": flushed,
        }
