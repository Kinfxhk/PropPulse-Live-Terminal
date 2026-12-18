"""
Shared Single-Instance Fast & Stable Whisper ASR Hub (macOS / Linux / Windows).
Phase-1 Hardened:
- Supports `faster-whisper` (CUDA with automatic CPU int8 fallback if cuBLAS/cuDNN missing)
  AND optional `mlx-whisper` on Apple Silicon
- Thread-safe `_stats_lock` + rolling 60-chunk P95 queue & inference latency metrics
- Bounded queue (`MAX_PENDING_CHUNKS = 8`) & stale-chunk TTL (`max_age_s = 4.5s`)
  so NY Open bursts NEVER deliver 20s-old trades or starve workers
- Language-conditioned `initial_prompt` (EN / ES / PT / ZH / YUE) — never injects English prompt into ES/PT/ZH!
- Pinned `temperature=(0.0,)` (eliminates 6x retry latency spikes)
- Expanded multilingual hallucination & prompt-echo filter
- Odd-length PCM byte safety inside try/except
- Safe synchronized `set_model()` releasing old model cleanly
"""
from __future__ import annotations

import asyncio
import gc
import os
import re
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from backend.platform_hw import detect_asr_capability


TRADING_PROMPTS: dict[str, str] = {
    "en": (
        "Live futures and prop firm trading: NQ, MNQ, ES, MES, YM, MYM, RTY, M2K, GC, MGC, CL, MCL, "
        "XAUUSD, US30, Topstep, TopstepX, Tradeify, Apex, NinjaTrader, Tradovate, MFFU, FTMO, "
        "XFA, DLL, MLL, long, short, flat, micros, minis, contracts, stopped out, take profit, breakeven, order filled."
    ),
    "es": (
        "Trading en vivo de futuros y cuentas fondeadas: NQ, MNQ, ES, MES, oro, GC, MGC, Nasdaq, "
        "Apex, Topstep, Tradeify, largo, corto, compra, venta, fuera, esperando, stop loss, take profit, ganancia, pérdida."
    ),
    "pt": (
        "Trading ao vivo de futuros e mesa proprietária: NQ, MNQ, ES, mini índice, WIN, WDO, ouro, "
        "comprado, vendido, zerado, fora, aguardando, stopado, gain, loss, lucro, prejuízo."
    ),
    "zh": (
        "實盤期貨與 Prop Firm 交易直播：納指 NQ、微納 MNQ、標普 ES、道指 YM、黃金 GC、原油 CL、"
        "做多、做空、空倉、觀望、進場、平倉、止蝕、止損、止盈、爆倉、日限。"
    ),
    "yue": (
        "實盤期貨直播：納指 NQ、標普 ES、黃金、原油、做多、沽空、空倉、觀望、入咗多、入咗空、止蝕、平倉、爆倉。"
    ),
}

HALLUCINATION_PHRASES = {
    "thank you.", "thank you", "thank you so much.", "thank you so much",
    "thanks for watching.", "thanks for watching", "thank you for watching.", "thank you for watching",
    "subscribe.", "subscribe", "like and subscribe.", "like and subscribe",
    "please subscribe.", "please subscribe", "you", "you.", "...", ".", "bye.", "bye",
    "subtitles by the amara.org community", "mbc", "music", "[music]", "♪",
    "gracias por ver.", "gracias por ver", "gracias.", "suscríbete.", "suscríbete",
    "obrigado por assistir.", "obrigado por assistir", "inscreva-se.",
    "謝謝觀看", "謝謝觀看。", "感謝收看", "感謝收看。", "請不吝點讚訂閱", "字幕由",
}

MAX_PENDING_CHUNKS = 8
STALE_QUEUE_DROP_S = 4.5


class SharedASRHub:
    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self.cap = detect_asr_capability()
        self._model: Any = None
        self._batched_model: Any = None
        self._backend_active: str = self.cap["preferred"]
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._load_error: str | None = None
        self._pending_chunks: int = 0
        self._recent_ms: deque[float] = deque(maxlen=60)
        self._recent_wait_ms: deque[float] = deque(maxlen=60)
        self.stats = {
            "chunks_processed": 0,
            "chunks_dropped_stale": 0,
            "dropped_stale": 0,
            "avg_ms": 0.0,
            "p95_ms": 0.0,
            "avg_queue_wait_ms": 0.0,
            "avg_queue_ms": 0.0,
            "p95_queue_wait_ms": 0.0,
            "pending_chunks": 0,
            "vad_backend": "silero_onnx",
            "backend": self._backend_active,
            "model": model_name,
        }

    def set_model(self, model_name: str) -> None:
        if model_name != self.model_name:
            with self._infer_lock:
                with self._load_lock:
                    self.model_name = model_name
                    self._model = None
                    self._batched_model = None
                    self._load_error = None
                    self.stats["model"] = model_name
                    gc.collect()

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self.cap["preferred"] == "mlx-whisper":
                try:
                    import mlx_whisper  # noqa: F401
                    self._model = mlx_whisper
                    self._backend_active = "mlx-whisper"
                    self.stats["backend"] = "mlx-whisper"
                    self._load_error = None
                    return self._model
                except Exception as exc:
                    self._load_error = f"mlx-whisper fallback: {exc}"
            # Universal faster-whisper with automatic CUDA -> CPU int8 fallback!
            if "faster-whisper" in self.cap.get("available", []) or self.cap["preferred"] == "faster-whisper":
                from faster_whisper import WhisperModel
                device = self.cap.get("device", "cpu")
                compute_type = self.cap.get("compute_type", "int8")
                # Keep Whisper CPU thread pool conservative (<=4) so 12-stream OCR + Video-First Hero never starve!
                cpu_threads = max(2, min(4, (os.cpu_count() or 4) // 4))
                attempts = [(device, compute_type)]
                if device != "cpu":
                    attempts.append(("cpu", "int8"))
                last_exc: Exception | None = None
                for dev, ctype in attempts:
                    try:
                        self._model = WhisperModel(
                            self.model_name,
                            device=dev,
                            compute_type=ctype,
                            cpu_threads=cpu_threads,
                            num_workers=1,
                        )
                        if dev == "cuda":
                            try:
                                from faster_whisper import BatchedInferencePipeline
                                self._batched_model = BatchedInferencePipeline(model=self._model)
                                self._backend_active = "faster-whisper-batched(cuda)"
                            except Exception:
                                self._batched_model = None
                                self._backend_active = f"faster-whisper({dev})"
                        else:
                            self._batched_model = None
                            self._backend_active = f"faster-whisper({dev})"
                        self.stats["backend"] = self._backend_active
                        self._load_error = None
                        return self._model
                    except Exception as exc:
                        last_exc = exc
                self._load_error = str(last_exc) if last_exc else "faster_whisper_load_failed"
                return None
            self._load_error = "no_asr_backend_installed"
            return None

    @staticmethod
    def _is_hallucination(txt: str, prompt: str) -> bool:
        norm = re.sub(r"[\s\.,!?;:。，！？]+", " ", txt.lower()).strip()
        if not norm or norm in HALLUCINATION_PHRASES or txt.lower().strip() in HALLUCINATION_PHRASES:
            return True
        # Catch Whisper echoing fragments of our own trading prompt during silence/music
        if len(norm) >= 18 and norm in prompt.lower():
            return True
        return False

    def transcribe_pcm16_sync(self, pcm16_bytes: bytes, language_hint: str | None = None) -> dict[str, Any]:
        """Transcribe 16kHz mono s16le PCM bytes synchronously with queue protection."""
        t0 = time.monotonic()
        if not pcm16_bytes or len(pcm16_bytes) < 6400:  # < 0.2s
            return {"text": "", "language": language_hint or "en", "confidence": 0.0, "ms": 0}

        try:
            even_len = len(pcm16_bytes) & ~1
            audio = np.frombuffer(pcm16_bytes[:even_len], dtype=np.int16).astype(np.float32) / 32768.0
            # Remove DC offset before RMS check
            audio = audio - float(np.mean(audio))
            rms = float(np.sqrt(np.mean(audio * audio)))
            if rms < 0.006:
                return {"text": "", "language": language_hint or "en", "confidence": 0.0, "ms": 0}
        except Exception as exc:
            return {"text": "", "language": language_hint or "en", "confidence": 0.0, "ms": 0, "error": str(exc)[:100]}

        model = self._ensure_loaded()
        if model is None:
            return {
                "text": "",
                "language": language_hint or "en",
                "confidence": 0.0,
                "ms": int((time.monotonic() - t0) * 1000),
                "error": self._load_error or "asr_model_unavailable",
            }

        # Reject immediately if queue is saturated (protects live latency during NY Open floods!)
        with self._stats_lock:
            if self._pending_chunks >= MAX_PENDING_CHUNKS:
                self.stats["chunks_dropped_stale"] += 1
                self.stats["dropped_stale"] = self.stats["chunks_dropped_stale"]
                return {
                    "text": "",
                    "language": language_hint or "en",
                    "confidence": 0.0,
                    "ms": 0,
                    "dropped": "queue_full",
                }
            self._pending_chunks += 1
            self.stats["pending_chunks"] = self._pending_chunks

        t_wait0 = time.monotonic()
        try:
            with self._infer_lock:
                queue_wait_s = time.monotonic() - t_wait0
                queue_wait_ms = queue_wait_s * 1000.0
                if queue_wait_s > STALE_QUEUE_DROP_S:
                    with self._stats_lock:
                        self.stats["chunks_dropped_stale"] += 1
                        self.stats["dropped_stale"] = self.stats["chunks_dropped_stale"]
                    return {
                        "text": "",
                        "language": language_hint or "en",
                        "confidence": 0.0,
                        "ms": int((time.monotonic() - t0) * 1000),
                        "queue_wait_ms": int(queue_wait_ms),
                        "dropped": "stale_queue_timeout",
                    }

                lang_arg = language_hint if language_hint in ("en", "es", "pt", "zh", "yue") else None
                if self.model_name.endswith(".en"):
                    if lang_arg and lang_arg != "en":
                        return {
                            "text": "",
                            "language": lang_arg,
                            "confidence": 0.0,
                            "ms": 0,
                            "error": "en_only_model_skips_non_en_stream",
                        }
                    lang_arg = "en"
                prompt = TRADING_PROMPTS.get(lang_arg or "en", TRADING_PROMPTS["en"])

                parts: list[str] = []
                logprobs: list[float] = []
                detected_lang = lang_arg or "en"

                if self._backend_active == "mlx-whisper":
                    mlx_repo = f"mlx-community/whisper-{self.model_name}-mlx"
                    out = model.transcribe(
                        audio,
                        path_or_hf_repo=mlx_repo,
                        language=lang_arg,
                        initial_prompt=prompt,
                        temperature=0.0,
                        condition_on_previous_text=False,
                    )
                    detected_lang = out.get("language") or detected_lang
                    for seg in out.get("segments", []):
                        txt = str(seg.get("text", "")).strip()
                        nsp = float(seg.get("no_speech_prob", 0.0))
                        lp = float(seg.get("avg_logprob", -0.5))
                        cr = float(seg.get("compression_ratio", 1.0))
                        if not txt or nsp > 0.68 or cr > 2.3 or (nsp > 0.55 and lp < -0.9):
                            continue
                        if self._is_hallucination(txt, prompt):
                            continue
                        parts.append(txt)
                        logprobs.append(lp)
                elif self._batched_model is not None:
                    segments, info = self._batched_model.transcribe(
                        audio,
                        batch_size=8,
                        language=lang_arg,
                        initial_prompt=prompt,
                        beam_size=1,
                        best_of=1,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.68,
                        compression_ratio_threshold=2.3,
                    )
                    if getattr(info, "language_probability", 0.0) >= 0.5:
                        detected_lang = getattr(info, "language", detected_lang)
                    for seg in segments:
                        txt = (seg.text or "").strip()
                        if not txt:
                            continue
                        nsp = float(getattr(seg, "no_speech_prob", 0.0))
                        cr = float(getattr(seg, "compression_ratio", 1.0))
                        lp = float(getattr(seg, "avg_logprob", -0.5))
                        if nsp > 0.68 or cr > 2.3 or (nsp > 0.55 and lp < -0.9):
                            continue
                        if self._is_hallucination(txt, prompt):
                            continue
                        parts.append(txt)
                        logprobs.append(lp)
                else:
                    segments, info = model.transcribe(
                        audio,
                        language=lang_arg,
                        initial_prompt=prompt,
                        beam_size=1,
                        best_of=1,
                        temperature=0.0,  # Never spiral into 6x temperature retry latency spikes!
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 320},
                        condition_on_previous_text=False,
                        no_speech_threshold=0.68,
                        compression_ratio_threshold=2.3,
                    )
                    if getattr(info, "language_probability", 0.0) >= 0.5:
                        detected_lang = getattr(info, "language", detected_lang)
                    for seg in segments:
                        txt = (seg.text or "").strip()
                        if not txt:
                            continue
                        nsp = float(getattr(seg, "no_speech_prob", 0.0))
                        cr = float(getattr(seg, "compression_ratio", 1.0))
                        lp = float(getattr(seg, "avg_logprob", -0.5))
                        if nsp > 0.68 or cr > 2.3 or (nsp > 0.55 and lp < -0.9):
                            continue
                        if self._is_hallucination(txt, prompt):
                            continue
                        parts.append(txt)
                        logprobs.append(lp)

                full_text = " ".join(parts).strip()
                avg_lp = float(np.mean(logprobs)) if logprobs else -1.5
                conf = max(0.0, min(1.0, (avg_lp + 1.5) / 1.5))
                elapsed_ms = (time.monotonic() - t0) * 1000.0

                with self._stats_lock:
                    self._recent_ms.append(elapsed_ms)
                    self._recent_wait_ms.append(queue_wait_ms)
                    self.stats["chunks_processed"] += 1
                    self.stats["avg_ms"] = round(float(np.mean(self._recent_ms)), 1)
                    self.stats["p95_ms"] = round(float(np.percentile(self._recent_ms, 95)), 1)
                    self.stats["avg_queue_wait_ms"] = round(float(np.mean(self._recent_wait_ms)), 1)
                    self.stats["avg_queue_ms"] = self.stats["avg_queue_wait_ms"]
                    self.stats["p95_queue_wait_ms"] = round(float(np.percentile(self._recent_wait_ms, 95)), 1)

                return {
                    "text": full_text,
                    "language": detected_lang,
                    "confidence": round(conf, 2),
                    "ms": int(elapsed_ms),
                    "queue_wait_ms": int(queue_wait_ms),
                }
        except Exception as exc:
            return {
                "text": "",
                "language": language_hint or "en",
                "confidence": 0.0,
                "ms": int((time.monotonic() - t0) * 1000),
                "error": str(exc)[:120],
            }
        finally:
            with self._stats_lock:
                self._pending_chunks = max(0, self._pending_chunks - 1)
                self.stats["pending_chunks"] = self._pending_chunks

    async def transcribe_pcm16(self, pcm16_bytes: bytes, language_hint: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.transcribe_pcm16_sync, pcm16_bytes, language_hint)
