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
VALID_ASR_ENGINES = {"auto", "faster-whisper", "mlx-whisper"}

MLX_WHISPER_REPOS: dict[str, str] = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "tiny.en": "mlx-community/whisper-tiny.en-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "base.en": "mlx-community/whisper-base.en-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "small.en": "mlx-community/whisper-small.en-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


def resolve_mlx_whisper_repo(model_name: str) -> str:
    return MLX_WHISPER_REPOS.get(model_name, f"mlx-community/whisper-{model_name}-mlx")


def resolve_asr_engine_plan(
    requested_engine: str,
    cap: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    """
    Resolve `(target_engine, fallback_code, fallback_reason)` from user choice & detected host capability.
    - `auto` preserves the existing behavior (`cap['preferred']`: faster-whisper if installed, else first available).
    - `faster-whisper` selects faster-whisper across all platforms, falling back to mlx-whisper on Apple Silicon only if faster-whisper is missing.
    - `mlx-whisper` selects mlx-whisper strictly on Apple Silicon when installed; otherwise clearly falls back to faster-whisper with an explicit reason.
    """
    req = str(requested_engine or "auto").strip().lower()
    if req not in VALID_ASR_ENGINES:
        req = "auto"

    avail = list(cap.get("available") or [])
    apple_silicon = bool(cap.get("apple_silicon", False))
    preferred = str(cap.get("preferred") or "none")
    has_fw = "faster-whisper" in avail
    has_mlx = apple_silicon and ("mlx-whisper" in avail)

    if req == "auto":
        if preferred == "mlx-whisper" and has_mlx:
            return ("mlx-whisper", None, None)
        if has_fw or preferred == "faster-whisper":
            return ("faster-whisper", None, None)
        if has_mlx:
            return ("mlx-whisper", None, None)
        return ("none", None, None)

    if req == "faster-whisper":
        if has_fw:
            return ("faster-whisper", None, None)
        if has_mlx:
            return (
                "mlx-whisper",
                "faster_whisper_not_installed",
                "未安裝 faster-whisper，已自動回退至 mlx-whisper",
            )
        return (
            "none",
            "faster_whisper_not_installed",
            "未安裝 faster-whisper，且無可用本機回退引擎",
        )

    # req == "mlx-whisper"
    if not apple_silicon:
        if has_fw:
            return (
                "faster-whisper",
                "mlx_requires_apple_silicon",
                "mlx-whisper 僅支援 Apple Silicon，已自動回退至 faster-whisper",
            )
        return (
            "none",
            "mlx_requires_apple_silicon",
            "mlx-whisper 僅支援 Apple Silicon，且未安裝 faster-whisper 回退引擎",
        )
    if not has_mlx:
        if has_fw:
            return (
                "faster-whisper",
                "mlx_not_installed",
                "未安裝 mlx-whisper（請執行 pip install -r requirements-macos-optional.txt），已自動回退至 faster-whisper",
            )
        return (
            "none",
            "mlx_not_installed",
            "未安裝 mlx-whisper，且未安裝 faster-whisper 回退引擎",
        )
    return ("mlx-whisper", None, None)


class SharedASRHub:
    def __init__(
        self,
        model_name: str = "base",
        engine: str = "auto",
        cap: dict[str, Any] | None = None,
    ):
        self.model_name = model_name
        self.requested_engine = engine if engine in VALID_ASR_ENGINES else "auto"
        self.cap = dict(cap) if cap is not None else dict(detect_asr_capability())
        self._model: Any = None
        self._batched_model: Any = None
        target, fb_code, fb_reason = resolve_asr_engine_plan(self.requested_engine, self.cap)
        self._target_engine: str = target
        self._active_engine: str = target
        self._backend_active: str = target
        self._fallback_code: str | None = fb_code
        self._fallback_reason: str | None = fb_reason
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
            "requested_engine": self.requested_engine,
            "active_engine": self._active_engine,
            "fallback_active": bool(self._fallback_code),
            "fallback_code": self._fallback_code,
            "fallback_reason": self._fallback_reason,
            "apple_silicon": bool(self.cap.get("apple_silicon", False)),
            "available_engines": list(self.cap.get("available") or []),
            "model": model_name,
        }

    def _sync_engine_stats_locked(self) -> None:
        with self._stats_lock:
            self.stats["model"] = self.model_name
            self.stats["backend"] = self._backend_active
            self.stats["requested_engine"] = self.requested_engine
            self.stats["active_engine"] = self._active_engine
            self.stats["fallback_active"] = bool(self._fallback_code)
            self.stats["fallback_code"] = self._fallback_code
            self.stats["fallback_reason"] = self._fallback_reason
            self.stats["apple_silicon"] = bool(self.cap.get("apple_silicon", False))
            self.stats["available_engines"] = list(self.cap.get("available") or [])

    def configure(self, *, model_name: str | None = None, engine: str | None = None) -> None:
        new_model = self.model_name if model_name is None else model_name
        new_engine = self.requested_engine if engine is None else (engine if engine in VALID_ASR_ENGINES else "auto")
        if new_model == self.model_name and new_engine == self.requested_engine:
            return
        with self._infer_lock:
            with self._load_lock:
                self.model_name = new_model
                self.requested_engine = new_engine
                self._model = None
                self._batched_model = None
                self._load_error = None
                target, fb_code, fb_reason = resolve_asr_engine_plan(self.requested_engine, self.cap)
                self._target_engine = target
                self._active_engine = target
                self._backend_active = target
                self._fallback_code = fb_code
                self._fallback_reason = fb_reason
                self._sync_engine_stats_locked()
                gc.collect()

    def set_model(self, model_name: str) -> None:
        self.configure(model_name=model_name)

    def set_engine(self, engine: str) -> None:
        self.configure(engine=engine)

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            target, fb_code, fb_reason = resolve_asr_engine_plan(self.requested_engine, self.cap)
            self._target_engine = target
            self._fallback_code = fb_code
            self._fallback_reason = fb_reason

            if target == "mlx-whisper":
                try:
                    import mlx_whisper  # noqa: F401
                    self._model = mlx_whisper
                    self._active_engine = "mlx-whisper"
                    self._backend_active = "mlx-whisper"
                    self._load_error = None
                    self._sync_engine_stats_locked()
                    return self._model
                except Exception as exc:
                    self._load_error = f"mlx-whisper fallback: {exc}"
                    self._fallback_code = "mlx_runtime_fallback"
                    self._fallback_reason = f"mlx-whisper 載入失敗，已自動回退至 faster-whisper ({exc})"
                    target = "faster-whisper" if "faster-whisper" in (self.cap.get("available") or []) else "none"

            # Universal faster-whisper with automatic CUDA -> CPU int8 fallback!
            if target == "faster-whisper" or (target != "none" and "faster-whisper" in (self.cap.get("available") or [])):
                try:
                    from faster_whisper import WhisperModel
                except Exception as exc:
                    self._active_engine = "none"
                    self._backend_active = "none"
                    self._load_error = str(exc)
                    self._sync_engine_stats_locked()
                    return None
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
                        self._active_engine = "faster-whisper"
                        self._load_error = None
                        self._sync_engine_stats_locked()
                        return self._model
                    except Exception as exc:
                        last_exc = exc
                self._active_engine = "none"
                self._backend_active = "none"
                self._load_error = str(last_exc) if last_exc else "faster_whisper_load_failed"
                self._sync_engine_stats_locked()
                return None
            self._active_engine = "none"
            self._backend_active = "none"
            self._load_error = self._fallback_reason or "no_asr_backend_installed"
            self._sync_engine_stats_locked()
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

    def transcribe_pcm16_sync(
        self,
        pcm16_bytes: bytes,
        language_hint: str | None = None,
        prompt_override: str | None = None,
    ) -> dict[str, Any]:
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

        # Load and bind the engine only while holding the inference lock.
        # configure() swaps the model under that same lock, so a chunk loaded
        # before an engine switch cannot call the new backend on the old model.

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
                # Count only time spent waiting for the inference lock.
                # Cold model load happens after this check and must not look like a stale queue.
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

                model = self._ensure_loaded()
                if model is None:
                    return {
                        "text": "",
                        "language": language_hint or "en",
                        "confidence": 0.0,
                        "ms": int((time.monotonic() - t0) * 1000),
                        "error": self._load_error or "asr_model_unavailable",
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
                prompt = (prompt_override or "").strip() or TRADING_PROMPTS.get(lang_arg or "en", TRADING_PROMPTS["en"])

                parts: list[str] = []
                logprobs: list[float] = []
                detected_lang = lang_arg or "en"

                if self._backend_active == "mlx-whisper":
                    mlx_repo = resolve_mlx_whisper_repo(self.model_name)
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

    async def transcribe_pcm16(
        self,
        pcm16_bytes: bytes,
        language_hint: str | None = None,
        prompt_override: str | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.transcribe_pcm16_sync, pcm16_bytes, language_hint, prompt_override)
