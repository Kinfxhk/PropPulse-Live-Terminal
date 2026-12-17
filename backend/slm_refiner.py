"""
Optional Event-Triggered Local SLM Semantic Refiner (Phase 3).

Only activates when the user explicitly configures a local OpenAI-compatible server
(Ollama / MLX-LM / llama.cpp via `PROPPULSE_SLM_URL`, e.g. Qwen2.5-1.5B/3B-Instruct 4-bit).
Never sends data off-device unless the user sets an external URL; hard 1.2s timeout with
automatic zero-latency fallback to the hardened rule engine.
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

ALLOWED_INTENTS = {
    "entry", "exit", "partial", "scale_in", "flip",
    "flat", "bias", "recap", "hypothetical", "negated", "other",
}
ALLOWED_DIRS = {"LONG", "SHORT", "FLAT", None}
ALLOWED_ACCTS = {"live", "funded", "eval", "sim", "replay", "unknown"}

SYSTEM_PROMPT = (
    "You extract live prop-firm futures/CFD trade intent from one streamer transcript sentence. "
    "Return ONLY strict minified JSON with keys: "
    '{"intent":"entry|exit|partial|scale_in|flip|flat|bias|recap|hypothetical|negated|other",'
    '"speaker_is_self":true|false,"account_type":"live|funded|eval|sim|replay|unknown",'
    '"instrument":"NQ|ES|YM|RTY|GC|CL|SI|6E|6J|USDJPY|XAUUSD|BTC|null",'
    '"direction":"LONG|SHORT|FLAT|null","qty":null|string,"pnl_scope":"trade|day|unknown","pnl_usd":null|number}. '
    "If hypothetical, past recap, negated, or talking about chat/another trader, set intent accordingly and never output entry."
)


class LocalSLMRefiner:
    def __init__(self) -> None:
        self.url: str = os.environ.get("PROPPULSE_SLM_URL", "").strip()
        self.model: str = os.environ.get("PROPPULSE_SLM_MODEL", "qwen2.5:1.5b").strip()
        self.enabled: bool = bool(self.url)
        self._client = httpx.Client(timeout=1.25) if self.enabled else None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def refine(self, text: str, language: str = "en") -> dict[str, Any] | None:
        if not self.enabled or self._client is None or not text.strip():
            return None
        try:
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 120,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"[{language}] {text.strip()[:300]}"},
                ],
            }
            r = self._client.post(self.url, json=payload)
            if r.status_code != 200:
                return None
            content = r.json()["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.strip("`").lstrip("json").strip()
            obj = json.loads(content)
            if not isinstance(obj, dict):
                return None
            intent = str(obj.get("intent", "other"))
            if intent not in ALLOWED_INTENTS:
                intent = "other"
            direction = obj.get("direction")
            if direction not in ALLOWED_DIRS:
                direction = None
            acct = str(obj.get("account_type", "unknown"))
            if acct not in ALLOWED_ACCTS:
                acct = "unknown"
            return {
                "intent": intent,
                "speaker_is_self": bool(obj.get("speaker_is_self", True)),
                "account_type": acct,
                "instrument": obj.get("instrument"),
                "direction": direction,
                "qty": obj.get("qty"),
                "pnl_scope": obj.get("pnl_scope", "unknown"),
                "pnl_usd": obj.get("pnl_usd"),
            }
        except Exception:
            return None
