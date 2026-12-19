"""
Unified Pluggable AI Engine Hub for PropPulse Live Terminal (V3).

Supports:
1. Local HTTP Servers (auto-discovered):
   - LM Studio       (`http://127.0.0.1:1234/v1`)
   - Ollama          (`http://127.0.0.1:11434`)
   - llama.cpp       (`http://127.0.0.1:8080/v1`, `llama-server`)
2. Cloud / Remote APIs:
   - OpenAI          (`https://api.openai.com/v1`)
   - Anthropic       (`https://api.anthropic.com`, native `/v1/messages`)
   - Google Gemini   (`https://generativelanguage.googleapis.com/v1beta/openai`)
   - OpenRouter      (`https://openrouter.ai/api/v1`)
   - Custom API      (any OpenAI-compatible server: vLLM, DeepSeek, Groq, xAI, SGLang...)
3. Safe Allowlisted Local CLI Adapters (`provider == "cli"`):
   - Strictly allowlisted binaries: `claude`, `codex`, `gemini`, `ollama`, `llama-cli`, `grok`
   - NEVER invokes `shell=True`, NEVER accepts arbitrary binary paths, always resolves via
     `shutil.which` and executes via `asyncio.create_subprocess_exec` with hard timeout!

Also provides:
- Multimodal Vision-LLM (`VLM`) Chart Inspection returning strict normalized JSON
  (`platform`, `instrument`, `timeframe`, `direction`, `position_size`, `entry_price`,
  `stop_loss`, `take_profit`, `chart_time`, `confidence`, `reasoning`)
- Grounded Live Desk AI Chat with deterministic offline digest fallback when AI is disabled
- Strict API key masking (`sk-••••1234`) so secrets NEVER leak to frontend payloads or logs
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from backend.models_schema import AIProviderConfig, UNCERTAIN_MARK

DEFAULT_BASE_URLS: dict[str, str] = {
    "lmstudio": "http://127.0.0.1:1234/v1",
    "ollama": "http://127.0.0.1:11434",
    "llamacpp": "http://127.0.0.1:8080/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "custom_api": "http://127.0.0.1:8000/v1",
}

DEFAULT_MODELS: dict[str, str] = {
    "lmstudio": "",
    "ollama": "qwen2.5:7b",
    "llamacpp": "local-model",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "gemini": "gemini-2.5-flash",
    "openrouter": "google/gemini-2.5-flash",
    "custom_api": "",
}

ALLOWED_CLI_TOOLS: tuple[str, ...] = ("claude", "codex", "gemini", "ollama", "llama-cli", "grok")
VISION_CAPABLE_CLIS: tuple[str, ...] = ("claude", "codex", "gemini", "ollama")
LOCAL_WARMUP_PROVIDERS: tuple[str, ...] = ("ollama", "lmstudio", "llamacpp")


def provider_supports_vision(cfg: AIProviderConfig) -> tuple[bool, str]:
    """Single source of truth for whether the selected AI provider supports image input (M11)."""
    if cfg.provider == "disabled":
        return False, "AI provider is disabled"
    if cfg.provider == "cli" and cfg.cli_tool not in VISION_CAPABLE_CLIS:
        return False, f"CLI '{cfg.cli_tool}' only supports text prompts and cannot inspect chart images"
    return True, "ok"

_MASK_TOKEN = "••••"


def sanitize_error_text(text: str | None, max_len: int = 180) -> str:
    """Strip any echoed API key prefixes or Bearer tokens from upstream error messages (M7)."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", s)
    s = re.sub(r"\b(?:sk|pk|rk|api|xai|gsk|AIza)[A-Za-z0-9._\-]{4,}\b", "[REDACTED_KEY]", s)
    return s[:max_len]


def mask_api_key(key: str | None) -> str:
    """Return a masked representation (`sk-••••1234`) safe for UI display & API responses."""
    raw = (key or "").strip()
    if not raw:
        return ""
    if _MASK_TOKEN in raw:
        return raw
    if len(raw) <= 8:
        return _MASK_TOKEN
    return f"{raw[:3]}{_MASK_TOKEN}{raw[-4:]}"


def is_masked_api_key(key: str | None) -> bool:
    return _MASK_TOKEN in (key or "")


def sanitize_ai_config_dict(ai_cfg: AIProviderConfig | dict[str, Any]) -> dict[str, Any]:
    """Produce a frontend-safe dict with `api_key` strictly masked and `has_api_key` boolean."""
    d = ai_cfg.model_dump() if isinstance(ai_cfg, AIProviderConfig) else dict(ai_cfg)
    raw_key = str(d.get("api_key") or "").strip()
    d["has_api_key"] = bool(raw_key)
    d["api_key"] = mask_api_key(raw_key)
    return d


def resolve_effective_base_url(cfg: AIProviderConfig) -> str:
    url = (cfg.base_url or "").strip().rstrip("/")
    if url:
        return url
    return DEFAULT_BASE_URLS.get(cfg.provider, "")


def resolve_effective_model(cfg: AIProviderConfig, *, for_vision: bool = False) -> str:
    if for_vision and (cfg.vision_model or "").strip():
        return cfg.vision_model.strip()
    if (cfg.model or "").strip():
        return cfg.model.strip()
    return DEFAULT_MODELS.get(cfg.provider, "")


# ---------------------------------------------------------------------------
# Auto-Discovery (Local Servers + Installed Safe CLIs)
# ---------------------------------------------------------------------------
async def _probe_openai_models(client: httpx.AsyncClient, url: str) -> tuple[bool, list[str], str]:
    try:
        r = await client.get(f"{url.rstrip('/')}/models", timeout=1.6)
        if r.status_code == 200:
            data = r.json()
            models = [str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            return True, models[:30], "online"
        return False, [], f"HTTP {r.status_code}"
    except Exception as exc:
        return False, [], type(exc).__name__


async def _probe_ollama(client: httpx.AsyncClient, base_url: str = "http://127.0.0.1:11434") -> tuple[bool, list[str], str]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        r = await client.get(f"{root}/api/tags", timeout=1.6)
        if r.status_code == 200:
            data = r.json()
            models = [str(m.get("name")) for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
            return True, models[:30], "online"
        return False, [], f"HTTP {r.status_code}"
    except Exception as exc:
        return False, [], type(exc).__name__


async def _probe_llamacpp(client: httpx.AsyncClient, base_url: str = "http://127.0.0.1:8080/v1") -> tuple[bool, list[str], str]:
    ok, models, status = await _probe_openai_models(client, base_url)
    if ok:
        return True, models or ["local-model"], status
    # Fallback to llama-server `/health`
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        r = await client.get(f"{root}/health", timeout=1.4)
        if r.status_code == 200:
            return True, ["local-model"], "online"
    except Exception:
        pass
    return False, [], status


def discover_local_clis() -> list[dict[str, Any]]:
    """Fast non-spawning check of strictly allowlisted local AI CLIs."""
    items: list[dict[str, Any]] = []
    for tool in ALLOWED_CLI_TOOLS:
        path = shutil.which(tool)
        items.append({
            "tool": tool,
            "installed": bool(path),
            "binary_name": Path(path).name if path else tool,
            "supports_vision": tool in VISION_CAPABLE_CLIS,
        })
    return items


async def probe_local_ai_backends(cfg: AIProviderConfig | None = None) -> dict[str, Any]:
    """Concurrently probe LM Studio, Ollama, llama.cpp servers and installed local CLIs."""
    lms_url = cfg.base_url if (cfg and cfg.provider == "lmstudio" and cfg.base_url) else DEFAULT_BASE_URLS["lmstudio"]
    ol_url = cfg.base_url if (cfg and cfg.provider == "ollama" and cfg.base_url) else DEFAULT_BASE_URLS["ollama"]
    lc_url = cfg.base_url if (cfg and cfg.provider == "llamacpp" and cfg.base_url) else DEFAULT_BASE_URLS["llamacpp"]

    async with httpx.AsyncClient() as client:
        lms_res, ol_res, lc_res = await asyncio.gather(
            _probe_openai_models(client, lms_url),
            _probe_ollama(client, ol_url),
            _probe_llamacpp(client, lc_url),
        )

    clis = discover_local_clis()
    servers = {
        "lmstudio": {"online": lms_res[0], "base_url": lms_url, "models": lms_res[1], "status": lms_res[2]},
        "ollama": {"online": ol_res[0], "base_url": ol_url, "models": ol_res[1], "status": ol_res[2]},
        "llamacpp": {"online": lc_res[0], "base_url": lc_url, "models": lc_res[1], "status": lc_res[2]},
    }
    recommended: dict[str, Any] | None = None
    for key in ("lmstudio", "ollama", "llamacpp"):
        if servers[key]["online"]:
            recommended = {
                "provider": key,
                "base_url": servers[key]["base_url"],
                "model": servers[key]["models"][0] if servers[key]["models"] else DEFAULT_MODELS.get(key, ""),
            }
            break
    if recommended is None:
        for c in clis:
            if c["installed"]:
                recommended = {"provider": "cli", "cli_tool": c["tool"], "model": ""}
                break

    return {
        "servers": servers,
        "clis": clis,
        "recommended": recommended,
        "default_urls": DEFAULT_BASE_URLS,
    }


# ---------------------------------------------------------------------------
# Safe Local CLI Execution (Strictly Allowlisted, Zero `shell=True`)
# ---------------------------------------------------------------------------
def build_safe_cli_argv(
    cli_tool: str,
    prompt_text: str,
    *,
    model: str = "",
    cli_model_path: str = "",
    image_path: str | None = None,
) -> tuple[list[str], bytes | None]:
    """
    Build strictly allowlisted argv + optional stdin payload for local AI CLI execution.
    Raises ValueError if `cli_tool` is not in `ALLOWED_CLI_TOOLS` or binary is missing.
    """
    tool = (cli_tool or "").strip().lower()
    if tool not in ALLOWED_CLI_TOOLS:
        raise ValueError(f"CLI tool '{tool}' is not in the allowlist {ALLOWED_CLI_TOOLS}")
    if image_path and tool not in VISION_CAPABLE_CLIS:
        raise ValueError(f"CLI tool '{tool}' only supports text prompts and does not accept image input")

    exe = shutil.which(tool)
    if not exe:
        raise FileNotFoundError(f"CLI binary '{tool}' not found in PATH")

    mdl = (model or "").strip()
    # Reject flag-like model names to prevent option injection
    if mdl.startswith("-"):
        raise ValueError("Model name cannot start with '-'")

    if tool == "claude":
        argv = [exe, "-p", "--output-format", "text"]
        if mdl:
            argv.extend(["--model", mdl])
        full_prompt = prompt_text
        if image_path:
            full_prompt = f"Please inspect the chart image at local path: {image_path}\n\n{prompt_text}"
        return argv, full_prompt.encode("utf-8")

    if tool == "codex":
        argv = [exe, "exec"]
        if mdl:
            argv.extend(["-m", mdl])
        if image_path:
            argv.extend(["--image", image_path])
        argv.append("-")
        return argv, prompt_text.encode("utf-8")

    if tool == "gemini":
        argv = [exe]
        if mdl:
            argv.extend(["-m", mdl])
        full_prompt = prompt_text
        if image_path:
            full_prompt = f"@{image_path}\n{prompt_text}"
        argv.extend(["-p", ""])
        return argv, full_prompt.encode("utf-8")

    if tool == "ollama":
        target_model = mdl or "qwen2.5:7b"
        argv = [exe, "run", target_model]
        full_prompt = f"{image_path}\n{prompt_text}" if image_path else prompt_text
        return argv, full_prompt.encode("utf-8")

    if tool == "llama-cli":
        gguf = (cli_model_path or mdl).strip()
        if not gguf or not Path(gguf).expanduser().is_file():
            raise ValueError("llama-cli requires a valid local .gguf path in `cli_model_path`")
        argv = [
            exe,
            "-m",
            str(Path(gguf).expanduser().resolve()),
            "--no-display-prompt",
            "-n",
            "700",
            "-p",
            prompt_text,
        ]
        return argv, None

    if tool == "grok":
        argv = [exe]
        if mdl:
            argv.extend(["-m", mdl])
        argv.extend(["-p", prompt_text])
        return argv, None

    raise ValueError(f"Unsupported CLI tool: {tool}")


async def _run_local_cli(
    cfg: AIProviderConfig,
    prompt_text: str,
    *,
    image_bytes: bytes | None = None,
    timeout_s: float = 45.0,
) -> tuple[str, dict[str, Any]]:
    if image_bytes and cfg.cli_tool not in VISION_CAPABLE_CLIS:
        raise ValueError(f"CLI tool '{cfg.cli_tool}' only supports text prompts and does not support chart vision")
    t0 = time.monotonic()
    tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="proppulse_cli_") if image_bytes else None
    image_path: str | None = None
    try:
        if tmp_dir_ctx and image_bytes:
            p = Path(tmp_dir_ctx.name) / "chart_frame.jpg"
            p.write_bytes(image_bytes)
            image_path = str(p)

        mdl = resolve_effective_model(cfg, for_vision=bool(image_bytes))
        argv, stdin_bytes = build_safe_cli_argv(
            cfg.cli_tool,
            prompt_text,
            model=mdl,
            cli_model_path=cfg.cli_model_path,
            image_path=image_path,
        )
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout_s)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise TimeoutError(f"CLI '{cfg.cli_tool}' timed out after {int(timeout_s)}s")
        except BaseException:
            # M8: Ensure CancelledError on settings/model switch also terminates the spawned CLI cleanly!
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise

        out_text = (stdout_b or b"").decode("utf-8", errors="replace").strip()
        err_text = (stderr_b or b"").decode("utf-8", errors="replace").strip()
        # M10: ANY non-zero exit code is a failure regardless of stdout noise; empty stdout is also invalid!
        if proc.returncode != 0:
            diag = err_text or out_text or "no diagnostic output"
            raise RuntimeError(f"CLI '{cfg.cli_tool}' exited {proc.returncode}: {diag[:300]}")
        # Strip ANSI escape codes cleanly
        clean_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", out_text).strip()
        if not clean_text:
            raise RuntimeError(f"CLI '{cfg.cli_tool}' exited 0 but returned empty output")
        return clean_text, {
            "provider": "cli",
            "cli_tool": cfg.cli_tool,
            "model": mdl or cfg.cli_tool,
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }
    finally:
        if tmp_dir_ctx:
            try:
                tmp_dir_ctx.cleanup()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Lightweight Local Model Warmup (Preload weights into RAM/VRAM with clear status)
# ---------------------------------------------------------------------------
async def unload_ollama_model(base_url: str, model: str) -> None:
    """Best-effort unload of a previous Ollama model (`keep_alive: 0`) on model switch so RAM is freed (M7)."""
    mdl = (model or "").strip()
    if not mdl:
        return
    root = (base_url or DEFAULT_BASE_URLS["ollama"]).strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            await client.post(
                f"{root.rstrip('/')}/api/generate",
                json={"model": mdl, "prompt": "", "stream": False, "keep_alive": 0},
            )
    except Exception:
        pass


async def warmup_ai_backend(cfg: AIProviderConfig, *, timeout_s: float = 45.0) -> dict[str, Any]:
    """
    Preload a configured AI model so the first Live Desk AI Chat reply does not stall unexpectedly.
    - Ollama: uses `/api/generate` with empty prompt + `keep_alive: "15m"` (universally supported across Ollama versions).
    - LM Studio / llama.cpp: runs a minimal 4-token completion to force weights resident in memory.
    - Cloud / CLI (only when explicitly triggered by user): minimal ping via `ai_chat_complete`.
    Never includes raw upstream error bodies (which may echo API key prefixes) in raised exceptions (M7).
    """
    if cfg.provider == "disabled":
        return {"ok": False, "skipped": True, "provider": "disabled", "model": "", "latency_ms": 0}

    t0 = time.monotonic()
    base_url = resolve_effective_base_url(cfg)
    model = resolve_effective_model(cfg, for_vision=False)

    if cfg.provider == "ollama":
        root = base_url[:-3] if base_url.endswith("/v1") else base_url
        target_model = model or "qwen2.5:7b"
        payload = {
            "model": target_model,
            "prompt": "",
            "stream": False,
            "keep_alive": "15m",
        }
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(f"{root.rstrip('/')}/api/generate", json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"Ollama warmup failed (HTTP {r.status_code})")
        return {
            "ok": True,
            "provider": "ollama",
            "model": target_model,
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }

    if cfg.provider in ("lmstudio", "llamacpp"):
        if not model:
            async with httpx.AsyncClient() as c:
                ok, mods, _ = await _probe_openai_models(c, base_url)
                model = mods[0] if (ok and mods) else "local-model"
        headers = {"Content-Type": "application/json"}
        if (cfg.api_key or "").strip():
            headers["Authorization"] = f"Bearer {cfg.api_key.strip()}"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 4,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"{cfg.provider} warmup failed (HTTP {r.status_code})")
        return {
            "ok": True,
            "provider": cfg.provider,
            "model": model,
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }

    # Explicit manual warmup for cloud/CLI backends (sanitize errors so upstream key prefixes never leak!)
    try:
        _, meta = await ai_chat_complete(
            [{"role": "user", "content": "Reply OK"}],
            cfg,
            timeout_s=min(timeout_s, 25.0),
        )
    except Exception as exc:
        raise RuntimeError(sanitize_error_text(str(exc), max_len=140) or f"{cfg.provider} warmup failed") from None
    return {
        "ok": True,
        "provider": meta.get("provider") or cfg.provider,
        "model": meta.get("model") or model,
        "latency_ms": int(meta.get("latency_ms") or ((time.monotonic() - t0) * 1000)),
    }


# ---------------------------------------------------------------------------
# Unified Chat Completion (LM Studio, Ollama, llama.cpp, OpenAI, Anthropic, Gemini, OpenRouter, CLI)
# ---------------------------------------------------------------------------
async def ai_chat_complete(
    messages: list[dict[str, str]],
    cfg: AIProviderConfig,
    *,
    image_bytes: bytes | None = None,
    timeout_s: float = 40.0,
) -> tuple[str, dict[str, Any]]:
    """Execute a text or vision completion against whichever backend the user configured."""
    if cfg.provider == "disabled":
        raise RuntimeError("AI provider is disabled")

    if cfg.provider == "cli":
        lines = []
        for m in messages:
            role = (m.get("role") or "user").upper()
            lines.append(f"[{role}]\n{m.get('content', '')}")
        prompt_text = "\n\n".join(lines)
        return await _run_local_cli(cfg, prompt_text, image_bytes=image_bytes, timeout_s=timeout_s)

    base_url = resolve_effective_base_url(cfg)
    model = resolve_effective_model(cfg, for_vision=bool(image_bytes))
    api_key = (cfg.api_key or "").strip()
    t0 = time.monotonic()

    # Auto-pick first loaded model for LM Studio if model left blank
    if not model and cfg.provider in ("lmstudio", "llamacpp"):
        async with httpx.AsyncClient() as c:
            ok, mods, _ = await _probe_openai_models(c, base_url)
            if ok and mods:
                model = mods[0]
            else:
                model = "local-model"

    b64_img = base64.b64encode(image_bytes).decode("ascii") if image_bytes else None

    # 1. Native Ollama `/api/chat` (works reliably for both text & vision models!)
    if cfg.provider == "ollama":
        root = base_url[:-3] if base_url.endswith("/v1") else base_url
        ol_msgs: list[dict[str, Any]] = []
        for i, m in enumerate(messages):
            entry: dict[str, Any] = {"role": m.get("role", "user"), "content": m.get("content", "")}
            if b64_img and i == len(messages) - 1 and entry["role"] == "user":
                entry["images"] = [b64_img]
            ol_msgs.append(entry)
        payload = {
            "model": model or "qwen2.5:7b",
            "messages": ol_msgs,
            "stream": False,
            "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        }
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(f"{root.rstrip('/')}/api/chat", json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:260]}")
            data = r.json()
            text = str(((data.get("message") or {}).get("content")) or "").strip()
            return text, {
                "provider": "ollama",
                "model": payload["model"],
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }

    # 2. Native Anthropic `/v1/messages`
    if cfg.provider == "anthropic":
        if not api_key:
            raise ValueError("Anthropic API key is required")
        sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        anth_msgs: list[dict[str, Any]] = []
        non_sys = [m for m in messages if m.get("role") != "system"]
        for i, m in enumerate(non_sys):
            role = "assistant" if m.get("role") == "assistant" else "user"
            if b64_img and i == len(non_sys) - 1 and role == "user":
                content: Any = [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_img},
                    },
                    {"type": "text", "text": m.get("content", "")},
                ]
            else:
                content = m.get("content", "")
            anth_msgs.append({"role": role, "content": content})
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model or DEFAULT_MODELS["anthropic"],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "messages": anth_msgs,
        }
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)
        endpoint = base_url.rstrip("/")
        if not endpoint.endswith("/v1/messages"):
            endpoint = f"{endpoint}/v1/messages" if not endpoint.endswith("/v1") else f"{endpoint}/messages"
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(endpoint, headers=headers, json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"Anthropic HTTP {r.status_code}: {r.text[:260]}")
            data = r.json()
            blocks = data.get("content") or []
            text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
            return text, {
                "provider": "anthropic",
                "model": payload["model"],
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }

    # 3. OpenAI-Compatible API (LM Studio, llama.cpp server, OpenAI, Gemini OpenAI-compat, OpenRouter, Custom API)
    oai_msgs: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        role = m.get("role", "user")
        if b64_img and i == len(messages) - 1 and role == "user":
            oai_msgs.append({
                "role": role,
                "content": [
                    {"type": "text", "text": m.get("content", "")},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            })
        else:
            oai_msgs.append({"role": role, "content": m.get("content", "")})

    headers = {"content-type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif cfg.provider in ("openai", "gemini", "openrouter"):
        raise ValueError(f"{cfg.provider.upper()} API key is required")
    if cfg.provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/Kinfxhk/PropPulse-Live-Terminal"
        headers["X-Title"] = "PropPulse Live Terminal"

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    payload = {
        "model": model or "local-model",
        "messages": oai_msgs,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(endpoint, headers=headers, json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"{cfg.provider} HTTP {r.status_code}: {r.text[:260]}")
        data = r.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        content = msg.get("content")
        if isinstance(content, list):
            text = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict)).strip()
        else:
            text = str(content or "").strip()
        return text, {
            "provider": cfg.provider,
            "model": str(data.get("model") or payload["model"]),
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }


# ---------------------------------------------------------------------------
# Multimodal Vision-LLM (VLM) Chart & DOM Deep Inspection
# ---------------------------------------------------------------------------
VLM_CHART_SYSTEM_PROMPT = """You are an ultra-precise multi-asset trading chart / DOM / exchange visual analyzer covering Futures, US/HK/Global Equities & Options, Forex/CFDs, and Crypto Spot/Perpetuals.
Inspect the trading livestream screenshot carefully and return STRICT JSON ONLY (no markdown prose outside JSON).
CRITICAL HONESTY RULES:
- Read ONLY what is visibly printed or drawn on the trading chart / DOM / position bar.
- NEVER guess or invent entry price, stop loss, take profit, lot/share size, or direction!
- If a field is NOT clearly visible, set it to null (or "！" for direction if genuinely contradictory).
- Distinguish active open positions (position badge / blue avg entry line / open P&L / positions table row) from resting limit orders, watchlists, or order-ticket preset QTY.
- For TradingView/TopstepX Risk-Reward tool boxes: green zone above red zone = LONG setup; red zone above green zone = SHORT setup.

Return exact JSON schema:
{
  "platform": "TradingView | TopstepX | ProjectX | NinjaTrader | Tradovate | Quantower | Rithmic | MT5 | Thinkorswim | Webull | Futu | IBKR | Binance | Bybit | OKX | Hyperliquid | unknown",
  "instrument": "canonical symbol like NQ, ES, GC, NVDA, TSLA, SPY, 0700.HK, 2330.TW, BTC, ETH, SOL, XAUUSD or null",
  "timeframe": "e.g. 1m, 5m, 15m, 1H, 1D, 2000T or null",
  "direction": "LONG | SHORT | FLAT | ！",
  "position_size": "e.g. +2, -5, +500 shares, 10 calls, 1.00 lot, FLAT, or null",
  "entry_price": 21480.25 or null,
  "stop_loss": 21455.0 or null,
  "take_profit": 21530.0 or null,
  "chart_time": "visible chart clock string e.g. 09:42:15 ET or null",
  "unrealized_pnl": "e.g. +$420.00, +HK$3,200, +420 USDT or null",
  "account_type": "live | funded | eval | sim | replay | unknown",
  "confidence": 0.0 to 1.0,
  "reasoning": "1 concise sentence citing exact visual evidence on chart/DOM"
}"""


def parse_vlm_chart_json(raw_text: str) -> dict[str, Any]:
    """
    Safely parse & validate Vision-LLM JSON output with strict contract guards (H08):
    - Rejects empty / non-JSON responses (`valid=False`)
    - Validates `confidence` strictly within [0.0, 1.0] without rounding up 0.699 -> 0.7 or clamping 35 -> 1.0
    - Preserves explicit `0.0` confidence cleanly instead of defaulting to `0.5`
    """
    text = (raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start : end + 1] if (start >= 0 and end > start) else ""

    json_ok = False
    obj: dict[str, Any] = {}
    if candidate:
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                obj = loaded
                json_ok = True
        except Exception:
            json_ok = False

    def _clean_price(v: Any) -> float | None:
        if v is None or isinstance(v, bool):
            return None
        try:
            s = str(v).replace(",", "").strip()
            if not s or s.lower() in ("null", "none", "n/a", "—"):
                return None
            num = float(s)
            if math.isfinite(num) and 0.000001 <= num <= 1_000_000.0:
                return round(num, 8)
        except Exception:
            return None
        return None

    def _clean_confidence(v: Any) -> tuple[float | None, bool]:
        """Returns (confidence_0_to_1, is_invalid). Preserves 0.0; rejects <0, >1, NaN/Inf!"""
        if v is None:
            return None, False
        if isinstance(v, bool):
            return None, True
        try:
            s = str(v).strip()
            if not s or s.lower() in ("null", "none", "n/a"):
                return None, False
            num = float(s)
        except Exception:
            return None, True
        if not math.isfinite(num) or num < 0.0 or num > 1.0:
            return None, True
        return num, False

    def _clean_str(v: Any, max_len: int = 40) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s.lower() in ("null", "none", "n/a"):
            return None
        return s[:max_len]

    raw_dir = str(obj.get("direction") or "").strip().upper()
    if raw_dir in ("LONG", "BUY", "BULL"):
        direction = "LONG"
    elif raw_dir in ("SHORT", "SELL", "BEAR"):
        direction = "SHORT"
    elif raw_dir in ("FLAT", "NONE", "NO POSITION"):
        direction = "FLAT"
    elif raw_dir in ("!", UNCERTAIN_MARK, "CONFLICT", "UNCERTAIN"):
        direction = UNCERTAIN_MARK
    else:
        direction = None

    entry_price = _clean_price(obj.get("entry_price"))
    stop_loss = _clean_price(obj.get("stop_loss"))
    take_profit = _clean_price(obj.get("take_profit"))
    if entry_price is not None:
        if stop_loss is not None and abs(stop_loss - entry_price) / entry_price > 0.25:
            stop_loss = None
        if take_profit is not None and abs(take_profit - entry_price) / entry_price > 0.35:
            take_profit = None

    confidence, conf_invalid = _clean_confidence(obj.get("confidence"))
    platform = _clean_str(obj.get("platform"), 32) or "unknown"
    instrument = (_clean_str(obj.get("instrument"), 16) or "").upper() or None

    acct = str(obj.get("account_type") or "unknown").strip().lower()
    if acct not in ("live", "funded", "eval", "sim", "replay", "unknown"):
        acct = "unknown"

    has_meaningful_signal = any(
        x is not None
        for x in (direction, instrument, entry_price, stop_loss, take_profit)
    ) or (platform != "unknown")
    valid = bool(json_ok and not conf_invalid and has_meaningful_signal)
    error_reason: str | None = None
    if not json_ok:
        error_reason = "VLM returned empty or non-JSON response"
    elif conf_invalid:
        error_reason = f"VLM confidence out of contract range [0.0, 1.0]: {obj.get('confidence')!r}"
    elif not has_meaningful_signal:
        error_reason = "VLM returned no recognized chart fields"

    return {
        "valid": valid,
        "error": error_reason,
        "platform": platform,
        "instrument": instrument,
        "timeframe": _clean_str(obj.get("timeframe"), 16),
        "direction": direction,
        "position_size": _clean_str(obj.get("position_size"), 24),
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "chart_time": _clean_str(obj.get("chart_time"), 32),
        "unrealized_pnl": _clean_str(obj.get("unrealized_pnl"), 24),
        "account_type": acct,
        "confidence": confidence,
        "reasoning": _clean_str(obj.get("reasoning"), 260) or "",
        "raw_response": text[:400],
    }


async def ai_vision_inspect_chart(
    jpeg_bytes: bytes,
    context_hint: str,
    cfg: AIProviderConfig,
) -> dict[str, Any]:
    """Run deep Vision-LLM inspection on a single live chart JPEG frame."""
    ok_vis, vis_err = provider_supports_vision(cfg)
    if not ok_vis:
        raise ValueError(vis_err)
    messages = [
        {"role": "system", "content": VLM_CHART_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context hint from OCR/audio (verify visually, override if wrong):\n{context_hint}\n\n"
                "Analyze this trading screenshot now and output STRICT JSON only."
            ),
        },
    ]
    raw_text, meta = await ai_chat_complete(messages, cfg, image_bytes=jpeg_bytes, timeout_s=45.0)
    parsed = parse_vlm_chart_json(raw_text)
    parsed["meta"] = meta
    return parsed


# ---------------------------------------------------------------------------
# Grounded Live Desk AI Chat + Offline Deterministic Digest Fallback
# ---------------------------------------------------------------------------
def build_offline_desk_digest(context_obj: dict[str, Any], *, lang: str = "zh") -> str:
    """
    Deterministic zero-LLM summary when user opens AI Chat before configuring an AI provider.
    Guarantees instant utility out of the box with zero hallucination!
    """
    is_en = lang == "en"
    tiles = context_obj.get("tiles") or []
    utterances = context_obj.get("utterances") or []
    judgments = context_obj.get("judgments") or []
    predictions = context_obj.get("predictions") or []
    ity_events = context_obj.get("i_told_you") or []
    window_min = context_obj.get("window_minutes", 15)
    scope_name = context_obj.get("scope_label", "All Live Channels" if is_en else "全部直播台")

    lines: list[str] = []
    if is_en:
        lines.append(f"### Offline Live Desk Digest — {scope_name} (Last {window_min}m)")
        lines.append("> No external/local LLM connected yet — showing real-time deterministic transcript & chart telemetry. Configure **LM Studio / Ollama / llama.cpp / API / CLI** in **Settings → AI Engine** for full conversational Q&A.\n")
    else:
        lines.append(f"### 離線即時摘要 — {scope_name}（近 {window_min} 分鐘）")
        lines.append("> 尚未連接本機或雲端 AI 引擎，以下為系統即時整理的圖表持倉與語音重點。到 **設定 → AI 引擎** 連接 **LM Studio / Ollama / llama.cpp / API / 本機 CLI** 即可自由對話發問。\n")

    if tiles:
        lines.append("**Active Channels & Positions:**" if is_en else "**監看中直播與持倉狀態：**")
        for t in tiles[:12]:
            bits = [f"{t.get('channel_name')} ({t.get('active_host_name')})"]
            bits.append(f"{t.get('instrument', '—')} {t.get('direction', 'FLAT')} {t.get('position_size', '')}".strip())
            if t.get("entry_price") is not None:
                bits.append(f"@{t['entry_price']}")
            if t.get("stop_loss") is not None:
                bits.append(f"SL {t['stop_loss']}")
            if t.get("take_profit") is not None:
                bits.append(f"TP {t['take_profit']}")
            if t.get("chart_timeframe"):
                bits.append(f"[{t['chart_timeframe']}]")
            if t.get("conflicts"):
                bits.append("！CONFLICT" if is_en else "！偵測矛盾")
            lines.append("- " + " · ".join(bits))
        lines.append("")

    if utterances:
        lines.append("**Recent Host Quotes:**" if is_en else "**近期主播發言重點：**")
        for u in utterances[:8]:
            ts = str(u.get("timestamp_utc") or "")[11:19]
            lines.append(f"- `{ts}` **{u.get('trader_name')}** ({u.get('instrument', '—')}): {u.get('text', '')[:160]}")
        lines.append("")
    else:
        lines.append(
            "_No speech transcripts captured in this window yet._\n"
            if is_en
            else "_此時間段暫未擷取到語音轉錄紀錄。_\n"
        )

    alerts = [j for j in judgments if j.get("is_alert")]
    if alerts:
        lines.append("**Alerts & Conflicts (`！`):**" if is_en else "**異常判斷與矛盾警報（`！`）：**")
        for a in alerts[:5]:
            ts = str(a.get("timestamp_utc") or "")[11:19]
            lines.append(f"- `{ts}` **{a.get('trader_name')}**: {a.get('headline')} — {a.get('commentary', '')[:120]}")
        lines.append("")

    if predictions or ity_events:
        lines.append("**Prediction Oracle & 'I Told You':**" if is_en else "**預言與「我早講過」核實：**")
        for p in predictions[:4]:
            lines.append(
                f"- [{p.get('outcome')}] **{p.get('trader_name')}** {p.get('instrument')} {p.get('direction')}: {p.get('quote_text', '')[:100]}"
            )
        for ev in ity_events[:3]:
            lines.append(
                f"- [{ev.get('verdict')}] **{ev.get('trader_name')}**: {ev.get('verdict_detail', '')[:120]}"
            )

    return "\n".join(lines).strip()


def format_desk_context_for_llm(context_obj: dict[str, Any]) -> str:
    """Serialize live wall state, chart entry/SL/TP, consensus, transcripts & alerts into a compact prompt block."""
    parts: list[str] = [
        f"Scope: {context_obj.get('scope_label', 'All Live Channels')} | Window: last {context_obj.get('window_minutes', 15)} minutes | Generated UTC: {context_obj.get('generated_utc', '')}"
    ]

    consensus = context_obj.get("consensus") or {}
    buckets = consensus.get("instruments") or []
    if buckets:
        c_lines = [
            f"  - {b['instrument']}: verdict={b['verdict']} "
            f"bull={b['bull_count']} bear={b['bear_count']} flat={b['flat_count']} "
            f"conflict={b['uncertain_count']} in_trade={b['in_trade_count']} "
            f"(in_trade_long={b.get('in_trade_bull', 0)} in_trade_short={b.get('in_trade_bear', 0)})"
            for b in buckets[:8]
        ]
        parts.append("LIVE TOP CONSENSUS (all visible channels):\n" + "\n".join(c_lines))

    tiles = context_obj.get("tiles") or []
    if tiles:
        t_lines = []
        for t in tiles[:12]:
            line = (
                f"  - {t.get('channel_name')} (host={t.get('active_host_name')}, status={t.get('status')}, "
                f"inst={t.get('instrument')}, dir={t.get('direction')}, size={t.get('position_size')}, "
                f"entry={t.get('entry_price')}, sl={t.get('stop_loss')}, tp={t.get('take_profit')}, "
                f"tf={t.get('chart_timeframe')}, entry_time={t.get('entry_time_utc')}, "
                f"day_pnl={t.get('day_realized_pnl_text')}, open_pnl={t.get('unrealized_pnl_text')}, "
                f"congruence={t.get('congruence_score')}/{t.get('congruence_level')}, action={t.get('action_state')})"
            )
            if t.get("conflicts"):
                line += f" | CONFLICTS={t['conflicts']}"
            if t.get("vlm_last_summary"):
                line += f" | VLM={t['vlm_last_summary']}"
            t_lines.append(line)
        parts.append("VISIBLE CHANNEL TELEMETRY:\n" + "\n".join(t_lines))

    utterances = context_obj.get("utterances") or []
    if utterances:
        # Chronological order makes narratives far easier for LLMs to summarize accurately!
        ordered = list(reversed(utterances[:90]))
        u_lines = [
            f"  [{str(u.get('timestamp_utc') or '')[11:19]}Z] {u.get('trader_name')} ({u.get('channel_id')} / {u.get('instrument')} / {u.get('direction')}): {u.get('text')}"
            for u in ordered
        ]
        parts.append("TIMESTAMPED HOST SPEECH TRANSCRIPTS (oldest -> newest):\n" + "\n".join(u_lines))
    else:
        parts.append("TIMESTAMPED HOST SPEECH TRANSCRIPTS: (none in selected window)")

    judgments = context_obj.get("judgments") or []
    if judgments:
        j_lines = [
            f"  [{str(j.get('timestamp_utc') or '')[11:19]}Z] {j.get('trader_name')} | {j.get('headline')}: {j.get('commentary')}"
            for j in reversed(judgments[:30])
        ]
        parts.append("AI TRACKING JUDGMENTS & CONFLICTS:\n" + "\n".join(j_lines))

    preds = context_obj.get("predictions") or []
    ity = context_obj.get("i_told_you") or []
    if preds or ity:
        p_lines = [
            f"  - PRED [{p.get('outcome')}] {p.get('trader_name')} {p.get('instrument')} {p.get('direction')} target={p.get('target_price')}: {p.get('quote_text')}"
            for p in preds[:12]
        ] + [
            f"  - I_TOLD_YOU [{e.get('verdict')}] {e.get('trader_name')} ({e.get('instrument')}): {e.get('verdict_detail')}"
            for e in ity[:8]
        ]
        parts.append("PREDICTION ORACLE & 'I TOLD YOU' RECORDS:\n" + "\n".join(p_lines))

    return "\n\n".join(parts)


async def ai_desk_chat(
    question: str,
    context_obj: dict[str, Any],
    cfg: AIProviderConfig,
    *,
    history: list[dict[str, str]] | None = None,
    lang: str = "zh",
) -> dict[str, Any]:
    """Answer user questions about single or multiple live trading streams strictly grounded in telemetry."""
    if cfg.provider == "disabled":
        return {
            "answer": build_offline_desk_digest(context_obj, lang=lang),
            "meta": {"provider": "offline_digest", "model": "deterministic", "latency_ms": 0},
            "offline_fallback": True,
        }

    is_en = lang == "en"
    system_prompt = (
        "You are PropPulse Desk Copilot — an objective real-time multi-stream, multi-asset trading floor assistant "
        "(covering Futures, US/HK/Global Equities & Options, Forex/CFDs, and Crypto Spot/Perpetuals).\n"
        f"Respond concisely in {'English' if is_en else 'Traditional Chinese (繁體中文 / 港式財經口吻清晰直接)'}.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Rely ONLY on the LIVE TELEMETRY, TIMESTAMPED TRANSCRIPTS, JUDGMENTS, and PREDICTION RECORDS provided below.\n"
        "2. Cite exact timestamps (HH:MM:SS), channel/host names, instruments (using exact symbols like NQ, NVDA, 0700.HK, BTC), units (contracts/shares/calls/puts/lots), entry prices, SL/TP, and quotes whenever relevant.\n"
        "3. Highlight any `！` conflicts (words vs chart OCR / red day / unverified 'I told you' brags) neutrally.\n"
        "4. NEVER hallucinate prices, trades, or quotes not present in the context. If the stream hasn't mentioned it yet, say so directly.\n"
        "5. Never give financial advice or tell the user to buy/sell — summarize what each trader said & showed.\n\n"
        "=== LIVE DESK CONTEXT ===\n"
        f"{format_desk_context_for_llm(context_obj)}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for h in (history or [])[-6:]:
        role = h.get("role")
        content = (h.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1200]})
    messages.append({"role": "user", "content": question.strip()[:1200]})

    answer, meta = await ai_chat_complete(messages, cfg, timeout_s=45.0)
    return {"answer": answer, "meta": meta, "offline_fallback": False}
