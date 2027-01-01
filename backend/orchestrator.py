#!/usr/bin/env python3
"""
PropPulse Live Terminal — Cross-Platform FastAPI + WebSocket Orchestrator (Phase-1 Hardened).
Coordinates:
- Lightweight 33-channel live discovery & DST/CME-holiday aware schedule alignment
- 2-consecutive-clean-offline hysteresis (ignores transient HTTP glitches)
- Hard-capped (<=12) process-isolated stream workers with RSS watchdogs, stall watchdogs & circuit breakers
- Ultra-low-latency 64-bit-safe fMP4 Init+Fragment Relay (atomic init-version sync, bounded queue)
- Single-instance Shared fast Whisper ASR Hub + Cross-platform OCR
- Multimodal Fusion Engine with strict `！` No-Guessing Conflict Protocol & atomic FLIP tracking
- Strict localhost CORS/WS origin checks, internal worker token auth, bounded bodies & SPA path-traversal guard
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import struct
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Awaitable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import ClientDisconnect
from websockets.exceptions import ConnectionClosed

from backend.asr_hub import SharedASRHub
from backend.discovery import (
    _get_shared_client,
    classify_x_url,
    close_discovery_client,
    compute_schedule_alignment,
    is_x_url,
    load_catalog,
    probe_kick_live,
    probe_twitch_live,
    probe_x_live,
    probe_youtube_live,
    scan_all_channels,
)
from backend.fusion_engine import FusionEngine, detect_speech_disfluencies
from backend.instrument_registry import (
    InstrumentRegistry,
    map_profile_to_asset_class,
    profile_matches_asset_classes,
)
from backend.llm_provider import (
    LOCAL_WARMUP_PROVIDERS,
    ai_chat_complete,
    ai_desk_chat,
    ai_vision_inspect_chart,
    is_masked_api_key,
    probe_local_ai_backends,
    provider_supports_vision,
    resolve_effective_base_url,
    resolve_effective_model,
    sanitize_ai_config_dict,
    sanitize_error_text,
    unload_ollama_model,
    warmup_ai_backend,
)
from backend.models_schema import (
    AIProviderConfig,
    ActionInfo,
    CongruenceInfo,
    CustomChannelCreate,
    ManualLiveOverride,
    ManualTradeResolution,
    OverlayTelemetry,
    ROIConfig,
    SubHostState,
    TileState,
    UserSettings,
    WorkerHealth,
    normalize_channel_language,
)
from backend.platform_hw import hardware_profile
from backend.prediction_oracle import PredictionOracle
from backend.pyav_ingest import moof_has_video_keyframe as _moof_has_video_keyframe
from backend.screen_ocr import CrossPlatformScreenOCR
from backend.storage import LocalStore, utc_now_iso
from backend.supervisor import MAX_HARD_SLOTS, StreamSupervisor
from backend.vad_audio import SpeakerVoiceBook

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT / "frontend" / "dist"


def _detect_listen_port(argv: list[str] | None = None, env_port: str | None = None) -> int:
    """Resolve actual listening port from CLI (`--port N` / `--port=N`) before falling back to `PROPPULSE_PORT`."""
    args = sys.argv[1:] if argv is None else argv
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args):
            try:
                p = int(args[i + 1])
                if 1 <= p <= 65535:
                    return p
            except ValueError:
                pass
        elif arg.startswith("--port="):
            try:
                p = int(arg.split("=", 1)[1])
                if 1 <= p <= 65535:
                    return p
            except ValueError:
                pass
    raw_env = os.environ.get("PROPPULSE_PORT", "8765") if env_port is None else env_port
    try:
        p = int(raw_env)
        if 1 <= p <= 65535:
            return p
    except ValueError:
        pass
    return 8765


PORT = _detect_listen_port()
INTERNAL_SECRET = os.environ.get("PROPPULSE_INTERNAL_SECRET") or secrets.token_hex(16)

MAX_FMP4_BOX_BYTES = 16 * 1024 * 1024
MAX_FMP4_BUF_BYTES = 20 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
MAX_OCR_BYTES = 4 * 1024 * 1024
MAX_ASR_BYTES = 2 * 1024 * 1024


def _allowed_cors_origins() -> list[str]:
    origins = [
        f"http://127.0.0.1:{PORT}",
        f"http://localhost:{PORT}",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ]
    extra = os.environ.get("PROPPULSE_CORS_ORIGINS", "")
    for item in extra.split(","):
        s = item.strip()
        if s and s not in origins:
            origins.append(s)
    return origins


def _is_allowed_ws_origin(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    if not origin:
        return True
    try:
        parsed = urlparse(origin)
        if parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            return True
    except Exception:
        return False
    return origin in _allowed_cors_origins()


def _require_internal(request: Request) -> None:
    token = request.headers.get("x-proppulse-internal", "")
    if not token or not secrets.compare_digest(token, INTERNAL_SECRET):
        raise HTTPException(status_code=403, detail="Forbidden: internal worker authentication failed")


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    cl = request.headers.get("content-length")
    if cl:
        try:
            if int(cl) > max_bytes:
                raise HTTPException(status_code=413, detail=f"Payload exceeds {max_bytes} bytes")
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(status_code=413, detail=f"Payload exceeds {max_bytes} bytes")
            chunks.append(chunk)
    except ClientDisconnect:
        return b""
    return b"".join(chunks)


def _validate_media_source_path(url_or_path: str) -> str:
    """
    Allow http://, https://, demo://, OR local files strictly inside allowed replay directories
    (repo demo_output/, repo data/, OS temp dir, or PROPPULSE_REPLAY_DIR).
    Prevents arbitrary local filesystem exfiltration via replay APIs!
    """
    s = (url_or_path or "").strip()
    if not s:
        raise HTTPException(status_code=400, detail="Empty media source URL/path")
    if s.startswith(("https://", "http://", "demo://")):
        return s

    base_path = s.split("?", 1)[0]
    try:
        resolved = Path(base_path).expanduser().resolve()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid media file path")

    allowed_roots = [
        (ROOT / "demo_output").resolve(),
        (ROOT / "data").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    env_dir = os.environ.get("PROPPULSE_REPLAY_DIR")
    if env_dir:
        try:
            allowed_roots.append(Path(env_dir).expanduser().resolve())
        except Exception:
            pass

    if not any(resolved.is_relative_to(r) for r in allowed_roots):
        raise HTTPException(
            status_code=400,
            detail="Local replay file must reside in demo_output/, temp dir, or PROPPULSE_REPLAY_DIR",
        )
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Replay file not found: {resolved.name}")
    return s


def compute_effective_module_state(
    settings: UserSettings,
    size_tier: str,
    override_val: bool | None,
    module: str,
) -> bool:
    """
    Single source of truth for whether Whisper ASR or Screen OCR runs on a channel:
    - `analysis_mode == 'watch_only'` pauses both modules globally.
    - Master switch (`enable_asr` / `enable_ocr` == False) pauses that module globally.
    - Otherwise per-channel override (`True`/`False`) wins; `None` follows global scope
      (`all`, `hero_medium`, `hero_only`, `off`).
    """
    if settings.analysis_mode == "watch_only":
        return False
    master = settings.enable_asr if module == "asr" else settings.enable_ocr
    if not master:
        return False
    if override_val is not None:
        return bool(override_val)
    scope = settings.asr_scope if module == "asr" else settings.ocr_scope
    if scope == "off":
        return False
    if scope == "hero_only":
        return size_tier == "hero"
    if scope == "hero_medium":
        return size_tier in ("hero", "medium")
    return True


class ChannelFMP4Buffer:
    """
    Parses incoming fragmented MP4 stream into:
    - `init_segment` (ftyp + moov) cached with monotonic `init_version` for instant mid-stream browser join
    - Current IDR-aligned GOP micro-fragment cache (`_gop_cache`, capped at 48 frags / 10 MB) so any tab
      joining mid-GOP on 4-8s Twitch/YouTube streams decodes frame 1 in <150ms!
    - Live `moof + mdat` fragments dispatched as `(init_version, bytes)` to bounded subscriber queues
      with per-subscriber IDR-aligned overload recovery (NEVER emits orphan non-IDR P/B-frames!).
    """

    def __init__(self) -> None:
        self.init_segment: bytes = b""
        self.init_version: int = 0
        self.stream_epoch: int = 0
        self.latest_snapshot_jpg: bytes = b""
        self.snapshot_seq: int = 0
        self._buf = bytearray()
        self._pending_moof: bytes = b""
        self._subscribers: set[asyncio.Queue[tuple[int, bytes]]] = set()
        self._sub_awaiting_kf: dict[asyncio.Queue[tuple[int, bytes]], bool] = {}
        self._seen_real_kf: bool = False
        self._init_boxes: list[bytes] = []
        self._gop_cache: list[bytes] = []
        self._gop_cache_bytes: int = 0
        self._init_event = asyncio.Event()
        self.last_chunk_ts: float = 0.0

    def reset(self) -> None:
        self.init_segment = b""
        self.stream_epoch += 1
        self.latest_snapshot_jpg = b""
        self.snapshot_seq += 1
        self._buf.clear()
        self._pending_moof = b""
        self._init_boxes.clear()
        self._gop_cache.clear()
        self._gop_cache_bytes = 0
        self._init_event.clear()
        for q in list(self._subscribers):
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            if self._seen_real_kf:
                self._sub_awaiting_kf[q] = True

    def feed(self, data: bytes) -> None:
        self.last_chunk_ts = time.monotonic()
        self._buf.extend(data)
        if len(self._buf) > MAX_FMP4_BUF_BYTES:
            self._buf.clear()
            self._pending_moof = b""
            return

        while len(self._buf) >= 8:
            box_size = struct.unpack(">I", self._buf[0:4])[0]
            box_type = bytes(self._buf[4:8])
            if box_size == 1:
                if len(self._buf) < 16:
                    break
                box_size = struct.unpack(">Q", self._buf[8:16])[0]
                if box_size < 16 or box_size > MAX_FMP4_BOX_BYTES:
                    self._buf.clear()
                    self._pending_moof = b""
                    return
            elif box_size < 8 or box_size > MAX_FMP4_BOX_BYTES:
                self._buf.clear()
                self._pending_moof = b""
                return

            if len(self._buf) < box_size:
                break
            box = bytes(self._buf[:box_size])
            del self._buf[:box_size]

            if box_type == b"ftyp":
                self._init_boxes = [box]
                self._pending_moof = b""
            elif box_type == b"moov":
                if self._init_boxes:
                    self._init_boxes.append(box)
                    self.init_segment = b"".join(self._init_boxes)
                else:
                    self.init_segment = box
                self.init_version += 1
                self._gop_cache.clear()
                self._gop_cache_bytes = 0
                for q in list(self._subscribers):
                    # Drain stale pre-init fragments so a subscriber NEVER pairs new init_segment with old fragments!
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    if self._seen_real_kf:
                        self._sub_awaiting_kf[q] = True
                self._init_event.set()
            elif box_type == b"moof":
                self._pending_moof = box
            elif box_type == b"mdat":
                if not self._pending_moof or not self.init_segment:
                    # Never broadcast orphan mdat without moof + init_segment (causes MSE decode error!)
                    self._pending_moof = b""
                    continue
                is_kf = _moof_has_video_keyframe(self._pending_moof)
                if is_kf:
                    self._seen_real_kf = True
                frag = self._pending_moof + box
                self._pending_moof = b""
                if is_kf:
                    self._gop_cache = [frag]
                    self._gop_cache_bytes = len(frag)
                elif self._gop_cache:
                    self._gop_cache.append(frag)
                    self._gop_cache_bytes += len(frag)
                if len(self._gop_cache) > 48 or self._gop_cache_bytes > 10 * 1024 * 1024:
                    # A partial GOP leaves a gap before live media. Late joiners must wait for the next IDR.
                    self._gop_cache.clear()
                    self._gop_cache_bytes = 0
                self._broadcast_fragment(self.init_version, frag, is_kf=is_kf)

    def _broadcast_fragment(self, init_ver: int, frag: bytes, *, is_kf: bool = False) -> None:
        item = (init_ver, frag)
        for q in list(self._subscribers):
            if self._sub_awaiting_kf.get(q):
                if not is_kf:
                    continue
                self._sub_awaiting_kf[q] = False
            if q.full():
                # GOP-aligned overload recovery: evict oldest FULL GOP up to next IDR inside q!
                backlog: list[tuple[int, bytes]] = []
                while not q.empty():
                    try:
                        backlog.append(q.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                next_kf_idx: int | None = None
                for idx in range(1, len(backlog)):
                    if _moof_has_video_keyframe(backlog[idx][1]):
                        next_kf_idx = idx
                        break
                if next_kf_idx is not None:
                    for keep in backlog[next_kf_idx:]:
                        try:
                            q.put_nowait(keep)
                        except asyncio.QueueFull:
                            break
                elif self._seen_real_kf:
                    # Single GOP longer than subscriber queue -> drop stale GOP and recover strictly on IDR!
                    if not is_kf:
                        self._sub_awaiting_kf[q] = True
                        continue
                else:
                    # Stream has no track-1 IDR metadata (e.g. audio-only/synthetic boxes) -> drop oldest fragment cleanly
                    for keep in backlog[1:]:
                        try:
                            q.put_nowait(keep)
                        except asyncio.QueueFull:
                            break
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                self._sub_awaiting_kf[q] = True

    def subscribe(self, maxsize: int = 24) -> asyncio.Queue[tuple[int, bytes]]:
        q: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue(maxsize=max(2, int(maxsize)))
        self._subscribers.add(q)
        # If stream already emits real IDR keyframes and GOP cache is empty (e.g., mid-reset), wait for IDR!
        self._sub_awaiting_kf[q] = bool(self._seen_real_kf and not self._gop_cache)
        return q

    def get_gop_snapshot(self) -> list[bytes]:
        return list(self._gop_cache)

    def unsubscribe(self, q: asyncio.Queue[tuple[int, bytes]]) -> None:
        self._subscribers.discard(q)
        self._sub_awaiting_kf.pop(q, None)


class AppState:
    def __init__(self) -> None:
        self.store = LocalStore()
        self.settings: UserSettings = self.store.load_settings()
        self.catalog = load_catalog()
        self.registry = InstrumentRegistry(
            custom_symbols=[c.model_dump() for c in self.settings.custom_symbols]
        )
        self.fusion = FusionEngine(registry=self.registry)
        self.asr = SharedASRHub(model_name=self.settings.whisper_model, engine=self.settings.asr_engine)
        self.ocr = CrossPlatformScreenOCR(registry=self.registry)
        self.streams: dict[str, ChannelFMP4Buffer] = {}
        self.tiles: dict[str, TileState] = {}
        self.ws_clients: set[WebSocket] = set()
        self.demo_active: bool = False
        self.last_discovery_utc: str | None = None

        self._sync_lock = asyncio.Lock()
        self._settings_lock = asyncio.Lock()
        self._overrides_cache: dict[str, dict[str, Any]] = self.store.get_channel_overrides()
        self._offline_strikes: dict[str, int] = {}
        self._last_tick_ts: dict[str, float] = {}
        self._last_judgment_ts: dict[str, float] = {}
        self._last_face_seen_ts: dict[str, float] = {}
        self._worker_started_ts: dict[str, float] = {}
        self._latest_ocr: dict[str, tuple[float, dict[str, Any]]] = {}
        self._last_worker_ocr_ts: dict[str, float] = {}
        self._latest_face: dict[str, dict[str, Any]] = {}
        self._latest_action: dict[str, dict[str, Any]] = {}
        self._pts_ring: dict[str, deque[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]]] = {}
        self._recent_asr_dedup: dict[str, tuple[float, str]] = {}
        self._active_screen_conflict: dict[str, bool] = {}
        self._vlm_last_ts: dict[str, float] = {}
        self._vlm_inflight: set[str] = set()
        self._tile_revision: dict[str, int] = {}
        self._manual_ocr_watermark: dict[str, float | None] = {}
        self._voicebooks: dict[str, SpeakerVoiceBook] = {}
        self._disfluency_hist: dict[str, deque[tuple[float, int, int, float | None]]] = {}
        self._demo_stashed_tiles: dict[str, dict[str, Any]] = {}
        self._bg_tasks: list[asyncio.Task] = []
        self._ai_warmup_key: tuple[str, str, str] = ("", "", "")
        self._ai_warmup_task: asyncio.Task | None = None
        self.ai_warmup: dict[str, Any] = self._make_idle_warmup(self.settings.ai)

        self.supervisor = StreamSupervisor(
            orchestrator_port=PORT,
            on_worker_event=self.handle_worker_event,
            get_ram_cap_gb=lambda: self.settings.ram_cap_gb,
            get_ram_unlimited=lambda: self.settings.ram_unlimited,
            get_analysis_mode=lambda: self.settings.analysis_mode,
            internal_secret=INTERNAL_SECRET,
        )
        self.offline = os.getenv("PROPPULSE_OFFLINE") == "1"
        self.oracle = PredictionOracle(self.store, offline=self.offline, registry=self.registry)
        self._init_tiles_from_catalog()
        self._refresh_schedule()

    def _apply_module_states(self, tile: TileState) -> tuple[bool, bool]:
        ov = self._overrides_cache.get(tile.channel_id) or {}
        tile.asr_override = ov.get("asr_enabled")
        tile.ocr_override = ov.get("ocr_enabled")
        tile.asr_active = compute_effective_module_state(self.settings, tile.size_tier, tile.asr_override, "asr")
        tile.ocr_active = compute_effective_module_state(self.settings, tile.size_tier, tile.ocr_override, "ocr")
        return (tile.asr_active, tile.ocr_active)

    def is_module_active(self, channel_id: str | None, module: str) -> bool:
        if self.settings.analysis_mode == "watch_only":
            return False
        master = self.settings.enable_asr if module == "asr" else self.settings.enable_ocr
        if not master:
            return False
        if not channel_id or channel_id not in self.tiles:
            scope = self.settings.asr_scope if module == "asr" else self.settings.ocr_scope
            return scope != "off"
        tile = self.tiles[channel_id]
        asr_on, ocr_on = self._apply_module_states(tile)
        return asr_on if module == "asr" else ocr_on

    async def broadcast_module_states(self) -> None:
        visible = self.get_visible_tiles()
        for tile in visible:
            asr_on, ocr_on = self._apply_module_states(tile)
            if tile.channel_id in self.supervisor.slots:
                await self.supervisor.set_slot_modules(
                    tile.channel_id,
                    enable_asr=asr_on,
                    enable_ocr=ocr_on,
                    size_tier=tile.size_tier,
                )

    def _upsert_override(self, channel_id: str, **kwargs: Any) -> dict[str, Any]:
        ov = self.store.upsert_channel_override(channel_id, **kwargs)
        self._overrides_cache[channel_id] = ov
        return ov

    @staticmethod
    def _set_schedule(tile: TileState, slot: dict[str, Any] | None) -> None:
        slot = slot or {}
        tile.schedule_next_utc = slot.get("start_utc")
        tile.schedule_next_local = slot.get("start_local")
        tile.schedule_next_et = slot.get("start_et")
        tile.schedule_show = slot.get("show")

    def _refresh_schedule(self) -> None:
        hosts = {t["id"]: t for t in self.catalog["traders"]}
        now = datetime.now(timezone.utc)
        for channel in self.catalog["channels"]:
            tile = self.tiles.get(channel["id"])
            if tile and not (tile.is_replay_test or tile.is_live):
                info = compute_schedule_alignment(channel, hosts, now, self.settings.target_timezone)
                self._set_schedule(tile, info.get("next_scheduled"))

    def _reset_daily_red_states(self) -> None:
        """Reset daily RED_DAY & day_realized_pnl fields cleanly at CME 18:00 ET trading-day rollover."""
        for t in list(self.tiles.values()):
            t.in_trade_while_red = False
            t.day_realized_pnl_text = None
            t.daily_pnl_text = None
            if t.status == "RED_DAY":
                t.status = "WATCHING" if (t.is_live or t.is_replay_test) else "OFFLINE"
                t.status_light = "yellow" if (t.is_live or t.is_replay_test) else "grey"

    def _all_catalog_channels(self) -> list[dict[str, Any]]:
        overrides = self._overrides_cache
        customs = self.store.list_custom_channels()
        merged = []
        for ch in list(self.catalog["channels"]) + customs:
            c = dict(ch)
            ov = overrides.get(c["id"])
            if ov:
                c["pinned"] = ov["pinned"]
                c["enabled"] = ov["enabled"]
                if ov["subscribers_override"] is not None:
                    c["subscribers"] = ov["subscribers_override"]
                if ov.get("language_override"):
                    c["language"] = normalize_channel_language(ov["language_override"])
                c["custom_roi"] = {"webcam_roi": ov["webcam_roi"], "dom_roi": ov["dom_roi"]}
            merged.append(c)
        return merged

    def _init_tiles_from_catalog(self) -> None:
        traders_by_id = {t["id"]: t for t in self.catalog["traders"]}
        for ch in self._all_catalog_channels():
            cid = ch["id"]
            mirrors = ch.get("mirrors") or []
            platforms = list(dict.fromkeys(m.get("platform") for m in mirrors if m.get("platform")))
            if cid in self.tiles:
                self.tiles[cid].pinned = bool(ch.get("pinned", False))
                self.tiles[cid].subscribers = int(ch.get("subscribers", 0))
                self.tiles[cid].platforms = platforms
                if ch.get("language"):
                    self.tiles[cid].language = normalize_channel_language(ch.get("language"))
                continue
            host_ids = ch.get("host_trader_ids") or []
            host_name = (
                traders_by_id[host_ids[0]]["name"]
                if len(host_ids) == 1 and host_ids[0] in traders_by_id
                else ch["display_name"]
            )
            init_inst = (ch.get("default_instruments") or ["—"])[0]
            init_mp = ch.get("market_profile", "auto")
            init_ac = (
                self.registry.get_asset_class(init_inst)
                if init_inst not in ("—", "！", "")
                else map_profile_to_asset_class(init_mp)
            )
            self.tiles[cid] = TileState(
                channel_id=cid,
                channel_name=ch["display_name"],
                active_host_name=host_name,
                active_host_id=host_ids[0] if len(host_ids) == 1 else None,
                subscribers=int(ch.get("subscribers", 0)),
                size_tier=ch.get("size_tier", "compact"),
                pinned=bool(ch.get("pinned", False)),
                language=ch.get("language", "en"),
                prop_firms=list(ch.get("prop_firms") or []),
                active_platform=mirrors[0].get("platform") if mirrors else None,
                platforms=platforms,
                active_stream_url=mirrors[0].get("url") if mirrors else None,
                instrument=init_inst,
                asset_class=init_ac,
                market_profile=init_mp,
            )
            self.streams.setdefault(cid, ChannelFMP4Buffer())

    def _passes_channel_filters(self, t: TileState, *, include_transient: bool) -> bool:
        s = self.settings
        ov = self._overrides_cache.get(t.channel_id)
        if ov and not ov.get("enabled", True):
            return False
        if not s.show_offline_tiles and not (t.is_live or t.is_replay_test):
            return False
        if t.subscribers < s.min_subscribers and not t.pinned:
            return False
        if s.filter_platforms and not t.is_replay_test:
            tile_plats = set(t.platforms)
            if t.active_platform:
                tile_plats.add(t.active_platform)
            if tile_plats and not (tile_plats & set(s.filter_platforms)):
                return False
        if s.filter_languages:
            fl_set = set(s.filter_languages)
            t_lang = normalize_channel_language(t.language)
            legacy_all = fl_set == {"en", "zh"}
            if t_lang == "auto":
                if "auto" not in fl_set and not legacy_all:
                    return False
            elif t_lang == "yue":
                if "yue" not in fl_set and not legacy_all:
                    return False
            elif t_lang not in fl_set:
                return False
        if s.filter_firms and not any(f in t.prop_firms for f in s.filter_firms):
            return False
        if include_transient:
            if s.filter_asset_classes:
                if t.instrument not in ("—", "！", ""):
                    if self.registry.get_asset_class(t.instrument) not in s.filter_asset_classes:
                        return False
                else:
                    if not profile_matches_asset_classes(t.market_profile, s.filter_asset_classes):
                        return False
            if s.filter_instruments and t.instrument not in s.filter_instruments:
                return False
            if s.filter_lights and t.status_light not in s.filter_lights:
                return False
            eff_cam_mode = s.cam_filter_mode if s.cam_filter_mode != "all" else ("cam_or_vtuber" if s.cam_only else "all")
            if eff_cam_mode != "all" and (t.is_live or t.is_replay_test) and t.worker.running:
                now_m = time.monotonic()
                last_seen = self._last_face_seen_ts.get(t.channel_id, 0.0)
                started = self._worker_started_ts.get(t.channel_id, 0.0)
                if eff_cam_mode == "human_only":
                    if t.cam_kind != "human_real" and (now_m - last_seen) > 300.0 and (now_m - started) > 20.0:
                        return False
                elif eff_cam_mode == "cam_or_vtuber":
                    ok_kind = t.overlay.face_detected or t.cam_kind in ("human_real", "avatar_2d_vtuber")
                    if not ok_kind and (now_m - last_seen) > 300.0 and (now_m - started) > 20.0:
                        return False
        return True

    @staticmethod
    def _sort_tiles(tiles: list[TileState]) -> None:
        tiles.sort(
            key=lambda x: (
                0 if x.pinned else 1,
                0 if (x.is_live or x.is_replay_test) else (1 if x.is_upcoming else 2),
                -x.subscribers,
                x.channel_name.lower(),
            )
        )

    def get_visible_tiles(self) -> list[TileState]:
        """Apply user filters, sort Pinned -> Live -> Subscribers DESC, enforce HARD <= 12 cap, assign Bento tiers."""
        cands = [t for t in list(self.tiles.values()) if self._passes_channel_filters(t, include_transient=True)]
        self._sort_tiles(cands)
        cap = min(MAX_HARD_SLOTS, self.settings.max_tiles)
        selected = cands[:cap]

        for idx, tile in enumerate(selected):
            if idx < 2 and len(selected) >= 4:
                tile.size_tier = "hero"
            elif idx < 6 and len(selected) >= 7:
                tile.size_tier = "medium"
            elif len(selected) <= 3:
                tile.size_tier = "hero"
            else:
                tile.size_tier = "compact"
            self._apply_module_states(tile)
        return selected

    def _get_worker_target_tiles(self) -> list[TileState]:
        """
        Decouple active worker lifecycle from transient UI filters (filter_lights, filter_instruments, brief cam_only dip)
        so filtering to 'Green only' NEVER kills watching yellow tiles' workers!
        Still strictly enforces MAX_HARD_SLOTS (<=12) & respects channel/platform/language/firm filters.
        """
        visible = self.get_visible_tiles()
        base_live = [
            t for t in list(self.tiles.values())
            if (t.is_live or t.is_replay_test) and t.active_stream_url and self._passes_channel_filters(t, include_transient=False)
        ]
        self._sort_tiles(base_live)
        cap = min(MAX_HARD_SLOTS, self.settings.max_tiles)

        # Prioritize currently visible live tiles, then fill remaining slots up to cap with base live channels
        seen: set[str] = set()
        ordered: list[TileState] = []
        for t in visible:
            if (t.is_live or t.is_replay_test) and t.active_stream_url and t.channel_id not in seen:
                seen.add(t.channel_id)
                ordered.append(t)
        for t in base_live:
            if len(ordered) >= cap:
                break
            if t.channel_id not in seen:
                seen.add(t.channel_id)
                ordered.append(t)
        return ordered[:cap]

    def _bump_tile_revision(self, channel_id: str) -> int:
        rev = self._tile_revision.get(channel_id, 0) + 1
        self._tile_revision[channel_id] = rev
        return rev

    @staticmethod
    def _clear_active_position_fields(tile: TileState, *, clear_all_positions: bool = True, instrument: str | None = None) -> None:
        tile.entry_price = None
        tile.entry_time_utc = None
        tile.stop_loss = None
        tile.take_profit = None
        tile.chart_visual_bias = None
        if clear_all_positions:
            tile.positions.clear()
        elif instrument and instrument not in ("—", "！", ""):
            tile.positions.pop(instrument, None)

    async def _handle_host_handoff(self, tile: TileState, prev_host: str) -> None:
        cid = tile.channel_id
        self._bump_tile_revision(cid)
        self.store.close_all_open_for_host_handoff(cid, prev_host)
        self.fusion.clear_channel_context(cid)
        self._latest_ocr.pop(cid, None)
        self._last_worker_ocr_ts.pop(cid, None)
        self._manual_ocr_watermark.pop(cid, None)
        self._latest_face.pop(cid, None)
        self._latest_action.pop(cid, None)
        self._pts_ring.pop(cid, None)
        self._voicebooks.pop(cid, None)
        self._disfluency_hist.pop(cid, None)
        self.ocr.debouncer.clear(cid)
        self._last_tick_ts.pop(cid, None)
        self._active_screen_conflict.pop(cid, None)
        tile.direction = "FLAT"
        tile.direction_bias = "FLAT"
        tile.position_size = "FLAT"
        self._clear_active_position_fields(tile, clear_all_positions=True)
        # H09: Reset account type, SIM/replay flags, and chart metadata on host handoff!
        tile.account_type = "unknown"
        tile.is_sim_or_replay = False
        tile.platform_detected = "unknown"
        tile.chart_timeframe = None
        tile.chart_clock = None
        tile.vlm_last_summary = None
        tile.vlm_updated_utc = None
        tile.raw_contract = None
        tile.evidence_source = "none"
        tile.in_trade_while_red = False
        tile.daily_pnl_text = None
        tile.trade_realized_pnl_text = None
        tile.day_realized_pnl_text = None
        tile.unrealized_pnl_text = None
        tile.conflicts = []
        tile.congruence = CongruenceInfo()
        if tile.is_live or tile.is_replay_test:
            tile.status = "WATCHING"
            tile.status_light = "yellow"
        await self.supervisor.reset_baselines(cid)

    async def run_discovery_cycle(self) -> dict[str, Any]:
        async with self._sync_lock:
            if self.store.check_trading_day_rollover():
                self._reset_daily_red_states()

            if self.offline:
                self._refresh_schedule()
                return {"scanned": 0, "live": 0, "upcoming": 0, "skipped": "offline", "utc": utc_now_iso()}
            if self.demo_active:
                return {"scanned": 0, "live": 0, "upcoming": 0, "skipped": "demo_active", "utc": utc_now_iso()}

            channels = self._all_catalog_channels()
            results = await scan_all_channels(
                channels,
                self.catalog["traders"],
                concurrency=8,
                prefer_lowest_latency=self.settings.prefer_lowest_latency_mirror,
                target_tz=self.settings.target_timezone,
                cookies_from_browser=self.settings.cookies_from_browser,
            )
            self.last_discovery_utc = utc_now_iso()
            live_count = 0
            upcoming_count = 0

            for r in results:
                cid = r["channel_id"]
                tile = self.tiles.get(cid)
                if not tile or tile.is_replay_test:
                    continue

                probe_live = bool(r["is_live"])
                probe_attempted = bool(r.get("probe_attempted", True))
                probe_errored = bool(r.get("probe_errored", False))

                # H10: Custom direct URLs without YouTube/Kick/Twitch probes (`probe_attempted=False`)
                # MUST NOT accumulate offline strikes or be torn down by discovery scans!
                if not probe_attempted:
                    self._set_schedule(tile, (r.get("schedule") or {}).get("next_scheduled"))
                    if tile.is_live:
                        live_count += 1
                    continue

                # 2-consecutive-clean-offline hysteresis prevents transient HTTP glitches from tearing down live tiles!
                if probe_live:
                    self._offline_strikes[cid] = 0
                elif tile.is_live:
                    if probe_errored:
                        # Transient network/429 failure -> keep current live state untouched!
                        live_count += 1
                        continue
                    strikes = self._offline_strikes.get(cid, 0) + 1
                    self._offline_strikes[cid] = strikes
                    if strikes < 2:
                        live_count += 1
                        continue

                prev_host = tile.active_host_name
                was_live = tile.is_live
                tile.is_live = probe_live
                tile.source_kind = "live" if tile.is_live else "unknown"
                tile.is_upcoming = bool(r["is_upcoming"])
                tile.active_platform = r["active_platform"]
                tile.active_stream_url = r["direct_playback_url"] or r["active_stream_url"]
                tile.live_title = r["live_title"]
                tile.viewer_count = r["viewer_count"]
                tile.stream_start_utc = r["stream_start_utc"]
                tile.uptime_s = r["uptime_s"]
                tile.upcoming_countdown_s = r["upcoming_countdown_s"]
                tile.active_host_name = r["active_host"]["trader_name"]
                tile.active_host_id = r["active_host"]["trader_id"]
                self._set_schedule(tile, (r.get("schedule") or {}).get("next_scheduled"))

                if prev_host != tile.active_host_name:
                    await self._handle_host_handoff(tile, prev_host)

                if tile.is_live:
                    live_count += 1
                    if tile.status == "OFFLINE":
                        tile.status = "WATCHING"
                        tile.status_light = "yellow"
                else:
                    if was_live:
                        self._bump_tile_revision(cid)
                        self.fusion.clear_channel_context(cid)
                        self._latest_ocr.pop(cid, None)
                        self._last_worker_ocr_ts.pop(cid, None)
                        self._manual_ocr_watermark.pop(cid, None)
                        self.ocr.debouncer.clear(cid)
                        self._last_tick_ts.pop(cid, None)
                        self._active_screen_conflict.pop(cid, None)
                    if tile.is_upcoming:
                        upcoming_count += 1
                    tile.status = "OFFLINE"
                    tile.status_light = "grey"
                    tile.direction = "FLAT"
                    tile.direction_bias = "FLAT"
                    tile.position_size = "FLAT"
                    self._clear_active_position_fields(tile, clear_all_positions=True)
                    tile.vlm_last_summary = None
                    tile.vlm_updated_utc = None
                    tile.in_trade_while_red = False
                    tile.conflicts = []

            await self._sync_workers_locked()
            await self.broadcast_state()
            return {"scanned": len(results), "live": live_count, "upcoming": upcoming_count, "utc": self.last_discovery_utc}

    async def sync_workers_to_visible(self) -> None:
        async with self._sync_lock:
            await self._sync_workers_locked()

    async def _sync_workers_locked(self, force_restart_cids: set[str] | None = None) -> None:
        """Start isolated workers ONLY for target live/replay tiles (<=12); stop all others."""
        targets = self._get_worker_target_tiles()
        desired_ids = {t.channel_id for t in targets}
        overrides = self._overrides_cache
        force_set = force_restart_cids or set()

        stop_cids = [cid for cid in list(self.supervisor.slots.keys()) if cid not in desired_ids]
        if stop_cids:
            await asyncio.gather(*(self.supervisor.stop_slot(cid) for cid in stop_cids), return_exceptions=True)
            for active_cid in stop_cids:
                self._worker_started_ts.pop(active_cid, None)
                if active_cid in self.tiles:
                    self.tiles[active_cid].worker = WorkerHealth()

        for t in targets:
            cid = t.channel_id
            slot = self.supervisor.slots.get(cid)
            url = t.active_stream_url or ""
            asr_on, ocr_on = self._apply_module_states(t)
            if slot and slot.proc and slot.proc.returncode is None and cid not in force_set:
                if slot.stream_url == url:
                    # Dynamically update Bento size tier CV FPS & ASR/OCR module states without restarting worker!
                    if slot.size_tier != t.size_tier or slot.enable_asr != asr_on or slot.enable_ocr != ocr_on:
                        await self.supervisor.start_slot(
                            channel_id=cid,
                            stream_url=url,
                            platform=t.active_platform or "youtube",
                            size_tier=t.size_tier,
                            language=t.language,
                            is_replay_test=t.is_replay_test,
                            cookies_from_browser=self.settings.cookies_from_browser,
                            enable_asr=asr_on,
                            enable_ocr=ocr_on,
                        )
                    continue
                # Stream URL changed (e.g. mirror failover) -> cleanly reset buffer and restart!
            if slot and slot.circuit_open and slot.stream_url == url and cid not in force_set:
                continue

            ov = overrides.get(cid) or {}
            self.streams.setdefault(cid, ChannelFMP4Buffer()).reset()
            self._worker_started_ts[cid] = time.monotonic()
            await self.supervisor.start_slot(
                channel_id=cid,
                stream_url=url,
                platform=t.active_platform or "youtube",
                size_tier=t.size_tier,
                language=t.language,
                is_replay_test=t.is_replay_test,
                cookies_from_browser=self.settings.cookies_from_browser,
                webcam_roi=ov.get("webcam_roi"),
                dom_roi=ov.get("dom_roi"),
                enable_asr=asr_on,
                enable_ocr=ocr_on,
                force_restart=bool(cid in force_set or (slot and slot.stream_url != url)),
            )
            await asyncio.sleep(0.35)

    async def handle_worker_event(self, channel_id: str, ev: dict[str, Any]) -> None:
        tile = self.tiles.get(channel_id)
        if not tile:
            return
        etype = ev.get("type")
        slot = self.supervisor.slots.get(channel_id)

        if etype == "worker_status":
            tile.worker.running = bool(ev.get("running", False))
            tile.worker.pid = ev.get("pid") or (slot.proc.pid if slot and slot.proc else None)
            tile.worker.restarts = int(ev.get("restarts", slot.restarts if slot else 0))
            tile.worker.circuit_open = bool(ev.get("circuit_open", False))
            tile.worker.error = ev.get("error")
            return

        if etype == "demo_speech":
            await self.process_transcript(
                channel_id=channel_id,
                text=ev.get("text", ""),
                language=ev.get("language", tile.language),
                pts_ms=int(ev.get("pts_ms", 0)),
                voice_stress_pct=ev.get("voice_stress_pct"),
            )
            return

        if etype == "cv_telemetry":
            face = ev.get("face") or {}
            act = ev.get("action") or {}
            ocr_raw = ev.get("ocr") or {}
            up_lag = ev.get("upstream_lag_s")
            now_m = time.monotonic()
            now_iso = utc_now_iso()

            tile.worker.running = True
            tile.worker.pid = slot.proc.pid if slot and slot.proc else tile.worker.pid
            tile.worker.rss_mb = slot.rss_mb if slot else tile.worker.rss_mb
            tile.worker.restarts = slot.restarts if slot else 0
            tile.worker.degraded_level = slot.degraded_level if slot else 0
            tile.worker.cv_fps = float(ev.get("cv_fps", 0.0))
            if ev.get("source_fps") is not None:
                try:
                    sf = round(float(ev["source_fps"]), 1)
                    if 5.0 <= sf <= 120.0:
                        tile.worker.source_fps = sf
                        if slot is not None:
                            slot.source_fps = sf
                except Exception:
                    pass
            tile.last_updated_utc = now_iso
            if ev.get("ingest_engine"):
                tile.ingest_engine = str(ev["ingest_engine"])
            tile.ad_break = bool(ev.get("ad_break", False))

            if face.get("face_detected"):
                self._last_face_seen_ts[channel_id] = now_m
            self._latest_face[channel_id] = face
            self._latest_action[channel_id] = act

            # Preserve REAL OCR freshness AND respect manual-override OCR watermarks (H03)!
            worker_ocr_ts = ev.get("ocr_captured_mono_s")
            ocr_for_fusion: dict[str, Any] = {}
            if ocr_raw:
                w_ts_float = float(worker_ocr_ts) if worker_ocr_ts is not None else None
                suppressed_by_manual = False
                if channel_id in self._manual_ocr_watermark:
                    wm = self._manual_ocr_watermark[channel_id]
                    if w_ts_float is None or (wm is not None and w_ts_float == wm):
                        suppressed_by_manual = True
                    else:
                        # Genuinely new OCR capture arrived AFTER manual override -> lift watermark!
                        self._manual_ocr_watermark.pop(channel_id, None)

                if not suppressed_by_manual:
                    prev_w_ts = self._last_worker_ocr_ts.get(channel_id)
                    if w_ts_float is not None and w_ts_float != prev_w_ts:
                        self._last_worker_ocr_ts[channel_id] = w_ts_float
                        orch_ocr_ts = now_m
                        tile.ocr_updated_utc = now_iso
                    elif channel_id in self._latest_ocr:
                        orch_ocr_ts = self._latest_ocr[channel_id][0]
                    else:
                        orch_ocr_ts = now_m
                        tile.ocr_updated_utc = now_iso
                    ocr_for_fusion = dict(ocr_raw)
                    ocr_for_fusion["captured_mono_s"] = orch_ocr_ts
                    if (now_m - orch_ocr_ts) > 15.0:
                        ocr_for_fusion["is_stale"] = True
                    self._latest_ocr[channel_id] = (orch_ocr_ts, ocr_for_fusion)

            # Store frame snapshot in 5-second PTS-aligned multimodal ring buffer (Phase 2)
            ev_pts = int(ev.get("pts_ms", 0))
            ring = self._pts_ring.setdefault(channel_id, deque(maxlen=60))
            ring.append((ev_pts, face, act, ocr_for_fusion))

            # Update latency telemetry (strictly keep total_lag_s=None whenever upstream_lag_s is unknown!)
            if ev.get("stream_wall_utc"):
                tile.latency.stream_wall_utc = ev["stream_wall_utc"]
            elif up_lag is None:
                tile.latency.stream_wall_utc = None
            tile.latency.is_simulated_drift = bool(ev.get("is_simulated_drift", False))
            if up_lag is not None:
                tile.latency.upstream_lag_s = round(float(up_lag), 2)
                tot = round(float(up_lag) + tile.latency.client_buffer_lag_s, 2)
                tile.latency.total_lag_s = tot
                tile.latency.state = (
                    "lagging" if tot >= self.settings.latency_alert_s else ("warn" if tot >= self.settings.latency_warn_s else "live")
                )
            else:
                tile.latency.upstream_lag_s = None
                tile.latency.total_lag_s = None
                tile.latency.state = "unknown"

            # Update overlay payload, cam_kind (human / VTuber / static_logo / no_cam), and multi-host sub_hosts[]
            eff_cam_kind = tile.cam_kind_override or face.get("cam_kind") or (
                "human_real" if face.get("face_detected") else "no_cam"
            )
            if eff_cam_kind not in ("human_real", "avatar_2d_vtuber", "static_logo", "no_cam", "unknown"):
                eff_cam_kind = "unknown"
            tile.cam_kind = eff_cam_kind  # type: ignore[assignment]
            face_eff = dict(face)
            face_eff["cam_kind"] = eff_cam_kind
            face_eff["micro_expression_applicable"] = (eff_cam_kind == "human_real")

            # Merge simultaneous detected face slots with multi-host banner OCR (e.g. Alice / Bob / Cara)
            raw_subs = face.get("sub_hosts") or []
            banner_hosts = ocr_raw.get("multi_host_positions") or []
            active_scr_host = str(ocr_raw.get("active_screen_host") or "").strip().lower()
            prev_sub_quotes_by_id = {sh.slot_id: sh.last_quote for sh in tile.sub_hosts if sh.last_quote}
            prev_sub_quotes_by_lbl = {sh.label.lower(): sh.last_quote for sh in tile.sub_hosts if sh.last_quote}
            merged_subs: list[SubHostState] = []
            max_n = max(len(raw_subs), len(banner_hosts))
            for i in range(min(4, max_n)):
                fs = raw_subs[i] if i < len(raw_subs) else {}
                bh = banner_hosts[i] if i < len(banner_hosts) else {}
                sid = str(fs.get("slot_id") or f"banner_{i}")
                lbl = str(bh.get("name") or fs.get("label") or f"Host #{i + 1}")
                b_inst = None
                b_raw_contract = None
                if bh.get("ticker"):
                    canon_b, raw_b, _ = self.fusion.normalizer.detect_from_text(str(bh["ticker"]), is_speech=False)
                    b_inst = canon_b or str(bh["ticker"])
                    b_raw_contract = raw_b or str(bh["ticker"])
                merged_subs.append(
                    SubHostState(
                        slot_id=sid,
                        label=lbl,
                        cam_kind=fs.get("cam_kind", "unknown"),
                        bbox=fs.get("bbox"),
                        speaking=bool(fs.get("speaking", False)),
                        mouth_activity=float(fs.get("mouth_activity", 0.0)),
                        lip_sync_score=float(fs.get("lip_sync_score", 0.0)),
                        speaker_source=fs.get("speaker_source"),
                        facs_aus=list(fs.get("facs_aus") or []),
                        face_detected=bool(fs.get("face_detected", False)),
                        calibrated=bool(fs.get("calibrated", False)),
                        head_euler_deg=fs.get("head_euler_deg"),
                        gaze_vec=fs.get("gaze_vec"),
                        ear=fs.get("ear"),
                        mar=fs.get("mar"),
                        blink_rate_pm=fs.get("blink_rate_pm"),
                        cheek_flush_delta=fs.get("cheek_flush_delta"),
                        lip_tension=fs.get("lip_tension"),
                        instrument=b_inst,
                        raw_contract=b_raw_contract,
                        direction=bh.get("direction", "FLAT"),
                        position_size=bh.get("position_size", "FLAT"),
                        entry_price=bh.get("entry_price"),
                        pnl_text=bh.get("pnl_text"),
                        is_active_screen=bool(active_scr_host and lbl.lower() == active_scr_host),
                        last_quote=prev_sub_quotes_by_lbl.get(lbl.lower()) or prev_sub_quotes_by_id.get(sid),
                    )
                )
            tile.sub_hosts = merged_subs

            ocr_snip = ocr_raw.get("raw_text") or (
                f"{ocr_raw.get('ticker') or ''} {ocr_raw.get('screen_position') or ''} {ocr_raw.get('pnl_text') or ''}".strip() or None
            )
            # Rolling 60s disfluency counters & speaker listening-mode detection (protects primary host baseline!)
            dhist = self._disfluency_hist.get(channel_id)
            sc_60 = 0
            rs_60 = 0
            latest_wps = tile.overlay.speech_rate_wps
            if dhist:
                while dhist and (now_m - dhist[0][0]) > 60.0:
                    dhist.popleft()
                sc_60 = sum(x[1] for x in dhist)
                rs_60 = sum(x[2] for x in dhist)
                for item in reversed(dhist):
                    if item[3] is not None:
                        latest_wps = item[3]
                        break

            active_spk_sub = next((sh for sh in merged_subs if sh.speaking), None)
            primary_sid = face.get("slot_id")
            spk_listening = bool(
                face.get("speaker_source") == "offcam_guest"
                or (active_spk_sub is not None and primary_sid is not None and active_spk_sub.slot_id != primary_sid)
            )
            active_spk_lbl = (
                active_spk_sub.label
                if active_spk_sub is not None
                else ("[旁白/來賓]" if face.get("speaker_source") == "offcam_guest" else None)
            )

            tile.overlay = OverlayTelemetry(
                pts_ms=int(ev.get("pts_ms", 0)),
                webcam_roi=face.get("webcam_roi"),
                dom_roi=act.get("dom_roi"),
                cam_kind=eff_cam_kind,  # type: ignore[arg-type]
                micro_expression_applicable=(eff_cam_kind == "human_real"),
                face_detected=bool(face.get("face_detected", False)),
                face_bbox=face.get("face_bbox"),
                face_points_2d=face.get("face_points_2d") or [],
                face_contours=dict(face.get("face_contours") or {}),
                eye_tilt_deg=face.get("eye_tilt_deg"),
                brow_raise=bool(face.get("brow_raise", False)),
                eye_wide=bool(face.get("eye_wide", False)),
                head_euler_deg=face.get("head_euler_deg"),
                gaze_vec=face.get("gaze_vec"),
                ear=face.get("ear"),
                mar=face.get("mar"),
                blink_rate_pm=face.get("blink_rate_pm"),
                cheek_flush_delta=face.get("cheek_flush_delta"),
                lip_tension=face.get("lip_tension"),
                brow_tension=face.get("brow_tension"),
                facs_aus=list(face.get("facs_aus") or []),
                head_nod=bool(face.get("head_nod", False)),
                pose_points_2d=act.get("pose_points_2d") or [],
                hand_bboxes=act.get("hand_bboxes") or [],
                hand_points_2d=act.get("hand_points_2d") or [],
                motion_metrics=dict(act.get("motion_metrics") or {}),
                voice_f0_hz=ev.get("voice_f0_hz"),
                voice_baseline_f0_hz=ev.get("voice_baseline_f0_hz"),
                voice_pitch_delta_pct=ev.get("voice_pitch_delta_pct"),
                voice_dbfs=ev.get("voice_dbfs"),
                voice_stress_pct=ev.get("voice_stress_pct"),
                quiet_pauses_30s=int(ev.get("quiet_pauses_30s", 0) or 0),
                speech_rate_wps=latest_wps,
                self_corrections_60s=sc_60,
                restarts_60s=rs_60,
                speaker_listening_mode=spk_listening,
                active_speaker_label=active_spk_lbl,
                ocr_snippet=ocr_snip,
            )

            prev_action_state = tile.action.state
            prev_cong_level = tile.congruence.level
            tile.action = ActionInfo(
                state=act.get("state", "！"),
                confidence=float(act.get("confidence", 0.0)),
                display_text=act.get("display_text", "！ 待偵測"),
                signals=act.get("signals") or [],
                click_events_10s=int(act.get("click_events_10s", 0)),
                cursor_in_dom=bool(act.get("cursor_in_dom", False)),
            )

            tr = self.fusion.apply_multimodal_update(
                tile,
                self.settings,
                speech_text=None,
                ocr_info=ocr_for_fusion,
                face_info=face_eff,
                action_info=act,
                voice_stress_pct=ev.get("voice_stress_pct"),
            )
            self._record_transition(tile, tr)

            await self._maybe_emit_judgment(tile, face, act, ocr_for_fusion, prev_action_state, prev_cong_level)

            click_inc = 1 if (tile.action.state == "ORDER_CLICK" and prev_action_state != "ORDER_CLICK") else 0
            contradiction_inc = self._handle_conflict_and_vlm_trigger(tile, click_inc=click_inc)
            if channel_id not in self._last_tick_ts:
                self._last_tick_ts[channel_id] = now_m
                if click_inc > 0 or contradiction_inc > 0:
                    self.store.record_observed_tick(
                        channel_id=channel_id,
                        trader_name=tile.active_host_name,
                        delta_s=0.0,
                        order_click_inc=click_inc,
                        contradiction_inc=contradiction_inc,
                        red_day=(tile.status == "RED_DAY"),
                        source_kind=tile.source_kind,
                    )
            else:
                delta_s = now_m - self._last_tick_ts[channel_id]
                if delta_s > 15.0:
                    self._last_tick_ts[channel_id] = now_m
                    if click_inc > 0 or contradiction_inc > 0:
                        self.store.record_observed_tick(
                            channel_id=channel_id,
                            trader_name=tile.active_host_name,
                            delta_s=0.0,
                            order_click_inc=click_inc,
                            contradiction_inc=contradiction_inc,
                            red_day=(tile.status == "RED_DAY"),
                            source_kind=tile.source_kind,
                        )
                elif delta_s >= 2.0 or click_inc > 0 or contradiction_inc > 0:
                    self._last_tick_ts[channel_id] = now_m
                    self.store.record_observed_tick(
                        channel_id=channel_id,
                        trader_name=tile.active_host_name,
                        delta_s=delta_s,
                        congruence_score=tile.congruence.score,
                        order_click_inc=click_inc,
                        contradiction_inc=contradiction_inc,
                        red_day=(tile.status == "RED_DAY"),
                        source_kind=tile.source_kind,
                    )

    async def _maybe_emit_judgment(
        self,
        tile: TileState,
        face: dict[str, Any],
        act: dict[str, Any],
        ocr: dict[str, Any],
        prev_action: str,
        prev_cong: str,
    ) -> None:
        now_m = time.monotonic()
        last_j = self._last_judgment_ts.get(tile.channel_id, 0.0)
        state_changed = (
            (tile.action.state != prev_action and tile.action.state in ("ORDER_CLICK", "STALKING_ENTRY", "PLAYING_MOUSE"))
            or (tile.congruence.level != prev_cong and tile.congruence.level in ("LOW", "MEDIUM", "HIGH"))
            or bool(tile.conflicts)
        )
        min_gap = 3.0 if state_changed else 7.5
        if now_m - last_j < min_gap:
            return
        self._last_judgment_ts[tile.channel_id] = now_m

        face_ok = bool(face.get("face_detected"))
        metrics: list[str] = []
        parts: list[str] = []

        if face_ok:
            blk = face.get("blink_rate_pm")
            lip = face.get("lip_tension")
            euler = face.get("head_euler_deg")
            flush = face.get("cheek_flush_delta")
            if blk is not None:
                metrics.append(f"眨眼 {float(blk):.0f}/m")
            if lip is not None:
                metrics.append(f"唇張力 {int(float(lip) * 100)}%")
            if flush is not None and abs(float(flush)) >= 0.8:
                metrics.append(f"潮紅 {float(flush):+.1f}")
            if isinstance(euler, (list, tuple)) and len(euler) >= 2:
                metrics.append(f"頭姿 Y:{float(euler[1]):+.0f}° P:{float(euler[0]):+.0f}°")

            if tile.congruence.level == "！":
                if face.get("side_profile"):
                    parts.append("頭部角度過大（側臉/低頭），暫停臉部偏移評估（標「！」不猜測）。")
                else:
                    parts.append("已鎖定人臉，正累積個人基準線（暫標「！」不猜測）。")
            elif tile.congruence.level == "HIGH":
                chips_txt = "、".join(tile.congruence.evidence_chips[:2])
                parts.append(
                    f"臉部與聲線穩定、符合個人基準，判定「{tile.congruence.display_text}」"
                    + (f"（{chips_txt}）。" if chips_txt else "。")
                )
            elif tile.congruence.level == "MEDIUM":
                chips_txt = "、".join(tile.congruence.evidence_chips[:3])
                parts.append(
                    f"偵測臉部/聲學緊繃偏移，判定「{tile.congruence.display_text}」"
                    + (f"（{chips_txt}）。" if chips_txt else "。")
                )
            else:
                # Avoid duplicating conflict text already emitted below in `！ 衝突警示：...`
                non_conflict_chips = [
                    c for c in tile.congruence.evidence_chips[:3]
                    if not (tile.conflicts and str(c).strip().startswith(("！", "!")))
                ]
                chips_txt = "、".join(non_conflict_chips)
                parts.append(
                    f"多通道訊號顯著偏移，判定「{tile.congruence.display_text}」"
                    + (f"（{chips_txt}）。" if chips_txt else "。")
                )
        else:
            metrics.append("無開Cam/遮擋")
            parts.append("畫面未偵測有效人臉（標記「！」不猜測臉部），持續依語音與圖表監察。")

        if tile.action.state == "ORDER_CLICK":
            parts.append(f"動作觀察：疑似正在操作下單/平倉區（{'、'.join(tile.action.signals[:3])}）。")
        elif tile.action.state == "STALKING_ENTRY":
            parts.append(f"動作觀察：身體前傾/視線鎖定盯盤準備操作（{'、'.join(tile.action.signals[:3])}）。")
        elif tile.action.state == "PLAYING_MOUSE":
            parts.append(f"動作觀察：一般滑鼠操作/瀏覽圖表（{'、'.join(tile.action.signals[:2])}）。")
        elif tile.action.state == "IDLE_CHAT":
            parts.append("動作觀察：正常講解/看圖互動中。")
        else:
            parts.append("動作觀察：！ 訊號不足，暫不猜測。")

        if act.get("hand_near_face"):
            metrics.append("手部觸臉")
            parts.append("手部追蹤偵測觸臉姿態。")
        if act.get("recoil_back"):
            metrics.append("突然後仰")
            parts.append("姿態追蹤偵測突然後仰／退縮反應。")
        if act.get("hands_up"):
            metrics.append("雙手舉高")
            parts.append("動作追蹤偵測雙手舉高／抱頭反應。")
        facs_list = face.get("facs_aus") or []
        if facs_list:
            metrics.append("FACS " + "/".join(facs_list[:3]))
        if tile.overlay.voice_stress_pct and tile.overlay.voice_stress_pct >= 18:
            metrics.append(f"聲調+{int(tile.overlay.voice_stress_pct)}%")
        if tile.is_sim_or_replay:
            metrics.append("SIM/回放帳戶")
        if tile.conflicts:
            parts.append(f"！ 衝突警示：{tile.conflicts[0].reason}。")

        is_alert = bool(
            tile.conflicts
            or tile.action.state in ("ORDER_CLICK", "STALKING_ENTRY")
            or tile.congruence.level in ("LOW", "MEDIUM")
            or act.get("hand_near_face")
        )
        headline = f"{tile.congruence.display_text} · {tile.action.display_text}"
        rec = self.store.add_judgment({
            "channel_id": tile.channel_id,
            "trader_name": tile.active_host_name,
            "stream_wall_utc": tile.latency.stream_wall_utc or utc_now_iso(),
            "instrument": tile.instrument,
            "status_light": tile.status_light,
            "face_detected": face_ok,
            "action_state": tile.action.state,
            "congruence_score": tile.congruence.score,
            "congruence_level": tile.congruence.level,
            "headline": headline,
            "commentary": "".join(parts),
            "metrics": metrics[:5],
            "is_alert": is_alert,
            "source_kind": tile.source_kind,
        })
        await self.broadcast_payload({"type": "judgment", "data": rec})

    def _lookup_pts_aligned_frame(
        self,
        channel_id: str,
        target_pts_ms: int,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Retrieve video/face/action/OCR snapshot closest to speech `target_pts_ms` (within ±1500ms)."""
        ring = self._pts_ring.get(channel_id)
        if ring and target_pts_ms > 0:
            best = min(ring, key=lambda item: abs(item[0] - target_pts_ms))
            if abs(best[0] - target_pts_ms) <= 1500:
                return (dict(best[1]), dict(best[2]), dict(best[3]))
        tile = self.tiles.get(channel_id)
        face_snap = dict(self._latest_face.get(channel_id) or {
            "face_detected": bool(tile.overlay.face_detected) if tile else False,
            "calibrated": (tile.congruence.score is not None) if tile else False,
        })
        act_snap = dict(self._latest_action.get(channel_id) or {"hand_near_face": False})
        ocr_entry = self._latest_ocr.get(channel_id)
        if ocr_entry:
            ocr_ts_m, raw_ocr = ocr_entry
            ocr_snap = dict(raw_ocr)
            ocr_snap["captured_mono_s"] = ocr_ts_m
            if (time.monotonic() - ocr_ts_m) > 15.0:
                ocr_snap["is_stale"] = True
        else:
            ocr_snap = {}
        return (face_snap, act_snap, ocr_snap)

    def _aggregate_pts_window_speakers(
        self,
        channel_id: str,
        target_pts_ms: int,
        face_snap: dict[str, Any],
        window_ms: int = 1600,
    ) -> dict[str, Any]:
        """Aggregate AV Lip-Sync & mouth activity across a 1.6s PTS speech window for rock-solid speaker attribution."""
        ring = self._pts_ring.get(channel_id)
        frames: list[dict[str, Any]] = []
        if ring and target_pts_ms > 0:
            for f_pts, f_face, _, _ in ring:
                if (target_pts_ms - 350) <= f_pts <= (target_pts_ms + window_ms):
                    frames.append(f_face)
        if not frames and face_snap:
            frames = [face_snap]

        slot_ls: dict[str, list[float]] = {}
        slot_mouth: dict[str, list[float]] = {}
        offcam_votes = 0
        visible_frames = 0

        for f in frames:
            subs = f.get("sub_hosts") or []
            if subs:
                visible_frames += 1
            if f.get("speaker_source") == "offcam_guest":
                offcam_votes += 1
            for s in subs:
                sid = str(s.get("slot_id") or "")
                if not sid:
                    continue
                slot_ls.setdefault(sid, []).append(float(s.get("lip_sync_score", 0.0)))
                slot_mouth.setdefault(sid, []).append(float(s.get("mouth_activity", 0.0)))

        slot_scores: dict[str, dict[str, float]] = {}
        for sid in set(slot_ls.keys()) | set(slot_mouth.keys()):
            ls_vals = slot_ls.get(sid) or [0.0]
            m_vals = slot_mouth.get(sid) or [0.0]
            slot_scores[sid] = {
                "lip_sync": round(0.60 * max(ls_vals) + 0.40 * (sum(ls_vals) / len(ls_vals)), 3),
                "mouth": round(0.60 * max(m_vals) + 0.40 * (sum(m_vals) / len(m_vals)), 3),
            }
        return {
            "slot_scores": slot_scores,
            "offcam_votes": offcam_votes,
            "visible_frames": visible_frames,
        }

    async def process_transcript(
        self,
        channel_id: str,
        text: str,
        language: str,
        pts_ms: int,
        voice_stress_pct: float | None = None,
        asr_confidence: float | None = None,
        speaker_match: str = "uncalibrated",
        speaker_cluster_id: int = 0,
        voiceprint: np.ndarray | None = None,
        duration_s: float = 0.0,
    ) -> dict[str, Any] | None:
        tile = self.tiles.get(channel_id)
        cleaned = (text or "").strip()
        if not tile or not cleaned:
            return None

        # Deduplicate overlap chunks with identical text within 6 seconds
        now_m = time.monotonic()
        norm_txt = " ".join(cleaned.lower().split())
        prev_dedup = self._recent_asr_dedup.get(channel_id)
        if prev_dedup and (now_m - prev_dedup[0] <= 6.0) and prev_dedup[1] == norm_txt:
            return None
        self._recent_asr_dedup[channel_id] = (now_m, norm_txt)

        # PTS-aligned frame lookup (matches exact moment trader spoke, fixing 2-4s ASR delay!)
        face_snap, act_snap, ocr_snap = self._lookup_pts_aligned_frame(channel_id, pts_ms)

        # 4-Tier Audio-Visual Speaker Attribution Cascade:
        #   1) 1.6s PTS-window AV Lip-Sync correlation (binds voiceprint -> visual host)
        #   2) Learned SpeakerVoiceBook acoustic match (works even when host looks away / full-screen chart!)
        #   3) Off-camera guest/narrator rejection (all on-cam faces silent + non-host voice)
        #   4) Visual mouth-activity / spectral cluster fallback
        attributed_host = tile.active_host_name
        active_sub_label: str | None = None
        speaker_source: str | None = None
        speaker_confidence: float | None = None
        is_other_speaker = False

        vb = self._voicebooks.setdefault(channel_id, SpeakerVoiceBook())
        win_spk = self._aggregate_pts_window_speakers(channel_id, pts_ms, face_snap)
        slot_scores: dict[str, dict[str, float]] = win_spk["slot_scores"]
        visible_frames: int = win_spk["visible_frames"]
        offcam_votes: int = win_spk["offcam_votes"]

        ranked_ls = sorted(slot_scores.items(), key=lambda kv: kv[1]["lip_sync"], reverse=True)
        ranked_m = sorted(slot_scores.items(), key=lambda kv: kv[1]["mouth"], reverse=True)
        best_ls_sid, best_ls = (ranked_ls[0][0], ranked_ls[0][1]["lip_sync"]) if ranked_ls else (None, 0.0)
        second_ls = ranked_ls[1][1]["lip_sync"] if len(ranked_ls) >= 2 else 0.0
        best_m_sid, best_m = (ranked_m[0][0], ranked_m[0][1]["mouth"]) if ranked_m else (None, 0.0)

        def _apply_matched_slot(sid: str | None, src: str, conf: float, *, bind_vp: bool = False) -> None:
            nonlocal attributed_host, active_sub_label, speaker_source, speaker_confidence
            speaker_source = src
            speaker_confidence = round(conf, 2)
            match_sub = next((sh for sh in tile.sub_hosts if sh.slot_id == sid), None) if sid else None
            if match_sub is None and len(tile.sub_hosts) == 1:
                match_sub = tile.sub_hosts[0]
            if match_sub is not None:
                match_sub.last_quote = cleaned[:140]
                match_sub.speaker_source = src
                if src == "av_lipsync":
                    match_sub.lip_sync_score = round(conf, 3)
                active_sub_label = match_sub.label
                if not match_sub.label.startswith("Host #"):
                    attributed_host = match_sub.label
                host_key = match_sub.label if not match_sub.label.startswith("Host #") else match_sub.slot_id
            else:
                host_key = tile.active_host_name
            if bind_vp and voiceprint is not None:
                vb.bind(host_key, voiceprint, confidence=conf)

        if best_ls_sid and best_ls >= 0.34 and (len(ranked_ls) == 1 or (best_ls - second_ls) >= 0.05 or second_ls < 0.28):
            _apply_matched_slot(best_ls_sid, "av_lipsync", best_ls, bind_vp=True)
        else:
            vp_host, vp_sim = vb.identify(voiceprint) if voiceprint is not None else (None, 0.0)
            if vp_host is not None:
                speaker_source = "voiceprint"
                speaker_confidence = round(vp_sim, 2)
                match_sub = next(
                    (sh for sh in tile.sub_hosts if sh.label == vp_host or sh.slot_id == vp_host),
                    None,
                )
                if match_sub is not None:
                    match_sub.last_quote = cleaned[:140]
                    match_sub.speaker_source = "voiceprint"
                    active_sub_label = match_sub.label
                    if not match_sub.label.startswith("Host #"):
                        attributed_host = match_sub.label
                elif vp_host != tile.active_host_name and not vp_host.startswith("slot_"):
                    attributed_host = vp_host
            elif (
                visible_frames >= 1
                and best_ls < 0.20
                and best_m < 0.14
                and speaker_match != "host"
                and (speaker_match == "other" or (offcam_votes >= 2 and best_m < 0.09))
            ):
                is_other_speaker = True
                speaker_source = "offcam_guest"
                speaker_confidence = 0.82
            elif len(tile.sub_hosts) >= 2:
                if best_m_sid and best_m >= 0.11:
                    _apply_matched_slot(best_m_sid, "mouth_only", best_m, bind_vp=False)
                elif speaker_cluster_id > 0 and speaker_cluster_id < len(tile.sub_hosts):
                    sub_by_cluster = tile.sub_hosts[speaker_cluster_id]
                    sub_by_cluster.last_quote = cleaned[:140]
                    sub_by_cluster.speaker_source = "cluster"
                    active_sub_label = sub_by_cluster.label
                    speaker_source = "cluster"
                    if not sub_by_cluster.label.startswith("Host #"):
                        attributed_host = sub_by_cluster.label
                elif speaker_match == "other":
                    is_other_speaker = True
                    speaker_source = "offcam_guest"
            else:
                if speaker_match == "other":
                    is_other_speaker = True
                    speaker_source = "offcam_guest"
                elif best_m_sid and best_m >= 0.14:
                    _apply_matched_slot(best_m_sid, "mouth_only", best_m, bind_vp=(speaker_match != "other"))

        low_conf = asr_confidence is not None and asr_confidence < 0.25
        parsed = self.fusion.parse_utterance(cleaned, language=language or tile.language)
        disf = detect_speech_disfluencies(cleaned, language=language or tile.language)
        if not is_other_speaker and not low_conf:
            wps = round(disf["word_count"] / max(0.5, float(duration_s)), 1) if duration_s >= 0.4 else None
            dhist = self._disfluency_hist.setdefault(channel_id, deque(maxlen=40))
            dhist.append((now_m, int(disf["self_corrections"]), int(disf["restarts"]), wps))
            while dhist and (now_m - dhist[0][0]) > 60.0:
                dhist.popleft()
            tile.overlay.self_corrections_60s = sum(x[1] for x in dhist)
            tile.overlay.restarts_60s = sum(x[2] for x in dhist)
            if wps is not None:
                tile.overlay.speech_rate_wps = wps
            tile.overlay.speaker_listening_mode = False
        elif is_other_speaker:
            tile.overlay.speaker_listening_mode = True
            tile.overlay.active_speaker_label = "[旁白/來賓]"
        prev_screen_conflict = self._active_screen_conflict.get(channel_id, False)

        if not low_conf and not is_other_speaker:
            tr = self.fusion.apply_multimodal_update(
                tile,
                self.settings,
                speech_text=cleaned,
                ocr_info=ocr_snap,
                face_info=face_snap,
                action_info=act_snap,
                voice_stress_pct=voice_stress_pct,
            )
            self._record_transition(tile, tr)

            # Prediction & "I Told You" Oracle hook
            oracle_sig = self.fusion.extract_prediction_and_brag(
                cleaned,
                language=language or tile.language,
                default_instrument=tile.instrument,
            )
            if oracle_sig.get("prediction"):
                pinfo = oracle_sig["prediction"]
                if pinfo.get("instrument") not in ("—", "！", "", None):
                    await self.oracle.record_pre_move_call(
                        channel_id=channel_id,
                        trader_name=attributed_host,
                        instrument=pinfo["instrument"],
                        direction=pinfo["direction"],
                        quote_text=pinfo["quote"],
                        source_kind=tile.source_kind,
                        target_price=pinfo.get("target_price"),
                    )
            elif oracle_sig.get("i_told_you"):
                iinfo = oracle_sig["i_told_you"]
                ity_ev = await self.oracle.evaluate_i_told_you_claim(
                    channel_id=channel_id,
                    trader_name=attributed_host,
                    instrument=iinfo.get("instrument"),
                    claimed_direction=iinfo.get("claimed_direction"),
                    quote_text=iinfo["quote"],
                    source_kind=tile.source_kind,
                )
                if ity_ev["verdict"] == "VERIFIED_ORACLE":
                    tile.i_told_you_verified += 1
                elif ity_ev["verdict"] in ("UNVERIFIED_BRAG", "FLIP_CAUGHT", "WRONG_CALL_BRAG"):
                    tile.i_told_you_unverified += 1
                is_alert_ity = ity_ev["verdict"] in ("FLIP_CAUGHT", "WRONG_CALL_BRAG", "UNVERIFIED_BRAG")
                j_rec = self.store.add_judgment({
                    "channel_id": channel_id,
                    "trader_name": attributed_host,
                    "stream_wall_utc": tile.latency.stream_wall_utc,
                    "instrument": ity_ev["instrument"],
                    "status_light": "conflict" if is_alert_ity else "green",
                    "action_state": tile.action.state,
                    "congruence_score": tile.congruence.score,
                    "congruence_level": "！" if is_alert_ity else "HIGH",
                    "headline": f'"I Told You" 核實 · {ity_ev["verdict"]}',
                    "commentary": f'{ity_ev["verdict_detail"]}（原句：「{cleaned[:90]}」）',
                    "metrics": [ity_ev["instrument"], ity_ev["verdict"]],
                    "is_alert": is_alert_ity,
                    "source_kind": tile.source_kind,
                })
                await self.broadcast_payload({"type": "judgment", "data": j_rec})

        if is_other_speaker:
            display_text = f"[旁白/來賓] {cleaned}"
        elif active_sub_label and len(tile.sub_hosts) >= 2:
            display_text = f"[{active_sub_label}] {cleaned}"
        else:
            display_text = cleaned
        conflict_reason = tile.conflicts[0].reason if tile.conflicts else tile.congruence.conflict_reason
        # M05: Unified conflict episode counting & event-driven VLM trigger across BOTH speech & OCR paths!
        contradiction_inc = self._handle_conflict_and_vlm_trigger(tile, click_inc=0)
        if contradiction_inc > 0 or (bool(tile.conflicts) and not any("screen_ocr" in c.sources for c in tile.conflicts) and not prev_screen_conflict):
            self.store.record_observed_tick(
                channel_id, attributed_host, 0.0, contradiction_inc=1, source_kind=tile.source_kind
            )

        rec = self.store.add_utterance({
            "channel_id": channel_id,
            "trader_name": attributed_host,
            "language": language,
            "stream_pts_ms": pts_ms,
            "text": display_text,
            "instrument": tile.instrument,
            "direction": tile.direction if tile.status in ("IN_TRADE", "UNCERTAIN") else tile.direction_bias,
            "status_light": tile.status_light,
            "congruence_score": tile.congruence.score,
            "congruence_level": tile.congruence.level,
            "is_trade_related": False if (low_conf or is_other_speaker) else parsed["is_trade_related"],
            "conflict_reason": conflict_reason,
            "source_kind": tile.source_kind,
            "speaker_source": speaker_source,
            "speaker_confidence": speaker_confidence,
        })
        tile.last_utterance = display_text
        tile.last_utterance_utc = rec["timestamp_utc"]
        tile.last_updated_utc = rec["timestamp_utc"]
        await self.broadcast_payload({"type": "utterance", "data": rec})
        return rec

    def _handle_conflict_and_vlm_trigger(self, tile: TileState, *, click_inc: int = 0) -> int:
        """
        Single unified handler for screen-conflict edge transitions and background VLM scheduling (M05 + M11).
        Guarantees identical behavior regardless of whether speech arrives before OCR or OCR before speech!
        """
        cid = tile.channel_id
        has_screen_conflict = any("screen_ocr" in c.sources for c in tile.conflicts)
        prev_screen_conflict = self._active_screen_conflict.get(cid, False)
        self._active_screen_conflict[cid] = has_screen_conflict
        contradiction_inc = 1 if (has_screen_conflict and not prev_screen_conflict) else 0

        now_m = time.monotonic()
        ok_vis, _ = provider_supports_vision(self.settings.ai)
        if (
            ok_vis
            and self.settings.ai.enable_vlm_chart_boost
            and (click_inc > 0 or contradiction_inc > 0)
            and cid not in self._vlm_inflight
            and (now_m - self._vlm_last_ts.get(cid, 0.0)) >= self.settings.ai.vlm_cooldown_s
        ):
            buf_vlm = self.streams.get(cid)
            if buf_vlm and buf_vlm.latest_snapshot_jpg:
                asyncio.create_task(self._safe_bg_vlm_inspect(cid))
        return contradiction_inc

    def _record_transition(self, tile: TileState, tr: dict[str, Any]) -> None:
        ev = tr.get("event")
        inst = tr.get("instrument") or tile.instrument
        if ev == "OPEN":
            rec = self.store.open_observed_trade(
                channel_id=tile.channel_id,
                trader_name=tile.active_host_name,
                instrument=inst,
                direction=tr.get("direction") or tile.direction,
                position_size=tr.get("position_size"),
                congruence_at_entry=tile.congruence.score,
                evidence=tr.get("evidence", ""),
                source_kind=tile.source_kind,
                entry_price=tr.get("entry_price") if tr.get("entry_price") is not None else tile.entry_price,
                stop_loss=tr.get("stop_loss") if tr.get("stop_loss") is not None else tile.stop_loss,
                take_profit=tr.get("take_profit") if tr.get("take_profit") is not None else tile.take_profit,
            )
            if inst in tile.positions:
                tile.positions[inst]["trade_id"] = rec["id"]
        elif ev == "CLOSE":
            self.store.close_open_trade_for_channel(
                channel_id=tile.channel_id,
                outcome=tr.get("outcome", "！"),
                pnl_usd=tr.get("pnl_usd"),
                evidence_append=tr.get("evidence", ""),
                instrument=inst,
                trader_name=tile.active_host_name,
                trade_id=tr.get("trade_id"),
                pnl_scope=tr.get("pnl_scope", "trade"),
            )
        elif ev == "FLIP":
            # Atomic position reversal: close prior open trade first, then open reversed direction!
            self.store.close_open_trade_for_channel(
                channel_id=tile.channel_id,
                outcome=tr.get("close_outcome", "！"),
                pnl_usd=tr.get("close_pnl_usd"),
                evidence_append=f"反手平倉: {tr.get('evidence', '')}",
                instrument=inst,
                trader_name=tile.active_host_name,
                trade_id=tr.get("trade_id"),
                pnl_scope="trade",
            )
            rec = self.store.open_observed_trade(
                channel_id=tile.channel_id,
                trader_name=tile.active_host_name,
                instrument=inst,
                direction=tr.get("direction") or tile.direction,
                position_size=tr.get("position_size"),
                congruence_at_entry=tile.congruence.score,
                evidence=f"反手開倉: {tr.get('evidence', '')}",
                source_kind=tile.source_kind,
                entry_price=tr.get("entry_price") if tr.get("entry_price") is not None else tile.entry_price,
                stop_loss=tr.get("stop_loss") if tr.get("stop_loss") is not None else tile.stop_loss,
                take_profit=tr.get("take_profit") if tr.get("take_profit") is not None else tile.take_profit,
            )
            if inst in tile.positions:
                tile.positions[inst]["trade_id"] = rec["id"]

    def sanitized_settings_dict(self) -> dict[str, Any]:
        d = self.settings.model_dump()
        d["ai"] = sanitize_ai_config_dict(self.settings.ai)
        return d

    async def _safe_bg_vlm_inspect(self, channel_id: str) -> None:
        try:
            await self.run_vlm_chart_inspect(channel_id, force=False)
        except Exception:
            pass

    async def run_vlm_chart_inspect(self, channel_id: str, *, force: bool = False) -> dict[str, Any]:
        tile = self.tiles.get(channel_id)
        if not tile:
            raise HTTPException(404, "Channel not found")
        ok_vis, vis_err = provider_supports_vision(self.settings.ai)
        if not ok_vis:
            raise HTTPException(400, vis_err)
        buf = self.streams.get(channel_id)
        jpeg = buf.latest_snapshot_jpg if buf else b""
        if not jpeg:
            raise HTTPException(409, "No live video frame available for this channel yet")
        if channel_id in self._vlm_inflight:
            raise HTTPException(429, "VLM inspection already running for this channel")

        now_m = time.monotonic()
        if not force and (now_m - self._vlm_last_ts.get(channel_id, 0.0)) < self.settings.ai.vlm_cooldown_s:
            return {"skipped": "cooldown"}

        # H07: Snapshot exact channel/host/source/revision/stream epoch BEFORE awaiting slow VLM call!
        req_host = tile.active_host_name
        req_source = tile.source_kind
        req_rev = self._tile_revision.get(channel_id, 0)
        req_epoch = buf.stream_epoch
        req_init_ver = buf.init_version

        self._vlm_inflight.add(channel_id)
        self._vlm_last_ts[channel_id] = now_m
        try:
            hint = (
                f"Channel={tile.channel_name}, Host={req_host}, "
                f"Current OCR inst={tile.instrument}, dir={tile.direction}, size={tile.position_size}, "
                f"entry={tile.entry_price}, sl={tile.stop_loss}, tp={tile.take_profit}, "
                f"last_quote={(tile.last_utterance or '')[:140]}"
            )
            res = await ai_vision_inspect_chart(jpeg, hint, self.settings.ai)

            # H07: Verify state wasn't handed off, manually overridden, or stream-reset while VLM ran!
            cur_tile = self.tiles.get(channel_id)
            cur_buf = self.streams.get(channel_id)
            if (
                cur_tile is None
                or cur_buf is None
                or cur_tile.active_host_name != req_host
                or cur_tile.source_kind != req_source
                or self._tile_revision.get(channel_id, 0) != req_rev
                or cur_buf.stream_epoch != req_epoch
                or cur_buf.init_version != req_init_ver
            ):
                return {
                    "ok": False,
                    "stale": True,
                    "channel_id": channel_id,
                    "reason": "Channel host, revision, or stream changed while VLM inspection was in flight",
                }

            # H08: Reject malformed / empty / out-of-range confidence VLM responses without mutating state or logging!
            if not res.get("valid", False):
                return {
                    "ok": False,
                    "channel_id": channel_id,
                    "error": res.get("error") or "Invalid or empty VLM response",
                    "vlm": res,
                }

            # H05: Normalize VLM instrument FIRST & verify against active tile instrument/direction BEFORE writing prices!
            vlm_inst_canon: str | None = None
            vlm_inst_raw: str | None = None
            if res.get("instrument"):
                c_sym, r_sym, _ = self.fusion.normalizer.detect_from_text(str(res["instrument"]), is_speech=False)
                vlm_inst_canon = c_sym or str(res["instrument"]).strip().upper()
                vlm_inst_raw = r_sym or vlm_inst_canon

            vlm_dir = res.get("direction")
            conf = res.get("confidence")
            # Strict unrounded >= 0.7 threshold (H08: 0.699 MUST NOT pass; None/0.0 MUST NOT pass!)
            high_conf = isinstance(conf, (int, float)) and (conf >= 0.7)

            active_inst = cur_tile.instrument if cur_tile.instrument not in ("—", "！", "") else None
            has_confirmed_pos = (cur_tile.status == "IN_TRADE") or bool(cur_tile.positions)
            inst_mismatch = bool(vlm_inst_canon and active_inst and vlm_inst_canon != active_inst)
            dir_mismatch = bool(
                cur_tile.status == "IN_TRADE"
                and vlm_dir in ("LONG", "SHORT")
                and cur_tile.direction in ("LONG", "SHORT")
                and vlm_dir != cur_tile.direction
            )
            has_vlm_mismatch = has_confirmed_pos and (inst_mismatch or dir_mismatch)

            if not has_vlm_mismatch:
                if res.get("platform") and res["platform"] != "unknown":
                    cur_tile.platform_detected = str(res["platform"])
                if res.get("timeframe"):
                    cur_tile.chart_timeframe = str(res["timeframe"])
                if res.get("chart_time"):
                    cur_tile.chart_clock = str(res["chart_time"])
                if res.get("account_type") and res["account_type"] != "unknown":
                    cur_tile.account_type = res["account_type"]
                    if res["account_type"] in ("sim", "replay"):
                        cur_tile.is_sim_or_replay = True
                if vlm_inst_canon and not active_inst:
                    cur_tile.instrument = vlm_inst_canon
                    cur_tile.raw_contract = vlm_inst_raw
                if vlm_dir in ("LONG", "SHORT"):
                    cur_tile.chart_visual_bias = vlm_dir

                # H05 + H06 + H08: VLM is strictly advisory/enrichment!
                # NEVER silently flip WATCHING -> IN_TRADE without ledger confirmation (H06),
                # and ONLY enrich entry/SL/TP on an ALREADY confirmed same-instrument/same-direction trade at >= 0.7!
                if (
                    high_conf
                    and cur_tile.status == "IN_TRADE"
                    and not cur_tile.conflicts
                    and (not vlm_inst_canon or vlm_inst_canon == cur_tile.instrument)
                    and (not vlm_dir or vlm_dir == cur_tile.direction)
                ):
                    if res.get("entry_price") is not None:
                        cur_tile.entry_price = float(res["entry_price"])
                    if res.get("stop_loss") is not None:
                        cur_tile.stop_loss = float(res["stop_loss"])
                    if res.get("take_profit") is not None:
                        cur_tile.take_profit = float(res["take_profit"])
                    if res.get("unrealized_pnl"):
                        cur_tile.unrealized_pnl_text = str(res["unrealized_pnl"])
                    if cur_tile.instrument in cur_tile.positions:
                        pos_entry = cur_tile.positions[cur_tile.instrument]
                        pos_entry["entry_price"] = cur_tile.entry_price
                        pos_entry["stop_loss"] = cur_tile.stop_loss
                        pos_entry["take_profit"] = cur_tile.take_profit
                        if pos_entry.get("trade_id"):
                            self.store.update_open_trade_levels(
                                pos_entry["trade_id"],
                                entry_price=cur_tile.entry_price,
                                stop_loss=cur_tile.stop_loss,
                                take_profit=cur_tile.take_profit,
                            )

            summary_bits = [
                f"{vlm_inst_canon or cur_tile.instrument}",
                f"{vlm_dir or '—'} {res.get('position_size') or ''}".strip(),
            ]
            if res.get("entry_price") is not None:
                summary_bits.append(f"@{res['entry_price']}")
            if res.get("stop_loss") is not None:
                summary_bits.append(f"SL {res['stop_loss']}")
            if res.get("take_profit") is not None:
                summary_bits.append(f"TP {res['take_profit']}")
            if res.get("timeframe"):
                summary_bits.append(f"[{res['timeframe']}]")

            if has_vlm_mismatch:
                prefix = f"！VLM候選與現有倉位({cur_tile.instrument} {cur_tile.direction})不符: "
                cur_tile.vlm_last_summary = (prefix + " · ".join(summary_bits))[:220]
            else:
                cur_tile.vlm_last_summary = (res.get("reasoning") or " · ".join(summary_bits))[:220]
            cur_tile.vlm_updated_utc = utc_now_iso()

            j_rec = self.store.add_judgment({
                "channel_id": channel_id,
                "trader_name": req_host,
                "stream_wall_utc": cur_tile.latency.stream_wall_utc or utc_now_iso(),
                "instrument": vlm_inst_canon or cur_tile.instrument,
                "status_light": "conflict" if (has_vlm_mismatch or vlm_dir == "！") else cur_tile.status_light,
                "face_detected": cur_tile.overlay.face_detected,
                "action_state": cur_tile.action.state,
                "congruence_score": cur_tile.congruence.score,
                "congruence_level": "！" if has_vlm_mismatch else cur_tile.congruence.level,
                "headline": (
                    f"！ VLM 識圖差異候選 · {' '.join(summary_bits[:3])}"
                    if has_vlm_mismatch
                    else f"VLM 深度識圖 · {' '.join(summary_bits[:3])}"
                ),
                "commentary": (
                    f"VLM 讀到 {' · '.join(summary_bits)}，與目前確認倉位 {cur_tile.instrument} {cur_tile.direction} 不符（僅作候選提示，未覆寫現有價格）。"
                    if has_vlm_mismatch
                    else f"{' · '.join(summary_bits)} — {res.get('reasoning') or '視覺掃描完成'}"
                ),
                "metrics": [
                    f"VLM:{res.get('platform', 'chart')}",
                    *( [f"conf={conf:.2f}"] if isinstance(conf, (int, float)) else [] ),
                    *( [f"@{res['entry_price']}"] if res.get("entry_price") is not None else [] ),
                    *( [f"SL {res['stop_loss']}"] if res.get("stop_loss") is not None else [] ),
                    *( [f"TP {res['take_profit']}"] if res.get("take_profit") is not None else [] ),
                ][:5],
                "is_alert": bool(has_vlm_mismatch or vlm_dir == "！"),
                "source_kind": req_source,
            })
            await self.broadcast_payload({"type": "judgment", "data": j_rec})
            await self.broadcast_state()
            return {"ok": True, "channel_id": channel_id, "mismatch": has_vlm_mismatch, "vlm": res, "tile": cur_tile.model_dump()}
        finally:
            self._vlm_inflight.discard(channel_id)

    def build_ai_desk_context(
        self,
        channel_id: str | None = None,
        window_minutes: int = 15,
    ) -> dict[str, Any]:
        """
        Collect grounded real-time wall state, chart levels, transcripts, judgments & predictions for AI Chat.
        H12 + M08: Strictly filters ALL tables in SQL by the exact visible/target (channel_id, source_kind) pairs
        BEFORE LIMIT so stopped Demo, replay, or filtered-out channels NEVER bleed in or evict target records!
        """
        win = max(1, min(180, int(window_minutes)))
        cutoff_iso = (datetime.now(timezone.utc) - timedelta(minutes=win)).isoformat()
        visible = self.get_visible_tiles()
        if channel_id:
            target_tile = self.tiles.get(channel_id)
            scoped_tiles = [target_tile] if target_tile else []
            scope_label = f"{target_tile.channel_name} ({target_tile.active_host_name})" if target_tile else channel_id
        else:
            scoped_tiles = visible
            scope_label = f"All Live Channels ({len(visible)})"

        allowed_pairs: list[tuple[str, str]] = [
            (t.channel_id, t.source_kind) for t in scoped_tiles if t is not None
        ]

        utts = self.store.get_utterances_for_scope(allowed_pairs, cutoff_iso, limit=160)
        jdgs = self.store.get_judgments_for_scope(allowed_pairs, cutoff_iso, limit=80)
        preds = self.store.get_predictions_for_scope(allowed_pairs, cutoff_iso, limit=50)
        ity = self.store.get_i_told_you_for_scope(allowed_pairs, cutoff_iso, limit=40)
        consensus = self.fusion.compute_top_consensus(visible, self.settings, include_non_live=self.demo_active)

        tile_summaries = [
            {
                "channel_id": t.channel_id,
                "channel_name": t.channel_name,
                "active_host_name": t.active_host_name,
                "status": t.status,
                "status_light": t.status_light,
                "instrument": t.instrument,
                "direction": t.direction,
                "direction_bias": t.direction_bias,
                "position_size": t.position_size,
                "entry_price": t.entry_price,
                "entry_time_utc": t.entry_time_utc,
                "stop_loss": t.stop_loss,
                "take_profit": t.take_profit,
                "chart_timeframe": t.chart_timeframe,
                "chart_clock": t.chart_clock,
                "chart_visual_bias": t.chart_visual_bias,
                "day_realized_pnl_text": t.day_realized_pnl_text,
                "unrealized_pnl_text": t.unrealized_pnl_text,
                "congruence_score": t.congruence.score,
                "congruence_level": t.congruence.level,
                "action_state": t.action.state,
                "conflicts": [c.reason for c in t.conflicts],
                "vlm_last_summary": t.vlm_last_summary,
                "last_utterance": t.last_utterance,
            }
            for t in scoped_tiles
            if t is not None
        ]
        return {
            "generated_utc": utc_now_iso(),
            "scope_label": scope_label,
            "channel_id": channel_id,
            "window_minutes": win,
            "consensus": consensus,
            "tiles": tile_summaries,
            "utterances": utts,
            "judgments": jdgs,
            "predictions": preds,
            "i_told_you": ity,
        }

    def _ai_target_key(self, cfg: AIProviderConfig) -> tuple[str, str, str]:
        return (
            cfg.provider,
            resolve_effective_base_url(cfg),
            resolve_effective_model(cfg, for_vision=False) if cfg.provider != "cli" else f"{cfg.cli_tool}:{cfg.model}",
        )

    def _make_idle_warmup(self, cfg: AIProviderConfig) -> dict[str, Any]:
        return {
            "state": "idle",
            "provider": cfg.provider,
            "model": resolve_effective_model(cfg, for_vision=False) if cfg.provider != "cli" else (cfg.model or cfg.cli_tool),
            "started_utc": None,
            "ready_utc": None,
            "latency_ms": None,
            "error": None,
            "is_local": cfg.provider in LOCAL_WARMUP_PROVIDERS,
        }

    def sync_ai_warmup_state(self, *, auto_start: bool = False) -> dict[str, Any]:
        cfg = self.settings.ai
        old_key = self._ai_warmup_key
        new_key = self._ai_target_key(cfg)
        if new_key != old_key:
            if self._ai_warmup_task and not self._ai_warmup_task.done():
                self._ai_warmup_task.cancel()
            self._ai_warmup_task = None
            # M7: Unload previously warmed Ollama model so old weights do not stay pinned in RAM!
            if old_key[0] == "ollama" and old_key[2] and not self.offline:
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(unload_ollama_model(old_key[1], old_key[2]))
                except RuntimeError:
                    pass
            self._ai_warmup_key = new_key
            self.ai_warmup = self._make_idle_warmup(cfg)
        if auto_start and not self.offline and cfg.provider in LOCAL_WARMUP_PROVIDERS:
            return self.trigger_ai_warmup(force=False)
        return dict(self.ai_warmup)

    def mark_ai_ready(self, cfg: AIProviderConfig, latency_ms: int | None = None) -> None:
        if self._ai_target_key(cfg) != self._ai_target_key(self.settings.ai):
            return
        if self._ai_warmup_task and not self._ai_warmup_task.done():
            self._ai_warmup_task.cancel()
            self._ai_warmup_task = None
        self._ai_warmup_key = self._ai_target_key(cfg)
        self.ai_warmup = {
            "state": "ready",
            "provider": cfg.provider,
            "model": resolve_effective_model(cfg, for_vision=False) if cfg.provider != "cli" else (cfg.model or cfg.cli_tool),
            "started_utc": self.ai_warmup.get("started_utc"),
            "ready_utc": utc_now_iso(),
            "latency_ms": latency_ms,
            "error": None,
            "is_local": cfg.provider in LOCAL_WARMUP_PROVIDERS,
        }

    def trigger_ai_warmup(self, *, force: bool = False) -> dict[str, Any]:
        cfg = self.settings.ai
        key = self._ai_target_key(cfg)
        if cfg.provider == "disabled":
            self._ai_warmup_key = key
            self.ai_warmup = self._make_idle_warmup(cfg)
            return dict(self.ai_warmup)
        if key == self._ai_warmup_key and not force:
            if self.ai_warmup.get("state") in ("warming", "ready"):
                return dict(self.ai_warmup)

        if self._ai_warmup_task and not self._ai_warmup_task.done():
            self._ai_warmup_task.cancel()
        self._ai_warmup_key = key
        mdl = resolve_effective_model(cfg, for_vision=False) if cfg.provider != "cli" else (cfg.model or cfg.cli_tool)
        self.ai_warmup = {
            "state": "warming",
            "provider": cfg.provider,
            "model": mdl,
            "started_utc": utc_now_iso(),
            "ready_utc": None,
            "latency_ms": None,
            "error": None,
            "is_local": cfg.provider in LOCAL_WARMUP_PROVIDERS,
        }

        async def _run_warmup(target_cfg: AIProviderConfig, expected_key: tuple[str, str, str]) -> None:
            try:
                await self.broadcast_state()
                res = await warmup_ai_backend(target_cfg, timeout_s=50.0)
                if self._ai_warmup_key != expected_key:
                    return
                if res.get("ok"):
                    self.ai_warmup = {
                        "state": "ready",
                        "provider": res.get("provider") or target_cfg.provider,
                        "model": res.get("model") or mdl,
                        "started_utc": self.ai_warmup.get("started_utc"),
                        "ready_utc": utc_now_iso(),
                        "latency_ms": res.get("latency_ms"),
                        "error": None,
                        "is_local": target_cfg.provider in LOCAL_WARMUP_PROVIDERS,
                    }
                else:
                    self.ai_warmup = self._make_idle_warmup(target_cfg)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if self._ai_warmup_key != expected_key:
                    return
                self.ai_warmup = {
                    "state": "error",
                    "provider": target_cfg.provider,
                    "model": mdl,
                    "started_utc": self.ai_warmup.get("started_utc"),
                    "ready_utc": None,
                    "latency_ms": None,
                    "error": sanitize_error_text(str(exc), max_len=140) or "warmup_failed",
                    "is_local": target_cfg.provider in LOCAL_WARMUP_PROVIDERS,
                }
            finally:
                try:
                    await self.broadcast_state()
                except Exception:
                    pass

        try:
            loop = asyncio.get_running_loop()
            self._ai_warmup_task = loop.create_task(_run_warmup(cfg.model_copy(deep=True), key))
        except RuntimeError:
            # No running event loop (e.g. synchronous unit test)
            self._ai_warmup_task = None
        return dict(self.ai_warmup)

    def build_state_payload(self) -> dict[str, Any]:
        visible = self.get_visible_tiles()
        tiles_snap = list(self.tiles.values())
        for t in tiles_snap:
            self._apply_module_states(t)
            t.asset_class = (
                self.registry.get_asset_class(t.instrument)
                if t.instrument not in ("—", "！", "")
                else map_profile_to_asset_class(t.market_profile)
            )
        consensus = self.fusion.compute_top_consensus(visible, self.settings, include_non_live=self.demo_active)
        return {
            "type": "state_snapshot",
            "server_utc": utc_now_iso(),
            "demo_active": self.demo_active,
            "offline": self.offline,
            "last_discovery_utc": self.last_discovery_utc,
            "memory": self.supervisor.last_memory_snapshot,
            "asr_stats": self.asr.stats,
            "ai_warmup": dict(self.ai_warmup),
            "settings": self.sanitized_settings_dict(),
            "instruments_catalog": self.registry.get_catalog_payload(),
            "consensus": consensus,
            "visible_tiles": [t.model_dump() for t in visible],
            "all_channels_summary": [
                {
                    "channel_id": t.channel_id,
                    "channel_name": t.channel_name,
                    "active_host_name": t.active_host_name,
                    "subscribers": t.subscribers,
                    "is_live": t.is_live or t.is_replay_test,
                    "is_upcoming": t.is_upcoming,
                    "upcoming_countdown_s": t.upcoming_countdown_s,
                    "schedule_next_utc": t.schedule_next_utc,
                    "schedule_show": t.schedule_show,
                    "stream_start_utc": t.stream_start_utc,
                    "is_replay_test": t.is_replay_test,
                    "source_kind": t.source_kind,
                    "schedule_next_local": t.schedule_next_local,
                    "schedule_next_et": t.schedule_next_et,
                    "pinned": t.pinned,
                    "asr_override": t.asr_override,
                    "ocr_override": t.ocr_override,
                    "asr_active": t.asr_active,
                    "ocr_active": t.ocr_active,
                    "status_light": t.status_light,
                    "active_platform": t.active_platform,
                    "platforms": t.platforms,
                    "language": t.language,
                    "prop_firms": t.prop_firms,
                    "live_title": t.live_title,
                }
                for t in sorted(tiles_snap, key=lambda x: (-int(x.is_live or x.is_replay_test), -x.subscribers))
            ],
        }

    async def broadcast_payload(self, payload: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        msg = json.dumps(payload, ensure_ascii=False)
        clients = list(self.ws_clients)

        async def _send_one(ws: WebSocket) -> None:
            try:
                await asyncio.wait_for(ws.send_text(msg), timeout=1.5)
            except Exception:
                # A discarded socket could still answer pings and keep the UI on a stale snapshot.
                self.ws_clients.discard(ws)
                try:
                    await asyncio.wait_for(ws.close(code=1011), timeout=0.5)
                except Exception:
                    pass

        await asyncio.gather(*(_send_one(ws) for ws in clients))

    async def broadcast_state(self) -> None:
        if self.ws_clients:
            await self.broadcast_payload(self.build_state_payload())

    async def start_demo_mode(self, count: int = 8) -> dict[str, Any]:
        async with self._sync_lock:
            count = max(1, min(MAX_HARD_SLOTS, count))
            scenarios = [
                "nq_bull", "nq_bull", "nq_bear", "es_contradiction",
                "gc_red_day", "es_wait", "cl_long", "nq_bull",
                "nq_bear", "es_wait", "nq_bull", "gc_red_day",
            ]
            top_tiles = sorted(list(self.tiles.values()), key=lambda x: -x.subscribers)[:count]
            # Support empty default GitHub catalog seamlessly by creating clean generic synthetic slots!
            if len(top_tiles) < count:
                demo_insts = ["NQ", "NQ", "NQ", "ES", "GC", "ES", "CL", "NQ", "NQ", "ES", "NQ", "GC"]
                existing_ids = {t.channel_id for t in top_tiles}
                for idx in range(count):
                    if len(top_tiles) >= count:
                        break
                    cid = f"demo_slot_{idx + 1:02d}"
                    if cid in existing_ids:
                        continue
                    t = self.tiles.get(cid)
                    if t is None:
                        t = TileState(
                            channel_id=cid,
                            channel_name=f"Demo Desk #{idx + 1}",
                            active_host_name=f"Demo Trader #{idx + 1}",
                            subscribers=max(1000, 180_000 - idx * 14_000),
                            active_platform="custom",
                            platforms=["custom"],
                            language="en",
                            prop_firms=["Demo"],
                            instrument=demo_insts[idx % len(demo_insts)],
                        )
                        self.tiles[cid] = t
                        self.streams.setdefault(cid, ChannelFMP4Buffer())
                    top_tiles.append(t)
                    existing_ids.add(cid)
            self.demo_active = True
            force_restart_cids: set[str] = set()
            for idx, t in enumerate(top_tiles):
                sc = scenarios[idx % len(scenarios)]
                new_demo_url = f"demo://{sc}"
                # M01: Stash real channel URL/metadata before switching to synthetic Demo so stop_demo_mode
                # restores original URL even when offline=True, and NEVER leaks live positions into Demo!
                if not t.channel_id.startswith("demo_slot_") and t.channel_id not in self._demo_stashed_tiles:
                    self._demo_stashed_tiles[t.channel_id] = {
                        "active_stream_url": t.active_stream_url,
                        "active_platform": t.active_platform,
                        "live_title": t.live_title,
                        "is_live": t.is_live,
                        "source_kind": t.source_kind,
                        "stream_start_utc": t.stream_start_utc,
                    }
                self._bump_tile_revision(t.channel_id)
                t.is_replay_test = True
                t.is_live = True
                t.source_kind = "synthetic"
                t.active_stream_url = new_demo_url
                t.status = "WATCHING"
                t.status_light = "yellow"
                t.direction = "FLAT"
                t.direction_bias = "FLAT"
                t.position_size = "FLAT"
                self._clear_active_position_fields(t, clear_all_positions=True)
                t.account_type = "unknown"
                t.is_sim_or_replay = False
                t.chart_timeframe = None
                t.chart_clock = None
                t.vlm_last_summary = None
                t.vlm_updated_utc = None
                t.in_trade_while_red = False
                t.conflicts = []
                t.live_title = f"[模擬測試 · {sc}] {t.active_host_name}"
                t.stream_start_utc = utc_now_iso()
                self.fusion.clear_channel_context(t.channel_id)
                self._latest_ocr.pop(t.channel_id, None)
                self._last_worker_ocr_ts.pop(t.channel_id, None)
                self._manual_ocr_watermark.pop(t.channel_id, None)
                self.ocr.debouncer.clear(t.channel_id)
                self._last_tick_ts.pop(t.channel_id, None)
                self._active_screen_conflict.pop(t.channel_id, None)
                # NEVER wipe init_segment on an already-running worker with the same demo URL unless restarting it!
                # Otherwise new/reloaded browsers wait forever for ftyp+moov and loop WS 4408 timeouts.
                existing_slot = self.supervisor.slots.get(t.channel_id)
                buf = self.streams.get(t.channel_id)
                reuse_healthy_stream = bool(
                    existing_slot
                    and existing_slot.proc
                    and existing_slot.proc.returncode is None
                    and existing_slot.stream_url == new_demo_url
                    and buf is not None
                    and bool(buf.init_segment)
                )
                if not reuse_healthy_stream:
                    if buf is not None:
                        buf.reset()
                    force_restart_cids.add(t.channel_id)
            await self._sync_workers_locked(force_restart_cids=force_restart_cids)
            await self.broadcast_state()
            return {"demo_active": True, "slots_started": len(top_tiles)}

    async def start_real_replay_showcase(self, mappings: list[dict[str, Any]]) -> dict[str, Any]:
        async with self._sync_lock:
            self.demo_active = True
            started = 0
            for item in mappings[:MAX_HARD_SLOTS]:
                cid = item["channel_id"]
                t = self.tiles.get(cid)
                if not t:
                    continue
                validated_path = _validate_media_source_path(item["file_path"])
                t.is_replay_test = True
                t.is_live = True
                t.source_kind = "replay"
                t.active_host_name = item.get("host_name") or t.active_host_name
                t.active_platform = item.get("platform") or "twitch"
                t.active_stream_url = validated_path
                t.live_title = item.get("title") or t.live_title
                t.status = "WATCHING"
                t.status_light = "yellow"
                t.stream_start_utc = utc_now_iso()
                if item.get("instrument"):
                    t.instrument = item["instrument"]
                if item.get("webcam_roi") or item.get("dom_roi"):
                    self._upsert_override(
                        cid,
                        webcam_roi=item.get("webcam_roi"),
                        dom_roi=item.get("dom_roi"),
                    )
                started += 1
            await self._sync_workers_locked()
            await self.broadcast_state()
            return {"demo_active": True, "real_replay_slots": started}

    async def load_live_channels(self, channels: list[dict[str, Any]]) -> dict[str, Any]:
        async with self._sync_lock:
            self.demo_active = True
            for cid in list(self.supervisor.slots.keys()):
                await self.supervisor.stop_slot(cid)
            for t in list(self.tiles.values()):
                t.is_replay_test = False
                t.is_live = False
                t.pinned = False
                t.status = "OFFLINE"
                t.status_light = "grey"

            added = []
            for item in channels[:MAX_HARD_SLOTS]:
                cid = item.get("channel_id") or f"ch_live_{item['login']}"
                name = item.get("name") or item["login"]
                subs = int(item.get("subscribers") or 5000)
                plat = item.get("platform") or "twitch"
                url = _validate_media_source_path(item["url"])
                inst = item.get("instrument") or "NQ"
                lang = item.get("language") or "en"
                title = item.get("title") or f"{name} LIVE"

                is_rep = bool(item.get("is_replay_test", False)) or not url.startswith(("http://", "https://"))
                self.tiles[cid] = TileState(
                    channel_id=cid,
                    channel_name=name,
                    active_host_name=item.get("host_name") or name,
                    subscribers=subs,
                    pinned=True,
                    is_live=True,
                    is_replay_test=is_rep,
                    source_kind="replay" if is_rep else "live",
                    active_platform=plat,
                    platforms=[plat],
                    active_stream_url=url,
                    live_title=title,
                    viewer_count=item.get("viewers"),
                    stream_start_utc=item.get("created_at") or utc_now_iso(),
                    language=lang,
                    prop_firms=item.get("prop_firms") or ["Prop Firm / Live"],
                    instrument=inst,
                    status="WATCHING",
                    status_light="yellow",
                )
                self._upsert_override(
                    cid,
                    pinned=True,
                    enabled=True,
                    webcam_roi=item.get("webcam_roi"),
                    dom_roi=item.get("dom_roi"),
                )
                self.streams.setdefault(cid, ChannelFMP4Buffer())
                added.append(cid)

            await self._sync_workers_locked()
            await self.broadcast_state()
            return {"ok": True, "live_channels_loaded": added}

    async def stop_demo_mode(self) -> dict[str, Any]:
        async with self._sync_lock:
            self.demo_active = False
            demo_tiles = [
                t for t in list(self.tiles.values())
                if t.source_kind in ("synthetic", "replay") or t.is_replay_test
            ]
            # Stop all synthetic/replay workers concurrently so stopping 12 streams finishes in <0.5s instead of ~4s!
            if demo_tiles:
                await asyncio.gather(
                    *(self.supervisor.stop_slot(t.channel_id) for t in demo_tiles),
                    return_exceptions=True,
                )
            for t in demo_tiles:
                # Only stop synthetic/replay tiles — NEVER kill user's real custom live streams!
                self._bump_tile_revision(t.channel_id)
                stashed = self._demo_stashed_tiles.pop(t.channel_id, None)
                t.is_replay_test = False
                t.direction = "FLAT"
                t.direction_bias = "FLAT"
                t.position_size = "FLAT"
                self._clear_active_position_fields(t, clear_all_positions=True)
                t.account_type = "unknown"
                t.is_sim_or_replay = False
                t.chart_timeframe = None
                t.chart_clock = None
                t.vlm_last_summary = None
                t.vlm_updated_utc = None
                t.in_trade_while_red = False
                t.conflicts = []
                self.fusion.clear_channel_context(t.channel_id)
                self._latest_ocr.pop(t.channel_id, None)
                self._last_worker_ocr_ts.pop(t.channel_id, None)
                self._manual_ocr_watermark.pop(t.channel_id, None)
                self.ocr.debouncer.clear(t.channel_id)
                self._last_tick_ts.pop(t.channel_id, None)
                self._active_screen_conflict.pop(t.channel_id, None)
                t.worker = WorkerHealth()
                if t.channel_id in self.streams:
                    self.streams[t.channel_id].reset()
                if stashed:
                    # M01: Restore original channel URL/platform cleanly even in offline mode (never leave `demo://`!)
                    t.active_stream_url = stashed["active_stream_url"]
                    t.active_platform = stashed["active_platform"]
                    t.live_title = stashed["live_title"]
                    t.stream_start_utc = stashed["stream_start_utc"]
                    if stashed["active_platform"] == "custom" and stashed["is_live"]:
                        t.is_live = True
                        t.source_kind = "live"
                        t.status = "WATCHING"
                        t.status_light = "yellow"
                    else:
                        t.is_live = False
                        t.source_kind = "unknown"
                        t.status = "OFFLINE"
                        t.status_light = "grey"
                else:
                    t.is_live = False
                    t.source_kind = "unknown"
                    t.active_stream_url = None
                    t.status = "OFFLINE"
                    t.status_light = "grey"
            for cid in [k for k in list(self.tiles.keys()) if k.startswith("demo_slot_")]:
                self.tiles.pop(cid, None)
                self.streams.pop(cid, None)
            await self._sync_workers_locked()
            await self.broadcast_state()
            await self.broadcast_payload({"type": "clear_synthetic_feed"})
        await self.run_discovery_cycle()
        return {"demo_active": False}


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.supervisor.start_watchdog()

    async def _periodic_discovery():
        await asyncio.sleep(0.5)
        try:
            await state.run_discovery_cycle()
        except Exception:
            pass
        while True:
            await asyncio.sleep(55.0)
            try:
                await state.run_discovery_cycle()
            except Exception:
                pass

    async def _periodic_ws_push():
        while True:
            try:
                await asyncio.sleep(0.25)  # 4 Hz smooth HUD & consensus stream
                if state.ws_clients:
                    await state.broadcast_state()
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(0.5)

    async def _periodic_oracle_verify():
        while True:
            try:
                await asyncio.sleep(45.0)
                await state.oracle.verify_due_predictions()
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(30.0)

    t1 = asyncio.create_task(_periodic_discovery())
    t2 = asyncio.create_task(_periodic_ws_push())
    t3 = asyncio.create_task(_periodic_oracle_verify())
    state._bg_tasks.extend([t1, t2, t3])
    state.sync_ai_warmup_state(auto_start=True)
    yield
    if state._ai_warmup_task and not state._ai_warmup_task.done():
        state._ai_warmup_task.cancel()
        await asyncio.gather(state._ai_warmup_task, return_exceptions=True)
    for t in state._bg_tasks:
        t.cancel()
    await asyncio.gather(*state._bg_tasks, return_exceptions=True)
    await state.supervisor.stop_all()
    await close_discovery_client()
    state.fusion.slm.close()
    state.store.close()


app = FastAPI(title="PropPulse Live Terminal", version="3.6.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins(),
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.middleware("http")
async def _sync_actual_listen_port(request: Request, call_next):
    # Ensure workers always call back to the actual listening port even when started via `uvicorn --port` without PROPPULSE_PORT!
    if request.url.hostname in ("127.0.0.1", "localhost", "::1") and request.url.port:
        p = int(request.url.port)
        if 1 <= p <= 65535 and state.supervisor.orchestrator_port != p:
            state.supervisor.orchestrator_port = p
    return await call_next(request)


# ---- Core API ----
@app.get("/api/health")
async def api_health():
    return {
        "ok": True,
        "hardware": hardware_profile(),
        "memory": state.supervisor.last_memory_snapshot,
        "session_id": state.store.session_id,
        "trading_day_et": state.store.trading_day_et,
    }


@app.get("/api/bootstrap")
async def api_bootstrap():
    speech_rows = state.store.get_utterances(limit=100)
    judgment_rows = state.store.get_judgments(limit=100)
    if not state.demo_active:
        speech_rows = [r for r in speech_rows if r.get("source_kind") != "synthetic"]
        judgment_rows = [r for r in judgment_rows if r.get("source_kind") != "synthetic"]
    return {
        "hardware": hardware_profile(),
        "instruments": state.fusion.normalizer.instruments,
        "state": state.build_state_payload(),
        "speech_feed": speech_rows,
        "judgments": judgment_rows,
        "scorecard": state.store.get_scorecard("session"),
    }


@app.get("/api/judgments")
async def api_judgments(
    limit: int = Query(120, ge=1, le=500),
    channel_id: str | None = None,
    alerts_only: bool = False,
):
    return {"items": state.store.get_judgments(limit=limit, channel_id=channel_id, alerts_only=alerts_only)}


@app.post("/api/live/load_channels")
async def api_load_live_channels(request: Request):
    body = await request.json()
    return await state.load_live_channels(body.get("channels") or [])


@app.post("/api/discovery/scan")
async def api_discovery_scan():
    return await state.run_discovery_cycle()


@app.get("/api/settings")
async def api_get_settings():
    return state.sanitized_settings_dict()


@app.put("/api/settings")
async def api_update_settings(new_settings: UserSettings):
    async with state._settings_lock:
        old_model = state.settings.whisper_model
        old_engine = state.settings.asr_engine
        old_ram_cap = state.settings.ram_cap_gb
        old_ram_unlimited = state.settings.ram_unlimited
        old_custom_syms = [c.model_dump() for c in state.settings.custom_symbols]
        old_mode = state.settings.analysis_mode
        old_tz = state.settings.target_timezone
        old_mods = (
            state.settings.enable_asr,
            state.settings.enable_ocr,
            state.settings.asr_scope,
            state.settings.ocr_scope,
        )
        # Preserve stored secret API key if frontend sends back masked placeholder (`sk-••••1234`)
        if is_masked_api_key(new_settings.ai.api_key):
            if new_settings.ai.provider == state.settings.ai.provider:
                new_settings.ai.api_key = state.settings.ai.api_key
            else:
                new_settings.ai.api_key = ""
        new_settings.locale_initialized = True
        state.settings = state.store.save_settings(new_settings)
        new_custom_syms = [c.model_dump() for c in new_settings.custom_symbols]
        if new_custom_syms != old_custom_syms:
            state.registry.set_custom_symbols(new_custom_syms)
        if new_settings.whisper_model != old_model or new_settings.asr_engine != old_engine:
            state.asr.configure(model_name=new_settings.whisper_model, engine=new_settings.asr_engine)
        if new_settings.ram_cap_gb != old_ram_cap or new_settings.ram_unlimited != old_ram_unlimited:
            await state.supervisor.broadcast_ram_policy(
                relieve_cap_shed=(new_settings.ram_unlimited and not old_ram_unlimited)
                or (new_settings.ram_cap_gb > old_ram_cap)
            )
        if new_settings.analysis_mode != old_mode:
            await state.supervisor.broadcast_analysis_mode(new_settings.analysis_mode)
        new_mods = (
            new_settings.enable_asr,
            new_settings.enable_ocr,
            new_settings.asr_scope,
            new_settings.ocr_scope,
        )
        if new_mods != old_mods or new_settings.analysis_mode != old_mode:
            await state.broadcast_module_states()
        if new_settings.target_timezone != old_tz:
            state._refresh_schedule()
        state.sync_ai_warmup_state(auto_start=True)
        await state.sync_workers_to_visible()
        await state.broadcast_state()
        return state.sanitized_settings_dict()


# ---- V3 Pluggable AI Engine Hub, VLM Chart Inspection & Live Desk AI Chat ----
@app.get("/api/ai/discover")
async def api_ai_discover():
    """Auto-discover local LM Studio, Ollama, llama.cpp servers & allowlisted local CLIs."""
    return await probe_local_ai_backends(state.settings.ai)


@app.post("/api/ai/warmup")
async def api_ai_warmup(force: bool = Query(False)):
    """Trigger non-blocking AI model warmup (preloads local model weights and broadcasts live status)."""
    return state.trigger_ai_warmup(force=force)


@app.post("/api/ai/test")
async def api_ai_test(request: Request):
    """Test connectivity to the configured or candidate AI backend."""
    try:
        raw = await request.json()
    except Exception:
        raw = {}
    if isinstance(raw, dict) and raw:
        candidate = AIProviderConfig(**{**state.settings.ai.model_dump(), **raw})
        if is_masked_api_key(candidate.api_key):
            candidate.api_key = state.settings.ai.api_key if candidate.provider == state.settings.ai.provider else ""
    else:
        candidate = state.settings.ai

    if candidate.provider == "disabled":
        return {"ok": False, "error": "AI provider is disabled"}
    try:
        reply, meta = await ai_chat_complete(
            [{"role": "user", "content": "Reply with exactly: PropPulse AI OK"}],
            candidate,
            timeout_s=20.0,
        )
        # M10: Verify non-empty AND expected test token so broken/unauthenticated CLIs cannot pass!
        if not reply or not reply.strip():
            return {"ok": False, "error": "Backend returned empty reply", "meta": meta}
        if "proppulse ai ok" not in reply.lower():
            return {
                "ok": False,
                "error": f"Unexpected test reply (expected 'PropPulse AI OK'): {reply[:140]}",
                "reply": reply[:160],
                "meta": meta,
            }
        state.mark_ai_ready(candidate, latency_ms=meta.get("latency_ms"))
        await state.broadcast_state()
        return {"ok": True, "reply": reply[:160], "meta": meta}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:300]}


@app.post("/api/ai/chat")
async def api_ai_chat(request: Request):
    """Grounded live-desk AI chat for single channel catch-up or multi-channel synthesis."""
    body = await request.json()
    question = str(body.get("question") or "").strip()
    if not question:
        raise HTTPException(400, "question is required")
    channel_id = body.get("channel_id") or None
    if channel_id and channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    window_minutes = int(body.get("window_minutes") or 15)
    history = body.get("history") if isinstance(body.get("history"), list) else []
    lang = str(body.get("lang") or state.settings.ui_language or "zh")
    ctx = state.build_ai_desk_context(channel_id=channel_id, window_minutes=window_minutes)
    # H3: Capture AI config BEFORE await so a mid-flight model switch is never falsely marked ready!
    req_ai_cfg = state.settings.ai.model_copy(deep=True)
    try:
        res = await ai_desk_chat(question, ctx, req_ai_cfg, history=history, lang=lang)
        res["context_stats"] = {
            "scope_label": ctx["scope_label"],
            "window_minutes": ctx["window_minutes"],
            "tiles_count": len(ctx["tiles"]),
            "utterances_count": len(ctx["utterances"]),
            "judgments_count": len(ctx["judgments"]),
            "predictions_count": len(ctx["predictions"]),
        }
        if not res.get("offline_fallback"):
            state.mark_ai_ready(req_ai_cfg, latency_ms=(res.get("meta") or {}).get("latency_ms"))
            await state.broadcast_state()
        return res
    except Exception as exc:
        raise HTTPException(502, f"AI backend error: {sanitize_error_text(str(exc), max_len=240)}")


@app.post("/api/slots/{channel_id}/vlm_inspect")
async def api_slot_vlm_inspect(channel_id: str):
    """On-demand Vision-LLM deep chart & DOM analysis for a single live stream frame."""
    try:
        return await state.run_vlm_chart_inspect(channel_id, force=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"VLM chart inspect failed: {str(exc)[:280]}")


# ---- Per-Tile Controls (Pin, Mute, Overlay, Resync, Restart, ROI, Manual Override, Custom Channels) ----
@app.post("/api/slots/{channel_id}/pin")
async def api_pin_slot(channel_id: str, pinned: bool = Query(...)):
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    state._upsert_override(channel_id, pinned=pinned)
    state.tiles[channel_id].pinned = pinned
    await state.sync_workers_to_visible()
    await state.broadcast_state()
    return {"channel_id": channel_id, "pinned": pinned}


@app.post("/api/slots/{channel_id}/mute")
async def api_mute_slot(channel_id: str, muted: bool = Query(...), solo: bool = Query(False)):
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    if solo:
        for cid, t in state.tiles.items():
            t.muted_ui = (cid != channel_id)
    else:
        state.tiles[channel_id].muted_ui = muted
    await state.broadcast_state()
    return {"channel_id": channel_id, "muted_ui": state.tiles[channel_id].muted_ui}


@app.post("/api/slots/mute_all")
async def api_mute_all():
    for t in list(state.tiles.values()):
        t.muted_ui = True
    await state.broadcast_state()
    return {"ok": True}


@app.post("/api/slots/{channel_id}/overlay")
async def api_toggle_tile_overlay(channel_id: str, enabled: bool = Query(...)):
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    state.tiles[channel_id].overlay_enabled = enabled
    await state.broadcast_state()
    return {"channel_id": channel_id, "overlay_enabled": enabled}


@app.post("/api/slots/{channel_id}/modules")
async def api_set_slot_modules(channel_id: str, request: Request):
    """Per-channel Whisper ASR & Screen OCR override (`true` = force ON, `false` = pause, `null` = follow global)."""
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Invalid module toggle payload")
    kwargs: dict[str, Any] = {}
    if "asr_enabled" in body:
        if body["asr_enabled"] is None:
            kwargs["clear_asr_override"] = True
        else:
            kwargs["asr_enabled"] = bool(body["asr_enabled"])
    if "ocr_enabled" in body:
        if body["ocr_enabled"] is None:
            kwargs["clear_ocr_override"] = True
        else:
            kwargs["ocr_enabled"] = bool(body["ocr_enabled"])
    if kwargs:
        state._upsert_override(channel_id, **kwargs)
    tile = state.tiles[channel_id]
    asr_on, ocr_on = state._apply_module_states(tile)
    if not ocr_on:
        state._latest_ocr.pop(channel_id, None)
    await state.supervisor.set_slot_modules(channel_id, enable_asr=asr_on, enable_ocr=ocr_on, size_tier=tile.size_tier)
    await state.broadcast_state()
    return {
        "channel_id": channel_id,
        "asr_override": tile.asr_override,
        "ocr_override": tile.ocr_override,
        "asr_active": asr_on,
        "ocr_active": ocr_on,
    }


@app.post("/api/slots/{channel_id}/language")
async def api_set_slot_language(channel_id: str, request: Request):
    """Hot-switch a channel's Whisper ASR + Screen OCR language (`en` / `auto` / `zh` / `yue` / `es` / `pt`)."""
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    body = await request.json()
    if not isinstance(body, dict) or "language" not in body:
        raise HTTPException(400, "Missing 'language' field")
    norm_lang = normalize_channel_language(body.get("language"))
    state._upsert_override(channel_id, language_override=norm_lang)
    tile = state.tiles[channel_id]
    tile.language = norm_lang
    state._latest_ocr.pop(channel_id, None)
    await state.supervisor.set_slot_language(channel_id, norm_lang)
    await state.broadcast_state()
    return {"channel_id": channel_id, "language": norm_lang}


@app.post("/api/slots/{channel_id}/resync")
async def api_resync_slot(channel_id: str):
    ok = await state.supervisor.resync_live_edge(channel_id)
    if channel_id in state.tiles:
        state.tiles[channel_id].latency.last_sync_utc = utc_now_iso()
        # Note: Do NOT fabricate client_buffer_lag_s = 0.0; wait for real browser playback report!
    await state.broadcast_state()
    return {"channel_id": channel_id, "resync_sent": ok}


@app.post("/api/latency/sync_all")
async def api_sync_all_latency():
    synced = []
    for cid in list(state.supervisor.slots.keys()):
        if await state.supervisor.resync_live_edge(cid):
            synced.append(cid)
            if cid in state.tiles:
                state.tiles[cid].latency.last_sync_utc = utc_now_iso()
    await state.broadcast_payload({"type": "sync_all_client_video"})
    await state.broadcast_state()
    return {"synced_channels": synced}


@app.post("/api/slots/{channel_id}/client_lag")
async def api_report_client_lag(channel_id: str, buffer_lag_s: float = Query(..., ge=0.0, le=300.0)):
    tile = state.tiles.get(channel_id)
    if not tile:
        raise HTTPException(404, "Channel not found")
    tile.latency.client_buffer_lag_s = round(max(0.0, buffer_lag_s), 2)
    if tile.latency.upstream_lag_s is not None:
        tot = round(tile.latency.upstream_lag_s + tile.latency.client_buffer_lag_s, 2)
        tile.latency.total_lag_s = tot
        tile.latency.state = (
            "lagging" if tot >= state.settings.latency_alert_s else ("warn" if tot >= state.settings.latency_warn_s else "live")
        )
    else:
        tile.latency.total_lag_s = None
        tile.latency.state = "unknown"
    return tile.latency.model_dump()


@app.post("/api/slots/{channel_id}/restart")
async def api_restart_slot(channel_id: str):
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    state._bump_tile_revision(channel_id)
    state.fusion.clear_channel_context(channel_id)
    state._latest_ocr.pop(channel_id, None)
    state._last_worker_ocr_ts.pop(channel_id, None)
    state._manual_ocr_watermark.pop(channel_id, None)
    state._pts_ring.pop(channel_id, None)
    state.ocr.debouncer.clear(channel_id)
    state._last_tick_ts.pop(channel_id, None)
    state._active_screen_conflict.pop(channel_id, None)
    if channel_id in state.streams:
        state.streams[channel_id].reset()
    ok = await state.supervisor.reset_circuit_and_restart(channel_id)
    await state.broadcast_state()
    return {"channel_id": channel_id, "restarted": ok}


@app.put("/api/slots/{channel_id}/roi")
async def api_update_roi(channel_id: str, roi: ROIConfig):
    if channel_id not in state.tiles:
        raise HTTPException(404, "Channel not found")
    ov = state._upsert_override(
        channel_id,
        webcam_roi=roi.webcam_roi,
        dom_roi=roi.dom_roi,
        clear_webcam_roi=roi.clear_webcam_roi,
        clear_dom_roi=roi.clear_dom_roi,
    )
    await state.supervisor.update_roi(channel_id, ov["webcam_roi"], ov["dom_roi"])
    await state.broadcast_state()
    return {"ok": True, "webcam_roi": ov["webcam_roi"], "dom_roi": ov["dom_roi"]}


@app.post("/api/slots/{channel_id}/manual_override")
async def api_manual_override_slot(channel_id: str, req: ManualLiveOverride):
    """Operator 1-click live manual override for misread direction, instrument, or conflict resolution (H03 + H04 + H07)."""
    tile = state.tiles.get(channel_id)
    if not tile:
        raise HTTPException(404, "Channel not found")

    # H03 + H07: Bump state revision & watermark last seen OCR sample so cached worker OCR / in-flight VLM cannot undo override!
    state._bump_tile_revision(channel_id)
    state._manual_ocr_watermark[channel_id] = state._last_worker_ocr_ts.get(channel_id)
    state.ocr.debouncer.clear(channel_id)
    state._latest_ocr.pop(channel_id, None)

    prev_status = tile.status
    prev_dir = tile.direction
    if req.instrument:
        canon, raw, _ = state.fusion.normalizer.detect_from_text(req.instrument)
        tile.instrument = canon or req.instrument.strip().upper()
        tile.raw_contract = raw or req.instrument.strip().upper()

    if req.clear_conflicts:
        tile.conflicts = []
        state._active_screen_conflict[channel_id] = False
        state.fusion.clear_channel_context(channel_id)

    inst_key = tile.instrument if tile.instrument not in ("—", "！", "") else None
    existing_pos = tile.positions.get(inst_key) if inst_key else None
    open_tid = existing_pos.get("trade_id") if existing_pos else None
    open_db_rows = state.store.get_open_trades_for_channel(
        channel_id, trader_name=tile.active_host_name, instrument=inst_key
    )
    if open_tid is None and len(open_db_rows) == 1:
        open_tid = open_db_rows[0]["id"]
    prev_open_dir = (
        existing_pos.get("direction")
        if existing_pos
        else (open_db_rows[0]["direction"] if len(open_db_rows) == 1 else (prev_dir if prev_status == "IN_TRADE" else None))
    )
    has_existing_open = bool(existing_pos is not None or open_db_rows or prev_status == "IN_TRADE")

    note = f"[手動覆核] {req.note}" if req.note else "[手動覆核]"
    if req.direction == "FLAT":
        if has_existing_open:
            state.store.close_open_trade_for_channel(
                channel_id=channel_id,
                outcome="！",
                pnl_usd=None,
                evidence_append=note,
                instrument=inst_key or tile.instrument,
                trader_name=tile.active_host_name,
                trade_id=open_tid,
            )
        tile.status = "WATCHING" if (tile.is_live or tile.is_replay_test) else "OFFLINE"
        tile.status_light = "yellow" if (tile.is_live or tile.is_replay_test) else "grey"
        tile.direction = "FLAT"
        tile.direction_bias = "FLAT"
        tile.position_size = "FLAT"
        tile.in_trade_while_red = False
        tile.evidence_source = "manual"
        # H03: Shared clear path removes position entry, prices, and entry timestamp cleanly!
        state._clear_active_position_fields(tile, clear_all_positions=(inst_key is None), instrument=inst_key)
    else:
        same_open_dir = has_existing_open and prev_open_dir == req.direction
        if has_existing_open and prev_open_dir in ("LONG", "SHORT") and prev_open_dir != req.direction:
            state.store.close_open_trade_for_channel(
                channel_id=channel_id,
                outcome="！",
                pnl_usd=None,
                evidence_append=f"{note} 反手",
                instrument=inst_key or tile.instrument,
                trader_name=tile.active_host_name,
                trade_id=open_tid,
            )
            state._clear_active_position_fields(tile, clear_all_positions=False, instrument=inst_key)
            existing_pos = None
            open_tid = None

        tile.status = "IN_TRADE"
        tile.status_light = "green"
        tile.direction = req.direction
        tile.direction_bias = req.direction
        tile.position_size = req.position_size or (
            existing_pos.get("size") if existing_pos and existing_pos.get("size") not in (None, "FLAT", "！") else (tile.position_size if tile.position_size not in ("FLAT", "！") else "—")
        )
        tile.evidence_source = "manual"

        # H04: Confirming existing open direction resolves conflict WITHOUT creating a duplicate OPEN trade!
        if not same_open_dir:
            tile.entry_time_utc = utc_now_iso()
            tile.entry_price = None
            tile.stop_loss = None
            tile.take_profit = None
            rec = state.store.open_observed_trade(
                channel_id=channel_id,
                trader_name=tile.active_host_name,
                instrument=tile.instrument,
                direction=req.direction,
                position_size=tile.position_size,
                congruence_at_entry=tile.congruence.score,
                evidence=note,
                source_kind=tile.source_kind,
            )
            open_tid = rec["id"]
        else:
            if existing_pos:
                tile.entry_price = existing_pos.get("entry_price")
                tile.stop_loss = existing_pos.get("stop_loss")
                tile.take_profit = existing_pos.get("take_profit")
                tile.entry_time_utc = existing_pos.get("entry_time_utc") or tile.entry_time_utc
            if open_tid:
                state.store.update_open_trade_levels(open_tid, position_size=tile.position_size)

        if inst_key:
            tile.positions[inst_key] = {
                "trade_id": open_tid,
                "direction": tile.direction,
                "size": tile.position_size,
                "raw_contract": tile.raw_contract,
                "entry_price": tile.entry_price,
                "stop_loss": tile.stop_loss,
                "take_profit": tile.take_profit,
                "entry_time_utc": tile.entry_time_utc,
            }

    tile.last_updated_utc = utc_now_iso()
    await state.broadcast_state()
    return {"ok": True, "tile": tile.model_dump()}


@app.post("/api/slots/{channel_id}/cam_kind")
async def api_set_slot_cam_kind(channel_id: str, request: Request):
    tile = state.tiles.get(channel_id)
    if not tile:
        raise HTTPException(404, "Channel not found")
    body = await request.json()
    raw = str(body.get("cam_kind") or "auto")
    if raw == "auto":
        tile.cam_kind_override = None
    elif raw in ("human_real", "avatar_2d_vtuber", "static_logo", "no_cam"):
        tile.cam_kind_override = raw  # type: ignore[assignment]
        tile.cam_kind = raw  # type: ignore[assignment]
    else:
        raise HTTPException(400, "Invalid cam_kind")
    await state.supervisor.set_cam_kind(channel_id, tile.cam_kind_override)
    await state.broadcast_state()
    return {"ok": True, "cam_kind": tile.cam_kind, "cam_kind_override": tile.cam_kind_override}


def _infer_platform_and_name(url: str) -> tuple[str, str]:
    """Infer platform (`youtube`/`twitch`/`kick`/`x`/`custom`) and clean default channel name from a stream URL."""
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower().split(":", 1)[0]
    path_parts = [p for p in (parsed.path or "").split("/") if p]
    if "youtube.com" in host or "youtu.be" in host:
        plat = "youtube"
        name = ""
        for p in path_parts:
            if p.startswith("@"):
                name = p[1:]
                break
        if not name and path_parts:
            name = path_parts[-1] if path_parts[-1].lower() not in ("live", "watch", "streams") else (path_parts[-2] if len(path_parts) >= 2 else "YouTube Live")
        if not name or name.lower() == "watch":
            qs = dict(kv.split("=", 1) for kv in (parsed.query or "").split("&") if "=" in kv)
            name = f"YouTube ({qs.get('v', 'Live')[:11]})"
        return plat, name[:48]
    if "twitch.tv" in host:
        slug = path_parts[0] if path_parts else "Twitch Live"
        return "twitch", slug[:48]
    if "kick.com" in host:
        slug = path_parts[0] if path_parts else "Kick Live"
        return "kick", slug[:48]
    if is_x_url(url):
        kind, ident = classify_x_url(url)
        if kind == "status" and len(path_parts) >= 1 and path_parts[0].lower() != "i":
            return "x", f"@{path_parts[0].lstrip('@')}"[:48]
        if kind == "broadcast" and ident:
            return "x", f"X Live ({ident[:8]})"[:48]
        if kind == "profile" and ident:
            return "x", f"@{ident}"[:48]
        return "x", "X Live"
    fallback = (path_parts[-1] if path_parts else host) or "Custom Stream"
    return "custom", fallback[:48]


def parse_channels_text(raw_text: str) -> list[dict[str, Any]]:
    """
    Parse plain-text / CSV / multi-line pasted livestream links into CustomChannelCreate payloads.
    Supported line formats (ignoring blank lines & `#` comments):
      - `https://www.youtube.com/@Handle/live`
      - `Desk Name | https://www.twitch.tv/handle`
      - `Desk Name | https://www.youtube.com/watch?v=... | NQ`
      - `Desk Name, https://kick.com/handle, ES, en`
    """
    out: list[dict[str, Any]] = []
    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        # Support `|`, `\t`, or `,` delimiters (never split inside URLs!)
        parts: list[str]
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
        elif "\t" in line:
            parts = [p.strip() for p in line.split("\t")]
        elif "," in line and ("http://" in line or "https://" in line):
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = [line]

        url_idx = next((i for i, p in enumerate(parts) if p.lower().startswith(("http://", "https://"))), -1)
        if url_idx < 0:
            # Also try extracting bare URL embedded in a text line (e.g. "My Desk https://...")
            m = re.search(r"https?://\S+", line)
            if not m:
                continue
            url = m.group(0).rstrip(".,;)")
            prefix = line[: m.start()].strip(" -:|,")
            plat, inferred = _infer_platform_and_name(url)
            out.append({
                "name": prefix[:48] or inferred,
                "url": url,
                "platform": plat,
                "language": "en",
                "default_instruments": [],
            })
            continue

        url = parts[url_idx].strip()
        plat, inferred = _infer_platform_and_name(url)
        name = (parts[0] if url_idx > 0 and parts[0] else inferred)[:48]
        inst: str | None = None
        inst_set = False
        lang = "en"
        for extra in parts[url_idx + 1 :]:
            tok = extra.strip()
            if not tok:
                continue
            low = tok.lower()
            # Never confuse uppercase futures ticker `ES` (S&P 500) with Spanish language code `es`!
            if low in ("en", "auto", "zh", "zh-tw", "zh-hk", "zh-cn", "yue"):
                lang = normalize_channel_language(low)
            elif low in ("es", "pt") and (tok == low or inst_set):
                lang = normalize_channel_language(low)
            elif low in ("youtube", "twitch", "kick", "x", "twitter", "custom"):
                plat = "x" if low == "twitter" else low
            elif len(tok) <= 14 and tok.replace("/", "").replace(".", "").replace("-", "").replace("$", "").isalnum():
                inst = tok.lstrip("$").upper()
                inst_set = True
        out.append({
            "name": name,
            "url": url,
            "platform": plat,
            "language": lang,
            "default_instruments": [inst] if inst else [],
        })
    return out


@app.get("/api/channels/export")
async def api_export_channels():
    """Export user's custom channels as clean portable JSON for sharing/backup."""
    items = []
    for ch in state.store.list_custom_channels():
        mirrors = ch.get("mirrors") or []
        m0 = mirrors[0] if mirrors else {}
        cid = str(ch.get("id") or "")
        tile = state.tiles.get(cid)
        items.append({
            "name": ch.get("name", ""),
            "url": m0.get("url") or m0.get("channel_url") or "",
            "platform": m0.get("platform") or "youtube",
            "subscribers": int(ch.get("subscribers") or 0),
            "language": (tile.language if tile else ch.get("language")) or "en",
            "market_profile": (tile.market_profile if tile else ch.get("market_profile")) or "auto",
            "prop_firms": ch.get("prop_firms") or [],
            "default_instruments": ch.get("default_instruments") or [],
        })
    return {"version": "3.2", "channels": items}


@app.get("/api/channels/export.txt")
async def api_export_channels_txt():
    """Export user's custom channels as clean human-readable plain text (`Name | URL | Instrument | Language`)."""
    lines = [
        f"# PropPulse Live Terminal — Channels List Backup ({utc_now_iso()[:10]})",
        "# Format: Name | URL | Instrument | Language",
    ]
    for ch in state.store.list_custom_channels():
        mirrors = ch.get("mirrors") or []
        m0 = mirrors[0] if mirrors else {}
        url = (m0.get("url") or m0.get("channel_url") or "").strip()
        if not url:
            continue
        name = str(ch.get("name") or "").replace("|", " ").strip()
        def_insts = ch.get("default_instruments") or []
        inst = str(def_insts[0]).strip() if def_insts else ""
        tile = state.tiles.get(str(ch.get("id") or ""))
        lang = str((tile.language if tile else ch.get("language")) or "en").strip()
        lines.append(f"{name} | {url} | {inst} | {lang}" if inst else f"{name} | {url} | {lang}")
    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="proppulse-channels-{utc_now_iso()[:10]}.txt"'},
    )


@app.post("/api/channels/import_text")
async def api_import_channels_text(request: Request):
    """Bulk-import channels from plain text (.txt / .csv / multi-line pasted URLs)."""
    body = await request.json()
    raw_text = str(body.get("text") or "")
    parsed_items = parse_channels_text(raw_text)
    if not parsed_items:
        raise HTTPException(400, "No valid http/https livestream URLs found in text")
    added = []
    skipped = 0
    existing_urls = {
        (m.get("url") or m.get("channel_url") or "").strip().lower()
        for ch in state.store.list_custom_channels()
        for m in (ch.get("mirrors") or [])
    }
    for item in parsed_items[:60]:
        try:
            req = CustomChannelCreate(**item)
        except Exception:
            skipped += 1
            continue
        if req.url.strip().lower() in existing_urls:
            skipped += 1
            continue
        existing_urls.add(req.url.strip().lower())
        try:
            ch = await api_add_custom_channel(req)
        except HTTPException:
            skipped += 1
            continue
        added.append(ch["id"])
    return {"ok": True, "imported": len(added), "skipped": skipped, "channel_ids": added}


@app.get("/api/backup/export")
async def api_export_full_backup():
    """Export complete portable workspace backup (channels + pin/ROI overrides + sanitized settings; NEVER exports API keys!)."""
    ch_payload = await api_export_channels()
    sanitized = state.sanitized_settings_dict()
    if isinstance(sanitized.get("ai"), dict):
        sanitized["ai"]["api_key"] = ""
        sanitized["ai"]["has_api_key"] = False
    return {
        "version": "3.1",
        "kind": "proppulse_workspace_backup",
        "exported_utc": utc_now_iso(),
        "channels": ch_payload["channels"],
        "overrides": state.store.get_channel_overrides(),
        "settings": sanitized,
    }


@app.post("/api/backup/restore")
async def api_restore_full_backup(request: Request):
    """Restore workspace backup JSON (channels + pin/ROI overrides + non-secret settings; preserves local API key)."""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Invalid backup JSON object")
    imported_channels = 0
    skipped_channels = 0
    raw_channels = body.get("channels")
    if isinstance(raw_channels, list) and raw_channels:
        existing_urls = {
            (m.get("url") or m.get("channel_url") or "").strip().lower()
            for ch in state.store.list_custom_channels()
            for m in (ch.get("mirrors") or [])
        }
        for item in raw_channels[:60]:
            try:
                req = CustomChannelCreate(**item)
            except Exception:
                skipped_channels += 1
                continue
            if req.url.strip().lower() in existing_urls:
                skipped_channels += 1
                continue
            existing_urls.add(req.url.strip().lower())
            try:
                await api_add_custom_channel(req)
            except HTTPException:
                skipped_channels += 1
                continue
            imported_channels += 1

    restored_overrides = 0
    raw_overrides = body.get("overrides")
    if isinstance(raw_overrides, dict):
        for cid, ov in raw_overrides.items():
            if not isinstance(ov, dict):
                continue
            state._upsert_override(
                str(cid),
                pinned=ov.get("pinned"),
                enabled=ov.get("enabled"),
                webcam_roi=ov.get("webcam_roi"),
                dom_roi=ov.get("dom_roi"),
                asr_enabled=ov.get("asr_enabled"),
                ocr_enabled=ov.get("ocr_enabled"),
                clear_asr_override=("asr_enabled" in ov and ov.get("asr_enabled") is None),
                clear_ocr_override=("ocr_enabled" in ov and ov.get("ocr_enabled") is None),
                language_override=normalize_channel_language(ov.get("language_override")) if ov.get("language_override") else None,
                clear_language_override=("language_override" in ov and ov.get("language_override") is None),
            )
            restored_overrides += 1

    restored_settings = False
    raw_settings = body.get("settings")
    if isinstance(raw_settings, dict):
        merged = {**state.settings.model_dump(), **raw_settings}
        merged["locale_initialized"] = True
        if isinstance(raw_settings.get("ai"), dict):
            ai_merged = {**state.settings.ai.model_dump(), **raw_settings["ai"]}
            # Always keep local secret key if backup had blank/masked key
            if not ai_merged.get("api_key") or is_masked_api_key(ai_merged.get("api_key")):
                ai_merged["api_key"] = state.settings.ai.api_key if ai_merged.get("provider") == state.settings.ai.provider else ""
            merged["ai"] = ai_merged
        new_s = UserSettings(**merged)
        old_model = state.settings.whisper_model
        old_engine = state.settings.asr_engine
        old_ram_cap = state.settings.ram_cap_gb
        old_ram_unlimited = state.settings.ram_unlimited
        old_custom_syms = [c.model_dump() for c in state.settings.custom_symbols]
        state.settings = state.store.save_settings(new_s)
        new_custom_syms = [c.model_dump() for c in new_s.custom_symbols]
        if new_custom_syms != old_custom_syms:
            state.registry.set_custom_symbols(new_custom_syms)
        if new_s.whisper_model != old_model or new_s.asr_engine != old_engine:
            state.asr.configure(model_name=new_s.whisper_model, engine=new_s.asr_engine)
        if new_s.ram_cap_gb != old_ram_cap or new_s.ram_unlimited != old_ram_unlimited:
            await state.supervisor.broadcast_ram_policy(
                relieve_cap_shed=(new_s.ram_unlimited and not old_ram_unlimited)
                or (new_s.ram_cap_gb > old_ram_cap)
            )
        state.sync_ai_warmup_state(auto_start=True)
        restored_settings = True

    if restored_overrides:
        state._init_tiles_from_catalog()
    await state.sync_workers_to_visible()
    await state.broadcast_state()
    return {
        "ok": True,
        "imported_channels": imported_channels,
        "skipped_channels": skipped_channels,
        "restored_overrides": restored_overrides,
        "restored_settings": restored_settings,
    }


@app.post("/api/channels/import")
async def api_import_channels(request: Request):
    """Bulk-import user-provided channel list JSON cleanly (strict http/https URL validation)."""
    body = await request.json()
    raw_list = body.get("channels") if isinstance(body, dict) else body
    if not isinstance(raw_list, list):
        raise HTTPException(400, "Expected {'channels': [...]}")
    added = []
    skipped = 0
    existing_urls = {
        (m.get("url") or m.get("channel_url") or "").strip().lower()
        for ch in state.store.list_custom_channels()
        for m in (ch.get("mirrors") or [])
    }
    for item in raw_list[:60]:
        try:
            req = CustomChannelCreate(**item)
        except Exception:
            skipped += 1
            continue
        if req.url.strip().lower() in existing_urls:
            skipped += 1
            continue
        existing_urls.add(req.url.strip().lower())
        try:
            ch = await api_add_custom_channel(req)
        except HTTPException:
            skipped += 1
            continue
        added.append(ch["id"])
    return {"ok": True, "imported": len(added), "skipped": skipped, "channel_ids": added}


@app.get("/api/oracle")
async def api_oracle_leaderboard(
    scope: str = Query("session"),
    source: str = Query("live"),
    limit: int = Query(80, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    return state.store.get_oracle_leaderboard(scope=scope, source_filter=source, limit=limit, offset=offset)


@app.post("/api/oracle/predictions/{pred_id}/resolve")
async def api_resolve_prediction(pred_id: str, request: Request):
    body = await request.json()
    outcome = str(body.get("outcome") or "").upper()
    if outcome not in ("HIT", "MISS", "FLAT", "！"):
        raise HTTPException(400, "outcome must be HIT, MISS, FLAT, or ！")
    state.store.update_prediction_grade(pred_id, outcome, None, None, None, horizon_label="manual", manual_override=True)
    scope = str(body.get("scope") or "session")
    source = str(body.get("source") or "live")
    return {"ok": True, "oracle": state.store.get_oracle_leaderboard(scope=scope, source_filter=source)}


async def _probe_new_custom_channel(platform: str, url: str, name: str) -> dict[str, Any] | None:
    """Fast live-status check for newly added YouTube/Twitch/Kick/X channels so offline/404 URLs don't crash-loop."""
    if state.offline or platform not in ("youtube", "twitch", "kick", "x"):
        return None
    try:
        if platform == "x":
            return await asyncio.wait_for(
                probe_x_live(url, cookies_from_browser=state.settings.cookies_from_browser, timeout_s=10.0),
                timeout=11.0,
            )
        client = _get_shared_client()
        if platform == "youtube":
            coro = probe_youtube_live(client, url)
        elif platform == "twitch":
            coro = probe_twitch_live(client, name, url)
        else:
            coro = probe_kick_live(client, name, url)
        return await asyncio.wait_for(coro, timeout=4.5)
    except Exception:
        return None


@app.post("/api/channels/custom")
async def api_add_custom_channel(req: CustomChannelCreate):
    eff_platform = "x" if (is_x_url(req.url) and req.platform != "custom") else req.platform
    if eff_platform == "x":
        x_kind, _ = classify_x_url(req.url)
        if x_kind == "spaces":
            raise HTTPException(
                400,
                "目前 X.com 僅支援視訊直播（x.com/i/broadcasts/... 或直播貼文 x.com/<user>/status/...），暫不支援純語音 X Spaces。",
            )
        if x_kind == "profile":
            raise HTTPException(
                400,
                "X.com 請貼上實際直播網址（x.com/i/broadcasts/... 或直播貼文 x.com/<user>/status/...），而非帳戶主頁。",
            )
        if x_kind not in ("broadcast", "status"):
            raise HTTPException(
                400,
                "無效的 X.com 直播連結，請貼上 x.com/i/broadcasts/... 或 x.com/<user>/status/... 網址。",
            )

    norm_req_url = req.url.strip().rstrip("/").lower()
    for existing in state.store.list_custom_channels():
        for m in existing.get("mirrors") or []:
            ex_u = str(m.get("url") or m.get("channel_url") or "").strip().rstrip("/").lower()
            if ex_u and ex_u == norm_req_url:
                raise HTTPException(409, "此直播連結已存在於頻道清單中，請勿重複新增。")

    cid = f"ch_custom_{uuid.uuid4().hex[:8]}"
    ch = {
        "id": cid,
        "name": req.name,
        "display_name": req.name,
        "is_shared_network": False,
        "is_official": False,
        "subscribers": req.subscribers,
        "size_tier": "medium" if req.subscribers >= 30_000 else "compact",
        "language": req.language,
        "market_profile": req.market_profile,
        "prop_firms": req.prop_firms,
        "mirrors": [{"platform": eff_platform, "url": req.url, "channel_url": req.url, "handle": req.name, "latency_rank": 1}],
        "host_trader_ids": [],
        "default_instruments": req.default_instruments,
        "enabled": True,
        "pinned": True,
    }
    probe = await _probe_new_custom_channel(eff_platform, req.url, req.name)
    is_live = True
    is_upcoming = False
    live_title: str | None = None
    viewer_count: int | None = None
    stream_url = req.url
    stream_start_utc: str | None = None
    if state.offline and eff_platform in ("youtube", "twitch", "kick", "x"):
        is_live = False
    elif isinstance(probe, dict):
        if probe.get("is_live"):
            is_live = True
            stream_url = str(probe.get("url") or req.url)
            live_title = probe.get("title") or None
            if probe.get("viewer_count") is not None:
                try:
                    viewer_count = int(probe["viewer_count"])
                except Exception:
                    viewer_count = None
            stream_start_utc = probe.get("start_timestamp_utc")
        else:
            err_lc = str(probe.get("error") or "").lower()
            bot_with_cookies = (
                eff_platform in ("youtube", "x")
                and bool(state.settings.cookies_from_browser)
                and any(tok in err_lc for tok in ("bot", "consent", "sign in", "login_required"))
            )
            if bot_with_cookies:
                is_live = True
            else:
                is_live = False
                is_upcoming = bool(probe.get("is_upcoming"))
                live_title = probe.get("title") or None
                stream_start_utc = probe.get("start_timestamp_utc")

    state.store.add_custom_channel(ch)
    state._upsert_override(cid, pinned=True, enabled=True)
    init_inst = (req.default_instruments or ["—"])[0]
    init_ac = (
        state.registry.get_asset_class(init_inst)
        if init_inst not in ("—", "！", "")
        else map_profile_to_asset_class(req.market_profile)
    )
    # Custom live URLs are real `live` channels — NEVER mislabeled as `is_replay_test=True`!
    async with state._sync_lock:
        state.tiles[cid] = TileState(
            channel_id=cid,
            channel_name=req.name,
            active_host_name=req.name,
            subscribers=req.subscribers,
            pinned=True,
            is_live=is_live,
            is_upcoming=is_upcoming,
            is_replay_test=False,
            source_kind="live" if is_live else "unknown",
            active_platform=eff_platform,
            platforms=[eff_platform],
            active_stream_url=stream_url if is_live else req.url,
            live_title=live_title,
            viewer_count=viewer_count,
            stream_start_utc=stream_start_utc,
            language=req.language,
            prop_firms=req.prop_firms,
            instrument=init_inst,
            asset_class=init_ac,
            market_profile=req.market_profile,
            status="WATCHING" if is_live else "OFFLINE",
            status_light="yellow" if is_live else "grey",
        )
        state.streams.setdefault(cid, ChannelFMP4Buffer())
        await state._sync_workers_locked()
    await state.broadcast_state()
    return ch


@app.delete("/api/channels/custom/{channel_id}")
async def api_delete_custom_channel(channel_id: str):
    if not channel_id.startswith("ch_custom_"):
        raise HTTPException(400, "Only custom channels can be deleted")
    deleted = state.store.delete_custom_channel(channel_id)
    if not deleted and channel_id not in state.tiles:
        raise HTTPException(404, "Custom channel not found")
    async with state._sync_lock:
        await state.supervisor.stop_slot(channel_id)
        state.tiles.pop(channel_id, None)
        state.streams.pop(channel_id, None)
        state._overrides_cache.pop(channel_id, None)
        state.fusion.clear_channel_context(channel_id)
    await state.broadcast_state()
    return {"ok": True, "deleted": channel_id}


# ---- Unified Speech Feed & Session Scorecard ----
@app.get("/api/speech_feed")
async def api_speech_feed(
    limit: int = Query(150, ge=1, le=500),
    channel_id: str | None = None,
    instrument: str | None = None,
    trade_only: bool = False,
    conflicts_only: bool = False,
):
    return {
        "items": state.store.get_utterances(
            limit=limit,
            channel_id=channel_id,
            instrument=instrument,
            trade_only=trade_only,
            conflicts_only=conflicts_only,
        )
    }


@app.get("/api/scorecard")
async def api_scorecard(
    scope: str = Query("session", pattern="^(session|all)$"),
    source_filter: str = Query("live", pattern="^(live|replay|synthetic|unknown|all)$"),
    trades_limit: int = Query(100, ge=10, le=200),
    trades_offset: int = Query(0, ge=0),
):
    return state.store.get_scorecard(
        scope=scope,
        source_filter=source_filter,
        trades_limit=trades_limit,
        trades_offset=trades_offset,
    )


@app.post("/api/scorecard/trade/{trade_id}/resolve")
async def api_resolve_trade(
    trade_id: str,
    body: ManualTradeResolution,
    scope: str | None = Query(None, pattern="^(session|all)$"),
    source_filter: str | None = Query(None, pattern="^(live|replay|synthetic|unknown|all)$"),
):
    ok = state.store.resolve_trade_manually(
        trade_id,
        body.outcome,
        body.pnl_usd,
        body.note,
        clear_pnl=body.clear_pnl,
    )
    if not ok:
        raise HTTPException(404, "Trade not found")
    eff_scope = scope or body.scope or "session"
    eff_source = source_filter or body.source_filter or "live"
    await state.broadcast_state()
    return {"ok": True, "scorecard": state.store.get_scorecard(eff_scope, source_filter=eff_source)}


@app.post("/api/scorecard/reset")
async def api_reset_scorecard(
    source_filter: str = Query("live", pattern="^(live|replay|synthetic|unknown|all)$"),
):
    state.store.reset_current_session_stats(source_filter=source_filter)
    for t in list(state.tiles.values()):
        if source_filter == "all" or t.source_kind == source_filter:
            t.conflicts = []
            t.in_trade_while_red = False
            if t.status == "RED_DAY":
                t.status = "WATCHING" if (t.is_live or t.is_replay_test) else "OFFLINE"
                t.status_light = "yellow" if (t.is_live or t.is_replay_test) else "grey"
    await state.broadcast_state()
    return {"ok": True, "scorecard": state.store.get_scorecard("session", source_filter=source_filter)}


# ---- Off-Hours Live Demo / Test Harness ----
@app.post("/api/demo/start")
async def api_demo_start(count: int = Query(8, ge=1, le=12)):
    return await state.start_demo_mode(count=count)


@app.post("/api/demo/start_real_replays")
async def api_demo_start_real_replays(request: Request):
    body = await request.json()
    return await state.start_real_replay_showcase(body.get("mappings") or [])


@app.post("/api/demo/stop")
async def api_demo_stop():
    return await state.stop_demo_mode()


# ---- Internal Worker Ingest Endpoints (Localhost + per-launch secret token required) ----
@app.post("/internal/stream/{channel_id}/fmp4")
async def internal_push_fmp4(channel_id: str, request: Request):
    _require_internal(request)
    if channel_id not in state.tiles:
        raise HTTPException(404, "Unknown channel")
    buf = state.streams.setdefault(channel_id, ChannelFMP4Buffer())
    buf.reset()
    epoch = buf.stream_epoch
    try:
        async for chunk in request.stream():
            if buf.stream_epoch != epoch or state.streams.get(channel_id) is not buf:
                break  # A restart or channel removal superseded this upload.
            if chunk:
                buf.feed(chunk)
    except ClientDisconnect:
        return {"ok": True, "disconnected": True}
    return {"ok": True}


@app.post("/internal/stream/{channel_id}/snapshot")
async def internal_push_snapshot(channel_id: str, request: Request):
    _require_internal(request)
    if channel_id not in state.tiles:
        raise HTTPException(404, "Unknown channel")
    raw = await _read_bounded_body(request, MAX_SNAPSHOT_BYTES)
    buf = state.streams.setdefault(channel_id, ChannelFMP4Buffer())
    buf.latest_snapshot_jpg = raw
    buf.snapshot_seq += 1
    return {"ok": True}


@app.post("/internal/ocr/inspect")
async def internal_ocr_inspect(
    request: Request,
    dom_roi_json: str | None = Query(None),
    channel_id: str | None = Query(None),
):
    """Shared single-instance cross-platform Screen OCR with 6-platform parsers & 2-of-3 debounce."""
    _require_internal(request)
    if not state.is_module_active(channel_id, "ocr"):
        return {"skipped": "ocr_paused"}
    import cv2
    import numpy as np

    raw = await _read_bounded_body(request, MAX_OCR_BYTES)
    if not raw:
        return {}
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return {}
    try:
        dom_roi = json.loads(dom_roi_json) if dom_roi_json else None
    except Exception:
        dom_roi = None
    channel_lang = (state.tiles[channel_id].language if channel_id and channel_id in state.tiles else "en") or "en"
    return await asyncio.to_thread(state.ocr.inspect_screen, bgr, dom_roi, channel_id, channel_lang)


@app.post("/internal/asr/chunk")
async def internal_asr_chunk(
    request: Request,
    channel_id: str = Query(...),
    language: str = Query("en"),
    pts_ms: int = Query(0),
    duration_s: float = Query(0.0),
    voice_stress_pct: float = Query(0.0),
    speaker_match: str = Query("uncalibrated"),
    speaker_cluster_id: int = Query(0),
    vp: str | None = Query(None),
):
    _require_internal(request)
    if channel_id not in state.tiles:
        raise HTTPException(404, "Unknown channel")
    if not state.is_module_active(channel_id, "asr"):
        return {"text": "", "language": language, "confidence": 0.0, "ms": 0, "skipped": "asr_paused"}
    pcm = await _read_bounded_body(request, MAX_ASR_BYTES)
    eff_dur = duration_s if duration_s > 0.1 else round(len(pcm) / (16000.0 * 2.0), 2)
    vp_vec: np.ndarray | None = None
    if vp:
        try:
            vals = [float(x) for x in vp.split(",") if x]
            if 8 <= len(vals) <= 32:
                vp_vec = np.array(vals, dtype=np.float32)
        except Exception:
            vp_vec = None
    tile_obj = state.tiles.get(channel_id)
    ch_insts = [tile_obj.instrument] if (tile_obj and tile_obj.instrument not in ("—", "！", "")) else []
    prompt_override = state.registry.build_whisper_prompt(
        language=language,
        market_profile=(tile_obj.market_profile if tile_obj else "auto"),
        channel_instruments=ch_insts,
    )
    res = await state.asr.transcribe_pcm16(pcm, language_hint=language, prompt_override=prompt_override)
    text = (res.get("text") or "").strip()
    if text:
        await state.process_transcript(
            channel_id=channel_id,
            text=text,
            language=res.get("language", language),
            pts_ms=pts_ms,
            voice_stress_pct=voice_stress_pct,
            asr_confidence=res.get("confidence"),
            speaker_match=speaker_match,
            speaker_cluster_id=speaker_cluster_id,
            voiceprint=vp_vec,
            duration_s=eff_dur,
        )
    return res


# ---- Public Low-Latency Video Relay for Browser MSE `<video>` ----
@app.get("/api/stream/{channel_id}/fmp4")
async def api_stream_fmp4(channel_id: str):
    buf = state.streams.get(channel_id)
    if not buf:
        raise HTTPException(404, "Stream buffer not found")

    async def gen():
        try:
            await asyncio.wait_for(buf._init_event.wait(), timeout=8.0)
        except asyncio.TimeoutError:
            return
        if not buf.init_segment:
            return
        sent_ver = buf.init_version
        init_seg = buf.init_segment
        gop_snap = buf.get_gop_snapshot()
        q = buf.subscribe()
        try:
            yield init_seg
            for gf in gop_snap:
                yield gf
            while True:
                try:
                    frag_ver, frag = await asyncio.wait_for(q.get(), timeout=15.0)
                    if frag_ver != sent_ver:
                        if frag_ver != buf.init_version or not buf.init_segment:
                            continue
                        yield buf.init_segment
                        sent_ver = frag_ver
                    yield frag
                except asyncio.TimeoutError:
                    break
        finally:
            buf.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="video/mp4",
        headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/stream/{channel_id}/snapshot.jpg")
async def api_stream_snapshot(channel_id: str):
    buf = state.streams.get(channel_id)
    if not buf or not buf.latest_snapshot_jpg:
        return Response(status_code=204)
    return Response(content=buf.latest_snapshot_jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---- Binary WebSocket fMP4 Video Relay (Bypasses browser 6-socket HTTP/1.1 limit for all 12 tiles!) ----
@app.websocket("/ws/stream/{channel_id}/fmp4")
async def ws_stream_fmp4(ws: WebSocket, channel_id: str):
    if not _is_allowed_ws_origin(ws):
        await ws.close(code=4403)
        return
    if channel_id not in state.tiles and channel_id not in state.streams:
        await ws.close(code=4404)
        return
    await ws.accept()
    buf = state.streams.setdefault(channel_id, ChannelFMP4Buffer())

    async def wait_for_disconnect() -> None:
        while (await ws.receive())["type"] != "websocket.disconnect":
            pass

    # A stopped stream may never send another fragment to reveal a disconnected viewer.
    tasks = (asyncio.create_task(_send_fmp4(ws, buf)), asyncio.create_task(wait_for_disconnect()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _send_fmp4(ws: WebSocket, buf: ChannelFMP4Buffer) -> None:
    async def write(operation: Awaitable[None]) -> None:
        # A viewer can leave before the receive task observes the disconnect.
        try:
            await operation
        except (RuntimeError, OSError, ConnectionClosed) as exc:
            raise WebSocketDisconnect(code=1006) from exc

    q: asyncio.Queue[tuple[int, bytes]] | None = None
    try:
        # Wait cleanly for valid ftyp+moov init segment before sending ANY moof+mdat fragments!
        while not buf.init_segment:
            try:
                await asyncio.wait_for(buf._init_event.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                await write(ws.close(code=4408))
                return

        sent_ver = buf.init_version
        init_seg = buf.init_segment
        gop_snap = buf.get_gop_snapshot()
        q = buf.subscribe()
        await write(ws.send_bytes(init_seg))
        for gf in gop_snap:
            await write(ws.send_bytes(gf))
        while True:
            frag_ver, frag = await q.get()
            if frag_ver != sent_ver:
                if frag_ver != buf.init_version or not buf.init_segment:
                    continue
                # Worker restarted and produced a new init segment — resend cleanly before matching IDR fragments!
                await write(ws.send_bytes(buf.init_segment))
                sent_ver = frag_ver
            await write(ws.send_bytes(frag))
    finally:
        if q is not None:
            buf.unsubscribe(q)


# ---- Real-time Telemetry WebSocket ----
@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    if not _is_allowed_ws_origin(ws):
        await ws.close(code=4403)
        return
    await ws.accept()
    state.ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps(state.build_state_payload(), ensure_ascii=False))
        while ws in state.ws_clients:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "server_utc": utc_now_iso()}))
                elif mtype == "client_lag":
                    cid = msg.get("channel_id")
                    lag = min(300.0, max(0.0, float(msg.get("buffer_lag_s", 0.0))))
                    if cid in state.tiles:
                        t = state.tiles[cid]
                        t.latency.client_buffer_lag_s = round(lag, 2)
                        if t.latency.upstream_lag_s is not None:
                            tot = round(t.latency.upstream_lag_s + t.latency.client_buffer_lag_s, 2)
                            t.latency.total_lag_s = tot
                            t.latency.state = (
                                "lagging" if tot >= state.settings.latency_alert_s else ("warn" if tot >= state.settings.latency_warn_s else "live")
                            )
                        else:
                            t.latency.total_lag_s = None
                            t.latency.state = "unknown"
                        # Real client playback FPS / drop-rate / visibility telemetry drives Video-First auto-shedding!
                        pb_fps = msg.get("playback_fps")
                        src_fps = msg.get("source_fps")
                        drop_pct = msg.get("dropped_pct")
                        p95_ms = msg.get("frame_time_p95_ms")
                        raw_stalls = msg.get("stall_count")
                        visible = bool(msg.get("visible", True))
                        if not visible:
                            state.supervisor.report_playback_health(cid, visible=False)
                        else:
                            if pb_fps is not None:
                                t.worker.playback_fps = round(max(0.0, min(120.0, float(pb_fps))), 1)
                            if drop_pct is not None:
                                t.worker.dropped_pct = round(max(0.0, min(100.0, float(drop_pct))), 1)
                            if p95_ms is not None:
                                t.worker.frame_time_p95_ms = round(max(0.0, min(500.0, float(p95_ms))), 1)
                            if raw_stalls is not None:
                                t.worker.stall_count = max(0, int(raw_stalls))
                            if pb_fps is not None or drop_pct is not None:
                                state.supervisor.report_playback_health(
                                    cid,
                                    rendered_fps=t.worker.playback_fps,
                                    source_fps=float(src_fps) if src_fps is not None else t.worker.source_fps,
                                    dropped_pct=t.worker.dropped_pct,
                                    buffer_sec=t.latency.client_buffer_lag_s,
                                    stall_count=t.worker.stall_count,
                                    visible=True,
                                )
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        state.ws_clients.discard(ws)


# ---- Serve Built Frontend SPA (with strict path-traversal containment) ----
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    _DIST_ROOT = FRONTEND_DIST.resolve()

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith(("api/", "internal/", "ws/")):
            raise HTTPException(404)
        try:
            candidate = (FRONTEND_DIST / full_path).resolve()
            if candidate.is_relative_to(_DIST_ROOT) and candidate.is_file():
                return FileResponse(str(candidate))
        except Exception:
            pass
        return FileResponse(str(FRONTEND_DIST / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.orchestrator:app", host="127.0.0.1", port=PORT, log_level="info")
