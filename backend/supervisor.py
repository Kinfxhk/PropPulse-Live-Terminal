"""
Isolated Per-Stream Worker Supervisor (Phase-1 Hardened):
- Hard cap <= 12 simultaneous OS Process Groups (enforced inside `_spawn_locked` too!)
- Fixed `CancelledError + finally` RSS twin-worker spawn race (per-proc identity token + await reader cancel)
- 1 MB `StreamReader` readline limit + kills old proc before respawn (zero orphan leaks!)
- Always `await proc.wait()` (zero POSIX `<defunct>` zombies!)
- Win32 Job Object (`KILL_ON_JOB_CLOSE`) on Windows + `PYTHONUTF8=1` & `OMP/OPENBLAS/MKL_NUM_THREADS=1`
- Config delivered securely over stdin (never exposes URLs/cookies on `ps aux` CLI!)
- Case-insensitive `_read_stderr` capturing real Python `RuntimeError` / `ModuleNotFoundError` / `MemoryError`
- Per-slot `stdin_lock` preventing concurrent `stdin.drain()` races
- Telemetry stall watchdog (>28s dead silence -> recycle) + RAM Guard hysteresis (15s dwell) + true Stage-3 `watch_only`
- `reset_baselines(cid)` on host handoff & `update_size_tier(cid, tier)` on Bento promotion
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import psutil

worker_logger = logging.getLogger("proppulse.worker")

from backend.platform_hw import (
    WindowsKillJob,
    probe_system_memory,
    spawn_isolated_popen_kwargs,
    terminate_process_tree,
)

ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = ROOT / "backend" / "stream_worker.py"

MAX_HARD_SLOTS = 12
WORKER_SOFT_RSS_MB = 600.0
WORKER_HARD_RSS_MB = 950.0  # Realistic private tree ceiling (prevents healthy 720p recycle storm)
STALL_TIMEOUT_S = 28.0


@dataclass
class ManagedSlot:
    channel_id: str
    stream_url: str
    platform: str
    size_tier: str
    language: str
    is_replay_test: bool = False
    cookies_from_browser: str | None = None
    webcam_roi: list[float] | None = None
    dom_roi: list[float] | None = None
    enable_asr: bool = True
    enable_ocr: bool = True
    proc: asyncio.subprocess.Process | None = None
    reader_task: asyncio.Task | None = None
    stderr_task: asyncio.Task | None = None
    stdin_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    restarts: int = 0
    recent_crash_times: list[float] = field(default_factory=list)
    circuit_open: bool = False
    stopping: bool = False
    rss_mb: float = 0.0
    degraded_level: int = 0
    source_fps: float | None = None
    last_error: str | None = None
    last_telemetry_ts: float = 0.0


def evaluate_playback_shed(
    health_by_cid: dict[str, dict[str, Any]],
    *,
    cur_pb_shed: int = 0,
) -> tuple[int, set[str], float]:
    """
    Pure Video-First playback shedding classifier:
    - Evaluates ONLY visible tiles (`visible=True`), ignoring hidden/offscreen or replay/seek slots.
    - Uses `presented_fps / expected_fps` ratio + `dropped_pct` + sustained buffered stalls.
    - Separates local CPU/GPU overload (`buffer_sec >= 1.2s` while frozen at `< 1 fps`, or drops)
      from upstream network drought (`buffer_sec < 0.25s`, `0%` drops -> NEVER sheds healthy local AI).
    - Never penalizes native 15fps/20fps streams with 0% drops (`ratio == 1.0` -> Level 0).
    Returns `(cand_pb_shed in {0, 1, 2}, distressed_cids, worst_dropped_pct)`.
    """
    worst_drop = 0.0
    distressed: set[str] = set()
    any_severe = False
    any_moderate = False
    any_sticky = False

    for cid, h in health_by_cid.items():
        if not h.get("visible", True):
            continue
        exp_fps = max(5.0, float(h.get("expected_fps") or 30.0))
        fps = max(0.0, float(h.get("fps", 0.0)))
        drop_pct = max(0.0, float(h.get("dropped_pct", 0.0)))
        buf_s = max(0.0, float(h.get("buffer_sec", 0.0)))
        stall_delta = int(h.get("stall_delta", 0) or 0)
        stalled_s = float(h.get("stalled_s", 0.0) or 0.0)

        # Upstream network drought (empty buffer + no decoded drops): don't shed local AI!
        if fps < 1.0 and buf_s < 0.25 and drop_pct < 3.0:
            continue

        worst_drop = max(worst_drop, drop_pct)
        ratio = fps / exp_fps

        buffered_freeze_severe = (fps < 1.0 and buf_s >= 1.2 and (stalled_s >= 6.0 or stall_delta >= 2))
        buffered_freeze_mod = (fps < 1.0 and buf_s >= 1.2 and (stalled_s >= 2.5 or stall_delta >= 1))
        has_buf_for_fps = buf_s >= 0.4

        severe = (
            drop_pct >= 14.0
            or (has_buf_for_fps and fps >= 1.0 and ratio < 0.65)
            or buffered_freeze_severe
        )
        moderate = (
            drop_pct >= 6.0
            or (has_buf_for_fps and fps >= 1.0 and ratio < 0.82)
            or buffered_freeze_mod
            or (stall_delta >= 1 and buf_s >= 1.2)
        )
        sticky = cur_pb_shed > 0 and (
            drop_pct > 2.5
            or (has_buf_for_fps and fps >= 1.0 and ratio < 0.92)
            or buffered_freeze_mod
        )

        if severe:
            any_severe = True
            distressed.add(cid)
        elif moderate:
            any_moderate = True
            distressed.add(cid)
        elif sticky:
            any_sticky = True

    if any_severe:
        cand = 2
    elif any_moderate:
        cand = 1
    elif any_sticky:
        cand = cur_pb_shed
    else:
        cand = 0
    return (cand, distressed, round(worst_drop, 1))


def evaluate_ram_shed(
    *,
    app_tree_gb: float,
    ram_cap_gb: int,
    ram_unlimited: bool,
    reclaimable_gb: float,
    swap_percent: float,
    cur_shed: int = 0,
) -> tuple[int, float | None]:
    """
    Pure RAM pressure shedding classifier:
    - When `ram_unlimited=False`: evaluates BOTH `app_tree_gb / ram_cap_gb` ratio AND host emergency guards
      (`reclaimable_gb` & `swap_percent`), with hysteresis bands.
    - When `ram_unlimited=True`: disables `app_tree_gb / ram_cap_gb` ratio shedding (`cap_ratio_pct=None`),
      while STRICTLY preserving host emergency guards (`reclaimable_gb` & `swap_percent`) with hysteresis.
    Returns `(cand_shed in {0, 1, 2, 3}, cap_ratio_pct_or_none)`.
    """
    ratio: float | None = None if ram_unlimited else (app_tree_gb / max(1.0, float(ram_cap_gb)))
    if (ratio is not None and ratio >= 0.95) or reclaimable_gb < 1.5 or swap_percent >= 88.0:
        cand_shed = 3
    elif (ratio is not None and ratio >= 0.90) or reclaimable_gb < 2.2:
        cand_shed = 2
    elif (ratio is not None and ratio >= 0.80) or reclaimable_gb < 3.0:
        cand_shed = 1
    else:
        # Require lower exit thresholds to step down cleanly
        if cur_shed >= 1 and ((ratio is not None and ratio > 0.72) or reclaimable_gb < 3.6):
            cand_shed = cur_shed
        else:
            cand_shed = 0
    cap_ratio_pct = None if ratio is None else round(ratio * 100.0, 1)
    return (cand_shed, cap_ratio_pct)


class StreamSupervisor:
    def __init__(
        self,
        orchestrator_port: int,
        on_worker_event: Callable[[str, dict[str, Any]], Awaitable[None]],
        get_ram_cap_gb: Callable[[], int],
        get_analysis_mode: Callable[[], str],
        internal_secret: str = "",
        get_ram_unlimited: Callable[[], bool] | None = None,
    ):
        self.orchestrator_port = orchestrator_port
        self.on_worker_event = on_worker_event
        self.get_ram_cap_gb = get_ram_cap_gb
        self.get_ram_unlimited = get_ram_unlimited or (lambda: False)
        self.get_analysis_mode = get_analysis_mode
        self.internal_secret = internal_secret
        self.slots: dict[str, ManagedSlot] = {}
        self._lock = asyncio.Lock()
        self._watchdog_task: asyncio.Task | None = None
        self.global_shed_level: int = 0  # 0=normal, 1=80%, 2=90%, 3=95%
        self.playback_shed_level: int = 0
        self._last_shed_change_ts: float = 0.0
        self._last_pb_shed_ts: float = 0.0
        self._playback_health: dict[str, dict[str, Any]] = {}  # channel_id -> playback health snapshot
        self.last_memory_snapshot: dict[str, Any] = {}
        self._win_job = WindowsKillJob()

    def report_playback_health(
        self,
        channel_id: str,
        *,
        rendered_fps: float | None = None,
        source_fps: float | None = None,
        dropped_pct: float | None = None,
        buffer_sec: float | None = None,
        stall_count: int = 0,
        visible: bool = True,
    ) -> None:
        """Ingest real browser playback telemetry (isolated from replay/seek/hidden tiles)."""
        now_m = time.monotonic()
        if not visible:
            self._playback_health.pop(channel_id, None)
            return
        if rendered_fps is None and dropped_pct is None and stall_count <= 0:
            return

        slot = self.slots.get(channel_id)
        slot_src_fps = slot.source_fps if (slot and slot.source_fps and slot.source_fps >= 5.0) else None
        cli_src_fps = float(source_fps) if (source_fps is not None and source_fps >= 5.0) else None
        # Prefer authoritative stream demuxer source_fps; fallback to client dTotal/dtS, then 30fps
        expected_fps = slot_src_fps or cli_src_fps or 30.0

        prev = self._playback_health.get(channel_id)
        prev_stalls = int(prev.get("stall_count", 0)) if prev else stall_count
        stall_events: list[float] = list(prev.get("stall_events") or []) if prev else []
        stall_events = [t for t in stall_events if (now_m - t) <= 25.0]
        if stall_count > prev_stalls:
            for _ in range(min(5, stall_count - prev_stalls)):
                stall_events.append(now_m)

        fps_val = float(rendered_fps) if rendered_fps is not None else expected_fps
        buf_val = float(buffer_sec) if buffer_sec is not None else 0.0
        if fps_val < 1.0 and buf_val >= 1.2:
            freeze_since = float(prev.get("freeze_since") or now_m) if prev else now_m
            stalled_s = max(0.0, now_m - freeze_since)
        else:
            freeze_since = 0.0
            stalled_s = 0.0

        self._playback_health[channel_id] = {
            "fps": fps_val,
            "expected_fps": round(expected_fps, 1),
            "dropped_pct": float(dropped_pct) if dropped_pct is not None else 0.0,
            "buffer_sec": buf_val,
            "stall_count": int(stall_count),
            "stall_events": stall_events,
            "stall_delta": len(stall_events),
            "freeze_since": freeze_since,
            "stalled_s": round(stalled_s, 1),
            "visible": True,
            "ts": now_m,
        }

    def start_watchdog(self) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def stop_all(self) -> None:
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
        async with self._lock:
            slots_to_stop = list(self.slots.values())
            self.slots.clear()
        await asyncio.gather(*(self._terminate_slot_locked(s) for s in slots_to_stop), return_exceptions=True)

    async def start_slot(
        self,
        channel_id: str,
        stream_url: str,
        platform: str,
        size_tier: str = "compact",
        language: str = "en",
        is_replay_test: bool = False,
        cookies_from_browser: str | None = None,
        webcam_roi: list[float] | None = None,
        dom_roi: list[float] | None = None,
        enable_asr: bool = True,
        enable_ocr: bool = True,
        force_restart: bool = False,
    ) -> bool:
        async with self._lock:
            existing = self.slots.get(channel_id)
            if existing and existing.proc and existing.proc.returncode is None and not force_restart:
                if existing.stream_url == stream_url:
                    tier_changed = existing.size_tier != size_tier
                    mod_changed = (existing.enable_asr != bool(enable_asr)) or (existing.enable_ocr != bool(enable_ocr))
                    lang_changed = existing.language != language
                    existing.size_tier = size_tier
                    existing.enable_asr = bool(enable_asr)
                    existing.enable_ocr = bool(enable_ocr)
                    existing.language = language
                    if tier_changed:
                        fps = self._compute_target_cv_fps(size_tier, self.global_shed_level)
                        asyncio.create_task(self.send_command(channel_id, {"cmd": "SET_CV_FPS", "cv_fps": fps, "degraded_level": self.global_shed_level, "size_tier": size_tier}))
                    if mod_changed or tier_changed:
                        asyncio.create_task(self.send_command(channel_id, {"cmd": "SET_MODULES", "enable_asr": existing.enable_asr, "enable_ocr": existing.enable_ocr, "size_tier": size_tier}))
                    if lang_changed:
                        asyncio.create_task(self.send_command(channel_id, {"cmd": "SET_LANGUAGE", "language": language}))
                    return True
            if existing:
                await self._terminate_slot_locked(existing)

            # Count ALL non-stopping slots (including backoff slots) so MAX_HARD_SLOTS is NEVER breached!
            active_count = sum(1 for cid, s in self.slots.items() if cid != channel_id and not s.stopping and not s.circuit_open)
            if active_count >= MAX_HARD_SLOTS:
                return False

            slot = ManagedSlot(
                channel_id=channel_id,
                stream_url=stream_url,
                platform=platform,
                size_tier=size_tier,
                language=language,
                is_replay_test=is_replay_test,
                cookies_from_browser=cookies_from_browser,
                webcam_roi=webcam_roi,
                dom_roi=dom_roi,
                enable_asr=bool(enable_asr),
                enable_ocr=bool(enable_ocr),
            )
            self.slots[channel_id] = slot
            return await self._spawn_locked(slot)

    async def stop_slot(self, channel_id: str) -> None:
        async with self._lock:
            slot = self.slots.pop(channel_id, None)
        if slot:
            await self._terminate_slot_locked(slot)

    async def send_command(self, channel_id: str, cmd: dict[str, Any]) -> bool:
        slot = self.slots.get(channel_id)
        if not slot or not slot.proc or slot.proc.returncode is not None or not slot.proc.stdin:
            return False
        async with slot.stdin_lock:
            if not slot.proc or slot.proc.returncode is not None or not slot.proc.stdin:
                return False
            try:
                payload = (json.dumps(cmd, ensure_ascii=False) + "\n").encode("utf-8")
                slot.proc.stdin.write(payload)
                await slot.proc.stdin.drain()
                return True
            except Exception:
                return False

    async def resync_live_edge(self, channel_id: str) -> bool:
        return await self.send_command(channel_id, {"cmd": "RESYNC_LIVE_EDGE"})

    async def reset_baselines(self, channel_id: str) -> bool:
        return await self.send_command(channel_id, {"cmd": "RESET_BASELINES"})

    async def update_roi(self, channel_id: str, webcam_roi: list[float] | None, dom_roi: list[float] | None) -> bool:
        slot = self.slots.get(channel_id)
        if slot:
            slot.webcam_roi = webcam_roi
            slot.dom_roi = dom_roi
        return await self.send_command(channel_id, {"cmd": "SET_ROI", "webcam_roi": webcam_roi, "dom_roi": dom_roi})

    async def set_cam_kind(self, channel_id: str, cam_kind: str | None) -> bool:
        return await self.send_command(channel_id, {"cmd": "SET_CAM_KIND", "cam_kind": cam_kind or "auto"})

    async def set_slot_modules(self, channel_id: str, *, enable_asr: bool, enable_ocr: bool, size_tier: str | None = None) -> bool:
        slot = self.slots.get(channel_id)
        if slot:
            slot.enable_asr = bool(enable_asr)
            slot.enable_ocr = bool(enable_ocr)
            if size_tier:
                slot.size_tier = size_tier
        payload: dict[str, Any] = {"cmd": "SET_MODULES", "enable_asr": bool(enable_asr), "enable_ocr": bool(enable_ocr)}
        if size_tier:
            payload["size_tier"] = size_tier
        return await self.send_command(channel_id, payload)

    async def set_slot_language(self, channel_id: str, language: str) -> bool:
        slot = self.slots.get(channel_id)
        if slot:
            slot.language = language
        return await self.send_command(channel_id, {"cmd": "SET_LANGUAGE", "language": language})

    async def broadcast_analysis_mode(self, mode: str) -> None:
        for cid, slot in list(self.slots.items()):
            eff_mode = "watch_only" if self.global_shed_level >= 3 else mode
            fps = self._compute_target_cv_fps(slot.size_tier, self.global_shed_level)
            await self.send_command(cid, {"cmd": "SET_ANALYSIS_MODE", "analysis_mode": eff_mode, "cv_fps": fps})

    async def broadcast_ram_policy(self, *, relieve_cap_shed: bool = False) -> None:
        ram_unlimited = bool(self.get_ram_unlimited())
        ram_cap = self.get_ram_cap_gb()
        if relieve_cap_shed:
            self._last_shed_change_ts = 0.0
        if self.last_memory_snapshot:
            self.last_memory_snapshot["ram_unlimited"] = ram_unlimited
            self.last_memory_snapshot["ram_cap_gb"] = None if ram_unlimited else ram_cap
            if ram_unlimited:
                self.last_memory_snapshot["cap_ratio_pct"] = None
            else:
                app_gb = float(self.last_memory_snapshot.get("app_tree_gb", 0.0) or 0.0)
                self.last_memory_snapshot["cap_ratio_pct"] = round(app_gb / max(1.0, float(ram_cap)) * 100.0, 1)
        for cid, slot in list(self.slots.items()):
            eff_shed = slot.degraded_level
            fps = self._compute_target_cv_fps(slot.size_tier, eff_shed)
            await self.send_command(
                cid,
                {"cmd": "SET_CV_FPS", "cv_fps": fps, "degraded_level": eff_shed, "size_tier": slot.size_tier},
            )

    async def reset_circuit_and_restart(self, channel_id: str) -> bool:
        slot = self.slots.get(channel_id)
        if not slot:
            return False
        slot.circuit_open = False
        slot.recent_crash_times.clear()
        slot.restarts = 0
        slot.last_error = None
        return await self.start_slot(
            channel_id=slot.channel_id,
            stream_url=slot.stream_url,
            platform=slot.platform,
            size_tier=slot.size_tier,
            language=slot.language,
            is_replay_test=slot.is_replay_test,
            cookies_from_browser=slot.cookies_from_browser,
            webcam_roi=slot.webcam_roi,
            dom_roi=slot.dom_roi,
            enable_asr=slot.enable_asr,
            enable_ocr=slot.enable_ocr,
            force_restart=True,
        )

    def _compute_target_cv_fps(self, size_tier: str, shed_level: int) -> float:
        mode = self.get_analysis_mode()
        if mode in ("audio_ocr", "watch_only") or shed_level >= 3:
            return 0.0
        if shed_level == 2:
            return 3.0 if size_tier == "hero" else 0.0
        if shed_level == 1:
            return 4.0 if size_tier == "hero" else 2.0
        ram_unlimited = bool(self.get_ram_unlimited())
        ram_cap = self.get_ram_cap_gb()
        if ram_unlimited or ram_cap >= 24:
            return 8.0 if size_tier == "hero" else (5.0 if size_tier == "medium" else 4.0)
        return 6.0 if size_tier == "hero" else (4.0 if size_tier == "medium" else 3.0)

    async def _spawn_locked(self, slot: ManagedSlot) -> bool:
        # Secondary hard-cap enforcement inside _spawn_locked (closes backoff race!)
        running_other = sum(1 for cid, s in self.slots.items() if cid != slot.channel_id and s.proc and s.proc.returncode is None)
        if running_other >= MAX_HARD_SLOTS:
            return False

        eff_mode = "watch_only" if self.global_shed_level >= 3 else self.get_analysis_mode()
        cfg = {
            "channel_id": slot.channel_id,
            "stream_url": slot.stream_url,
            "platform": slot.platform,
            "size_tier": slot.size_tier,
            "language": slot.language,
            "is_replay_test": slot.is_replay_test,
            "cookies_from_browser": slot.cookies_from_browser,
            "webcam_roi": slot.webcam_roi,
            "dom_roi": slot.dom_roi,
            "enable_asr": slot.enable_asr,
            "enable_ocr": slot.enable_ocr,
            "cv_fps": self._compute_target_cv_fps(slot.size_tier, self.global_shed_level),
            "analysis_mode": eff_mode,
            "orchestrator_url": f"http://127.0.0.1:{self.orchestrator_port}",
        }
        kwargs = spawn_isolated_popen_kwargs()
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        if self.internal_secret:
            env["PROPPULSE_INTERNAL_SECRET"] = self.internal_secret

        slot.stopping = False
        # Pass config securely over stdin (`--config-stdin`) so URLs/cookies NEVER appear in `ps aux`!
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(WORKER_SCRIPT),
            "--config-stdin",
            cwd=str(ROOT),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=1024 * 1024,  # 1 MB readline cap prevents 64KB ValueError crashes!
            **kwargs,
        )
        slot.proc = proc
        if proc.pid:
            self._win_job.assign_pid(proc.pid)
        if proc.stdin:
            proc.stdin.write((json.dumps(cfg, ensure_ascii=False) + "\n").encode("utf-8"))
            await proc.stdin.drain()

        slot.last_telemetry_ts = time.monotonic()
        slot.reader_task = asyncio.create_task(self._read_stdout(slot, proc))
        slot.stderr_task = asyncio.create_task(self._read_stderr(slot, proc))
        return True

    async def _terminate_slot_locked(self, slot: ManagedSlot) -> None:
        slot.stopping = True
        proc = slot.proc
        slot.proc = None  # Disassociate BEFORE cancelling readers so cancelled finally NEVER respawns twin worker!
        tasks_to_await: list[asyncio.Task] = []
        for t in (slot.reader_task, slot.stderr_task):
            if t and not t.done():
                t.cancel()
                tasks_to_await.append(t)
        slot.reader_task = None
        slot.stderr_task = None

        if proc:
            try:
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.write(b'{"cmd":"SHUTDOWN"}\n')
                    await proc.stdin.drain()
            except Exception:
                pass
            if proc.returncode is None and proc.pid:
                await asyncio.to_thread(terminate_process_tree, proc.pid, 2.5)
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except Exception:
                pass

        for t in tasks_to_await:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass

    async def _read_stdout(self, slot: ManagedSlot, proc: asyncio.subprocess.Process) -> None:
        if not proc or not proc.stdout:
            return
        cancelled = False
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text or not text.startswith("{"):
                    continue
                try:
                    ev = json.loads(text)
                except Exception:
                    continue
                slot.last_telemetry_ts = time.monotonic()
                await self.on_worker_event(slot.channel_id, ev)
        except asyncio.CancelledError:
            cancelled = True
            return
        except Exception as exc:
            slot.last_error = f"stdout_err: {exc}"
        finally:
            # CRITICAL FIX (M-351): NEVER trigger exit/respawn if cancelled or proc was already replaced!
            if not cancelled and slot.proc is proc and not slot.stopping:
                await self._handle_worker_exit(slot, proc)

    async def _read_stderr(self, slot: ManagedSlot, proc: asyncio.subprocess.Process) -> None:
        if not proc or not proc.stderr:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                msg = line.decode("utf-8", errors="replace").strip()
                msg_lc = msg.lower()
                # Case-insensitive so RuntimeError / ModuleNotFoundError / ValueError / MemoryError are captured!
                if msg and ("error" in msg_lc or "exception" in msg_lc or "failed" in msg_lc or "traceback" in msg_lc):
                    slot.last_error = msg[-220:]
                    worker_logger.warning("[worker:%s] %s", slot.channel_id, msg[-300:])
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _handle_worker_exit(self, slot: ManagedSlot, proc: asyncio.subprocess.Process) -> None:
        # Ensure exited/broken process tree is fully killed & reaped before deciding on respawn!
        if proc.returncode is None and proc.pid:
            await asyncio.to_thread(terminate_process_tree, proc.pid, 2.0)
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
        except Exception:
            pass

        if slot.stopping or slot.proc is not proc or self.slots.get(slot.channel_id) is not slot:
            return

        now = time.monotonic()
        slot.recent_crash_times = [t for t in slot.recent_crash_times if now - t < 90.0]
        slot.recent_crash_times.append(now)
        slot.restarts += 1

        if len(slot.recent_crash_times) >= 3:
            slot.circuit_open = True
            slot.last_error = slot.last_error or "連續異常崩潰 3 次，已觸發隔離斷路器（其他頻道不受影響）"
            await self.on_worker_event(
                slot.channel_id,
                {"type": "worker_status", "running": False, "circuit_open": True, "restarts": slot.restarts, "error": slot.last_error},
            )
            return

        # Jittered exponential backoff prevents 12-worker reconnect thundering herd
        base_backoff = min(15.0, 2.0 * (2 ** (len(slot.recent_crash_times) - 1)))
        backoff = round(base_backoff * random.uniform(0.8, 1.25), 2)
        await self.on_worker_event(
            slot.channel_id,
            {"type": "worker_status", "running": False, "circuit_open": False, "restarts": slot.restarts, "error": f"Worker 重啟中 ({backoff:.1f}s)..."},
        )
        await asyncio.sleep(backoff)
        async with self._lock:
            if not slot.stopping and self.slots.get(slot.channel_id) is slot and not slot.circuit_open and slot.proc is proc:
                await self._spawn_locked(slot)

    async def _watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(3.0)
                snap = await asyncio.to_thread(probe_system_memory)
                ram_cap = self.get_ram_cap_gb()
                ram_unlimited = bool(self.get_ram_unlimited())
                app_gb = snap.app_tree_gb

                # Hysteresis bands (prevents 3s oscillation on 16GB laptops!)
                cur_shed = self.global_shed_level
                cand_shed, cap_ratio_pct = evaluate_ram_shed(
                    app_tree_gb=app_gb,
                    ram_cap_gb=ram_cap,
                    ram_unlimited=ram_unlimited,
                    reclaimable_gb=snap.reclaimable_gb,
                    swap_percent=snap.swap_percent,
                    cur_shed=cur_shed,
                )

                now_m = time.monotonic()
                if cand_shed > cur_shed:
                    new_shed = cand_shed  # Step UP immediately for RAM safety
                    self._last_shed_change_ts = now_m
                elif cand_shed < cur_shed and (now_m - self._last_shed_change_ts) >= 15.0:
                    new_shed = cand_shed  # Step DOWN only after 15s stable dwell
                    self._last_shed_change_ts = now_m
                else:
                    new_shed = cur_shed

                # Video-First Playback Distress Shedding: source-FPS-relative, buffered-stall-aware, visibility-aware!
                active_health: dict[str, dict[str, Any]] = {}
                for h_cid, h in list(self._playback_health.items()):
                    if (now_m - float(h.get("ts", 0.0))) > 15.0 or h_cid not in self.slots:
                        self._playback_health.pop(h_cid, None)
                        continue
                    # Refresh live stall duration if still frozen between ticks
                    if h.get("freeze_since"):
                        h["stalled_s"] = round(max(0.0, now_m - float(h["freeze_since"])), 1)
                    # Prune expired stall events
                    ev_ts = [t for t in (h.get("stall_events") or []) if (now_m - t) <= 25.0]
                    h["stall_events"] = ev_ts
                    h["stall_delta"] = len(ev_ts)
                    active_health[h_cid] = h

                cand_pb, distressed_cids, worst_drop = evaluate_playback_shed(
                    active_health, cur_pb_shed=self.playback_shed_level
                )

                if cand_pb > self.playback_shed_level:
                    new_pb_shed = cand_pb
                    self._last_pb_shed_ts = now_m
                elif cand_pb < self.playback_shed_level and (now_m - self._last_pb_shed_ts) >= 12.0:
                    new_pb_shed = cand_pb
                    self._last_pb_shed_ts = now_m
                else:
                    new_pb_shed = self.playback_shed_level

                pb_changed = new_pb_shed != self.playback_shed_level
                self.playback_shed_level = new_pb_shed

                self.last_memory_snapshot = {
                    "total_gb": snap.total_gb,
                    "reclaimable_gb": snap.reclaimable_gb,
                    "app_tree_gb": snap.app_tree_gb,
                    "ram_cap_gb": None if ram_unlimited else ram_cap,
                    "ram_unlimited": ram_unlimited,
                    "cap_ratio_pct": cap_ratio_pct,
                    "swap_percent": snap.swap_percent,
                    "shed_level": max(new_shed, new_pb_shed),
                    "ram_shed_level": new_shed,
                    "playback_shed_level": new_pb_shed,
                    "worst_dropped_pct": round(worst_drop, 1),
                    "probe_method": snap.probe_method,
                }

                shed_changed = (new_shed != self.global_shed_level) or pb_changed
                self.global_shed_level = new_shed

                for cid, slot in list(self.slots.items()):
                    proc = slot.proc
                    if not proc or proc.returncode is not None or not proc.pid:
                        slot.rss_mb = 0.0
                        continue
                    rss_mb = await asyncio.to_thread(self._tree_rss_mb, proc.pid)
                    slot.rss_mb = round(rss_mb, 1)
                    # Video-First Hierarchy: shed compact/medium tiles BEFORE touching Hero unless Hero itself drops!
                    if slot.size_tier == "hero":
                        eff_slot_shed = new_shed if (new_pb_shed < 2 or cid not in distressed_cids) else max(new_shed, 1)
                    else:
                        eff_slot_shed = max(new_shed, new_pb_shed)
                    slot_shed_changed = (eff_slot_shed != slot.degraded_level) or shed_changed
                    slot.degraded_level = eff_slot_shed

                    # Telemetry stall watchdog (catches frozen FFmpeg TCP sockets!)
                    stalled = (now_m - slot.last_telemetry_ts) > STALL_TIMEOUT_S

                    if rss_mb > WORKER_HARD_RSS_MB or stalled:
                        reason = (
                            f"單台記憶體超標 ({rss_mb:.0f} MB > {WORKER_HARD_RSS_MB:.0f} MB)，隔離熱重啟"
                            if rss_mb > WORKER_HARD_RSS_MB
                            else f"單台超過 {int(STALL_TIMEOUT_S)}s 無遙測回應，自動重啟"
                        )
                        async with self._lock:
                            # CRITICAL: Re-validate slot still exists and wasn't stopped while awaiting!
                            if self.slots.get(cid) is not slot or slot.stopping or slot.proc is not proc:
                                continue
                            slot.last_error = reason
                            await self._terminate_slot_locked(slot)
                            slot.restarts += 1
                            await self._spawn_locked(slot)
                        continue
                    elif rss_mb > WORKER_SOFT_RSS_MB:
                        await self.send_command(cid, {"cmd": "GC_TRIM"})

                    if slot_shed_changed:
                        if eff_slot_shed >= 3:
                            await self.send_command(cid, {"cmd": "SET_ANALYSIS_MODE", "analysis_mode": "watch_only", "cv_fps": 0.0})
                        else:
                            await self.send_command(
                                cid,
                                {
                                    "cmd": "SET_ANALYSIS_MODE",
                                    "analysis_mode": self.get_analysis_mode(),
                                    "cv_fps": self._compute_target_cv_fps(slot.size_tier, eff_slot_shed),
                                    "degraded_level": eff_slot_shed,
                                },
                            )
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(2.0)

    @staticmethod
    def _tree_rss_mb(pid: int) -> float:
        try:
            from backend.platform_hw import _proc_private_bytes
            p = psutil.Process(pid)
            total = _proc_private_bytes(p)
            for c in p.children(recursive=True):
                try:
                    total += _proc_private_bytes(c)
                except Exception:
                    pass
            return total / (1024 * 1024)
        except Exception:
            return 0.0
