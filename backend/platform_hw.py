"""
Cross-platform hardware, memory, FFmpeg HW-accel, and process-group utilities (Phase-1 Hardened).
Supports macOS (Apple Silicon / Intel), Linux (x86_64 / ARM64), and Windows (x64):
- macOS: zero-subprocess `ctypes` Mach `host_statistics64` (never spawns 1,200 vm_stat/hr or returns 0 on regex miss)
- Linux: reads `PSS` (deduplicates shared .so libs) + cgroup v2 `memory.max` + swap pressure
- Windows: reads `USS` private working set + Win32 Job Object (`KILL_ON_JOB_CLOSE`) to prevent orphan leaks
- Cached 1-frame runtime FFmpeg hwaccel probe (never blindly runs `cuda` on non-NVIDIA Linux!)
- Searches `/opt/homebrew/bin` & `/usr/local/bin` for `ffmpeg` on macOS
- Safe `recommended_ram_cap_gb` leaving OS + brokerage charts headroom on 16GB laptops
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil


OS_NAME = platform.system().lower()  # 'darwin', 'linux', 'windows'
IS_MAC = OS_NAME == "darwin"
IS_LINUX = OS_NAME == "linux"
IS_WINDOWS = OS_NAME == "windows"
ARCH = platform.machine().lower()


@dataclass
class MemorySnapshot:
    total_gb: float
    reclaimable_gb: float
    used_gb: float
    app_tree_gb: float
    percent_used: float
    probe_method: str
    swap_percent: float = 0.0


def _macos_host_memory_reclaimable_gb() -> float | None:
    """Zero-subprocess Mach `host_statistics64` query for free + inactive/external pages."""
    if not IS_MAC:
        return None
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        class VMStats64(ctypes.Structure):
            _fields_ = [
                ("free_count", ctypes.c_uint32),
                ("active_count", ctypes.c_uint32),
                ("inactive_count", ctypes.c_uint32),
                ("wire_count", ctypes.c_uint32),
                ("zero_fill_count", ctypes.c_uint64),
                ("reactivations", ctypes.c_uint64),
                ("pageins", ctypes.c_uint64),
                ("pageouts", ctypes.c_uint64),
                ("faults", ctypes.c_uint64),
                ("cow_faults", ctypes.c_uint64),
                ("lookups", ctypes.c_uint64),
                ("hits", ctypes.c_uint64),
                ("purges", ctypes.c_uint64),
                ("purgeable_count", ctypes.c_uint32),
                ("speculative_count", ctypes.c_uint32),
                ("decompressions", ctypes.c_uint64),
                ("compressions", ctypes.c_uint64),
                ("swapins", ctypes.c_uint64),
                ("swapouts", ctypes.c_uint64),
                ("compressor_page_count", ctypes.c_uint32),
                ("throttled_count", ctypes.c_uint32),
                ("external_page_count", ctypes.c_uint32),
                ("internal_page_count", ctypes.c_uint32),
                ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
            ]

        HOST_VM_INFO64 = 4
        HOST_VM_INFO64_COUNT = ctypes.sizeof(VMStats64) // ctypes.sizeof(ctypes.c_uint32)
        libc.mach_host_self.restype = ctypes.c_uint32
        host = libc.mach_host_self()
        stats = VMStats64()
        count = ctypes.c_uint32(HOST_VM_INFO64_COUNT)
        kr = libc.host_statistics64(host, HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(count))
        if kr != 0:
            return None
        page_size = os.sysconf("SC_PAGE_SIZE")
        # Free + clean external file cache + purgeable (accurate Apple Silicon reclaimable pool)
        reclaim_pages = int(stats.free_count) + int(stats.external_page_count) + int(stats.purgeable_count)
        if reclaim_pages <= 0:
            return None
        return (reclaim_pages * page_size) / (1024 ** 3)
    except Exception:
        return None


def _linux_cgroup_v2_memory() -> tuple[float | None, float | None]:
    """Read container/systemd cgroup v2 memory.max and memory.current if constrained."""
    if not IS_LINUX:
        return (None, None)
    try:
        max_p = Path("/sys/fs/cgroup/memory.max")
        cur_p = Path("/sys/fs/cgroup/memory.current")
        if max_p.exists() and cur_p.exists():
            raw_max = max_p.read_text().strip()
            if raw_max.isdigit():
                lim_gb = int(raw_max) / (1024 ** 3)
                cur_gb = int(cur_p.read_text().strip()) / (1024 ** 3)
                return (lim_gb, cur_gb)
    except Exception:
        pass
    return (None, None)


def _proc_private_bytes(proc: psutil.Process) -> int:
    """Prefer PSS (Linux) or USS (Windows/macOS) to avoid double-counting shared libraries."""
    try:
        mfull = proc.memory_full_info()
        if IS_LINUX and hasattr(mfull, "pss"):
            return int(mfull.pss)
        if hasattr(mfull, "uss") and mfull.uss > 0:
            return int(mfull.uss)
    except Exception:
        pass
    return int(proc.memory_info().rss)


def probe_system_memory(root_pid: int | None = None) -> MemorySnapshot:
    """Accurate cross-platform memory probe with zero subprocess spawning."""
    vm = psutil.virtual_memory()
    total_gb = vm.total / (1024 ** 3)
    reclaimable_gb = vm.available / (1024 ** 3)
    method = "psutil"

    if IS_MAC:
        mac_rec = _macos_host_memory_reclaimable_gb()
        if mac_rec is not None:
            reclaimable_gb = min(total_gb, mac_rec)
            method = "macos_mach_host_statistics64"
    elif IS_LINUX:
        cg_max, cg_cur = _linux_cgroup_v2_memory()
        if cg_max is not None and cg_cur is not None and cg_max < total_gb:
            total_gb = cg_max
            reclaimable_gb = min(reclaimable_gb, max(0.0, cg_max - cg_cur))
            method = "linux_cgroup_v2"

    try:
        swap_pct = float(psutil.swap_memory().percent)
    except Exception:
        swap_pct = 0.0

    app_bytes = 0
    try:
        proc = psutil.Process(root_pid or os.getpid())
        app_bytes += _proc_private_bytes(proc)
        for child in proc.children(recursive=True):
            try:
                app_bytes += _proc_private_bytes(child)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        pass

    used_gb = max(0.0, total_gb - reclaimable_gb)
    pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
    return MemorySnapshot(
        total_gb=round(total_gb, 2),
        reclaimable_gb=round(reclaimable_gb, 2),
        used_gb=round(used_gb, 2),
        app_tree_gb=round(app_bytes / (1024 ** 3), 3),
        percent_used=round(pct, 1),
        probe_method=method,
        swap_percent=round(swap_pct, 1),
    )


@lru_cache(maxsize=1)
def detect_ffmpeg_bin() -> str | None:
    env_bin = os.environ.get("FFMPEG_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    found = shutil.which("ffmpeg")
    if found:
        return found
    # macOS GUI / non-login shells often omit Homebrew paths
    if IS_MAC:
        for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            if Path(cand).exists():
                return cand
    return None


@lru_cache(maxsize=1)
def detect_ytdlp_bin() -> str | None:
    venv_bin = Path(sys.executable).parent / ("yt-dlp.exe" if IS_WINDOWS else "yt-dlp")
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("yt-dlp")
    if found:
        return found
    if IS_MAC:
        for cand in ("/opt/homebrew/bin/yt-dlp", "/usr/local/bin/yt-dlp"):
            if Path(cand).exists():
                return cand
    return None


def _probe_hwaccel_runtime(ffmpeg: str, cand: str) -> list[str] | None:
    """Actually execute a tiny 1-frame FFmpeg decode test to verify runtime GPU driver works."""
    extra: list[str] = []
    if cand == "vaapi":
        dev = Path("/dev/dri/renderD128")
        if not dev.exists():
            return None
        extra = ["-vaapi_device", str(dev)]
    elif cand == "cuda":
        if IS_LINUX and not Path("/dev/nvidia0").exists():
            return None
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        *extra, "-hwaccel", cand,
        "-f", "lavfi", "-i", "color=c=black:s=128x72:d=0.1",
        "-frames:v", "1", "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
        if r.returncode == 0:
            return [*extra, "-hwaccel", cand]
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def detect_ffmpeg_hwaccel_flags() -> tuple[str | None, tuple[str, ...]]:
    """Return `(hwaccel_name, ffmpeg_input_flags)` validated at runtime (cached once per process)."""
    ffmpeg = detect_ffmpeg_bin()
    if not ffmpeg:
        return (None, ())
    try:
        out = subprocess.check_output([ffmpeg, "-hide_banner", "-hwaccels"], text=True, stderr=subprocess.DEVNULL, timeout=3.0)
        avail = {line.strip().lower() for line in out.splitlines() if line.strip() and ":" not in line}
    except Exception:
        return (None, ())

    if IS_MAC:
        cands = ("videotoolbox",)
    elif IS_WINDOWS:
        cands = ("d3d11va", "cuda", "dxva2", "qsv")
    else:
        cands = ("cuda", "vaapi", "qsv")

    for cand in cands:
        if cand in avail:
            flags = _probe_hwaccel_runtime(ffmpeg, cand)
            if flags:
                return (cand, tuple(flags))
    return (None, ())


def detect_ffmpeg_hwaccel() -> str | None:
    name, _ = detect_ffmpeg_hwaccel_flags()
    return name


def _probe_hw_encoder_runtime(ffmpeg: str, enc: str, extra_in: list[str], extra_enc: list[str]) -> bool:
    """Actually execute a tiny 1-frame FFmpeg H.264 encode test so broken GPU drivers fall back cleanly."""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        *extra_in,
        "-f", "lavfi", "-i", "color=c=black:s=256x144:d=0.1:r=30",
        "-frames:v", "1", "-c:v", enc, *extra_enc,
        "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4.0)
        return r.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def detect_ffmpeg_hw_h264_encoder() -> tuple[str, tuple[str, ...]]:
    """
    Cross-platform hardware H.264 encoder auto-detection with 1-frame runtime verification:
    - macOS: `h264_videotoolbox` (Apple Silicon / Intel)
    - Windows: `h264_nvenc` (NVIDIA), `h264_amf` (AMD), `h264_qsv` (Intel)
    - Linux: `h264_nvenc` (NVIDIA), `h264_vaapi` (AMD/Intel)
    - Fallback: CPU `libx264` ultrafast zerolatency
    Returns `(encoder_name, encoder_output_flags)`.
    """
    cpu_fallback = (
        "libx264",
        ("-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline", "-level", "3.1", "-pix_fmt", "yuv420p"),
    )
    ffmpeg = detect_ffmpeg_bin()
    if not ffmpeg:
        return cpu_fallback
    try:
        out = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL, timeout=3.0)
    except Exception:
        return cpu_fallback

    if IS_MAC:
        candidates: list[tuple[str, list[str], list[str]]] = [
            ("h264_videotoolbox", [], ["-realtime", "true", "-b:v", "2200k", "-maxrate", "2800k", "-bufsize", "4400k", "-pix_fmt", "yuv420p"]),
        ]
    elif IS_WINDOWS:
        candidates = [
            ("h264_nvenc", [], ["-preset", "p1", "-tune", "ll", "-b:v", "2200k", "-pix_fmt", "yuv420p"]),
            ("h264_amf", [], ["-usage", "ultralowlatency", "-b:v", "2200k", "-pix_fmt", "yuv420p"]),
            ("h264_qsv", [], ["-preset", "veryfast", "-b:v", "2200k", "-pix_fmt", "yuv420p"]),
        ]
    else:
        candidates = [
            ("h264_nvenc", [], ["-preset", "p1", "-tune", "ll", "-b:v", "2200k", "-pix_fmt", "yuv420p"]),
        ]
        if Path("/dev/dri/renderD128").exists():
            candidates.append(("h264_vaapi", ["-vaapi_device", "/dev/dri/renderD128"], ["-vf", "format=nv12,hwupload", "-b:v", "2200k"]))

    for enc, ein, eout in candidates:
        if enc in out:
            if enc == "h264_vaapi":
                # Keep VAAPI safe only if hwupload probe succeeds
                if _probe_hw_encoder_runtime(ffmpeg, enc, ein, eout):
                    return (enc, tuple(["-c:v", enc, *eout]))
            elif _probe_hw_encoder_runtime(ffmpeg, enc, ein, eout):
                return (enc, tuple(["-c:v", enc, *eout]))
    return cpu_fallback


def is_apple_silicon() -> bool:
    return bool(IS_MAC and ("arm" in ARCH or "aarch64" in ARCH))


@lru_cache(maxsize=1)
def detect_asr_capability() -> dict[str, Any]:
    """Detect fastest stable local Whisper engine across macOS, Linux, and Windows."""
    backends: list[str] = []
    apple_silicon = is_apple_silicon()
    if apple_silicon:
        try:
            import mlx_whisper  # noqa: F401
            backends.append("mlx-whisper")
        except Exception:
            pass

    try:
        import faster_whisper  # noqa: F401
        backends.append("faster-whisper")
    except Exception:
        pass

    if shutil.which("whisper-cli"):
        backends.append("whisper-cli")

    device = "cpu"
    compute_type = "int8"
    if not IS_MAC:
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
                compute_type = "int8_float16"
        except Exception:
            pass

    # Prefer faster-whisper by default for stability & low RAM; mlx-whisper used if explicitly present without faster-whisper
    preferred = "faster-whisper" if "faster-whisper" in backends else (backends[0] if backends else "none")
    return {
        "preferred": preferred,
        "available": backends,
        "device": device,
        "compute_type": compute_type,
        "recommended_model": "base",
        "apple_silicon": apple_silicon,
    }


def spawn_isolated_popen_kwargs() -> dict[str, Any]:
    """Cross-platform subprocess kwargs ensuring each stream worker owns an isolated process group."""
    if IS_WINDOWS:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        return {"creationflags": flags}
    return {"start_new_session": True}


class WindowsKillJob:
    """
    Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    Guarantees zero orphaned workers or ffmpeg.exe processes if orchestrator crashes on Windows!
    No-op on macOS / Linux.
    """

    def __init__(self) -> None:
        self._handle = None
        if not IS_WINDOWS:
            return
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (set BasicLimitInformation.LimitFlags = 0x2000)
            class _BASIC(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _IO(ctypes.Structure):
                _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

            class _EXT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BASIC),
                    ("IoInfo", _IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _EXT()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if ok:
                self._handle = job
            else:
                k32.CloseHandle(job)
        except Exception:
            self._handle = None

    def assign_pid(self, pid: int) -> None:
        if not IS_WINDOWS or not self._handle:
            return
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            hproc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if hproc:
                try:
                    k32.AssignProcessToJobObject(self._handle, hproc)
                finally:
                    k32.CloseHandle(hproc)
        except Exception:
            pass


def terminate_process_tree(pid: int, timeout_s: float = 3.0) -> None:
    """Safely terminate an isolated worker AND all descendant ffmpeg/yt-dlp processes (re-scanning after SIGTERM!)."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    def _collect_all() -> list[psutil.Process]:
        procs: list[psutil.Process] = []
        try:
            procs.extend(parent.children(recursive=True))
        except Exception:
            pass
        procs.append(parent)
        return procs

    initial = _collect_all()
    if not IS_WINDOWS:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            for p in initial:
                try:
                    p.terminate()
                except Exception:
                    pass
    else:
        for p in initial:
            try:
                p.terminate()
            except Exception:
                pass

    _, alive = psutil.wait_procs(initial, timeout=timeout_s)
    # Re-scan to catch any grandchild spawned right during SIGTERM shutdown window!
    survivors = {p.pid: p for p in alive}
    for p in _collect_all():
        if p.is_running():
            survivors[p.pid] = p
    for p in survivors.values():
        try:
            p.kill()
        except Exception:
            pass
    if survivors:
        psutil.wait_procs(list(survivors.values()), timeout=1.0)


def recommended_ram_cap_gb(total_gb: float) -> int:
    """Leave healthy headroom for OS + browser + trading platform charts."""
    if total_gb <= 16.5:
        return 10
    if total_gb <= 24.5:
        return 14
    if total_gb <= 32.5:
        return 18
    return 24


def hardware_profile() -> dict[str, Any]:
    mem = probe_system_memory()
    return {
        "os": OS_NAME,
        "platform": platform.platform(),
        "arch": ARCH,
        "cpu_cores": os.cpu_count() or 4,
        "python": platform.python_version(),
        "ffmpeg": detect_ffmpeg_bin(),
        "ffmpeg_hwaccel": detect_ffmpeg_hwaccel(),
        "ffmpeg_hw_encoder": detect_ffmpeg_hw_h264_encoder()[0],
        "yt_dlp": detect_ytdlp_bin(),
        "asr": detect_asr_capability(),
        "memory": {
            "total_gb": mem.total_gb,
            "reclaimable_gb": mem.reclaimable_gb,
            "used_gb": mem.used_gb,
            "app_tree_gb": mem.app_tree_gb,
            "percent_used": mem.percent_used,
            "swap_percent": mem.swap_percent,
            "probe_method": mem.probe_method,
        },
        "recommended_ram_cap_gb": recommended_ram_cap_gb(mem.total_gb),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(hardware_profile(), indent=2))
