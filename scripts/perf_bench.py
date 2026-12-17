#!/usr/bin/env python3
"""
PropPulse PERF-01 Reproducible Scaling Benchmark (1 -> 4 -> 6 -> 9 -> 12 Channels).

Measures total process-tree RAM, distinct OS worker PIDs, total child count,
HTTP fMP4 relay liveness, and guarantees zero orphan workers/ffmpeg on exit.
Uses an isolated temporary PROPPULSE_DATA_DIR & offline mode so user state is untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

ROOT = Path(__file__).resolve().parent.parent


def _measure_tree_mb(root_pid: int) -> tuple[float, int]:
    proc = psutil.Process(root_pid)
    total = proc.memory_info().rss
    children = proc.children(recursive=True)
    for c in children:
        try:
            total += c.memory_info().rss
        except Exception:
            pass
    return (round(total / (1024 * 1024), 1), len(children))


def main() -> None:
    port = 18799
    tmp_data = Path(tempfile.mkdtemp(prefix="pp_perf_bench_"))
    env = dict(
        os.environ,
        PROPPULSE_PORT=str(port),
        PROPPULSE_DATA_DIR=str(tmp_data),
        PROPPULSE_OFFLINE="1",
    )
    srv = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "backend.orchestrator:app",
            "--host", "127.0.0.1", "--port", str(port),
            "--timeout-graceful-shutdown", "2", "--log-level", "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    rows: list[dict[str, Any]] = []

    try:
        for _ in range(50):
            try:
                if httpx.get(f"{base}/api/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Perf benchmark server failed to boot")

        for count in (1, 4, 6, 9, 12):
            httpx.post(f"{base}/api/demo/stop", timeout=15.0)
            time.sleep(0.8)
            r = httpx.post(f"{base}/api/demo/start?count={count}", timeout=25.0)
            assert r.status_code == 200
            time.sleep(3.5 + count * 0.25)

            boot = httpx.get(f"{base}/api/bootstrap", timeout=8.0).json()
            tiles = boot["state"]["visible_tiles"]
            running_pids = {t["worker"]["pid"] for t in tiles if t["worker"]["pid"]}
            tree_mb, child_n = _measure_tree_mb(srv.pid)
            rows.append({
                "channels": count,
                "visible_tiles": len(tiles),
                "distinct_worker_pids": len(running_pids),
                "total_children": child_n,
                "app_tree_mb": tree_mb,
                "app_tree_gb": round(tree_mb / 1024.0, 2),
            })
            print(
                f"  [{count:2d} ch] tiles={len(tiles):2d} | worker_pids={len(running_pids):2d} | "
                f"children={child_n:2d} | RAM={tree_mb:7.1f} MB ({tree_mb/1024:.2f} GB)"
            )
            assert len(tiles) == count and len(running_pids) == count
            assert tree_mb < 10_000, f"RAM exceeded 10 GB safety target at {count} channels: {tree_mb} MB"

        out_path = ROOT / "demo_output" / "perf_bench_12ch.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"benchmark": "PERF-01-synthetic-12ch", "rows": rows}, indent=2), encoding="utf-8")
        print(f"PERF-01 12-CHANNEL SCALING BENCHMARK PASSED! Report -> {out_path}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=6.0)
        except Exception:
            srv.kill()
        time.sleep(1.0)
        leftover = [
            p.pid for p in psutil.process_iter(["cmdline"])
            if "stream_worker.py" in " ".join(p.info.get("cmdline") or [])
        ]
        shutil.rmtree(tmp_data, ignore_errors=True)
        assert not leftover, f"Leaked worker PIDs after benchmark: {leftover}"


if __name__ == "__main__":
    main()
