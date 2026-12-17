#!/usr/bin/env python3
"""
Live End-to-End Integration, RAM, Strict `！` Conflict Persistence, Binary WS fMP4 Relay,
Internal Auth, 1-Click Latency Sync, Cross-Platform Crash Isolation, and Zero-Orphan Shutdown Test.
Uses an isolated temporary PROPPULSE_DATA_DIR so production user data is NEVER modified.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psutil
import websockets


async def _verify_ws_fmp4(port: int, cid: str) -> int:
    url = f"ws://127.0.0.1:{port}/ws/stream/{cid}/fmp4"
    got = bytearray()
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        for _ in range(5):
            chunk = await asyncio.wait_for(ws.recv(), timeout=8.0)
            if isinstance(chunk, bytes):
                got.extend(chunk)
            if b"ftyp" in got and b"moov" in got and b"moof" in got:
                break
    assert b"ftyp" in got and b"moov" in got, f"WS fMP4 missing init boxes ({len(got)} bytes)"
    return len(got)


def main() -> None:
    port = 18766
    tmp_data = Path(tempfile.mkdtemp(prefix="pp_e2e_data_"))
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
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{port}"
    server_child_pids: set[int] = set()

    try:
        for _ in range(50):
            try:
                r = httpx.get(f"{base}/api/health", timeout=1.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("Server failed to boot")

        spa = httpx.get(f"{base}/", timeout=3.0)
        assert spa.status_code == 200 and "PropPulse" in spa.text
        # Security: unauthenticated /internal/* MUST return 403
        unauth = httpx.post(f"{base}/internal/stream/ch_topstepofficial/snapshot", content=b"x", timeout=2.0)
        assert unauth.status_code == 403, f"Expected 403 on unauth internal endpoint, got {unauth.status_code}"
        print("[1/8] Server, SPA HTML, and internal-auth 403 gate verified OK")

        res = httpx.post(f"{base}/api/demo/start?count=6", timeout=15.0)
        assert res.status_code == 200 and res.json()["slots_started"] == 6
        time.sleep(4.5)

        boot = httpx.get(f"{base}/api/bootstrap", timeout=5.0).json()
        tiles = boot["state"]["visible_tiles"]
        assert len(tiles) == 6
        pids = {t["channel_id"]: t["worker"]["pid"] for t in tiles}
        assert all(p is not None for p in pids.values()) and len(set(pids.values())) == 6
        print(f"[2/8] 6 isolated OS workers running cleanly with distinct PIDs: {list(pids.values())}")

        first_cid = tiles[0]["channel_id"]
        with httpx.stream("GET", f"{base}/api/stream/{first_cid}/fmp4", timeout=8.0) as sr:
            assert sr.status_code == 200
            collected = bytearray()
            for chunk in sr.iter_bytes():
                collected.extend(chunk)
                if len(collected) >= 4096:
                    break
        assert b"ftyp" in collected and b"moov" in collected
        ws_bytes = asyncio.run(_verify_ws_fmp4(port, first_cid))
        print(f"[3/8] HTTP ({len(collected)}B) & Binary WS ({ws_bytes}B) fMP4 MSE relays verified (ftyp+moov+moof)")

        proc = psutil.Process(srv.pid)
        tree_bytes = proc.memory_info().rss
        children = proc.children(recursive=True)
        for c in children:
            server_child_pids.add(c.pid)
            try:
                tree_bytes += c.memory_info().rss
            except Exception:
                pass
        tree_mb = tree_bytes / (1024 * 1024)
        print(f"[4/8] Total RAM (Server + {len(children)} isolated children): {tree_mb:.1f} MB ({tree_mb/1024:.2f} GB << 16 GB)")
        assert tree_mb < 4000

        cons = boot["state"]["consensus"]
        feed = httpx.get(f"{base}/api/speech_feed", timeout=5.0).json()["items"]
        sc_live = httpx.get(f"{base}/api/scorecard?scope=session&source_filter=live", timeout=5.0).json()
        sc = httpx.get(f"{base}/api/scorecard?scope=session&source_filter=synthetic", timeout=5.0).json()
        assert len(sc_live["leaderboard"]) == 0, f"Synthetic leaked into live scorecard: {sc_live}"
        assert any(r.get("observed_seconds", 0) > 0 for r in sc["leaderboard"]), f"observed_seconds stuck at 0: {sc['leaderboard']}"
        conflict_tiles = [t for t in tiles if t["status_light"] == "conflict" and t["direction"] == "！"]
        es_cons = [i for i in cons["instruments"] if i["instrument"] == "ES"]
        summary_cons = [
            f"{i['instrument']}(+{i['bull_count']}/-{i['bear_count']}/！{i['uncertain_count']})"
            for i in cons["instruments"]
        ]
        print(f"[5/8] Consensus={summary_cons} | SpeechFeed={len(feed)} | Conflict `！` tiles={len(conflict_tiles)} | Scorecard={len(sc['leaderboard'])}")
        assert len(cons["instruments"]) >= 1
        assert len(feed) >= 1
        assert len(conflict_tiles) >= 1, "Expected deliberate contradiction tile to keep `！` persistently!"
        assert es_cons and es_cons[0]["uncertain_count"] >= 1, f"Expected ES consensus to surface `！`: {es_cons}"

        # Live Manual Override verification
        ov_res = httpx.post(
            f"{base}/api/slots/{conflict_tiles[0]['channel_id']}/manual_override",
            json={"direction": "FLAT", "clear_conflicts": True, "note": "E2E test override"},
            timeout=5.0,
        )
        assert ov_res.status_code == 200 and ov_res.json()["tile"]["evidence_source"] == "manual"
        print("[6/8] Live Manual Override resolved conflict cleanly")

        # CROSS-PLATFORM CRASH ISOLATION TEST (psutil.Process.kill works on macOS/Linux/Windows)
        victim_cid = tiles[0]["channel_id"]
        victim_pid = pids[victim_cid]
        sibling_pids_before = {cid: p for cid, p in pids.items() if cid != victim_cid}
        psutil.Process(victim_pid).kill()
        time.sleep(4.2)
        after = httpx.get(f"{base}/api/bootstrap", timeout=5.0).json()["state"]["visible_tiles"]
        after_map = {t["channel_id"]: t for t in after}
        for scid, spid in sibling_pids_before.items():
            assert after_map[scid]["worker"]["pid"] == spid, f"Sibling {scid} was disrupted!"
        new_victim_pid = after_map[victim_cid]["worker"]["pid"]
        assert new_victim_pid is not None and new_victim_pid != victim_pid
        server_child_pids.add(new_victim_pid)
        print(f"[7/8] CRASH ISOLATION PROVEN! Killed PID {victim_pid} -> auto-recovered PID {new_victim_pid} while all 5 siblings kept exact PIDs!")

        # 1-CLICK LATENCY SYNC TEST
        sync_r = httpx.post(f"{base}/api/latency/sync_all", timeout=5.0).json()
        assert len(sync_r["synced_channels"]) == 6
        print(f"[8/9] 1-Click Global Latency Sync succeeded across all {len(sync_r['synced_channels'])} streams!")

        # V3 AI DISCOVERY + LIVE DESK CHAT + API KEY MASKING CHECK
        disc = httpx.get(f"{base}/api/ai/discover", timeout=8.0).json()
        assert "servers" in disc and "lmstudio" in disc["servers"] and "ollama" in disc["servers"] and "llamacpp" in disc["servers"]
        assert len(disc.get("clis", [])) == 6
        chat = httpx.post(
            f"{base}/api/ai/chat",
            json={"question": "Summarize all live desks", "window_minutes": 15, "lang": "en"},
            timeout=10.0,
        ).json()
        assert chat.get("offline_fallback") is True
        assert chat.get("context_stats", {}).get("tiles_count") == 6
        assert len(chat.get("answer", "")) > 40
        # Verify secret API key masking on PUT/GET /api/settings!
        cur_s = httpx.get(f"{base}/api/settings", timeout=5.0).json()
        cur_s["ai"]["provider"] = "openai"
        cur_s["ai"]["api_key"] = "sk-test-secret-99998888"
        saved_s = httpx.put(f"{base}/api/settings", json=cur_s, timeout=5.0).json()
        assert saved_s["ai"]["has_api_key"] is True
        assert "99998888" not in saved_s["ai"]["api_key"] or "••••" in saved_s["ai"]["api_key"]
        assert "secret" not in saved_s["ai"]["api_key"]
        print("[9/9] V3 AI Discovery, Grounded Live Desk Chat & Secret API Key Masking PASSED!")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=6.0)
        except Exception:
            srv.kill()
        time.sleep(1.0)
        leftover_workers = [
            p.pid
            for p in psutil.process_iter(["cmdline"])
            if "stream_worker.py" in " ".join(p.info.get("cmdline") or [])
        ]
        leftover_children = [pid for pid in server_child_pids if psutil.pid_exists(pid)]
        shutil.rmtree(tmp_data, ignore_errors=True)
        assert not leftover_workers, f"Leaked worker processes: {leftover_workers}"
        assert not leftover_children, f"Leaked child processes (incl. ffmpeg): {leftover_children}"
        print("ALL 8/8 E2E CHECKS + ZERO-ORPHAN CLEAN SHUTDOWN PASSED!")


if __name__ == "__main__":
    main()
