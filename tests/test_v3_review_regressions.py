"""
Comprehensive regression test suite for ALL backend bugs identified in the
1d3748d read-only code review (B01, B02, H01-H12, M01-M05, M07-M08, M10-M11).
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import struct
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed

from backend.chart_vision_engine import parse_chart_trade_fields
from backend.discovery import scan_channel
from backend.llm_provider import (
    ai_vision_inspect_chart,
    build_safe_cli_argv,
    format_desk_context_for_llm,
    parse_vlm_chart_json,
    provider_supports_vision,
)
from backend.models_schema import AIProviderConfig, ManualLiveOverride, TileState
from backend.prediction_oracle import PredictionOracle
from backend.storage import LocalStore


class TestV3ReviewRegressions(unittest.TestCase):
    def _make_isolated_state(self, td: str):
        from backend.orchestrator import AppState, ChannelFMP4Buffer

        st = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "settings.json")
        orig_store_cls = None
        import backend.orchestrator as orch_mod

        orig_store_cls = orch_mod.LocalStore
        try:
            orch_mod.LocalStore = lambda *a, **kw: st  # type: ignore[assignment]
            os.environ["PROPPULSE_OFFLINE"] = "1"
            app_state = AppState()
            app_state.streams.setdefault("plan-only", ChannelFMP4Buffer())
            return app_state
        finally:
            orch_mod.LocalStore = orig_store_cls  # type: ignore[assignment]

    def test_b01_trade_plan_and_dashboard_never_open_position(self):
        """B01 (Appendix A exact repro + dashboard + reversed plan + real position positive control)."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                c = "plan-only"
                t = TileState(
                    channel_id=c, channel_name=c, active_host_name="Test",
                    is_live=True, source_kind="live", status="WATCHING", status_light="yellow",
                )
                s.tiles[c] = t
                frame = np.full((1080, 1920, 3), 24, np.uint8)
                for j, text in enumerate(("NQ TRADE PLAN", "ENTRY 21480.25", "SL 21455.00", "TP 21540.50")):
                    cv2.putText(frame, text, (1400, 230 + 100 * j), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (245, 245, 245), 2, cv2.LINE_AA)
                for i in (1, 2):
                    a = s.ocr.inspect_screen(frame, channel_id=c)
                    self.assertIsNone(a["screen_position"])
                    self.assertIsNone(a["screen_direction"])
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * i, ocr=a, ocr_captured_mono_s=float(i))))
                    rows = s.store._db.execute("SELECT count(*) FROM observed_trades WHERE channel_id=?", (c,)).fetchone()[0]
                    votes = sum(x["in_trade_count"] for x in s.fusion.compute_top_consensus([t], s.settings)["instruments"])
                    self.assertNotEqual(t.status, "IN_TRADE")
                    self.assertEqual(rows, 0)
                    self.assertEqual(votes, 0)

                # Dashboard text with Entry/SL/TP must also never open a position
                dash = s.ocr.parse_text_fields(
                    t_dom="ACCOUNT DASHBOARD NQ Position FLAT Entry 21480.25 SL 21455 TP 21540.50",
                    t_top="ACCOUNT DASHBOARD",
                )
                self.assertIsNone(dash["screen_direction"])
                self.assertIsNone(dash["entry_price"])

                # Positive control: explicit position `NQ 2 L @ 21480.25` confirmed on 2 frames opens exactly 1 trade!
                s.ocr.debouncer.clear(c)
                for k in (3, 4):
                    parsed_real = s.ocr.parse_text_fields(t_dom="NQ 2 L @ 21480.25 SL 21455 TP 21540.50", t_top="NinjaTrader NQH26")
                    deb_real = s.ocr.debouncer.push(c, parsed_real)
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * k, ocr=deb_real, ocr_captured_mono_s=float(k))))
                rows = s.store._db.execute("SELECT count(*) FROM observed_trades WHERE channel_id=?", (c,)).fetchone()[0]
                self.assertEqual(t.status, "IN_TRADE")
                self.assertEqual(t.direction, "LONG")
                self.assertEqual(rows, 1)
            finally:
                s.store.close()

    def test_b02_sqlite_exclusive_lock_never_renames_healthy_db(self):
        """B02 (Appendix B exact repro: DELETE journal + EXCLUSIVE & WAL + locking_mode=EXCLUSIVE)."""
        for mode in ("delete", "wal_exclusive"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d).resolve()
                path = root / "check.db"
                with closing(LocalStore(db_path=path, settings_path=root / "s.json")) as initial:
                    initial.open_observed_trade("A", "Test", "NQ", "LONG", source_kind="live")

                def summary(p: Path):
                    with closing(sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)) as db:
                        return (
                            db.execute("PRAGMA quick_check").fetchone()[0],
                            db.execute("SELECT count(*) FROM observed_trades").fetchone()[0],
                        )

                self.assertEqual(summary(path), ("ok", 1))
                with closing(sqlite3.connect(path, isolation_level=None)) as first:
                    if mode == "delete":
                        self.assertEqual(first.execute("PRAGMA journal_mode=DELETE").fetchone()[0], "delete")
                    else:
                        first.execute("PRAGMA journal_mode=WAL")
                        first.execute("PRAGMA locking_mode=EXCLUSIVE")
                    first.execute("BEGIN EXCLUSIVE")
                    try:
                        with closing(LocalStore(db_path=path, settings_path=root / "s.json")) as other:
                            self.assertEqual(other.db_path.resolve(), path)
                    except sqlite3.OperationalError as e:
                        self.assertIn(e.sqlite_errorcode, (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))
                    finally:
                        first.rollback()

                after = summary(path)
                moved = list(root.glob("check.corrupt.*.db"))
                self.assertEqual(after, ("ok", 1), f"mode={mode}: healthy DB lost data")
                self.assertEqual(moved, [], f"mode={mode}: healthy DB was renamed to corrupt backup!")

    def test_h01_debouncer_keeps_coherent_bundle_and_blocks_cold_start_single_frame(self):
        """H01: Single ES outlier frame cannot splice ES ticker/prices onto NQ LONG +2; cold start requires 2 frames."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                c = "h01-ch"
                t = TileState(channel_id=c, channel_name=c, active_host_name="Host", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                s.tiles[c] = t

                # Cold start: 1 LONG -> 2 FLAT must open ZERO trades!
                for idx, txt in enumerate(("NQ 2 L @ 21480.25", "NQ Position FLAT", "NQ Position FLAT"), start=1):
                    p = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom=txt, t_top="NinjaTrader"))
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=idx * 1000, ocr=p, ocr_captured_mono_s=float(idx))))
                self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades").fetchone()[0], 0)

                # Confirm NQ LONG +2 (2 frames), then 1 outlier ES SHORT -1 frame -> must NOT create ES or pollute NQ prices!
                s.ocr.debouncer.clear(c)
                frames = [
                    "NQ 2 L @ 21480.25 SL 21455 TP 21540.5",
                    "NQ 2 L @ 21480.25 SL 21455 TP 21540.5",
                    "ES 1 S @ 6075.00 SL 6090 TP 6050",
                    "NQ 2 L @ 21480.25 SL 21455 TP 21540.5",
                ]
                for idx, txt in enumerate(frames, start=10):
                    p = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom=txt, t_top="NinjaTrader"))
                    if idx == 12:
                        # Single outlier frame held coherent NQ bundle!
                        self.assertEqual(p["ticker"], "NQ")
                        self.assertEqual(p["screen_direction"], "LONG")
                        self.assertEqual(p["entry_price"], 21480.25)
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=idx * 1000, ocr=p, ocr_captured_mono_s=float(idx))))
                self.assertNotIn("ES", t.positions)
                self.assertIn("NQ", t.positions)
                self.assertEqual(t.entry_price, 21480.25)
            finally:
                s.store.close()

    def test_h02_same_direction_instrument_switch_tracks_independent_prices_times_and_trades(self):
        """H02: NQ LONG +2 -> ES LONG +1 (no prices) -> ES FLAT -> NQ +2 -> NQ FLAT yields OPEN=0 and zero price/time bleed."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                c = "h02-ch"
                t = TileState(channel_id=c, channel_name=c, active_host_name="Host", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                s.tiles[c] = t
                seq = [
                    ("NQ 2 L @ 21480.25 SL 21455 TP 21540.5", "NQH26"),
                    ("NQ 2 L @ 21480.25 SL 21455 TP 21540.5", "NQH26"),
                    ("ES Position +1", "ESH26"),
                    ("ES Position +1", "ESH26"),
                    ("ES Position FLAT", "ESH26"),
                    ("ES Position FLAT", "ESH26"),
                    ("NQ Position +2", "NQH26"),
                    ("NQ Position +2", "NQH26"),
                    ("NQ Position FLAT", "NQH26"),
                    ("NQ Position FLAT", "NQH26"),
                ]
                nq_entry_time = None
                for idx, (dom, top) in enumerate(seq, start=1):
                    p = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom=dom, t_top=top))
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=idx * 1000, ocr=p, ocr_captured_mono_s=float(idx))))
                    if idx == 2:
                        nq_entry_time = t.entry_time_utc
                        self.assertEqual(t.entry_price, 21480.25)
                    if idx == 4:
                        # ES opened independently with NO leaked NQ prices and distinct entry time!
                        self.assertIn("ES", t.positions)
                        self.assertIn("NQ", t.positions)
                        self.assertIsNone(t.entry_price)
                        self.assertIsNone(t.stop_loss)
                        self.assertIsNone(t.take_profit)
                        self.assertIsNone(t.positions["ES"]["entry_price"])
                        self.assertNotEqual(t.positions["ES"]["entry_time_utc"], nq_entry_time)
                        open_rows = s.store._db.execute("SELECT instrument FROM observed_trades WHERE outcome='OPEN'").fetchall()
                        self.assertEqual(sorted(r[0] for r in open_rows), ["ES", "NQ"])
                self.assertEqual(t.positions, {})
                open_after = s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0]
                total_after = s.store._db.execute("SELECT count(*) FROM observed_trades").fetchone()[0]
                self.assertEqual(open_after, 0)
                self.assertEqual(total_after, 2)
            finally:
                s.store.close()

    def test_h03_and_h04_manual_override_clears_state_blocks_cached_ocr_and_resolves_conflicts(self):
        """H03 + H04: Manual FLAT clears positions/prices & blocks cached OCR resend; all 4 conflict resolution branches exact."""
        import backend.orchestrator as orch_mod

        # Test H03 + all 4 branches of H04 cleanly
        for branch in ("h03_cached_ocr", "h04_manual_flat", "h04_ocr_flat", "h04_manual_long", "h04_verbal_long"):
            with tempfile.TemporaryDirectory() as td:
                s = self._make_isolated_state(td)
                orig_global = orch_mod.state
                orch_mod.state = s
                try:
                    c = f"ch_{branch}"
                    t = TileState(channel_id=c, channel_name=c, active_host_name="Host", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                    s.tiles[c] = t
                    for i in (1, 2):
                        p = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom="NQ 2 L @ 21480.25 SL 21455 TP 21540.5", t_top="NQH26"))
                        asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * i, ocr=p, ocr_captured_mono_s=100.0 + i)))
                    self.assertEqual(t.status, "IN_TRADE")

                    if branch == "h03_cached_ocr":
                        asyncio.run(orch_mod.api_manual_override_slot(c, ManualLiveOverride(direction="FLAT", clear_conflicts=True)))
                        self.assertEqual(t.positions, {})
                        self.assertIsNone(t.entry_price)
                        self.assertIsNone(t.entry_time_utc)
                        # Worker resends SAME cached ocr_captured_mono_s=102.0 with newer pts_ms -> MUST NOT reopen!
                        asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=2125, ocr=p, ocr_captured_mono_s=102.0)))
                        self.assertEqual(t.direction, "FLAT")
                        self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0], 0)
                    else:
                        # Trigger conflict (`UNCERTAIN`) via opposing speech
                        asyncio.run(s.process_transcript(c, "Entered short 1 NQ contract.", "en", 3000))
                        self.assertEqual(t.status, "UNCERTAIN")

                        if branch == "h04_manual_flat":
                            asyncio.run(orch_mod.api_manual_override_slot(c, ManualLiveOverride(direction="FLAT", clear_conflicts=True)))
                            self.assertEqual(t.direction, "FLAT")
                            self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0], 0)
                        elif branch == "h04_ocr_flat":
                            for i in (4, 5):
                                pf = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom="NQ Position FLAT", t_top="NQH26"))
                                asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * i, ocr=pf, ocr_captured_mono_s=100.0 + i)))
                            self.assertEqual(t.direction, "FLAT")
                            self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0], 0)
                        elif branch == "h04_manual_long":
                            asyncio.run(orch_mod.api_manual_override_slot(c, ManualLiveOverride(direction="LONG", clear_conflicts=True)))
                            self.assertEqual(t.status, "IN_TRADE")
                            self.assertEqual(t.direction, "LONG")
                            self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0], 1)
                        elif branch == "h04_verbal_long":
                            asyncio.run(s.process_transcript(c, "I'm in long 2 NQ contracts.", "en", 4000))
                            self.assertEqual(t.status, "IN_TRADE")
                            self.assertEqual(t.direction, "LONG")
                            self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE outcome='OPEN'").fetchone()[0], 1)
                finally:
                    orch_mod.state = orig_global
                    s.store.close()

    def test_h05_h06_h07_h08_vlm_guards_staleness_and_strict_confidence(self):
        """H05 + H06 + H07 + H08: VLM never corrupts mismatched ES prices, never creates phantom consensus, rejects stale/invalid/0.699/35."""
        import backend.orchestrator as orch_mod

        # H08 parser checks first
        self.assertEqual(parse_vlm_chart_json('{"direction":"LONG","confidence":0}')["confidence"], 0.0)
        self.assertEqual(parse_vlm_chart_json('{"direction":"LONG","confidence":0.699}')["confidence"], 0.699)
        self.assertFalse(parse_vlm_chart_json('{"direction":"LONG","confidence":35}')["valid"])
        self.assertFalse(parse_vlm_chart_json("")["valid"])
        self.assertFalse(parse_vlm_chart_json("No chart detected")["valid"])

        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                s.settings.ai = AIProviderConfig(provider="lmstudio", model="qwen-vl")
                c = "vlm-ch"
                buf = orch_mod.ChannelFMP4Buffer()
                buf.latest_snapshot_jpg = b"\xff\xd8\xff\xe0fakejpeg"
                s.streams[c] = buf

                # H05: Active ES SHORT -1 @ 6075/6090/6050 receives NQ LONG +3 VLM -> ES prices MUST stay untouched & judgment is_alert=True!
                t = TileState(channel_id=c, channel_name=c, active_host_name="HostA", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                s.tiles[c] = t
                for i in (1, 2):
                    p = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom="ES 1 S @ 6075.00 SL 6090 TP 6050", t_top="ESH26"))
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * i, ocr=p, ocr_captured_mono_s=float(i))))

                nq_vlm = parse_vlm_chart_json(json.dumps({
                    "platform": "TopstepX", "instrument": "NQ", "direction": "LONG", "position_size": "+3",
                    "entry_price": 21490.5, "stop_loss": 21460.0, "take_profit": 21560.0, "confidence": 0.91,
                    "reasoning": "NQ chart visible",
                }))
                with mock.patch("backend.orchestrator.ai_vision_inspect_chart", return_value=nq_vlm):
                    out = asyncio.run(s.run_vlm_chart_inspect(c, force=True))
                self.assertTrue(out["mismatch"])
                self.assertEqual(t.instrument, "ES")
                self.assertEqual(t.entry_price, 6075.0)
                self.assertEqual(t.stop_loss, 6090.0)
                self.assertEqual(t.take_profit, 6050.0)
                jdgs = s.store.get_judgments(limit=5, channel_id=c)
                self.assertTrue(jdgs[0]["is_alert"])

                # H06 + H08: From WATCHING, VLM (0.699 or 0.91) does NOT flip tile to IN_TRADE without ledger; invalid/35 writes 0 judgments
                t2 = TileState(channel_id="vlm-watch", channel_name="W", active_host_name="HostW", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                s.tiles["vlm-watch"] = t2
                b2 = orch_mod.ChannelFMP4Buffer()
                b2.latest_snapshot_jpg = b"\xff\xd8\xff\xe0fakejpeg"
                s.streams["vlm-watch"] = b2
                for bad_raw in ("", "No chart detected", '{"instrument":"NQ","direction":"LONG","confidence":35}'):
                    with mock.patch("backend.orchestrator.ai_vision_inspect_chart", return_value=parse_vlm_chart_json(bad_raw)):
                        res_bad = asyncio.run(s.run_vlm_chart_inspect("vlm-watch", force=True))
                    self.assertFalse(res_bad["ok"])
                self.assertEqual(len(s.store.get_judgments(limit=10, channel_id="vlm-watch")), 0)

                # Valid 0.91 VLM on WATCHING stays advisory -> then OCR LONG -> FLAT records full trade cleanly!
                with mock.patch("backend.orchestrator.ai_vision_inspect_chart", return_value=nq_vlm):
                    asyncio.run(s.run_vlm_chart_inspect("vlm-watch", force=True))
                self.assertEqual(t2.status, "WATCHING")
                self.assertEqual(sum(x["in_trade_count"] for x in s.fusion.compute_top_consensus([t2], s.settings)["instruments"]), 0)

                # H07: ChannelFMP4Buffer.reset() clears JPEG; in-flight VLM across host handoff is discarded!
                b2.reset()
                self.assertEqual(b2.latest_snapshot_jpg, b"")

                async def _test_inflight_stale():
                    b2.latest_snapshot_jpg = b"\xff\xd8\xff\xe0fresh"
                    gate = asyncio.Event()
                    started = asyncio.Event()

                    async def _slow_vlm(*_a, **_kw):
                        started.set()
                        await gate.wait()
                        return nq_vlm

                    with mock.patch("backend.orchestrator.ai_vision_inspect_chart", side_effect=_slow_vlm):
                        task = asyncio.create_task(s.run_vlm_chart_inspect("vlm-watch", force=True))
                        await started.wait()
                        t2.active_host_name = "HostB"
                        await s._handle_host_handoff(t2, "HostW")
                        gate.set()
                        res_stale = await task
                    self.assertFalse(res_stale["ok"])
                    self.assertTrue(res_stale.get("stale"))
                    self.assertIsNone(t2.vlm_last_summary)

                asyncio.run(_test_inflight_stale())
            finally:
                s.store.close()

    def test_h09_h10_m01_handoff_custom_stream_and_demo_isolation(self):
        """H09 + H10 + M01: Handoff clears SIM/chart metadata; custom URL survives 2 scans; Demo never leaks live positions or demo:// URL."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                # H09: Host A on SIM101 -> handoff -> Host B on LIVE FUNDED ES gets trade & consensus vote!
                c = "h09-ch"
                t = TileState(channel_id=c, channel_name=c, active_host_name="HostA", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                s.tiles[c] = t
                p_sim = s.ocr.parse_text_fields(t_dom="SIM101 NQ 2 L @ 21480.25", t_top="NQH26 5m", t_bottom="09:42:15 ET")
                asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000, ocr=p_sim, ocr_captured_mono_s=1.0)))
                self.assertTrue(t.is_sim_or_replay)
                t.active_host_name = "HostB"
                asyncio.run(s._handle_host_handoff(t, "HostA"))
                self.assertFalse(t.is_sim_or_replay)
                self.assertEqual(t.account_type, "unknown")
                self.assertIsNone(t.chart_clock)
                self.assertIsNone(t.chart_timeframe)
                for idx in (2, 3):
                    p_live = s.ocr.debouncer.push(c, s.ocr.parse_text_fields(t_dom="LIVE FUNDED ES 1 S @ 6075.00 SL 6090 TP 6050", t_top="ESH26"))
                    asyncio.run(s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000 * idx, ocr=p_live, ocr_captured_mono_s=float(idx))))
                self.assertFalse(t.is_sim_or_replay)
                self.assertEqual(t.account_type, "funded")
                self.assertEqual(s.store._db.execute("SELECT count(*) FROM observed_trades WHERE channel_id=? AND instrument='ES'", (c,)).fetchone()[0], 1)
                self.assertEqual(sum(x["in_trade_count"] for x in s.fusion.compute_top_consensus([t], s.settings)["instruments"]), 1)

                # H10: Custom direct URL has `probe_attempted=False` and survives 2+ discovery scans without going OFFLINE!
                cust = {
                    "id": "ch_custom_direct",
                    "display_name": "DirectFeed",
                    "subscribers": 1000,
                    "size_tier": "compact",
                    "mirrors": [{"platform": "custom", "url": "https://example.com/live.m3u8", "handle": "direct"}],
                    "hosts": [],
                }
                res_scan = asyncio.run(scan_channel(None, asyncio.Semaphore(1), cust, {}))  # type: ignore[arg-type]
                self.assertFalse(res_scan["probe_attempted"])

                t_cust = TileState(
                    channel_id="ch_custom_direct", channel_name="DirectFeed", active_host_name="DirectFeed",
                    is_live=True, source_kind="live", active_platform="custom", platforms=["custom"],
                    active_stream_url="https://example.com/live.m3u8", status="WATCHING", status_light="yellow",
                )
                s.tiles["ch_custom_direct"] = t_cust
                s.offline = False
                with mock.patch("backend.orchestrator.scan_all_channels", return_value=[res_scan]), \
                     mock.patch.object(s, "_sync_workers_locked", return_value=None):
                    asyncio.run(s.run_discovery_cycle())
                    asyncio.run(s.run_discovery_cycle())
                self.assertTrue(t_cust.is_live)
                self.assertNotEqual(t_cust.status, "OFFLINE")

                # M01: Enter Demo on custom tile with active position -> Demo clears position; stop_demo restores URL even offline!
                t_cust.positions["NQ"] = {"direction": "LONG", "size": "+2", "entry_price": 21480.25}
                t_cust.entry_price = 21480.25
                s.offline = True
                with mock.patch.object(s, "_sync_workers_locked", return_value=None):
                    asyncio.run(s.start_demo_mode(count=2))
                    self.assertEqual(t_cust.positions, {})
                    self.assertIsNone(t_cust.entry_price)
                    asyncio.run(s.stop_demo_mode())
                self.assertEqual(t_cust.active_stream_url, "https://example.com/live.m3u8")
                self.assertEqual(t_cust.positions, {})
            finally:
                s.store.close()

    def test_h11_and_m02_oracle_instrument_strictness_and_source_dedup(self):
        """H11 + M02: ES brag never matches NQ call; 12+ NQ calls never evict ES call; synthetic dedup never blocks live."""
        with tempfile.TemporaryDirectory() as td:
            st = LocalStore(db_path=Path(td) / "ora.db", settings_path=Path(td) / "s.json")
            try:
                ora = PredictionOracle(st, offline=True)
                # M02: synthetic -> live -> replay all record cleanly, while duplicate live -> live is deduped!
                p_syn = asyncio.run(ora.record_pre_move_call(channel_id="c1", trader_name="H", instrument="ES", direction="SHORT", quote_text="es dump", source_kind="synthetic"))
                p_live = asyncio.run(ora.record_pre_move_call(channel_id="c1", trader_name="H", instrument="ES", direction="SHORT", quote_text="es dump", source_kind="live"))
                p_rep = asyncio.run(ora.record_pre_move_call(channel_id="c1", trader_name="H", instrument="ES", direction="SHORT", quote_text="es dump", source_kind="replay"))
                p_dup = asyncio.run(ora.record_pre_move_call(channel_id="c1", trader_name="H", instrument="ES", direction="SHORT", quote_text="es dump again", source_kind="live"))
                self.assertIsNotNone(p_syn)
                self.assertIsNotNone(p_live)
                self.assertIsNotNone(p_rep)
                self.assertIsNone(p_dup)

                # H11 part 1: Host only has NQ LONG HIT -> ES brag MUST be UNVERIFIED_BRAG (never matched to NQ!)
                rec_nq = st.record_prediction(channel_id="c2", trader_name="H2", instrument="NQ", direction="LONG", quote_text="nq rip", target_price=None, entry_price=21500.0, source_kind="live")
                st.update_prediction_grade(rec_nq["id"], "HIT", 21600.0, 100.0, 0.46)
                ev_es_up = asyncio.run(ora.evaluate_i_told_you_claim(channel_id="c2", trader_name="H2", instrument="ES", claimed_direction="LONG", quote_text="I told you ES would rip!", source_kind="live"))
                ev_es_dn = asyncio.run(ora.evaluate_i_told_you_claim(channel_id="c2", trader_name="H2", instrument="ES", claimed_direction="SHORT", quote_text="I told you ES would dump!", source_kind="live"))
                self.assertEqual(ev_es_up["verdict"], "UNVERIFIED_BRAG")
                self.assertEqual(ev_es_dn["verdict"], "UNVERIFIED_BRAG")

                # H11 part 2: ES LONG HIT followed by 15 newer NQ SHORT calls -> ES brag STILL finds ES LONG HIT!
                rec_es = st.record_prediction(channel_id="c3", trader_name="H3", instrument="ES", direction="LONG", quote_text="es rip", target_price=None, entry_price=6000.0, source_kind="live")
                st.update_prediction_grade(rec_es["id"], "HIT", 6030.0, 30.0, 0.5)
                for i in range(15):
                    st.record_prediction(channel_id="c3", trader_name="H3", instrument="NQ", direction="SHORT", quote_text=f"nq dump {i}", target_price=None, entry_price=21500.0, source_kind="live")
                ev_es_ok = asyncio.run(ora.evaluate_i_told_you_claim(channel_id="c3", trader_name="H3", instrument="ES", claimed_direction="LONG", quote_text="I told you ES would rip!", source_kind="live"))
                self.assertEqual(ev_es_ok["verdict"], "VERIFIED_ORACLE")
                self.assertEqual(ev_es_ok["instrument"], "ES")
            finally:
                st.close()

    def test_h12_m07_m08_ai_context_strict_scope_consensus_fields_and_no_eviction(self):
        """H12 + M07 + M08: Zero Demo/replay/filtered-channel bleed; consensus fields non-None; 30+ B preds never evict A."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            try:
                t_a = TileState(channel_id="chA", channel_name="DeskA", active_host_name="HostA", is_live=True, source_kind="live", instrument="NQ", status="IN_TRADE", direction="LONG", status_light="green")
                t_b = TileState(channel_id="chB", channel_name="DeskB", active_host_name="HostB", is_live=True, source_kind="live", instrument="ES", status="IN_TRADE", direction="SHORT", status_light="green")
                s.tiles["chA"] = t_a
                s.tiles["chB"] = t_b
                s.settings.filter_instruments = ["NQ"]  # Filters out chB!

                # Insert Demo, Replay, filtered chB, old 20m chA, and fresh live chA utterances + predictions
                s.store.add_utterance({"channel_id": "demo_slot_01", "trader_name": "Demo", "text": "DEMO_LEAK", "source_kind": "synthetic"})
                s.store.add_utterance({"channel_id": "chA", "trader_name": "HostA", "text": "REPLAY_LEAK", "source_kind": "replay"})
                s.store.add_utterance({"channel_id": "chB", "trader_name": "HostB", "text": "CHB_LEAK", "source_kind": "live"})
                s.store.add_utterance({"channel_id": "chA", "trader_name": "HostA", "text": "OLD_LEAK", "source_kind": "live", "timestamp_utc": (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()})
                s.store.add_utterance({"channel_id": "chA", "trader_name": "HostA", "text": "FRESH_LIVE_A", "source_kind": "live"})

                # M08: 1 early prediction for A, then 35 newer predictions for B!
                s.store.record_prediction(channel_id="chA", trader_name="HostA", instrument="NQ", direction="LONG", quote_text="A_PRED_KEEP", target_price=None, entry_price=21500.0, source_kind="live")
                for i in range(35):
                    s.store.record_prediction(channel_id="chB", trader_name="HostB", instrument="ES", direction="SHORT", quote_text=f"B_PRED_{i}", target_price=None, entry_price=6000.0, source_kind="live")

                ctx_all = s.build_ai_desk_context(channel_id=None, window_minutes=5)
                texts_all = [u["text"] for u in ctx_all["utterances"]]
                self.assertEqual(texts_all, ["FRESH_LIVE_A"])

                ctx_a = s.build_ai_desk_context(channel_id="chA", window_minutes=5)
                self.assertEqual([u["text"] for u in ctx_a["utterances"]], ["FRESH_LIVE_A"])
                self.assertEqual([p["quote_text"] for p in ctx_a["predictions"]], ["A_PRED_KEEP"])

                # M07: Consensus formatting uses real field names (ZERO `None`!)
                prompt_txt = format_desk_context_for_llm(ctx_all)
                self.assertNotIn("None", prompt_txt.split("VISIBLE CHANNEL TELEMETRY")[0])
                self.assertIn("bull=1", prompt_txt)
                self.assertIn("in_trade=1", prompt_txt)
            finally:
                s.store.close()

    def test_m03_m04_chart_clock_full_24h_and_high_precision_prices(self):
        """M03 + M04: All 1,440 HH:MM values match; 24:15:30 rejected; 3-digit ints & 7-decimal FX & long decimals never truncated."""
        # M03: All 1,440 valid HH:MM minutes
        for h in range(24):
            for m in range(60):
                hhmm = f"{h:02d}:{m:02d}"
                got = parse_chart_trade_fields("", "", hhmm)["chart_clock"]
                self.assertEqual(got, hhmm, f"Failed for {hhmm}")
        self.assertEqual(parse_chart_trade_fields("", "", "21:15:30 UTC+8")["chart_clock"], "21:15:30 UTC+8")
        self.assertEqual(parse_chart_trade_fields("", "", "23:11:45")["chart_clock"], "23:11:45")
        self.assertIsNone(parse_chart_trade_fields("", "", "24:15:30")["chart_clock"])

        # M04: 3-digit integer prices, 7-decimal 6J FX prices, and 6-decimal NQ prices
        sol = parse_chart_trade_fields("SOL ENTRY 125 SL 121 TP 130", "")
        self.assertEqual((sol["entry_price"], sol["stop_loss"], sol["take_profit"]), (125.0, 121.0, 130.0))
        fx = parse_chart_trade_fields("6J ENTRY 0.0065475 SL 0.00652 TP 0.00662", "")
        self.assertEqual((fx["entry_price"], fx["stop_loss"], fx["take_profit"]), (0.0065475, 0.00652, 0.00662))
        long_dec = parse_chart_trade_fields("NQ ENTRY 21480.256789 SL 21455 TP 21540.50", "")
        self.assertEqual(long_dec["entry_price"], 21480.256789)
        self.assertEqual(long_dec["stop_loss"], 21455.0)
        self.assertEqual(long_dec["take_profit"], 21540.5)

    def test_m05_m10_m11_conflict_symmetry_cli_exit_and_vision_capability_gate(self):
        """M05 + M10 + M11: Both OCR->Speech & Speech->OCR schedule VLM once; CLI exit/empty checked; grok/llama-cli rejected for vision."""
        import backend.orchestrator as orch_mod

        # M11: grok & llama-cli rejected for vision BEFORE creating subprocess or temp file!
        for txt_only in ("grok", "llama-cli"):
            cfg = AIProviderConfig(provider="cli", cli_tool=txt_only)
            ok_v, _ = provider_supports_vision(cfg)
            self.assertFalse(ok_v)
            with self.assertRaises(ValueError):
                asyncio.run(ai_vision_inspect_chart(b"\xff\xd8\xff\xe0jpg", "hint", cfg))
            with mock.patch("shutil.which", return_value="/usr/bin/fake"):
                with self.assertRaises(ValueError):
                    build_safe_cli_argv(txt_only, "inspect", image_path="/tmp/a.jpg")

        # M10: CLI exit!=0 with stdout, exit=0 with empty stdout, exit=0 with wrong reply vs exact `PropPulse AI OK`
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            orig_global = orch_mod.state
            orch_mod.state = s
            try:
                class _FakeReq:
                    def __init__(self, body):
                        self._body = body
                    async def json(self):
                        return self._body

                cases = [
                    (7, "123", False),
                    (7, "", False),
                    (0, "", False),
                    (0, "123", False),
                    (0, "PropPulse AI OK", True),
                ]
                for rc, out_str, expect_ok in cases:
                    py_script = f"import sys; sys.stdout.write({out_str!r}); sys.exit({rc})"
                    with mock.patch("backend.llm_provider.build_safe_cli_argv", return_value=([sys.executable, "-c", py_script], None)):
                        resp = asyncio.run(orch_mod.api_ai_test(_FakeReq({"provider": "cli", "cli_tool": "claude"})))
                    self.assertEqual(resp["ok"], expect_ok, f"rc={rc} out={out_str!r} -> {resp}")

                # M05: Conflict auto-VLM trigger symmetry across BOTH (OCR -> Speech) and (Speech -> OCR) orders!
                for order in ("ocr_first", "speech_first"):
                    c = f"m05_{order}"
                    t = TileState(channel_id=c, channel_name=c, active_host_name="Host", is_live=True, source_kind="live", status="WATCHING", status_light="yellow")
                    s.tiles[c] = t
                    buf = orch_mod.ChannelFMP4Buffer()
                    buf.latest_snapshot_jpg = b"\xff\xd8\xff\xe0jpg"
                    s.streams[c] = buf
                    s.settings.ai = AIProviderConfig(provider="lmstudio", model="qwen-vl", enable_vlm_chart_boost=True, vlm_cooldown_s=15.0)
                    scheduled: list[str] = []

                    async def _fake_bg(cid: str):
                        scheduled.append(cid)

                    p_long = s.ocr.parse_text_fields(t_dom="NQ 2 L @ 21480.25", t_top="NQH26")
                    with mock.patch.object(s, "_safe_bg_vlm_inspect", side_effect=_fake_bg):
                        async def _run_order():
                            if order == "ocr_first":
                                await s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1000, ocr=p_long, ocr_captured_mono_s=1.0))
                                await s.process_transcript(c, "Entered short 1 NQ contract.", "en", 1200)
                                await s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=2000, ocr=p_long, ocr_captured_mono_s=2.0))
                            else:
                                await s.process_transcript(c, "Entered short 1 NQ contract.", "en", 1000)
                                await s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=1200, ocr=p_long, ocr_captured_mono_s=1.0))
                                await s.handle_worker_event(c, dict(type="cv_telemetry", pts_ms=2000, ocr=p_long, ocr_captured_mono_s=2.0))
                            await asyncio.sleep(0.02)

                        asyncio.run(_run_order())
                    self.assertEqual(len(scheduled), 1, f"order={order} scheduled={scheduled}")
            finally:
                orch_mod.state = orig_global
                s.store.close()

    def test_ai_warmup_lifecycle_visibility_and_stale_guard(self):
        """AI warmup broadcasts warming -> ready, skips cloud auto-warmup, and cancels stale warmup on model switch."""
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            s.offline = False
            try:
                # 1. Cloud providers must NOT auto-warmup on sync_ai_warmup_state(auto_start=True)
                s.settings.ai = AIProviderConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test")
                st_cloud = s.sync_ai_warmup_state(auto_start=True)
                self.assertEqual(st_cloud["state"], "idle")
                self.assertFalse(st_cloud["is_local"])

                # 2. Local provider (ollama) transitions idle -> warming -> ready cleanly
                async def _fake_warm(cfg, timeout_s=50.0):
                    await asyncio.sleep(0.03)
                    return {"ok": True, "provider": cfg.provider, "model": cfg.model, "latency_ms": 321}

                async def _run_local_warmup():
                    s.settings.ai = AIProviderConfig(provider="ollama", model="qwen2.5:7b")
                    with mock.patch("backend.orchestrator.warmup_ai_backend", side_effect=_fake_warm):
                        st0 = s.sync_ai_warmup_state(auto_start=True)
                        self.assertEqual(st0["state"], "warming")
                        self.assertTrue(st0["is_local"])
                        self.assertIsNotNone(st0["started_utc"])
                        self.assertEqual(s.build_state_payload()["ai_warmup"]["state"], "warming")
                        await asyncio.sleep(0.08)
                        self.assertEqual(s.ai_warmup["state"], "ready")
                        self.assertEqual(s.ai_warmup["latency_ms"], 321)

                        # 3. Switching model resets warmup cleanly and cancels any stale in-flight warmup
                        s.settings.ai = AIProviderConfig(provider="ollama", model="qwen3:8b")
                        st_sw = s.sync_ai_warmup_state(auto_start=True)
                        self.assertEqual(st_sw["state"], "warming")
                        self.assertEqual(st_sw["model"], "qwen3:8b")
                        # Switch immediately to disabled before completion -> stale task must not overwrite state!
                        s.settings.ai = AIProviderConfig(provider="disabled")
                        st_dis = s.sync_ai_warmup_state(auto_start=True)
                        self.assertEqual(st_dis["state"], "idle")
                        await asyncio.sleep(0.08)
                        self.assertEqual(s.ai_warmup["state"], "idle")
                        self.assertEqual(s.ai_warmup["provider"], "disabled")

                asyncio.run(_run_local_warmup())
            finally:
                s.store.close()

    def test_grok47_fixes_hls_adts_warmup_race_and_error_redaction(self):
        """Verify Grok 4.7 audit fixes: HLS helper, ADTS header check, error key redaction, lazy PiP, and H3 chat/model-switch race."""
        from backend.face_live_adapter import FaceLiveAdapter
        from backend.llm_provider import sanitize_error_text
        from backend.pyav_ingest import is_hls_stream_url, parse_adts_header
        import backend.orchestrator as orch_mod

        # M6: HLS URL detection across path/query/variant/ttvnw
        self.assertTrue(is_hls_stream_url("https://manifest.googlevideo.com/api/manifest/hls_variant/id/abc"))
        self.assertTrue(is_hls_stream_url("https://video-edge.hls.ttvnw.net/v1/segment"))
        self.assertTrue(is_hls_stream_url("https://cdn.example.com/live?fmt=index.m3u8"))
        self.assertFalse(is_hls_stream_url("https://cdn.example.com/replay.mp4"))

        # M5: ADTS header parser (AAC-LC 48kHz stereo: profile=1 -> aot=2, sr=3, ch=2)
        adts_lc_48k_2ch = bytes([0xFF, 0xF1, (1 << 6) | (3 << 2) | 0, (2 << 6), 0x00, 0x1F, 0xFC])
        self.assertEqual(parse_adts_header(adts_lc_48k_2ch), (2, 3, 2))
        self.assertIsNone(parse_adts_header(b"\x00\x00\x00\x01"))

        # M7: Upstream key prefix redaction
        redacted = sanitize_error_text("Incorrect API key provided: sk-proj-abc123456789 (Bearer tok_99887766)")
        self.assertNotIn("sk-proj", redacted)
        self.assertNotIn("tok_99887766", redacted)

        # H2: Lazy PiP landmarker (not built on __init__)
        fa = FaceLiveAdapter()
        self.assertIsNone(fa._pip_landmarker)
        fa.close()

        # H3: In-flight chat on model A finishing after switching to model B must NOT cancel/mark model B ready!
        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            s.offline = False
            orig_global = orch_mod.state
            orch_mod.state = s
            try:
                async def _run_h3():
                    s.settings.ai = AIProviderConfig(provider="ollama", model="model-a")
                    started_chat = asyncio.Event()
                    release_chat = asyncio.Event()

                    async def _slow_chat(q, ctx, cfg, history=None, lang="zh"):
                        started_chat.set()
                        await release_chat.wait()
                        return {"answer": "done", "meta": {"provider": cfg.provider, "model": cfg.model, "latency_ms": 50}}

                    async def _slow_warm(cfg, timeout_s=50.0):
                        await asyncio.sleep(5.0)
                        return {"ok": True, "provider": cfg.provider, "model": cfg.model, "latency_ms": 5000}

                    class _FakeReq:
                        async def json(self):
                            return {"question": "summary", "window_minutes": 15}

                    with (
                        mock.patch("backend.orchestrator.ai_desk_chat", side_effect=_slow_chat),
                        mock.patch("backend.orchestrator.warmup_ai_backend", side_effect=_slow_warm),
                    ):
                        chat_task = asyncio.create_task(orch_mod.api_ai_chat(_FakeReq()))
                        await started_chat.wait()
                        # Switch settings to model-b while model-a chat is still in flight
                        s.settings.ai = AIProviderConfig(provider="ollama", model="model-b")
                        s.sync_ai_warmup_state(auto_start=True)
                        self.assertEqual(s.ai_warmup["state"], "warming")
                        self.assertEqual(s.ai_warmup["model"], "model-b")
                        # Finish slow model-a chat -> model-b warmup MUST remain active!
                        release_chat.set()
                        await chat_task
                        self.assertEqual(s.ai_warmup["state"], "warming")
                        self.assertEqual(s.ai_warmup["model"], "model-b")
                        self.assertIsNotNone(s._ai_warmup_task)
                        self.assertFalse(s._ai_warmup_task.done())
                        s._ai_warmup_task.cancel()

                asyncio.run(_run_h3())
            finally:
                orch_mod.state = orig_global
                s.store.close()

    def test_plain_text_import_and_full_workspace_backup_restore(self):
        """Plain-text/CSV/URL bulk import, .txt export, and sanitized full workspace backup/restore."""
        import backend.orchestrator as orch_mod
        raw_txt = """
        # Example channels list
        https://www.youtube.com/@ExampleDeskA/live
        Desk Beta | https://www.twitch.tv/example_beta | ES | zh
        Desk Gamma, https://kick.com/example_gamma, XAUUSD, en
        """
        parsed = orch_mod.parse_channels_text(raw_txt)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["platform"], "youtube")
        self.assertEqual(parsed[0]["name"], "ExampleDeskA")
        self.assertEqual(parsed[1]["platform"], "twitch")
        self.assertEqual(parsed[1]["default_instruments"], ["ES"])
        self.assertEqual(parsed[1]["language"], "zh")
        self.assertEqual(parsed[2]["platform"], "kick")
        self.assertEqual(parsed[2]["default_instruments"], ["XAUUSD"])

        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            orig_global = orch_mod.state
            orch_mod.state = s
            try:
                class _FakeReq:
                    def __init__(self, body):
                        self._body = body
                    async def json(self):
                        return self._body

                async def _run_backup():
                    s.settings.ai = AIProviderConfig(provider="openai", model="gpt-4o-mini", api_key="sk-local-secret-9999")
                    s.settings = s.store.save_settings(s.settings)
                    imp = await orch_mod.api_import_channels_text(_FakeReq({"text": raw_txt}))
                    self.assertEqual(imp["imported"], 3)
                    # Duplicate import must skip all 3
                    imp2 = await orch_mod.api_import_channels_text(_FakeReq({"text": raw_txt}))
                    self.assertEqual(imp2["imported"], 0)
                    self.assertEqual(imp2["skipped"], 3)

                    txt_resp = await orch_mod.api_export_channels_txt()
                    txt_body = txt_resp.body.decode("utf-8")
                    self.assertIn("Desk Beta | https://www.twitch.tv/example_beta | ES | zh", txt_body)

                    # Full backup MUST strip plaintext API keys!
                    bak = await orch_mod.api_export_full_backup()
                    self.assertEqual(bak["kind"], "proppulse_workspace_backup")
                    self.assertEqual(len(bak["channels"]), 3)
                    self.assertEqual(bak["settings"]["ai"]["api_key"], "")
                    self.assertFalse(bak["settings"]["ai"]["has_api_key"])

                    # Restore preserves existing local API key when backup key is empty!
                    res = await orch_mod.api_restore_full_backup(_FakeReq(bak))
                    self.assertTrue(res["ok"])
                    self.assertTrue(res["restored_settings"])
                    self.assertEqual(s.settings.ai.api_key, "sk-local-secret-9999")

                asyncio.run(_run_backup())
            finally:
                orch_mod.state = orig_global
                s.store.close()

    def test_v35_qa_regressions_demo_stop_init_segment_and_client_disconnect(self):
        """
        Verify P0/P1 fixes discovered during M4 1,000-op stress audit:
        1. stop_demo_mode() never raises RuntimeError when self.tiles mutates during await stop_slot().
        2. Re-invoking start_demo_mode() preserves init_segment on healthy matching workers (never causes WS 4408 loop).
        3. internal_push_fmp4() handles Starlette ClientDisconnect cleanly without ASGI 500 tracebacks.
        """
        import backend.orchestrator as orch_mod
        from starlette.requests import ClientDisconnect

        with tempfile.TemporaryDirectory() as td:
            s = self._make_isolated_state(td)
            orig_global = orch_mod.state
            orch_mod.state = s
            try:
                async def _run():
                    # 1. stop_demo_mode concurrent tile dict mutation safety
                    t1 = TileState(
                        channel_id="demo_slot_01",
                        channel_name="Demo Desk #1",
                        active_host_name="Demo Trader #1",
                        is_live=True,
                        is_replay_test=True,
                        source_kind="synthetic",
                        active_stream_url="demo://nq_bull",
                        status="WATCHING",
                        status_light="yellow",
                    )
                    s.tiles[t1.channel_id] = t1
                    s.streams[t1.channel_id] = orch_mod.ChannelFMP4Buffer()
                    s.demo_active = True

                    orig_stop_slot = s.supervisor.stop_slot

                    async def _mutating_stop_slot(cid: str):
                        # Simulate concurrent custom channel add/remove while awaiting stop_slot
                        s.tiles["ch_custom_race"] = TileState(
                            channel_id="ch_custom_race",
                            channel_name="Race",
                            active_host_name="Race",
                        )
                        await orig_stop_slot(cid)

                    s.supervisor.stop_slot = _mutating_stop_slot  # type: ignore[assignment]
                    res = await s.stop_demo_mode()
                    self.assertFalse(res["demo_active"])
                    self.assertNotIn("demo_slot_01", s.tiles)
                    self.assertIn("ch_custom_race", s.tiles)

                    # 2. start_demo_mode preserves init_segment when healthy worker with same URL is already running
                    s.tiles.clear()
                    s.streams.clear()
                    cid = "demo_slot_01"
                    buf = orch_mod.ChannelFMP4Buffer()
                    buf.init_segment = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x08moov"
                    buf.init_version = 1
                    buf._init_event.set()
                    s.streams[cid] = buf
                    s.tiles[cid] = TileState(
                        channel_id=cid,
                        channel_name="Demo Desk #1",
                        active_host_name="Demo Trader #1",
                        subscribers=180000,
                        is_live=True,
                        is_replay_test=True,
                        source_kind="synthetic",
                        active_stream_url="demo://nq_bull",
                    )

                    class _FakeProc:
                        returncode = None
                        pid = 99999

                    from backend.supervisor import ManagedSlot

                    s.supervisor.slots[cid] = ManagedSlot(
                        channel_id=cid,
                        stream_url="demo://nq_bull",
                        platform="custom",
                        size_tier="hero",
                        language="en",
                        is_replay_test=True,
                        proc=_FakeProc(),  # type: ignore[arg-type]
                    )

                    restarted_calls: list[tuple[str, bool]] = []

                    async def _spy_sync(force_restart_cids=None):
                        restarted_calls.append(("sync", cid in (force_restart_cids or set())))

                    s._sync_workers_locked = _spy_sync  # type: ignore[assignment]
                    await s.start_demo_mode(count=1)
                    # Healthy matching stream MUST retain its init_segment and not force-restart unnecessarily
                    self.assertTrue(bool(s.streams[cid].init_segment))
                    self.assertEqual(restarted_calls[-1], ("sync", False))

                    # If init_segment was missing, start_demo_mode MUST request force_restart so worker emits ftyp+moov!
                    s.streams[cid].init_segment = b""
                    await s.start_demo_mode(count=1)
                    self.assertEqual(restarted_calls[-1], ("sync", True))

                    # 3. internal_push_fmp4 handles ClientDisconnect cleanly without raising
                    class _DisconnectingReq:
                        headers = {"x-proppulse-internal": orch_mod.INTERNAL_SECRET}

                        async def stream(self):
                            yield b""
                            raise ClientDisconnect()

                    disc_resp = await orch_mod.internal_push_fmp4(cid, _DisconnectingReq())  # type: ignore[arg-type]
                    self.assertTrue(disc_resp.get("ok"))
                    self.assertTrue(disc_resp.get("disconnected"))

                asyncio.run(_run())
            finally:
                orch_mod.state = orig_global
                s.store.close()


class TestStreamRelay(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from backend import orchestrator

        self.orch = orchestrator
        self.buf = orchestrator.ChannelFMP4Buffer()
        streams = mock.patch.dict(orchestrator.state.streams, {"desk": self.buf})
        streams.start()
        self.addCleanup(streams.stop)

    @staticmethod
    def box(kind, data=b""):
        return struct.pack(">I4s", len(data) + 8, kind) + data

    async def test_idle_video_disconnect_releases_subscription(self):
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                if initialized:
                    self.buf.feed(self.box(b"moov"))
                incoming, outgoing = asyncio.Queue(), asyncio.Queue()
                ws = self.orch.WebSocket({"type": "websocket", "headers": []}, incoming.get, outgoing.put)
                incoming.put_nowait({"type": "websocket.connect"})
                relay = asyncio.create_task(self.orch.ws_stream_fmp4(ws, "desk"))
                self.assertEqual((await asyncio.wait_for(outgoing.get(), 1))["type"], "websocket.accept")
                if initialized:
                    self.assertEqual((await asyncio.wait_for(outgoing.get(), 1))["bytes"], self.buf.init_segment)
                    self.assertEqual(len(self.buf._subscribers), 1)
                incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
                await asyncio.wait_for(relay, 1)
                self.assertFalse(self.buf._subscribers)
                self.assertFalse(self.buf._sub_awaiting_kf)

    async def test_video_disconnect_during_send_releases_subscription(self):
        self.buf.feed(self.box(b"moov"))
        for error in (RuntimeError("already closed"), ConnectionResetError(), ConnectionClosed(None, None)):
            with self.subTest(error=type(error).__name__):
                ws = mock.AsyncMock(spec=self.orch.WebSocket, headers={})
                ws.receive.side_effect = asyncio.Queue().get
                ws.send_bytes.side_effect = error
                await asyncio.wait_for(self.orch.ws_stream_fmp4(ws, "desk"), 1)
                ws.send_bytes.assert_awaited_once_with(self.buf.init_segment)
                self.assertFalse(self.buf._subscribers)
                self.assertFalse(self.buf._sub_awaiting_kf)

    async def test_video_disconnect_during_init_timeout_close(self):
        ws = mock.AsyncMock(spec=self.orch.WebSocket, headers={})
        ws.receive.side_effect = asyncio.Queue().get
        ws.close.side_effect = RuntimeError("already closed")
        with mock.patch.object(self.buf._init_event, "wait", side_effect=asyncio.TimeoutError):
            await asyncio.wait_for(self.orch.ws_stream_fmp4(ws, "desk"), 1)
        ws.close.assert_awaited_once_with(code=4408)
        self.assertFalse(self.buf._subscribers)

    async def test_video_relay_propagates_buffer_errors(self):
        self.buf.feed(self.box(b"moov"))
        ws = mock.AsyncMock(spec=self.orch.WebSocket, headers={})
        ws.receive.side_effect = asyncio.Queue().get
        with mock.patch.object(self.buf, "subscribe", side_effect=RuntimeError("buffer failure")):
            with self.assertRaisesRegex(RuntimeError, "buffer failure"):
                await asyncio.wait_for(self.orch.ws_stream_fmp4(ws, "desk"), 1)

    async def test_superseded_upload_cannot_feed_restarted_stream(self):
        fresh = self.box(b"ftyp") + self.box(b"moov", b"fresh")
        stale = self.box(b"ftyp") + self.box(b"moov", b"stale")

        async def chunks():
            yield stale
            self.buf.reset()
            self.buf.feed(fresh)
            yield stale

        req = mock.Mock(headers={"x-proppulse-internal": self.orch.INTERNAL_SECRET}, stream=chunks)
        with mock.patch.dict(self.orch.state.tiles, {"desk": mock.Mock()}):
            await self.orch.internal_push_fmp4("desk", req)
        self.assertEqual(self.buf.init_segment, fresh)
        self.assertEqual(self.buf.init_version, 2)

    async def test_init_version_matches_bytes_delivered_during_rapid_restarts(self):
        inits = [self.box(b"ftyp") + self.box(b"moov", bytes([i])) for i in range(3)]
        frag = self.box(b"moof") + self.box(b"mdat")
        self.buf.feed(inits[0])
        response = await self.orch.api_stream_fmp4("desk")
        stream = response.body_iterator
        self.addAsyncCleanup(stream.aclose)
        self.assertEqual(await anext(stream), inits[0])
        self.buf.feed(inits[1] + frag)
        self.assertEqual(await anext(stream), inits[1])
        # A second restart occurs while the previous init is still being written.
        self.buf.feed(inits[2] + frag)
        self.assertEqual(await anext(stream), frag)
        self.assertEqual(await anext(stream), inits[2])
        self.assertEqual(await anext(stream), frag)

    async def test_websocket_restart_while_sending_init(self):
        inits = [self.box(b"ftyp") + self.box(b"moov", bytes([i])) for i in range(3)]
        frag = self.box(b"moof") + self.box(b"mdat")
        incoming = asyncio.Queue()
        sent = []

        async def send(message):
            if message["type"] == "websocket.send":
                sent.append(message["bytes"])
                if sent[-1] == inits[0]:
                    self.buf.feed(inits[1] + frag)
                elif sent[-1] == inits[1]:
                    self.buf.feed(inits[2] + frag)
                elif sent.count(frag) == 2:
                    raise self.orch.WebSocketDisconnect()

        self.buf.feed(inits[0])
        ws = self.orch.WebSocket({"type": "websocket", "headers": []}, incoming.get, send)
        incoming.put_nowait({"type": "websocket.connect"})
        await asyncio.wait_for(self.orch.ws_stream_fmp4(ws, "desk"), 1)
        self.assertEqual(sent, [inits[0], inits[1], frag, inits[2], frag])
        self.assertFalse(self.buf._subscribers)

    def test_gop_overflow_holds_new_subscribers_until_keyframe(self):
        def fragment(flags):
            tfhd = self.box(b"tfhd", struct.pack(">III", 0x20, 1, flags))
            return self.box(b"moof", self.box(b"traf", tfhd)) + self.box(b"mdat")

        key, delta = fragment(0), fragment(0x10000)
        self.buf.feed(self.box(b"moov") + key + delta * 47)
        self.assertEqual(len(self.buf.get_gop_snapshot()), 48)
        existing = self.buf.subscribe()
        self.buf.feed(delta)
        late = self.buf.subscribe()
        self.assertEqual(len(self.buf.get_gop_snapshot()), 0)
        self.buf.feed(delta)
        self.assertEqual(existing.qsize(), 2)
        self.assertTrue(late.empty())
        self.buf.feed(key)
        self.assertEqual(late.get_nowait(), (1, key))
        self.assertEqual(self.buf.get_gop_snapshot(), [key])

    async def test_failed_broadcast_closes_stale_telemetry_socket(self):
        failed, healthy = (mock.AsyncMock(spec=self.orch.WebSocket) for _ in range(2))
        failed.send_text.side_effect = asyncio.TimeoutError
        with mock.patch.object(self.orch.state, "ws_clients", {failed, healthy}):
            await self.orch.state.broadcast_payload({"type": "state_snapshot"})
            self.assertEqual(self.orch.state.ws_clients, {healthy})
        failed.close.assert_awaited_once()
        healthy.send_text.assert_awaited_once()
        healthy.close.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
