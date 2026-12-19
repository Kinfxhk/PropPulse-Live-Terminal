#!/usr/bin/env python3
"""
Unit & contract regression tests for PropPulse Live Terminal (Phase-1 Hardened):
- 50-trader / 33-channel catalog, collision-free host attribution, London TZ & CME holidays
- Prop Firm multi-asset instrument normalizer (including inverse FX separation 6J vs USDJPY, 6C vs USDCAD)
- Multilingual NLP (negation, conditional, past-tense, Chinese, money `$`, lot vs points, DLL, atomic FLIP, SIM)
- Screen OCR field parser (Balance/QTY/$50K exclusion, $-450, POS: 0, TopstepX, SIM101, anti-marquee)
- Face adapter forehead-None guard & Action detector webcam-DOM overlap exclusion
- Strict `！` No-Guessing / Conflict Protocol, consensus dedup & SIM/circuit_open exclusion
- Persistent SQLite store, host handoff, clear_pnl, scoped reset, pnl_scope isolation & >200 trade aggregation
- 64-bit-safe ChannelFMP4Buffer & orchestrator internal auth / path-traversal guards
"""
from __future__ import annotations

import struct
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.action_order_detector import ActionOrderDetector
from backend.discovery import CME_HOLIDAYS, compute_schedule_alignment, load_catalog, resolve_active_host
from backend.face_live_adapter import GazeClusterCalibrator, _measure_cheek_a_star, classify_cam_kind
from backend.fusion_engine import FusionEngine, InstrumentNormalizer
from backend.models_schema import SubHostState, TileState, UNCERTAIN_MARK, UserSettings
from backend.orchestrator import ChannelFMP4Buffer, _validate_media_source_path, app
from backend.platform_hw import hardware_profile
from backend.prediction_oracle import PredictionOracle
from backend.screen_ocr import (
    CrossPlatformScreenOCR,
    OCRTemporalDebouncer,
    POS_PATTERNS,
    TICKER_PATTERN,
    detect_platform_layout,
    parse_multi_host_banner,
)
from backend.storage import LocalStore
from backend.vad_audio import SileroAudioSegmenter, detect_fill_chime


class TestPropPulseCore(unittest.TestCase):
    def test_empty_default_catalog_and_schedule_alignment(self):
        # Default open-source catalog ships intentionally EMPTY (zero hardcoded streamer links!)
        cat = load_catalog()
        self.assertEqual(cat["channels"], [])
        self.assertEqual(cat["traders"], [])

        # Verify schedule alignment, collision-free host attribution, DST timezone, & CME holiday guard with fixture data
        fixture_traders = {
            "t_joey": {
                "id": "t_joey",
                "name": "Joey",
                "title_match_keywords": ["Joey", "Midday Markets"],
                "schedules": [{"days": [0, 1, 2, 3, 4], "start": "09:00", "end": "12:00", "tz": "America/New_York", "show": "Morning Desk"}],
            },
            "t_london": {
                "id": "t_london",
                "name": "London Host",
                "title_match_keywords": ["London Open"],
                "schedules": [{"days": [0, 1, 2, 3, 4], "start": "08:00", "end": "10:00", "tz": "Europe/London", "show": "London Open"}],
            },
        }
        fixture_ch = {
            "id": "ch_shared_desk",
            "name": "Shared Futures Desk",
            "display_name": "Shared Futures Desk",
            "is_shared_network": True,
            "is_official": True,
            "host_trader_ids": ["t_joey", "t_london"],
        }

        sched = compute_schedule_alignment(fixture_ch, fixture_traders, target_tz_name="Asia/Hong_Kong")
        self.assertIsNotNone(sched["next_scheduled"])

        # Title match attribution on shared network
        host = resolve_active_host(fixture_ch, "Midday Markets with Joey LIVE", sched, fixture_traders)
        self.assertEqual(host["trader_name"], "Joey")
        self.assertEqual(host["attribution_source"], "title_match")

        # Collision-free keyword check: generic "NASDAQ" title must NOT misattribute to a random host!
        host_generic = resolve_active_host(fixture_ch, "Live NASDAQ Futures Session", {"active_scheduled_hosts": []}, fixture_traders)
        self.assertIsNone(host_generic["trader_id"])
        self.assertEqual(host_generic["attribution_source"], "network_default")

        # CME Christmas holiday (2026-12-25) MUST be skipped cleanly
        self.assertIn(datetime(2026, 12, 25).date(), CME_HOLIDAYS)
        xmas_morning = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
        sched_xmas = compute_schedule_alignment(fixture_ch, fixture_traders, now_utc=xmas_morning)
        self.assertEqual(sched_xmas["scheduled_hosts_now"], [])
        if sched_xmas["next_scheduled"]:
            self.assertNotEqual(sched_xmas["next_scheduled"]["start_utc"][:10], "2026-12-25")

    def test_instrument_normalizer_all_propfirm_classes_and_fx_inverse(self):
        norm = InstrumentNormalizer()
        cases = [
            ("Watching MNQH26 sweep on Nasdaq", "NQ"),
            ("Looking for US100 longs", "NQ"),
            ("Scalping MES1! right now", "ES"),
            ("Gold XAUUSD breaking out", "GC"),
            ("Crude oil WTI CLH26", "CL"),
            ("EURUSD 6E bounce", "6E"),
            ("Bitcoin MBT futures long", "BTC"),
            ("US30 Dow YM short", "YM"),
            ("Russell M2K breakout", "RTY"),
            # Inverse FX separation (P0 direction-inversion fix!)
            ("Going long USDJPY 155.20", "USDJPY"),
            ("Long 6J yen futures", "6J"),
            ("Short USDCAD on oil rally", "USDCAD"),
            ("Short 6C Canadian dollar futures", "6C"),
        ]
        for text, expected in cases:
            canon, _raw, _all = norm.detect_from_text(text)
            self.assertEqual(canon, expected, f"Failed for: {text}")

        # Removed noisy aliases must NOT trigger false instruments
        for noisy in ("Profit target met today!", "That was a nasty candle", "I lost a pound"):
            canon, _, _ = norm.detect_from_text(noisy, is_speech=True, language="en")
            self.assertIsNone(canon, f"Noisy text falsely matched {canon}: {noisy}")

    def test_nlp_negation_conditional_past_chinese_money_and_flip(self):
        fe = FusionEngine()
        # Negation / conditional / past-tense / third-party must NOT open live positions!
        for txt in (
            "I would never short NQ here",
            "Don't buy ES right now",
            "If NQ breaks 21500 I'll go long",
            "Yesterday I went long 5 NQ and made $1000",
            "My buddy went short 3 ES",
        ):
            p = fe.parse_utterance(txt, language="en")
            self.assertFalse(p["long_entry"], f"False long_entry on: {txt}")
            self.assertFalse(p["short_entry"], f"False short_entry on: {txt}")

        # Chinese / Cantonese live entry without ASCII \b failure
        p_zh = fe.parse_utterance("我進場做多 2 口那指", language="zh")
        self.assertTrue(p_zh["long_entry"])
        self.assertEqual(p_zh["instrument"], "NQ")
        self.assertEqual(p_zh["size_str"], "2 口")

        # Strict `$` requirement on money + account size exclusion + rejecting `points` as lot size
        p_pts = fe.parse_utterance("I'm long 2 NQ, target is 25 points on my $50K account", language="en")
        self.assertTrue(p_pts["long_entry"])
        self.assertIn("2", p_pts["size_str"] or "")
        self.assertNotIn("25", p_pts["size_str"] or "")
        self.assertIsNone(p_pts["money_val"])

        p_up_pts = fe.parse_utterance("Up 500 points on Nasdaq", language="en")
        self.assertIsNone(p_up_pts["money_val"])

        p_dll = fe.parse_utterance("Hit daily loss limit, I'm done for the day", language="en")
        self.assertTrue(p_dll["day_red_claim"])

        # Atomic FLIP transition on stop-out + reversal
        settings = UserSettings()
        t = TileState(channel_id="c_flip", channel_name="F", active_host_name="F", is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG")
        tr = fe.apply_multimodal_update(
            t,
            settings,
            speech_text="Stopped out on long, flipping short 2 NQ now",
            face_info={"face_detected": True, "calibrated": True},
        )
        self.assertEqual(tr["event"], "FLIP")
        self.assertEqual(tr["direction"], "SHORT")
        self.assertEqual(t.direction, "SHORT")
        self.assertEqual(t.status, "IN_TRADE")

    def test_ocr_parse_text_fields_hardened(self):
        # Excludes Balance/$50K/QTY preset; parses Day P&L $-1,250.00 + Open P&L +$320 + SIM101
        ocr_inst = CrossPlatformScreenOCR()
        parsed = ocr_inst.parse_text_fields(
            t_top="MNQH26 1m SIM101 Balance: $50,420",
            t_dom="QTY: 5 Day P&L: $-1,250.00 Open P&L: +$320.50 Short 4 /MYM",
        )
        # DOM active order ticket ticker (/MYM) takes priority over top strip!
        self.assertEqual(parsed["ticker"], "MYM")
        self.assertEqual(parsed["screen_direction"], "SHORT")
        self.assertEqual(parsed["screen_position"], "-4")
        self.assertEqual(parsed["day_pnl_usd"], -1250.0)
        self.assertEqual(parsed["unrealized_pnl_text"], "+$320.50")
        self.assertTrue(parsed["is_sim_or_replay"])
        self.assertEqual(parsed["account_type"], "sim")

        # Explicit POS: 0 -> FLAT (and top ticker MNQH26 is used when DOM has no ticker)
        parsed_flat = ocr_inst.parse_text_fields(t_top="MNQH26", t_dom="POS: 0 QTY: 2")
        self.assertEqual(parsed_flat["ticker"], "MNQH26")
        self.assertEqual(parsed_flat["screen_direction"], "FLAT")
        self.assertEqual(parsed_flat["screen_position"], "FLAT")

    def test_face_and_action_safety_guards(self):
        import numpy as np

        # Forehead None / tiny image MUST return None (never +140a* false blush!)
        dummy = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertIsNone(_measure_cheek_a_star(dummy, np.zeros((468, 2), dtype=np.float32)))

        # Action detector MUST ignore motion inside webcam_roi overlapping dom_roi!
        det = ActionOrderDetector()
        try:
            f1 = np.zeros((270, 480, 3), dtype=np.uint8)
            f2 = f1.copy()
            f2[20:90, 20:100] = 255  # Motion exclusively inside webcam area (0.0..0.3, 0.0..0.4)
            det.process_frame(f1, 1.0, [0.0, 0.0, 0.3, 0.4], [0.0, 0.0, 0.5, 0.5], {}, degraded_level=2)
            res = det.process_frame(f2, 1.2, [0.0, 0.0, 0.3, 0.4], [0.0, 0.0, 0.5, 0.5], {}, degraded_level=2)
            self.assertNotEqual(res["state"], "ORDER_CLICK")
            self.assertFalse(res["cursor_in_dom"])
        finally:
            det.close()

    def test_strict_conflict_protocol_never_guesses(self):
        fe = FusionEngine()
        settings = UserSettings()

        # 1. Verbal says flat, OCR shows +3 LONG => MUST emit `！`
        t = TileState(channel_id="c_conf", channel_name="A", active_host_name="A", subscribers=100000, is_live=True)
        fe.apply_multimodal_update(
            t, settings,
            speech_text="I am flat, not in yet on ES.",
            ocr_info={"ticker": "ESH26", "screen_position": "+3", "screen_direction": "LONG", "pnl_text": "-$500", "pnl_usd": -500},
            face_info={"face_detected": True, "calibrated": True, "blinks_last_5s": 5},
        )
        self.assertEqual(t.status, "UNCERTAIN")
        self.assertEqual(t.status_light, "conflict")
        self.assertEqual(t.direction, UNCERTAIN_MARK)
        self.assertEqual(t.position_size, UNCERTAIN_MARK)
        self.assertTrue(len(t.conflicts) >= 1)

        # 1b. Subsequent silent CV frame MUST NOT wipe out active verbal-vs-screen `！` conflict!
        fe.apply_multimodal_update(
            t, settings,
            speech_text=None,
            ocr_info={"ticker": "ESH26", "screen_position": "+3", "screen_direction": "LONG", "pnl_text": "-$500", "pnl_usd": -500},
            face_info={"face_detected": True, "calibrated": True, "blinks_last_5s": 5},
        )
        self.assertEqual(t.status, "UNCERTAIN")
        self.assertEqual(t.status_light, "conflict")
        self.assertEqual(t.direction, UNCERTAIN_MARK)

        # 2. Simultaneous bullish & bearish speech => `！`
        t2 = TileState(channel_id="c_amb", channel_name="B", active_host_name="B", subscribers=50000, is_live=True)
        fe.apply_multimodal_update(
            t2, settings,
            speech_text="NQ looks bullish looking for longs, actually bearish looking for shorts.",
            face_info={"face_detected": False, "calibrated": False},
        )
        self.assertEqual(t2.direction, UNCERTAIN_MARK)
        self.assertEqual(t2.congruence.level, UNCERTAIN_MARK)
        self.assertIsNone(t2.congruence.score)

        # 3. Uncalibrated face MUST emit `！` congruence instead of fake score
        t3 = TileState(channel_id="c_uncal", channel_name="C", active_host_name="C", subscribers=50000, is_live=True)
        fe.apply_multimodal_update(
            t3, settings,
            speech_text="I'm in long 2 NQ contracts",
            face_info={"face_detected": True, "calibrated": False},
        )
        self.assertEqual(t3.status_light, "green")
        self.assertEqual(t3.congruence.level, UNCERTAIN_MARK)
        self.assertIsNone(t3.congruence.score)

        # 4. Generic close with unknown PnL => transition outcome MUST be `！`
        tr_close = fe.apply_multimodal_update(
            t3, settings,
            speech_text="Flattened out of the trade.",
            face_info={"face_detected": True, "calibrated": True},
        )
        self.assertEqual(tr_close["event"], "CLOSE")
        self.assertEqual(tr_close["outcome"], UNCERTAIN_MARK)

    def test_consensus_bar_separates_conflicts_dedups_and_excludes_sim(self):
        fe = FusionEngine()
        settings = UserSettings(consensus_mode="equal")

        t_bull = TileState(channel_id="b1", channel_name="B1", active_host_name="B1", active_host_id="tr_b1", subscribers=100000, is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG", position_size="+2")
        # Duplicate mirror of SAME canonical trader tr_b1 MUST be deduplicated to 1 vote!
        t_bull_dup = TileState(channel_id="b1_kick", channel_name="B1 Kick", active_host_name="B1", active_host_id="tr_b1", subscribers=10000, is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG", position_size="+2")
        # SIM account MUST be excluded from real live consensus!
        t_sim = TileState(channel_id="sim1", channel_name="Sim", active_host_name="Sim", subscribers=50000, is_live=True, source_kind="live", is_sim_or_replay=True, status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG", position_size="+5")
        t_bear = TileState(channel_id="s1", channel_name="S1", active_host_name="S1", subscribers=100000, is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="SHORT", position_size="-1")
        t_conf = TileState(channel_id="u1", channel_name="U1", active_host_name="U1", subscribers=200000, is_live=True, source_kind="live", status="UNCERTAIN", status_light="conflict", instrument="NQ", direction="！", position_size="！")

        cons = fe.compute_top_consensus([t_bull, t_bull_dup, t_sim, t_bear, t_conf], settings)
        nq = [i for i in cons["instruments"] if i["instrument"] == "NQ"][0]
        self.assertEqual(nq["bull_count"], 1)
        self.assertEqual(nq["bear_count"], 1)
        self.assertEqual(nq["uncertain_count"], 1)
        self.assertEqual(nq["verdict"], UNCERTAIN_MARK)

    def test_session_scorecard_excludes_uncertain_day_pnl_and_supports_scoped_reset(self):
        with tempfile.TemporaryDirectory() as td:
            store = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "settings.json")
            try:
                t1 = store.open_observed_trade("ch1", "TraderOne", "NQ", "LONG", "+2", source_kind="live")
                store.close_open_trade_for_channel("ch1", "WIN", 600.0, instrument="NQ", trader_name="TraderOne", pnl_scope="trade")
                # Day-scoped PnL MUST NOT double-add into observed_pnl_usd!
                store.open_observed_trade("ch1", "TraderOne", "NQ", "SHORT", "-1", source_kind="live")
                store.close_open_trade_for_channel("ch1", UNCERTAIN_MARK, -1200.0, instrument="NQ", trader_name="TraderOne", pnl_scope="day")
                # Synthetic trade to test scoped reset
                store.open_observed_trade("ch_syn", "SynHost", "ES", "LONG", "+1", source_kind="synthetic")

                sc = store.get_scorecard("session", source_filter="live")
                row = sc["leaderboard"][0]
                self.assertEqual(row["wins"], 1)
                self.assertEqual(row["losses"], 0)
                self.assertEqual(row["unresolved"], 1)
                self.assertEqual(row["win_rate_pct"], 100.0)
                self.assertEqual(row["observed_pnl_usd"], 600.0)
                self.assertEqual(row["unresolved_ratio_pct"], 50.0)

                # Test clear_pnl=True in manual resolution
                self.assertTrue(store.resolve_trade_manually(t1["id"], "BREAKEVEN", clear_pnl=True))
                sc_after = store.get_scorecard("session", source_filter="live")
                self.assertEqual(sc_after["leaderboard"][0]["observed_pnl_usd"], 0.0)

                # Test host handoff cleanup
                store.open_observed_trade("ch_net", "HostA", "NQ", "LONG", "+1", source_kind="live")
                closed_n = store.close_all_open_for_host_handoff("ch_net", "HostA")
                self.assertEqual(closed_n, 1)

                # Scoped reset of synthetic MUST NOT wipe live rows!
                store.reset_current_session_stats(source_filter="synthetic")
                self.assertEqual(store.get_scorecard("session", source_filter="synthetic")["total_trades_count"], 0)
                self.assertGreater(store.get_scorecard("session", source_filter="live")["total_trades_count"], 0)
            finally:
                store.close()

    def test_p0_source_kind_isolation_in_scorecard_and_consensus(self):
        with tempfile.TemporaryDirectory() as td:
            store = LocalStore(db_path=Path(td) / "iso.db", settings_path=Path(td) / "s.json")
            try:
                store.open_observed_trade("ch_live", "HostLive", "NQ", "LONG", "+1", source_kind="live")
                store.close_open_trade_for_channel("ch_live", "WIN", 300.0, instrument="NQ", trader_name="HostLive")
                store.open_observed_trade("ch_syn", "HostSyn", "NQ", "SHORT", "-2", source_kind="synthetic")
                store.close_open_trade_for_channel("ch_syn", "LOSS", -500.0, instrument="NQ", trader_name="HostSyn")
                store.open_observed_trade("ch_rep", "HostRep", "ES", "LONG", "+1", source_kind="replay")
                store.open_observed_trade("ch_unk", "HostUnk", "GC", "LONG", "+1", source_kind="unknown")

                sc_live = store.get_scorecard("session", source_filter="live")
                self.assertEqual(len(sc_live["leaderboard"]), 1)
                self.assertEqual(sc_live["leaderboard"][0]["trader_name"], "HostLive")
                self.assertEqual(sc_live["total_trades_count"], 1)

                fe = FusionEngine()
                settings = UserSettings(consensus_mode="equal")
                t_live = TileState(channel_id="c1", channel_name="L", active_host_name="L", is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG")
                t_syn = TileState(channel_id="c2", channel_name="S", active_host_name="S", is_live=True, is_replay_test=True, source_kind="synthetic", status="IN_TRADE", status_light="green", instrument="NQ", direction="SHORT")
                cons = fe.compute_top_consensus([t_live, t_syn], settings, include_non_live=True)
                self.assertEqual(cons["source_scope"], "live")
                self.assertEqual(cons["active_live_tiles"], 1)
                self.assertEqual(cons["instruments"][0]["bull_count"], 1)
                self.assertEqual(cons["instruments"][0]["bear_count"], 0)
            finally:
                store.close()

    def test_p0_close_trade_pairs_by_instrument_and_host(self):
        with tempfile.TemporaryDirectory() as td:
            store = LocalStore(db_path=Path(td) / "pair.db", settings_path=Path(td) / "s.json")
            try:
                t_nq = store.open_observed_trade("ch_desk", "Alice", "NQ", "LONG", "+2", source_kind="live")
                store.open_observed_trade("ch_desk", "Alice", "ES", "SHORT", "-4", source_kind="live")
                store.open_observed_trade("ch_desk", "Cara", "YM", "SHORT", "-4", source_kind="live")

                closed = store.close_open_trade_for_channel("ch_desk", "WIN", 420.0, instrument="NQ", trader_name="Alice")
                self.assertIsNotNone(closed)
                self.assertEqual(closed["id"], t_nq["id"])

                sc = store.get_scorecard("session", source_filter="live")
                by_host = {r["trader_name"]: r for r in sc["leaderboard"]}
                self.assertIn("Alice", by_host)
                self.assertIn("Cara", by_host)
                self.assertEqual(by_host["Alice"]["wins"], 1)
                self.assertEqual(by_host["Alice"]["open_trades"], 1)
                self.assertEqual(by_host["Cara"]["open_trades"], 1)
            finally:
                store.close()

    def test_p0_scorecard_no_200_row_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            store = LocalStore(db_path=Path(td) / "big.db", settings_path=Path(td) / "s.json")
            try:
                for i in range(235):
                    store.open_observed_trade("ch1", "TraderA", "NQ", "LONG", "+1", source_kind="live")
                    outcome = "WIN" if i < 135 else "LOSS"
                    pnl = 100.0 if i < 135 else -50.0
                    store.close_open_trade_for_channel("ch1", outcome, pnl, instrument="NQ", trader_name="TraderA")
                sc = store.get_scorecard("session", source_filter="live")
                row = sc["leaderboard"][0]
                self.assertEqual(sc["total_trades_count"], 235)
                self.assertEqual(row["wins"], 135)
                self.assertEqual(row["losses"], 100)
                self.assertEqual(row["observed_pnl_usd"], 8500.0)
            finally:
                store.close()

    def test_p0_single_trade_profit_on_red_day_not_false_conflict(self):
        fe = FusionEngine()
        settings = UserSettings()
        t = TileState(channel_id="c_pnl", channel_name="P", active_host_name="P", is_live=True, source_kind="live", status="IN_TRADE", instrument="NQ", direction="LONG")
        fe.apply_multimodal_update(
            t, settings,
            speech_text="Took profit +$200 on that bounce!",
            ocr_info={"pnl_usd": -850.0, "pnl_text": "-$850", "pnl_scope": "day"},
            face_info={"face_detected": True, "calibrated": True},
        )
        self.assertEqual([c for c in t.conflicts if c.field == "pnl"], [])

        fe.apply_multimodal_update(
            t, settings,
            speech_text="I'm green on the day right now!",
            ocr_info={"pnl_usd": -850.0, "pnl_text": "-$850", "pnl_scope": "day"},
            face_info={"face_detected": True, "calibrated": True},
        )
        self.assertTrue(any(c.field == "pnl" for c in t.conflicts))

    def test_p1_consensus_low_coverage_not_majority_bull(self):
        fe = FusionEngine()
        settings = UserSettings(consensus_mode="equal")
        tiles = [
            TileState(channel_id="b0", channel_name="B0", active_host_name="B0", is_live=True, source_kind="live", status="IN_TRADE", status_light="green", instrument="NQ", direction="LONG")
        ] + [
            TileState(channel_id=f"f{i}", channel_name=f"F{i}", active_host_name=f"F{i}", is_live=True, source_kind="live", status="WATCHING", status_light="yellow", instrument="NQ", direction="FLAT", direction_bias="FLAT")
            for i in range(9)
        ]
        cons = fe.compute_top_consensus(tiles, settings)
        nq = cons["instruments"][0]
        self.assertEqual(nq["bull_count"], 1)
        self.assertEqual(nq["flat_count"], 9)
        self.assertEqual(nq["verdict"], "FLAT")
        self.assertIn("僅 1 台有方向", nq["verdict_note"])

    def test_fmp4_buffer_init_cache_64bit_and_orphan_mdat_drop(self):
        buf = ChannelFMP4Buffer()
        q = buf.subscribe()

        # Orphan mdat before init_segment MUST be dropped!
        orphan_mdat = struct.pack(">I", 12) + b"mdat" + b"XXXX"
        buf.feed(orphan_mdat)
        self.assertTrue(q.empty())

        ftyp = struct.pack(">I", 12) + b"ftyp" + b"isom"
        moov = struct.pack(">I", 12) + b"moov" + b"1234"
        buf.feed(ftyp + moov)
        self.assertEqual(buf.init_segment, ftyp + moov)
        self.assertEqual(buf.init_version, 1)

        # Feed 30 micro-fragments into bounded maxsize=24 queue -> drops oldest cleanly without drift!
        for i in range(30):
            moof = struct.pack(">I", 12) + b"moof" + f"{i:04d}".encode()
            mdat = struct.pack(">I", 12) + b"mdat" + f"{i:04d}".encode()
            buf.feed(moof + mdat)
        self.assertLessEqual(q.qsize(), 24)
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        self.assertEqual(items[-1][0], 1)
        self.assertIn(b"0029", items[-1][1])

        # 64-bit largesize box (size==1 + 8-byte uint64) parses cleanly
        moof64 = struct.pack(">I4sQ", 1, b"moof", 20) + b"ABCD"
        mdat64 = struct.pack(">I4sQ", 1, b"mdat", 20) + b"WXYZ"
        buf.feed(moof64 + mdat64)
        ver, frag64 = q.get_nowait()
        self.assertEqual(ver, 1)
        self.assertIn(b"WXYZ", frag64)

        # Oversized corrupt box (>16MB) clears buffer safely without OOM
        buf.feed(struct.pack(">I", 50 * 1024 * 1024) + b"mdat" + b"0000")
        self.assertEqual(len(buf._buf), 0)

    def test_security_internal_auth_and_path_traversal_guards(self):
        with self.assertRaises(HTTPException) as ctx:
            _validate_media_source_path("/etc/passwd")
        self.assertEqual(ctx.exception.status_code, 400)

        client = TestClient(app)
        # Missing X-PropPulse-Internal token MUST be rejected with 403!
        r = client.post("/internal/stream/ch_topstepofficial/snapshot", content=b"jpg")
        self.assertEqual(r.status_code, 403)
        r_ocr = client.post("/internal/ocr/inspect", content=b"img")
        self.assertEqual(r_ocr.status_code, 403)

    def test_hardware_profile_cross_platform_fields(self):
        hw = hardware_profile()
        for k in ("os", "cpu_cores", "memory", "asr", "recommended_ram_cap_gb"):
            self.assertIn(k, hw)

    def test_spanish_speech_does_not_hijack_si_or_es(self):
        norm = InstrumentNormalizer()
        canon, _, _ = norm.detect_from_text("Si el precio es muy bueno, esperamos", is_speech=True, language="es")
        self.assertIsNone(canon)
        canon2, _, _ = norm.detect_from_text("Estoy mirando el /ES y MNQ ahora", is_speech=True, language="es")
        self.assertIn(canon2, ("ES", "NQ"))

    def test_side_profile_yaw_emits_uncertain_instead_of_guessing(self):
        eng = FusionEngine()
        cong = eng.evaluate_congruence(
            face_info={"face_detected": True, "calibrated": True, "side_profile": True},
            action_info={},
            voice_stress_pct=10.0,
            parsed_speech=None,
            direct_contradictions=[],
        )
        self.assertEqual(cong.level, "！")
        self.assertIsNone(cong.score)

    def test_topstepx_position_and_anti_marquee_ocr(self):
        matched = None
        for _kind, pat in POS_PATTERNS:
            m = pat.search("Cara Short 4 /MYM 48,140 UP&L: $298.00")
            if m and m.lastindex and m.lastindex >= 2:
                matched = (m.group(1).upper(), m.group(2))
                break
        self.assertEqual(matched, ("SHORT", "4"))
        banner = "| /GCG7: 3668 | /MCLF7: 77.75 | /NQH7: 26279 | /ESH7: 6989 |"
        tickers = list(dict.fromkeys(m.group(1).upper() for m in TICKER_PATTERN.finditer(banner)))
        self.assertGreaterEqual(len(tickers), 3)

    def test_phase2_six_platform_ocr_box_color_and_2of3_debouncer(self):
        self.assertEqual(detect_platform_layout("TopstepX 50KTC UP&L: $200"), "TopstepX")
        self.assertEqual(detect_platform_layout("NinjaTrader SIM101 Buy Mkt"), "NinjaTrader")
        self.assertEqual(detect_platform_layout("Tradovate Open P/L Total P/L"), "Tradovate")
        self.assertEqual(detect_platform_layout("Quantower DOM Surface Net P&L"), "Quantower")
        self.assertEqual(detect_platform_layout("TradingView Bar Replay"), "TradingView")
        self.assertEqual(detect_platform_layout("MetaTrader 5 Free Margin"), "MetaTrader")

        ocr = CrossPlatformScreenOCR()
        parsed_red = ocr.parse_text_fields(
            t_dom="Buy Mkt Sell Mkt",
            t_top="NinjaTrader NQH26",
            dom_boxes=[{"text": "2", "conf": 0.94, "bg_color": "red"}],
        )
        self.assertEqual(parsed_red["screen_direction"], "SHORT")
        self.assertEqual(parsed_red["screen_position"], "-2")

        deb = OCRTemporalDebouncer()
        # 2 frames confirm LONG, then 1 glitch frame SHORT MUST be suppressed!
        deb.push("ch_deb", {"screen_direction": "LONG", "screen_position": "+2", "ticker": "NQH26"})
        c2 = deb.push("ch_deb", {"screen_direction": "LONG", "screen_position": "+2", "ticker": "NQH26"})
        self.assertEqual(c2["screen_direction"], "LONG")
        c3 = deb.push("ch_deb", {"screen_direction": "SHORT", "screen_position": "-2", "ticker": "NQH26"})
        self.assertEqual(c3["screen_direction"], "LONG")  # Single-frame glitch rejected!

    def test_phase2_silero_vad_fill_chime_and_multi_monitor_gaze(self):
        import numpy as np

        seg = SileroAudioSegmenter()
        self.assertEqual(seg.vad_backend, "silero_onnx")
        # Pure silence -> no speech flushed
        sil = np.zeros(4000, dtype=np.int16).tobytes()
        out_s = seg.push_chunk(sil, pts_ms=250)
        self.assertIsNone(out_s["flushed_segment"])
        self.assertEqual(out_s["clicks"], 0)

        # Synthetic 1500Hz tonal platform fill chime -> detected cleanly!
        t = np.arange(4000, dtype=np.float32) / 16000.0
        chime = (np.sin(2 * np.pi * 1500.0 * t) * 0.45).astype(np.float32)
        self.assertTrue(detect_fill_chime(chime))

        # 60s Multi-Monitor Gaze Clustering: train left monitor (-0.65, 0.0) & center (0.0, 0.0)
        cal = GazeClusterCalibrator(max_clusters=3, min_samples=35)
        for i in range(40):
            gx = -0.65 if i % 2 == 0 else 0.02
            cal.update_and_score(gx, 0.0, is_calm=True)
        self.assertGreaterEqual(len(cal.centers), 2)
        # Looking at learned left chart monitor (-0.65, 0.0) now scores low aversion (< 0.12)!
        self.assertLess(cal.update_and_score(-0.64, 0.01, is_calm=True), 0.12)

    def test_phase2_multi_position_table_and_pts_ring_alignment(self):
        import asyncio
        fe = FusionEngine()
        settings = UserSettings()
        t = TileState(channel_id="c_multi", channel_name="M", active_host_name="M", is_live=True, source_kind="live")
        fe.apply_multimodal_update(t, settings, speech_text="I'm in long 2 NQ contracts.", face_info={"face_detected": True, "calibrated": True})
        fe.apply_multimodal_update(t, settings, speech_text="Entered short 1 ES contract.", face_info={"face_detected": True, "calibrated": True})
        self.assertIn("NQ", t.positions)
        self.assertIn("ES", t.positions)
        self.assertEqual(t.positions["NQ"]["direction"], "LONG")
        self.assertEqual(t.positions["ES"]["direction"], "SHORT")

        # Verify PTS ring lookup returns exact matching frame (e.g. head_shake at 10000ms instead of calm frame at 13000ms!)
        from backend.orchestrator import state as orch_state
        from collections import deque
        cid = "ch_unit_pts_ring"
        orch_state.tiles[cid] = TileState(
            channel_id=cid, channel_name="UnitRing", active_host_name="UnitRing",
            is_live=True, status="WATCHING", direction="FLAT", source_kind="live",
        )
        tile = orch_state.tiles[cid]
        try:
            orch_state._pts_ring[cid] = deque([
                (10000, {"face_detected": True, "calibrated": True, "head_shake": True}, {"hand_near_face": True}, {}),
                (13000, {"face_detected": True, "calibrated": True, "head_shake": False}, {"hand_near_face": False}, {}),
            ], maxlen=60)
            f_snap, a_snap, _ = orch_state._lookup_pts_aligned_frame(cid, 10200)
            self.assertTrue(f_snap["head_shake"])
            self.assertTrue(a_snap["hand_near_face"])

            # Verify non-host speaker_match="other" does NOT open a live position for primary host!
            rec = asyncio.run(
                orch_state.process_transcript(cid, "I'm in long 5 NQ right now!", "en", 10200, speaker_match="other")
            )
            self.assertIsNotNone(rec)
            self.assertIn("[旁白/來賓]", rec["text"])
            self.assertEqual(tile.direction, "FLAT")
        finally:
            orch_state.tiles.pop(cid, None)
            orch_state._pts_ring.pop(cid, None)

    def test_phase2_pyav_single_ingest_zero_reencode_copy(self):
        import av
        import numpy as np
        import threading
        from backend.pyav_ingest import run_pyav_single_ingest

        with tempfile.TemporaryDirectory() as td:
            mp4_path = Path(td) / "sample_h264.mp4"
            sc = av.open(str(mp4_path), mode="w", format="mp4")
            sv = sc.add_stream("h264", rate=24)
            sv.cctx.width, sv.cctx.height, sv.cctx.pix_fmt = 320, 180, "yuv420p"
            sa = sc.add_stream("aac", rate=16000)
            sa.cctx.layout = "mono"
            for i in range(16):
                vf = av.VideoFrame.from_ndarray(np.full((180, 320, 3), i * 10, dtype=np.uint8), format="bgr24")
                for p in sv.encode(vf):
                    sc.mux(p)
            af = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
            af.sample_rate = 16000
            for p in sa.encode(af):
                sc.mux(p)
            for p in sv.encode():
                sc.mux(p)
            for p in sa.encode():
                sc.mux(p)
            sc.close()

            stop_ev = threading.Event()
            resync_ev = threading.Event()
            seen_engine = []
            seen_frames = []

            def _on_frame(bgr, pts_ms, _s):
                seen_frames.append((bgr.shape, pts_ms))
                if len(seen_frames) >= 2:
                    stop_ev.set()

            handled, count, eng = run_pyav_single_ingest(
                v_url=str(mp4_path),
                a_url=str(mp4_path),
                http_headers={},
                is_local_file=True,
                is_live=False,
                orchestrator_url="http://127.0.0.1:9",  # unreachable port OK; poster fails silently
                channel_id="test_pyav",
                auth_headers={},
                stop_event=stop_ev,
                resync_live_event=resync_ev,
                get_analysis_mode=lambda: "full",
                get_cv_fps=lambda: 8.0,
                is_ad_break=lambda: False,
                on_video_frame=_on_frame,
                on_audio_pcm=lambda _b, _p: None,
                on_engine_ready=lambda e: seen_engine.append(e),
            )
            self.assertTrue(handled)
            self.assertEqual(eng, "pyav_copy")
            self.assertEqual(seen_engine, ["pyav_copy"])
            self.assertGreaterEqual(count, 2)
            self.assertEqual(seen_frames[0][0], (180, 320, 3))

    def test_v25_avatar_vtuber_static_detection_and_voice_pivot(self):
        import cv2
        import numpy as np

        # 1. Flat cell-shaded cartoon vector graphic -> avatar_2d_vtuber
        cartoon = np.full((128, 128, 3), (255, 220, 40), dtype=np.uint8)
        cv2.circle(cartoon, (64, 64), 40, (255, 180, 255), -1)
        cv2.circle(cartoon, (64, 64), 40, (0, 0, 0), 3)
        cv2.circle(cartoon, (48, 55), 10, (0, 0, 0), -1)
        cv2.circle(cartoon, (80, 55), 10, (0, 0, 0), -1)
        kind_vt, _ = classify_cam_kind(cartoon, static_duration_s=0.0, eye_to_face_h=0.18, has_face=True)
        self.assertEqual(kind_vt, "avatar_2d_vtuber")

        # 2. Static graphic sustained >= 4.0s -> static_logo
        kind_st, _ = classify_cam_kind(cartoon, static_duration_s=5.2, has_face=False)
        self.assertEqual(kind_st, "static_logo")

        # 3. Natural noisy human-skin texture patch -> human_real
        rng = np.random.default_rng(7)
        human = np.zeros((128, 128, 3), dtype=np.uint8)
        human[:, :, 0] = np.clip(115 + rng.normal(0, 14, (128, 128)), 0, 255).astype(np.uint8)
        human[:, :, 1] = np.clip(145 + rng.normal(0, 14, (128, 128)), 0, 255).astype(np.uint8)
        human[:, :, 2] = np.clip(195 + rng.normal(0, 14, (128, 128)), 0, 255).astype(np.uint8)
        kind_hu, _ = classify_cam_kind(human, static_duration_s=0.0, eye_to_face_h=0.06, has_face=True)
        self.assertEqual(kind_hu, "human_real")

        # 4. FusionEngine MUST NOT fabricate facial scores on avatar_2d_vtuber / static_logo!
        fe = FusionEngine()
        cong_vt = fe.evaluate_congruence(
            {"face_detected": True, "calibrated": True, "cam_kind": "avatar_2d_vtuber", "micro_expression_applicable": False},
            {},
            12.0,
            None,
            [],
        )
        self.assertIsNone(cong_vt.score)
        self.assertIn("VTuber", cong_vt.display_text)

    def test_v25_multi_host_banner_and_host_granularity_consensus(self):
        # Parse multi-host desk top banner into 3 distinct individual sub-hosts
        banner = "Opening Call | Alice Short 4 /ES 6986 | Bob No Position | Cara Short 4 /MYM 48,140"
        hosts = parse_multi_host_banner(banner)
        self.assertEqual(len(hosts), 3)
        self.assertEqual(hosts[0]["name"], "Alice")
        self.assertEqual(hosts[0]["direction"], "SHORT")
        self.assertEqual(hosts[0]["ticker"], "ES")
        self.assertEqual(hosts[1]["name"], "Bob")
        self.assertEqual(hosts[1]["direction"], "FLAT")
        self.assertEqual(hosts[2]["name"], "Cara")
        self.assertEqual(hosts[2]["ticker"], "MYM")

        # Host-granularity consensus expands multi-host tile into individual votes!
        fe = FusionEngine()
        tile = TileState(
            channel_id="ch_multi_desk",
            channel_name="Multi Desk",
            active_host_name="Multi Desk",
            is_live=True,
            source_kind="live",
            status="WATCHING",
            instrument="NQ",
            sub_hosts=[
                SubHostState(slot_id="s0", label="Alice", instrument="ES", direction="SHORT", position_size="-4"),
                SubHostState(slot_id="s1", label="Bob", instrument=None, direction="FLAT", position_size="FLAT"),
                SubHostState(slot_id="s2", label="Cara", instrument="YM", direction="SHORT", position_size="-4"),
            ],
        )
        c_host = fe.compute_top_consensus([tile], UserSettings(consensus_granularity="host"))
        by_inst = {b["instrument"]: b for b in c_host["instruments"]}
        self.assertIn("ES", by_inst)
        self.assertIn("YM", by_inst)
        self.assertEqual(by_inst["ES"]["bear_count"], 1)
        self.assertEqual(by_inst["YM"]["bear_count"], 1)

    def test_v31_spatial_two_row_studio_banner_and_entry_promotion(self):
        # Simulate real 2-row studio header (scrolling ticker marquee at cy=0.12 + 3 host columns below)
        ocr = CrossPlatformScreenOCR()
        top_boxes = [
            {"text": ".29%Long:55.71|/MYMH7:AvgEntry:48998.69%Short:24.91%Long:75.09|/GCG7:AvgEntr", "cx": 0.50, "cy": 0.12, "conf": 0.97, "bg_color": "neutral"},
            {"text": "Alice", "cx": 0.31, "cy": 0.42, "conf": 0.99, "bg_color": "neutral"},
            {"text": "Bob", "cx": 0.49, "cy": 0.43, "conf": 0.99, "bg_color": "neutral"},
            {"text": "Cara", "cx": 0.68, "cy": 0.43, "conf": 0.98, "bg_color": "neutral"},
            {"text": "P&L:S5.456", "cx": 0.32, "cy": 0.57, "conf": 0.91, "bg_color": "neutral"},
            {"text": "P&L:$6.000", "cx": 0.50, "cy": 0.58, "conf": 0.86, "bg_color": "neutral"},
            {"text": "Short/MNO27,506", "cx": 0.70, "cy": 0.57, "conf": 0.92, "bg_color": "neutral"},
        ]
        flat_top = " ".join(b["text"] for b in top_boxes)
        parsed = ocr.parse_text_fields(
            t_dom="Cara's Screen Time and Sales ESH27 7233.50",
            t_top=flat_top,
            top_boxes=top_boxes,
        )
        mhp = parsed["multi_host_positions"]
        self.assertEqual(len(mhp), 3)
        self.assertEqual(mhp[0]["name"], "Alice")
        self.assertEqual(mhp[0]["pnl_text"], "$5,456")
        self.assertEqual(mhp[0]["direction"], "FLAT")
        self.assertEqual(mhp[1]["name"], "Bob")
        self.assertEqual(mhp[1]["pnl_text"], "$6,000")
        self.assertEqual(mhp[2]["name"], "Cara")
        self.assertEqual(mhp[2]["direction"], "SHORT")
        self.assertEqual(mhp[2]["ticker"], "MNQ")
        self.assertEqual(mhp[2]["entry_price"], 27506.0)
        # Active featured screen host's banner position is promoted into primary OCR fields!
        self.assertEqual(parsed["active_screen_host"], "Cara")
        self.assertEqual(parsed["screen_direction"], "SHORT")
        self.assertEqual(parsed["ticker"], "MNQ")
        self.assertEqual(parsed["entry_price"], 27506.0)
        # Co-host P&L must NOT be stolen onto Cara's active trade
        self.assertIsNone(parsed["day_pnl_text"])

        # When all hosts return to flat P&L-only banner, primary OCR cleanly reports FLAT so exit clears!
        top_boxes_flat = [dict(b) for b in top_boxes[:-1]] + [
            {"text": "P&L:$1,250", "cx": 0.70, "cy": 0.57, "conf": 0.95, "bg_color": "neutral"}
        ]
        parsed_flat = ocr.parse_text_fields(
            t_dom="Cara's Screen Time and Sales",
            t_top=" ".join(b["text"] for b in top_boxes_flat),
            top_boxes=top_boxes_flat,
        )
        self.assertEqual(parsed_flat["screen_direction"], "FLAT")
        self.assertEqual(parsed_flat["day_pnl_text"], "$1,250")

        # Tradovate DOM `2@27569.50` with red/green pill disambiguation + entry price extraction
        parsed_tv = ocr.parse_text_fields(
            t_dom="OPENPIL TOTALPIL POSTION 2@27569.50 Exit at Mkt",
            t_top="NQH27",
            dom_boxes=[{"text": "2@27569.50", "conf": 0.95, "bg_color": "red"}],
        )
        self.assertEqual(parsed_tv["screen_direction"], "SHORT")
        self.assertEqual(parsed_tv["screen_position"], "-2")
        self.assertEqual(parsed_tv["entry_price"], 27569.5)

    def test_v25_i_told_you_prediction_oracle_verify_flip_and_hindsight(self):
        import asyncio
        fe = FusionEngine()

        # Bilingual EN + ZH pre-move call & "I told you" extraction
        sig_en = fe.extract_prediction_and_brag("Watch NQ going to rip to 21650 right here!", language="en")
        self.assertIsNotNone(sig_en["prediction"])
        self.assertEqual(sig_en["prediction"]["instrument"], "NQ")
        self.assertEqual(sig_en["prediction"]["direction"], "LONG")
        self.assertEqual(sig_en["prediction"]["target_price"], 21650.0)

        sig_zh = fe.extract_prediction_and_brag("我睇跌納指，準備插水！", language="zh")
        self.assertIsNotNone(sig_zh["prediction"])
        self.assertEqual(sig_zh["prediction"]["direction"], "SHORT")

        sig_ity = fe.extract_prediction_and_brag("Boom! I told you guys NQ would rip!", language="en")
        self.assertIsNotNone(sig_ity["i_told_you"])
        self.assertEqual(sig_ity["i_told_you"]["claimed_direction"], "LONG")

        sig_ity_zh = fe.extract_prediction_and_brag("我早講過啦，講中晒！", language="zh")
        self.assertIsNotNone(sig_ity_zh["i_told_you"])

        # End-to-end Oracle verification: VERIFIED_ORACLE vs FLIP_CAUGHT vs UNVERIFIED_BRAG
        with tempfile.TemporaryDirectory() as td:
            st = LocalStore(db_path=Path(td) / "oracle.db", settings_path=Path(td) / "s.json")
            try:
                ora = PredictionOracle(st, offline=True)
                # 1. Host A makes pre-move LONG call on NQ @ 21500 -> price moves to 21660 -> says "I told you!" -> VERIFIED_ORACLE!
                asyncio.run(
                    ora.record_pre_move_call(
                        channel_id="ch_a", trader_name="HostA", instrument="NQ", direction="LONG",
                        quote_text="NQ going to rip to 21650", source_kind="live", target_price=21650.0, entry_price_override=21500.0,
                    )
                )
                ev_ok = asyncio.run(
                    ora.evaluate_i_told_you_claim(
                        channel_id="ch_a", trader_name="HostA", instrument="NQ", claimed_direction="LONG",
                        quote_text="I told you guys NQ would rip!", source_kind="live", current_price_override=21660.0,
                    )
                )
                self.assertEqual(ev_ok["verdict"], "VERIFIED_ORACLE")

                # 2. Host B predicts SHORT on ES, then later claims "I told you it would go up!" -> FLIP_CAUGHT!
                asyncio.run(
                    ora.record_pre_move_call(
                        channel_id="ch_b", trader_name="HostB", instrument="ES", direction="SHORT",
                        quote_text="ES gonna dump", source_kind="live", entry_price_override=6000.0,
                    )
                )
                ev_flip = asyncio.run(
                    ora.evaluate_i_told_you_claim(
                        channel_id="ch_b", trader_name="HostB", instrument="ES", claimed_direction="LONG",
                        quote_text="I told you ES would bounce up!", source_kind="live",
                    )
                )
                self.assertEqual(ev_flip["verdict"], "FLIP_CAUGHT")

                # 3. Host C says "Called it! 我早講過" with ZERO prior recorded call -> UNVERIFIED_BRAG!
                ev_brag = asyncio.run(
                    ora.evaluate_i_told_you_claim(
                        channel_id="ch_c", trader_name="HostC", instrument="GC", claimed_direction="LONG",
                        quote_text="Called it! 我早講過會升!", source_kind="live",
                    )
                )
                self.assertEqual(ev_brag["verdict"], "UNVERIFIED_BRAG")

                # Leaderboard strict accuracy & source isolation
                board = st.get_oracle_leaderboard(scope="session", source_filter="live")
                by_name = {r["trader_name"]: r for r in board["leaderboard"]}
                self.assertEqual(by_name["HostA"]["hits"], 1)
                self.assertEqual(by_name["HostA"]["hit_rate_pct"], 100.0)
                self.assertEqual(by_name["HostA"]["verified_i_told_you"], 1)
                self.assertEqual(by_name["HostB"]["flip_caught"], 1)
                self.assertEqual(by_name["HostC"]["hindsight_brags"], 1)
                self.assertEqual(st.get_oracle_leaderboard(scope="session", source_filter="synthetic")["leaderboard"], [])
            finally:
                st.close()

    def test_v3_chart_vision_entry_sl_tp_timeframe_and_rr_box_geometry(self):
        import numpy as np
        from backend.chart_vision_engine import analyze_chart_geometry, parse_chart_trade_fields

        # 1. Text field extraction (Entry, SL, TP, Timeframe, Clock, Geometric Direction)
        f_long = parse_chart_trade_fields(
            t_dom="POS: +2 Avg Entry: 21,480.25 SL: 21,455.00 TP: 21,540.50",
            t_top="NQH26 · 5m · TopstepX",
            t_bottom="09:42:15 ET",
        )
        self.assertEqual(f_long["entry_price"], 21480.25)
        self.assertEqual(f_long["stop_loss"], 21455.0)
        self.assertEqual(f_long["take_profit"], 21540.5)
        self.assertEqual(f_long["chart_timeframe"], "5m")
        self.assertEqual(f_long["chart_clock"], "09:42:15 ET")
        self.assertEqual(f_long["price_geometry_direction"], "LONG")

        f_short = parse_chart_trade_fields(
            t_dom="S 3 @ 6015.50 Stop Loss 6025.00 Target 5990.00",
            t_top="ESH26 2000T",
            t_bottom="10:15:00",
        )
        self.assertEqual(f_short["entry_price"], 6015.5)
        self.assertEqual(f_short["stop_loss"], 6025.0)
        self.assertEqual(f_short["take_profit"], 5990.0)
        self.assertEqual(f_short["chart_timeframe"], "2000T")
        self.assertEqual(f_short["price_geometry_direction"], "SHORT")

        # Outlier SL > 15% away from entry MUST be rejected cleanly!
        f_outlier = parse_chart_trade_fields(
            t_dom="Entry: 21500.00 SL: 1200.00",
            t_top="NQ 1m",
        )
        self.assertEqual(f_outlier["entry_price"], 21500.0)
        self.assertIsNone(f_outlier["stop_loss"])

        # 2. Pure-OpenCV TradingView/TopstepX LONG Risk-Reward Box (Green above Red) + Right Price-Axis Pill & Position Line
        canvas = np.full((360, 640, 3), 24, dtype=np.uint8)
        # Green TP zone (y=80..170, x=220..420), Red SL zone directly below (y=171..216, x=220..420) => ~2.0 R:R LONG
        canvas[80:170, 220:420] = (70, 175, 50)
        canvas[171:216, 220:420] = (50, 55, 190)
        # Right Price-Axis blue Entry pill at y=164..178 + horizontal blue entry line across chart body
        canvas[164:178, 578:635] = (210, 120, 35)
        canvas[170:172, 120:578] = (210, 120, 35)
        g_long = analyze_chart_geometry(canvas)
        self.assertEqual(g_long["rr_box_direction"], "LONG")
        self.assertIsNotNone(g_long["rr_ratio"])
        self.assertGreaterEqual(g_long["rr_ratio"], 1.7)
        self.assertTrue(g_long["has_position_line"])
        self.assertTrue(any(p["color"] == "blue" for p in g_long["axis_pills"]))

        # SHORT Risk-Reward Box (Red above Green)
        canvas_s = np.full((360, 640, 3), 24, dtype=np.uint8)
        canvas_s[80:125, 220:420] = (50, 55, 190)
        canvas_s[126:216, 220:420] = (70, 175, 50)
        g_short = analyze_chart_geometry(canvas_s)
        self.assertEqual(g_short["rr_box_direction"], "SHORT")

        # 3. FusionEngine copies entry_price/SL/TP/TF/entry_time_utc & clears them on FLAT
        fe = FusionEngine()
        settings = UserSettings()
        tile = TileState(channel_id="c_v3", channel_name="V3", active_host_name="V3", is_live=True, source_kind="live")
        ocr_in = {
            "ticker": "NQH26",
            "screen_direction": "LONG",
            "screen_position": "+2",
            "entry_price": 21480.25,
            "stop_loss": 21455.0,
            "take_profit": 21540.5,
            "chart_timeframe": "5m",
            "chart_clock": "09:42:15 ET",
            "chart_visual_bias": "LONG",
        }
        tr_open = fe.apply_multimodal_update(tile, settings, ocr_info=ocr_in)
        self.assertEqual(tr_open["event"], "OPEN")
        self.assertEqual(tile.entry_price, 21480.25)
        self.assertEqual(tile.stop_loss, 21455.0)
        self.assertEqual(tile.take_profit, 21540.5)
        self.assertEqual(tile.chart_timeframe, "5m")
        self.assertIsNotNone(tile.entry_time_utc)
        self.assertEqual(tile.positions["NQ"]["entry_price"], 21480.25)

        fe.apply_multimodal_update(tile, settings, ocr_info={"ticker": "NQH26", "screen_direction": "FLAT", "screen_position": "FLAT"})
        self.assertIsNone(tile.entry_price)
        self.assertIsNone(tile.entry_time_utc)
        self.assertIsNone(tile.stop_loss)
        self.assertIsNone(tile.take_profit)

    def test_v3_llm_provider_masking_cli_allowlist_vlm_json_and_offline_chat(self):
        import asyncio
        from backend.llm_provider import (
            ai_desk_chat,
            build_safe_cli_argv,
            discover_local_clis,
            is_masked_api_key,
            mask_api_key,
            parse_vlm_chart_json,
            sanitize_ai_config_dict,
        )
        from backend.models_schema import AIProviderConfig

        # 1. Strict API key masking (never leak raw secret!)
        secret = "testkey-placeholder-secret9876543210"
        masked = mask_api_key(secret)
        self.assertTrue(is_masked_api_key(masked))
        self.assertNotIn("placeholder-secret", masked)
        self.assertTrue(masked.endswith("3210"))
        san = sanitize_ai_config_dict(AIProviderConfig(provider="openai", api_key=secret))
        self.assertTrue(san["has_api_key"])
        self.assertNotIn("placeholder-secret", san["api_key"])

        # 2. Strict CLI allowlist & option-injection guard
        for forbidden in ("bash", "sh", "/bin/sh", "rm", "curl", "python3"):
            with self.assertRaises(ValueError):
                build_safe_cli_argv(forbidden, "hello")
        clis = discover_local_clis()
        self.assertEqual(len(clis), 6)
        installed_tool = next((c["tool"] for c in clis if c["installed"]), None)
        if installed_tool:
            with self.assertRaises(ValueError):
                build_safe_cli_argv(installed_tool, "hello", model="--malicious-flag")

        # 3. Robust VLM JSON parser with markdown fence & outlier rejection
        raw_vlm = '''```json
        {
          "platform": "TopstepX",
          "instrument": "nq",
          "timeframe": "5m",
          "direction": "LONG",
          "position_size": "+3",
          "entry_price": "21,490.50",
          "stop_loss": "21,460.00",
          "take_profit": "21,560.00",
          "chart_time": "09:45:10 ET",
          "account_type": "funded",
          "confidence": 0.91,
          "reasoning": "Blue avg entry line at 21490.50 with +3 badge on DOM."
        }
        ```'''
        parsed = parse_vlm_chart_json(raw_vlm)
        self.assertEqual(parsed["platform"], "TopstepX")
        self.assertEqual(parsed["instrument"], "NQ")
        self.assertEqual(parsed["direction"], "LONG")
        self.assertEqual(parsed["entry_price"], 21490.5)
        self.assertEqual(parsed["stop_loss"], 21460.0)
        self.assertEqual(parsed["take_profit"], 21560.0)
        self.assertEqual(parsed["account_type"], "funded")

        # 4. Grounded Offline Desk Chat Digest fallback when AI provider is disabled
        ctx = {
            "scope_label": "All Live Channels (2)",
            "window_minutes": 15,
            "tiles": [
                {
                    "channel_name": "Desk A",
                    "active_host_name": "Trader A",
                    "instrument": "NQ",
                    "direction": "LONG",
                    "position_size": "+2",
                    "entry_price": 21480.25,
                    "stop_loss": 21455.0,
                    "take_profit": 21540.5,
                    "chart_timeframe": "5m",
                    "conflicts": [],
                }
            ],
            "utterances": [
                {"timestamp_utc": "2026-12-17T14:35:00Z", "trader_name": "Trader A", "instrument": "NQ", "text": "Long 2 NQ off VWAP bounce!"}
            ],
            "judgments": [],
            "predictions": [],
            "i_told_you": [],
        }
        chat_res = asyncio.run(ai_desk_chat("Summarize all desks", ctx, AIProviderConfig(provider="disabled"), lang="en"))
        self.assertTrue(chat_res["offline_fallback"])
        self.assertIn("21480.25", chat_res["answer"])
        self.assertIn("VWAP bounce", chat_res["answer"])

    def test_v32_av_lipsync_voicebook_facs_and_4tier_speaker_attribution(self):
        import asyncio
        from collections import deque
        import numpy as np
        from backend.face_live_adapter import _extract_facs_aus, compute_av_lipsync
        from backend.vad_audio import AUDIO_SR, SpeakerVoiceBook, compute_log_band_fingerprint

        # 1. Audio-Visual Lip-Sync correlation: in-sync speaker (even with +100ms mux jitter) beats silent & out-of-sync co-hosts
        pts = list(range(1000, 3200, 125))
        # Modulated syllable envelope (speaking bursts at ~1.5 Hz)
        audio_env = [(t, round(0.15 + 0.70 * max(0.0, float(np.sin(2.0 * np.pi * (t - 1000) / 700.0))), 3)) for t in pts]
        # Host A: mouth opens in sync with +100ms mux lag
        mouth_host_a = [(t + 100, round(0.08 + 0.65 * max(0.0, float(np.sin(2.0 * np.pi * (t - 1000) / 700.0))), 3)) for t in pts[::2]]
        # Host B: silent co-host (mouth barely closed)
        mouth_host_b = [(t, 0.03) for t in pts[::2]]
        # Host C: chewing/yawning out-of-phase (180 deg inverted)
        mouth_host_c = [(t, round(0.08 + 0.50 * max(0.0, float(np.sin(2.0 * np.pi * (t - 1000) / 700.0 + np.pi))), 3)) for t in pts[::2]]

        ls_a, active_a = compute_av_lipsync(mouth_host_a, audio_env)
        ls_b, active_b = compute_av_lipsync(mouth_host_b, audio_env)
        ls_c, active_c = compute_av_lipsync(mouth_host_c, audio_env)
        self.assertTrue(active_a and active_b and active_c)
        self.assertGreaterEqual(ls_a, 0.65)
        self.assertLessEqual(ls_b, 0.05)
        self.assertGreater(ls_a - ls_c, 0.35)

        # 2. 22-D Acoustic Voiceprint & SpeakerVoiceBook separates distinct voices even off-camera
        t_arr = np.arange(int(AUDIO_SR * 1.2), dtype=np.float32) / AUDIO_SR
        # Low-pitched host A (~115 Hz + low formants) vs higher-pitched host B (~215 Hz + bright formants)
        pcm_a = (0.25 * np.sin(2 * np.pi * 115 * t_arr) + 0.14 * np.sin(2 * np.pi * 345 * t_arr) + 0.06 * np.sin(2 * np.pi * 690 * t_arr)).astype(np.float32)
        pcm_b = (0.20 * np.sin(2 * np.pi * 215 * t_arr) + 0.18 * np.sin(2 * np.pi * 1100 * t_arr) + 0.12 * np.sin(2 * np.pi * 2600 * t_arr)).astype(np.float32)
        fp_a = compute_log_band_fingerprint(pcm_a)
        fp_b = compute_log_band_fingerprint(pcm_b)
        self.assertIsNotNone(fp_a)
        self.assertIsNotNone(fp_b)
        self.assertEqual(fp_a.size, 22)
        self.assertLess(float(np.dot(fp_a, fp_b)), 0.75)

        vb = SpeakerVoiceBook()
        vb.bind("Alice", fp_a, confidence=0.88)
        vb.bind("Bob", fp_b, confidence=0.85)
        # Slightly noisy variant of Alice's voice -> matches Alice cleanly
        rng = np.random.default_rng(42)
        fp_a2 = compute_log_band_fingerprint((pcm_a + rng.normal(0, 0.015, pcm_a.size)).astype(np.float32))
        id_a, sim_a = vb.identify(fp_a2)
        self.assertEqual(id_a, "Alice")
        self.assertGreaterEqual(sim_a, 0.85)
        id_b, sim_b = vb.identify(fp_b)
        self.assertEqual(id_b, "Bob")
        self.assertGreaterEqual(sim_b, 0.90)

        # 3. FACS Action Units extraction + side-profile / avatar suppression
        bs_tense = {
            "browDownLeft": 0.48, "browDownRight": 0.44,
            "mouthSmileLeft": 0.38, "mouthSmileRight": 0.05,
            "mouthFrownLeft": 0.40, "mouthFrownRight": 0.36,
            "mouthPressLeft": 0.42, "mouthPressRight": 0.38,
        }
        aus = _extract_facs_aus(bs_tense, blinks_last_5s=4, is_celebration_smile=False, micro_applicable=True, side_profile=False)
        for expected_au in ("AU4", "AU12a", "AU15", "AU24", "AU45"):
            self.assertIn(expected_au, aus)
        self.assertEqual(
            _extract_facs_aus(bs_tense, blinks_last_5s=4, is_celebration_smile=False, micro_applicable=True, side_profile=True),
            [],
        )
        self.assertEqual(
            _extract_facs_aus(bs_tense, blinks_last_5s=4, is_celebration_smile=False, micro_applicable=False, side_profile=False),
            [],
        )

        # 4. End-to-end 4-tier speaker attribution in orchestrator state (AV Lip-Sync -> Voiceprint off-cam -> Off-cam Guest)
        from backend.orchestrator import state as orch
        cid = "ch_desk_av_unit"
        orch.tiles[cid] = TileState(
            channel_id=cid,
            channel_name="Studio Desk",
            active_host_name="Studio Desk",
            is_live=True,
            source_kind="live",
            sub_hosts=[
                SubHostState(slot_id="slot_0", label="Alice", face_detected=True),
                SubHostState(slot_id="slot_1", label="Bob", face_detected=True),
            ],
        )
        try:
            # Step A: AV Lip-Sync shows Alice talking across 1.6s window -> binds Alice voiceprint!
            orch._pts_ring[cid] = deque([
                (2000, {"sub_hosts": [{"slot_id": "slot_0", "lip_sync_score": 0.84, "mouth_activity": 0.45}, {"slot_id": "slot_1", "lip_sync_score": 0.04, "mouth_activity": 0.02}], "speaker_source": "av_lipsync"}, {}, {}),
                (2500, {"sub_hosts": [{"slot_id": "slot_0", "lip_sync_score": 0.78, "mouth_activity": 0.39}, {"slot_id": "slot_1", "lip_sync_score": 0.05, "mouth_activity": 0.03}], "speaker_source": "av_lipsync"}, {}, {}),
            ], maxlen=60)
            rec1 = asyncio.run(orch.process_transcript(cid, "I am watching NQ support right here", "en", 2000, voiceprint=fp_a))
            self.assertEqual(rec1["trader_name"], "Alice")
            self.assertEqual(rec1["speaker_source"], "av_lipsync")

            # Step B: Stream switches to full-screen chart (no faces visible!) -> Alice's voiceprint STILL attributes to Alice!
            orch._pts_ring[cid] = deque([
                (6000, {"sub_hosts": [], "speaker_source": None}, {}, {}),
            ], maxlen=60)
            rec2 = asyncio.run(orch.process_transcript(cid, "Still liking NQ upside on this pullback", "en", 6000, voiceprint=fp_a2))
            self.assertEqual(rec2["trader_name"], "Alice")
            self.assertEqual(rec2["speaker_source"], "voiceprint")

            # Step C: Both hosts visible & totally silent, unfamiliar off-cam guest voice speaks -> marked [旁白/來賓]!
            orch._pts_ring[cid] = deque([
                (9000, {"sub_hosts": [{"slot_id": "slot_0", "lip_sync_score": 0.02, "mouth_activity": 0.02}, {"slot_id": "slot_1", "lip_sync_score": 0.03, "mouth_activity": 0.01}], "speaker_source": "offcam_guest"}, {}, {}),
                (9500, {"sub_hosts": [{"slot_id": "slot_0", "lip_sync_score": 0.01, "mouth_activity": 0.02}, {"slot_id": "slot_1", "lip_sync_score": 0.02, "mouth_activity": 0.01}], "speaker_source": "offcam_guest"}, {}, {}),
            ], maxlen=60)
            rec3 = asyncio.run(orch.process_transcript(cid, "Going short 10 NQ right now", "en", 9000, speaker_match="other", voiceprint=fp_b))
            self.assertEqual(rec3["speaker_source"], "offcam_guest")
            self.assertTrue(rec3["text"].startswith("[旁白/來賓]"))
            self.assertFalse(rec3["is_trade_related"])
        finally:
            orch.tiles.pop(cid, None)
            orch._pts_ring.pop(cid, None)
            orch._voicebooks.pop(cid, None)
            orch._recent_asr_dedup.pop(cid, None)
            with orch.store._lock:
                orch.store._db.execute("DELETE FROM utterances WHERE channel_id = ?", (cid,))
                orch.store._db.execute("DELETE FROM tracking_judgments WHERE channel_id = ?", (cid,))
                orch.store._db.commit()

    def test_v33_video_first_atomic_fmp4_overflow_disfluency_and_hw_encoder(self):
        import av
        import io
        import numpy as np
        from backend.fusion_engine import detect_speech_disfluencies
        from backend.orchestrator import ChannelFMP4Buffer
        from backend.platform_hw import detect_ffmpeg_hw_h264_encoder
        from backend.pyav_ingest import _AtomicFragmentQueue, _QueueSinkStream
        from backend.vad_audio import AUDIO_SR, SileroAudioSegmenter

        # 1. Exact reproduction of 65+/overflow backpressure: _AtomicFragmentQueue MUST NEVER corrupt MP4 boxes!
        out_q = _AtomicFragmentQueue(max_fragments=12)
        sink = _QueueSinkStream(out_q)
        oc = av.open(sink, mode="w", format="mp4", options={"movflags": "frag_keyframe+empty_moov+default_base_moof", "frag_duration": "250000"})
        sv = oc.add_stream("h264", rate=30)
        sv.cctx.width, sv.cctx.height, sv.cctx.pix_fmt = 320, 180, "yuv420p"
        sv.cctx.options = {"g": "15", "keyint_min": "15", "tune": "zerolatency", "preset": "ultrafast"}
        for i in range(180):
            vf = av.VideoFrame.from_ndarray(np.full((180, 320, 3), (i * 5) % 255, dtype=np.uint8), format="bgr24")
            for p in sv.encode(vf):
                oc.mux(p)
        for p in sv.encode():
            oc.mux(p)
        oc.close()
        sink.close()

        buf = ChannelFMP4Buffer()
        chunks = []
        while True:
            c = out_q.get(timeout=0.05)
            if c is None:
                break
            chunks.append(c)
            buf.feed(c)
        self.assertGreater(out_q.dropped_fragments, 0)
        self.assertTrue(len(buf.init_segment) > 100)
        self.assertEqual(len(buf._buf), 0)  # Zero half-sliced box bytes!
        ic = av.open(io.BytesIO(b"".join(chunks)), format="mp4")
        dec_frames = sum(1 for _ in ic.decode(video=0))
        ic.close()
        self.assertGreaterEqual(dec_frames, 60)

        # 2. Bilingual speech disfluency & cadence metrics (self-corrections + restarts)
        d_en = detect_speech_disfluencies("I make... no wait, I- I actually didn't enter, you could you could wait.", language="en")
        self.assertGreaterEqual(d_en["self_corrections"], 1)
        self.assertGreaterEqual(d_en["restarts"], 2)
        self.assertGreater(d_en["word_count"], 10.0)

        d_zh = detect_speech_disfluencies("我入場—唔係唔係，其實其實我仲觀望緊", language="zh")
        self.assertGreaterEqual(d_zh["self_corrections"], 1)
        self.assertGreaterEqual(d_zh["restarts"], 1)

        # 3. Acoustic dBFS + quiet hesitation pause counter (<= -40 dBFS surrounded by speech)
        seg = SileroAudioSegmenter(speech_threshold=0.2)
        t = np.arange(4000, dtype=np.float32) / AUDIO_SR
        tone = (np.sin(2 * np.pi * 160.0 * t) * 0.25 * 32767.0).astype(np.int16).tobytes()
        silent = np.zeros(4000, dtype=np.int16).tobytes()
        r1 = seg.push_chunk(tone, pts_ms=250)
        self.assertIsNotNone(r1["dbfs"])
        self.assertGreater(r1["dbfs"], -25.0)
        seg._had_recent_speech_pts = 250
        r2 = seg.push_chunk(silent, pts_ms=500)
        self.assertLessEqual(r2["dbfs"], -40.0)
        self.assertGreaterEqual(r2["quiet_pauses_30s"], 1)

        # 4. Cross-platform HW H.264 encoder detection returns a valid verified codec name & flags
        enc_name, enc_flags = detect_ffmpeg_hw_h264_encoder()
        self.assertIn(enc_name, ("h264_videotoolbox", "h264_nvenc", "h264_amf", "h264_qsv", "h264_vaapi", "libx264"))
        self.assertIn("-c:v", enc_flags)

    def test_v34_whole_relay_idr_overload_and_supervisor_playback_shed(self):
        import asyncio
        import av
        import io
        import numpy as np
        from backend.orchestrator import ChannelFMP4Buffer
        from backend.pyav_ingest import _AtomicFragmentQueue, _QueueSinkStream, moof_has_video_keyframe
        from backend.supervisor import evaluate_playback_shed

        # 1. Exact reviewer 18s / 540-frame 30fps (GOP=60 / 2s) stress test into 48-slot Stage-1 queue!
        out_q = _AtomicFragmentQueue(max_fragments=48)
        sink = _QueueSinkStream(out_q)
        oc = av.open(sink, mode="w", format="mp4", options={"movflags": "frag_keyframe+empty_moov+default_base_moof", "frag_duration": "250000"})
        sv = oc.add_stream("h264", rate=30)
        sv.cctx.width, sv.cctx.height, sv.cctx.pix_fmt = 320, 180, "yuv420p"
        sv.cctx.options = {"g": "60", "keyint_min": "60", "tune": "zerolatency", "preset": "ultrafast"}
        for i in range(540):
            vf = av.VideoFrame.from_ndarray(np.full((180, 320, 3), (i * 2) % 255, dtype=np.uint8), format="bgr24")
            for p in sv.encode(vf):
                oc.mux(p)
        for p in sv.encode():
            oc.mux(p)
        oc.close()
        sink.close()

        chunks = []
        while True:
            c = out_q.get(timeout=0.05)
            if c is None:
                break
            chunks.append(c)

        self.assertGreater(out_q.dropped_fragments, 0)
        self.assertGreaterEqual(len(chunks), 2)
        # Item 0 MUST be pinned ftyp+moov init segment; item 1 MUST be IDR keyframe (0 leading non-IDR orphans!)
        self.assertEqual(chunks[0][4:8], b"ftyp")
        self.assertIn(b"moov", chunks[0])
        self.assertTrue(moof_has_video_keyframe(chunks[1]), "First media fragment after overflow MUST be IDR!")

        # Feed all surviving chunks into PyAV and confirm 100% intact GOP decoding (every surviving fragment decodes!)
        ic = av.open(io.BytesIO(b"".join(chunks)), format="mp4")
        dec_frames = sum(1 for _ in ic.decode(video=0))
        ic.close()
        # Surviving GOPs are multiples of 60 frames (at least 360+ frames from 48-slot queue with 0 broken leading P-frames)
        self.assertGreaterEqual(dec_frames, 240)
        self.assertEqual(dec_frames % 60, 0)

        # 2. Stage-2 ChannelFMP4Buffer slow subscriber overload recovery MUST also resume strictly on IDR!
        async def _check_stage2():
            buf = ChannelFMP4Buffer()
            buf.feed(chunks[0])
            slow_q = buf.subscribe(maxsize=12)   # Overflow with GOP-level eviction
            tiny_q = buf.subscribe(maxsize=4)    # Overflow shorter than 1 GOP -> latches awaiting_kf until IDR!
            fast_q = buf.subscribe(maxsize=128)
            for frag in chunks[1:]:
                buf.feed(frag)
            # Also push one final IDR fragment so tiny_q demonstrates clean recovery right after long-GOP drain!
            buf.feed(chunks[1])
            self.assertEqual(len(buf._buf), 0)
            slow_items = []
            while not slow_q.empty():
                slow_items.append(slow_q.get_nowait())
            tiny_items = []
            while not tiny_q.empty():
                tiny_items.append(tiny_q.get_nowait())
            fast_items = []
            while not fast_q.empty():
                fast_items.append(fast_q.get_nowait())
            self.assertGreater(len(slow_items), 0)
            self.assertTrue(moof_has_video_keyframe(slow_items[0][1]), "Stage-2 slow subscriber MUST resume on IDR!")
            self.assertGreater(len(tiny_items), 0)
            self.assertTrue(moof_has_video_keyframe(tiny_items[0][1]), "Stage-2 tiny subscriber MUST recover on IDR!")
            # Fast subscriber unaffected by slow subscriber overflow
            self.assertEqual(len(fast_items), len(chunks))
            # Slow subscriber stream + buf.init_segment MUST decode cleanly with zero errors!
            ic2 = av.open(io.BytesIO(buf.init_segment + b"".join(x[1] for x in slow_items)), format="mp4")
            dec2 = sum(1 for _ in ic2.decode(video=0))
            ic2.close()
            self.assertGreater(dec2, 0)
            # Re-feeding a new ftyp+moov init segment MUST bump init_version, drain stale pre-init items, and resume on IDR!
            ver_before = buf.init_version
            buf.feed(chunks[1])
            self.assertFalse(slow_q.empty())
            buf.feed(chunks[0])  # new init
            self.assertEqual(buf.init_version, ver_before + 1)
            self.assertTrue(slow_q.empty(), "Stale pre-init fragments must be drained on new moov!")
            # Non-IDR fragment right after new moov is skipped until real IDR arrives
            non_idr_frag = next((c for c in chunks[2:] if not moof_has_video_keyframe(c)), None)
            if non_idr_frag is not None:
                buf.feed(non_idr_frag)
                self.assertTrue(slow_q.empty())
            buf.feed(chunks[1])  # IDR fragment
            self.assertFalse(slow_q.empty())
            v_new, frag_new = slow_q.get_nowait()
            self.assertEqual(v_new, buf.init_version)
            self.assertTrue(moof_has_video_keyframe(frag_new))
            buf.unsubscribe(slow_q)
            buf.unsubscribe(tiny_q)
            buf.unsubscribe(fast_q)

        asyncio.run(_check_stage2())

        # 3. Supervisor evaluate_playback_shed decision table (source FPS, drops, buffered stalls, drought, visibility)
        # Case A: Native 15fps stream with 0% drop -> Level 0 (NEVER false Level 2!)
        lvl_a, dist_a, _ = evaluate_playback_shed({
            "c15": {"fps": 15.0, "expected_fps": 15.0, "dropped_pct": 0.0, "buffer_sec": 1.8, "stall_delta": 0, "stalled_s": 0.0, "visible": True}
        })
        self.assertEqual(lvl_a, 0)
        self.assertEqual(dist_a, set())

        # Case B: 30fps stream dropping 20% (presented 24fps) -> Level 2
        lvl_b, dist_b, wd_b = evaluate_playback_shed({
            "c30": {"fps": 24.0, "expected_fps": 30.0, "dropped_pct": 20.0, "buffer_sec": 1.5, "stall_delta": 0, "stalled_s": 0.0, "visible": True}
        })
        self.assertEqual(lvl_b, 2)
        self.assertIn("c30", dist_b)
        self.assertEqual(wd_b, 20.0)

        # Case C: 0fps + buffered stall (local CPU/GPU freeze) -> Level 1 (single stall) / Level 2 (sustained >=6s)
        lvl_c1, dist_c1, _ = evaluate_playback_shed({
            "cst": {"fps": 0.0, "expected_fps": 30.0, "dropped_pct": 0.0, "buffer_sec": 2.4, "stall_delta": 1, "stalled_s": 3.0, "visible": True}
        })
        self.assertEqual(lvl_c1, 1)
        self.assertIn("cst", dist_c1)
        lvl_c2, _, _ = evaluate_playback_shed({
            "cst": {"fps": 0.0, "expected_fps": 30.0, "dropped_pct": 0.0, "buffer_sec": 2.4, "stall_delta": 2, "stalled_s": 6.5, "visible": True}
        })
        self.assertEqual(lvl_c2, 2)

        # Case D: 0fps + empty buffer (upstream network drought) -> Level 0 (don't falsely shed healthy local AI!)
        lvl_d, dist_d, _ = evaluate_playback_shed({
            "cnet": {"fps": 0.0, "expected_fps": 30.0, "dropped_pct": 0.0, "buffer_sec": 0.05, "stall_delta": 1, "stalled_s": 3.0, "visible": True}
        })
        self.assertEqual(lvl_d, 0)
        self.assertEqual(dist_d, set())

        # Case E: Hidden / scrolled-off-screen tile -> Level 0 (ignored!)
        lvl_e, dist_e, _ = evaluate_playback_shed({
            "chid": {"fps": 0.0, "expected_fps": 30.0, "dropped_pct": 50.0, "buffer_sec": 2.0, "stall_delta": 3, "stalled_s": 10.0, "visible": False}
        })
        self.assertEqual(lvl_e, 0)
        self.assertEqual(dist_e, set())

    def test_v35_asr_ocr_module_controls_persistence_and_poll_dxy_ocr_guards(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from backend.models_schema import UserSettings
        from backend.orchestrator import compute_effective_module_state
        from backend.screen_ocr import CrossPlatformScreenOCR, parse_multi_host_banner
        from backend.storage import LocalStore

        # 1. Global + Scope + Per-Channel override decision matrix for Whisper ASR & Screen OCR
        s_all = UserSettings(enable_asr=True, enable_ocr=True, asr_scope="all", ocr_scope="hero_medium")
        self.assertTrue(compute_effective_module_state(s_all, "compact", None, "asr"))
        self.assertFalse(compute_effective_module_state(s_all, "compact", False, "asr"))
        self.assertTrue(compute_effective_module_state(s_all, "hero", None, "ocr"))
        self.assertTrue(compute_effective_module_state(s_all, "medium", None, "ocr"))
        self.assertFalse(compute_effective_module_state(s_all, "compact", None, "ocr"))
        # Per-channel opt-in on compact overrides hero_medium / off scope!
        self.assertTrue(compute_effective_module_state(s_all, "compact", True, "ocr"))

        s_off_scope = UserSettings(enable_asr=True, asr_scope="off")
        self.assertFalse(compute_effective_module_state(s_off_scope, "hero", None, "asr"))
        self.assertTrue(compute_effective_module_state(s_off_scope, "hero", True, "asr"))

        # Master OFF pauses all channels even with per-channel opt-in
        s_master_off = UserSettings(enable_asr=False, enable_ocr=False)
        self.assertFalse(compute_effective_module_state(s_master_off, "hero", True, "asr"))
        self.assertFalse(compute_effective_module_state(s_master_off, "hero", True, "ocr"))

        # 2. SQLite channel_overrides persistence for asr_enabled & ocr_enabled
        with tempfile.TemporaryDirectory(prefix="pp_mod_test_") as td:
            st = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "settings.json")
            try:
                ov1 = st.upsert_channel_override("ch_demo", asr_enabled=False, ocr_enabled=True)
                self.assertIs(ov1["asr_enabled"], False)
                self.assertIs(ov1["ocr_enabled"], True)
                loaded = st.get_channel_overrides()["ch_demo"]
                self.assertIs(loaded["asr_enabled"], False)
                self.assertIs(loaded["ocr_enabled"], True)
                ov2 = st.upsert_channel_override("ch_demo", clear_asr_override=True)
                self.assertIsNone(ov2["asr_enabled"])
                self.assertIs(ov2["ocr_enabled"], True)
            finally:
                st.close()

        # 3. OCR noise guards: Tradeify "POLL LONG 44% SHORT 29% FLAT 27%" & "BUY 106.6 DXY" MUST NOT create fake hosts/trades!
        ocr = CrossPlatformScreenOCR()
        poll_boxes = [
            {"text": "POLL", "cx": 0.62, "cy": 0.45, "conf": 0.95, "bg_color": "neutral"},
            {"text": "LONG 44%", "cx": 0.70, "cy": 0.45, "conf": 0.95, "bg_color": "green"},
            {"text": "SHORT 29%", "cx": 0.82, "cy": 0.45, "conf": 0.95, "bg_color": "red"},
            {"text": "FLAT 27%", "cx": 0.92, "cy": 0.45, "conf": 0.95, "bg_color": "neutral"},
        ]
        self.assertEqual(parse_multi_host_banner("Asia Session POLL LONG 44% SHORT 29% FLAT 27%", top_boxes=poll_boxes), [])
        parsed_poll = ocr.parse_text_fields(
            t_dom="",
            t_top="Asia Session POLL LONG 44% SHORT 29% FLAT 27%",
            t_bottom="",
            top_boxes=poll_boxes,
        )
        self.assertEqual(parsed_poll["multi_host_positions"], [])
        self.assertNotEqual(parsed_poll["screen_direction"], "LONG")

        parsed_dxy = ocr.parse_text_fields(t_dom="BUY 106.6 DXY", t_top="", t_bottom="")
        self.assertIsNone(parsed_dxy["screen_direction"])
        self.assertIsNone(parsed_dxy["screen_position"])

        # Legitimate trading positions still parse cleanly!
        parsed_ok = ocr.parse_text_fields(t_dom="LONG 2 NQ", t_top="Alice Short 4 /ES 6986", t_bottom="")
        self.assertEqual(parsed_ok["screen_direction"], "LONG")
        self.assertEqual(parsed_ok["screen_position"], "+2")
        self.assertEqual(len(parsed_ok["multi_host_positions"]), 1)
        self.assertEqual(parsed_ok["multi_host_positions"][0]["name"], "Alice")

        # 4. Bounded OCR concurrency gate rejects excess load cleanly without stacking threads
        ocr._pending_ocr = ocr.MAX_PENDING_OCR
        try:
            busy_res = ocr.inspect_screen(np.zeros((180, 320, 3), dtype=np.uint8), channel_id="ch_busy")
            self.assertEqual(busy_res.get("skipped"), "ocr_busy")
        finally:
            ocr._pending_ocr = 0

    def test_34_international_locale_en_ocr_and_channel_language(self):
        import json
        import tempfile
        from pathlib import Path
        from backend.models_schema import CustomChannelCreate, UserSettings, normalize_channel_language
        from backend.orchestrator import parse_channels_text
        from backend.screen_ocr import sanitize_ocr_text_for_language
        from backend.storage import LocalStore

        # 1. EN OCR sanitization strips spurious CJK hallucinations while preserving tickers & currency symbols
        dirty_en = "LONG 2 MNQ 倉位 +$1,250.00 €340.50 £-120 【測試】"
        clean_en = sanitize_ocr_text_for_language(dirty_en, "en")
        self.assertEqual(clean_en, "LONG 2 MNQ +$1,250.00 €340.50 £-120")
        # Chinese / Cantonese / Auto streams retain CJK characters untouched
        self.assertIn("倉位", sanitize_ocr_text_for_language(dirty_en, "zh"))
        self.assertIn("倉位", sanitize_ocr_text_for_language(dirty_en, "yue"))
        self.assertIn("倉位", sanitize_ocr_text_for_language(dirty_en, "auto"))

        # 2. Whisper English-only models accepted & normalized cleanly
        for m in ("tiny.en", "base.en", "small.en", "tiny", "base", "small"):
            self.assertEqual(UserSettings(whisper_model=m).whisper_model, m)
        self.assertEqual(UserSettings(whisper_model="invalid_model").whisper_model, "base")

        # 3. Fresh install leaves locale_initialized=False & empty filter_languages (all),
        #    while pre-existing user_settings.json preserves saved language/timezone & marks locale_initialized=True!
        with tempfile.TemporaryDirectory(prefix="pp_locale_test_") as td:
            sp = Path(td) / "user_settings.json"
            dbp = Path(td) / "test.db"
            st_fresh = LocalStore(db_path=dbp, settings_path=sp)
            try:
                s_fresh = st_fresh.load_settings()
                self.assertFalse(s_fresh.locale_initialized)
                self.assertEqual(s_fresh.filter_languages, [])
            finally:
                st_fresh.close()

            # Simulate legacy user settings saved before locale_initialized existed
            sp.write_text(
                json.dumps({"ui_language": "zh", "target_timezone": "Asia/Hong_Kong", "whisper_model": "base"}),
                encoding="utf-8",
            )
            st_existing = LocalStore(db_path=dbp, settings_path=sp)
            try:
                s_old = st_existing.load_settings()
                self.assertTrue(s_old.locale_initialized)
                self.assertEqual(s_old.ui_language, "zh")
                self.assertEqual(s_old.target_timezone, "Asia/Hong_Kong")
                # Channel language override persists in SQLite channel_overrides
                ov = st_existing.upsert_channel_override("ch_demo", language_override="yue")
                self.assertEqual(ov["language_override"], "yue")
                self.assertEqual(st_existing.get_channel_overrides()["ch_demo"]["language_override"], "yue")
                ov_clr = st_existing.upsert_channel_override("ch_demo", clear_language_override=True)
                self.assertIsNone(ov_clr["language_override"])
            finally:
                st_existing.close()

        # 4. Channel language normalization & plain-text import support en / auto / zh / yue
        self.assertEqual(normalize_channel_language("auto"), "auto")
        self.assertEqual(normalize_channel_language("yue"), "yue")
        self.assertEqual(normalize_channel_language("zh-HK"), "zh")
        self.assertEqual(normalize_channel_language("unknown_lang"), "en")
        self.assertEqual(
            CustomChannelCreate(name="Desk HK", url="https://youtube.com/@hk/live", language="yue").language,
            "yue",
        )
        parsed_lines = parse_channels_text(
            "US Desk | https://youtube.com/@us/live | NQ | en\n"
            "Auto Desk | https://twitch.tv/auto_desk | ES | auto\n"
            "HK Desk | https://youtube.com/@hk/live | HSI | yue\n"
        )
        self.assertEqual([x["language"] for x in parsed_lines], ["en", "auto", "yue"])

    def test_35_user_review_fixes_port_conflict_dedup_and_flush(self):
        from backend.fusion_engine import FusionEngine
        from backend.models_schema import ConflictDetail
        from backend.orchestrator import _detect_listen_port

        # 1. B3: `--port` CLI flag takes priority over default/env PROPPULSE_PORT
        self.assertEqual(_detect_listen_port(["backend.orchestrator:app", "--port", "18765"], env_port="8765"), 18765)
        self.assertEqual(_detect_listen_port(["backend.orchestrator:app", "--port=19001"], env_port="8765"), 19001)
        self.assertEqual(_detect_listen_port(["backend.orchestrator:app"], env_port="9123"), 9123)
        self.assertEqual(_detect_listen_port([], env_port="bad"), 8765)

        # 2. #4.3: Conflict chip never clips mid-parenthesis (`(LONG` without `)`)
        fe = FusionEngine()
        cong = fe.evaluate_congruence(
            face_info={"face_detected": True, "calibrated": True},
            action_info={},
            voice_stress_pct=10.0,
            parsed_speech=None,
            direct_contradictions=[
                ConflictDetail(
                    field="direction",
                    reason="口頭強調未下單/空倉，但畫面 OCR 顯示持倉 +3 (LONG)",
                    sources=["speech", "screen_ocr"],
                )
            ],
        )
        self.assertTrue(cong.evidence_chips)
        chip = cong.evidence_chips[0]
        self.assertEqual(chip.count("("), chip.count(")"))
        self.assertIn("+3 (LONG)", chip)

        # 3. #4.8: Cheek flush chip omits cryptic CIELAB `a*` suffix
        cong_flush = fe.evaluate_congruence(
            face_info={"face_detected": True, "calibrated": True, "cheek_flush_delta": 5.8},
            action_info={},
            voice_stress_pct=0.0,
            parsed_speech=None,
            direct_contradictions=[],
        )
        self.assertTrue(any("臉頰潮紅(+5.8)" in c for c in cong_flush.evidence_chips))
        self.assertFalse(any("a*" in c for c in cong_flush.evidence_chips))

    def test_36_asr_engine_selection_fallback_and_mlx_repo_mapping(self):
        import json
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest import mock
        import numpy as np

        from backend.asr_hub import SharedASRHub, resolve_asr_engine_plan, resolve_mlx_whisper_repo
        from backend.models_schema import UserSettings
        from backend.storage import LocalStore

        # 1. Legacy user_settings.json without asr_engine / ram_unlimited loads cleanly with unchanged defaults
        with tempfile.TemporaryDirectory(prefix="pp_asr_ram_legacy_") as td:
            sp = Path(td) / "user_settings.json"
            dbp = Path(td) / "test.db"
            sp.write_text(
                json.dumps({"ram_cap_gb": 16, "whisper_model": "base", "ui_language": "zh"}),
                encoding="utf-8",
            )
            st = LocalStore(db_path=dbp, settings_path=sp)
            try:
                s = st.load_settings()
                self.assertEqual(s.asr_engine, "auto")
                self.assertFalse(s.ram_unlimited)
                self.assertEqual(s.ram_cap_gb, 16)
                self.assertEqual(s.whisper_model, "base")
            finally:
                st.close()

        # Unknown asr_engine coerces safely to auto; medium / large-v3-turbo accepted
        self.assertEqual(UserSettings(asr_engine="nonexistent_engine").asr_engine, "auto")  # type: ignore[arg-type]
        self.assertEqual(UserSettings(whisper_model="medium").whisper_model, "medium")
        self.assertEqual(UserSettings(whisper_model="large-v3-turbo").whisper_model, "large-v3-turbo")

        # 2. MLX repo mapping (large-v3-turbo omits `-mlx` suffix!)
        self.assertEqual(resolve_mlx_whisper_repo("large-v3-turbo"), "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(resolve_mlx_whisper_repo("medium"), "mlx-community/whisper-medium-mlx")
        self.assertEqual(resolve_mlx_whisper_repo("base.en"), "mlx-community/whisper-base.en-mlx")

        # 3. Engine plan matrix across Apple Silicon (with/without mlx) & non-Apple Silicon
        cap_as_both = {
            "preferred": "faster-whisper",
            "available": ["mlx-whisper", "faster-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": True,
        }
        cap_as_fw_only = {
            "preferred": "faster-whisper",
            "available": ["faster-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": True,
        }
        cap_as_mlx_only = {
            "preferred": "mlx-whisper",
            "available": ["mlx-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": True,
        }
        cap_linux = {
            "preferred": "faster-whisper",
            "available": ["faster-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": False,
        }

        # Auto preserves existing behavior (prefers faster-whisper even on Apple Silicon when both installed)
        self.assertEqual(resolve_asr_engine_plan("auto", cap_as_both), ("faster-whisper", None, None))
        self.assertEqual(resolve_asr_engine_plan("auto", cap_as_mlx_only), ("mlx-whisper", None, None))
        self.assertEqual(resolve_asr_engine_plan("faster-whisper", cap_as_both), ("faster-whisper", None, None))
        self.assertEqual(resolve_asr_engine_plan("mlx-whisper", cap_as_both), ("mlx-whisper", None, None))

        # Missing mlx-whisper on Apple Silicon -> clear fallback to faster-whisper
        tgt, code, reason = resolve_asr_engine_plan("mlx-whisper", cap_as_fw_only)
        self.assertEqual((tgt, code), ("faster-whisper", "mlx_not_installed"))
        self.assertTrue(reason and "mlx-whisper" in reason)

        # Non-Apple Silicon requesting mlx-whisper -> clear fallback to faster-whisper
        tgt2, code2, reason2 = resolve_asr_engine_plan("mlx-whisper", cap_linux)
        self.assertEqual((tgt2, code2), ("faster-whisper", "mlx_requires_apple_silicon"))
        self.assertTrue(reason2 and "Apple Silicon" in reason2)

        # Missing faster-whisper on Apple Silicon with mlx installed -> clear fallback to mlx-whisper
        tgt3, code3, _ = resolve_asr_engine_plan("faster-whisper", cap_as_mlx_only)
        self.assertEqual((tgt3, code3), ("mlx-whisper", "faster_whisper_not_installed"))

        # 4. SharedASRHub actually routes transcription to mlx-whisper when explicitly selected on Apple Silicon
        calls: list[dict] = []
        fake_mlx = types.ModuleType("mlx_whisper")

        def _fake_transcribe(audio, **kw):
            calls.append(kw)
            return {
                "language": "en",
                "segments": [{"text": "long two NQ contracts", "no_speech_prob": 0.05, "avg_logprob": -0.2, "compression_ratio": 1.1}],
            }

        fake_mlx.transcribe = _fake_transcribe  # type: ignore[attr-defined]
        pcm = (np.sin(np.linspace(0, 80, 16000)) * 10000).astype(np.int16).tobytes()

        with mock.patch.dict(sys.modules, {"mlx_whisper": fake_mlx}):
            hub = SharedASRHub(model_name="large-v3-turbo", engine="mlx-whisper", cap=cap_as_both)
            self.assertEqual(hub.stats["requested_engine"], "mlx-whisper")
            self.assertEqual(hub.stats["active_engine"], "mlx-whisper")
            self.assertFalse(hub.stats["fallback_active"])
            res = hub.transcribe_pcm16_sync(pcm, language_hint="en")
            self.assertEqual(res["text"], "long two NQ contracts")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["path_or_hf_repo"], "mlx-community/whisper-large-v3-turbo")

            # Hot-switch engine to faster-whisper clears cached model & updates stats
            hub.set_engine("faster-whisper")
            self.assertEqual(hub.stats["requested_engine"], "faster-whisper")
            self.assertEqual(hub.stats["active_engine"], "faster-whisper")
            self.assertIsNone(hub._model)

        # 5. Runtime import failure for mlx-whisper falls back cleanly to faster-whisper
        fake_fw_mod = types.ModuleType("faster_whisper")

        class _FakeWhisperModel:
            def __init__(self, model_name, **kw):
                self.model_name = model_name

        fake_fw_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"mlx_whisper": None, "faster_whisper": fake_fw_mod}):
            hub_fb = SharedASRHub(model_name="base", engine="mlx-whisper", cap=cap_as_both)
            loaded = hub_fb._ensure_loaded()
            self.assertIsInstance(loaded, _FakeWhisperModel)
            self.assertTrue(hub_fb.stats["fallback_active"])
            self.assertEqual(hub_fb.stats["fallback_code"], "mlx_runtime_fallback")
            self.assertEqual(hub_fb.stats["active_engine"], "faster-whisper")

    def test_37_ram_unlimited_disables_ratio_shed_preserves_emergency_and_worker_guards(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from unittest import mock

        from backend.models_schema import UserSettings
        from backend.storage import LocalStore
        from backend.supervisor import (
            StreamSupervisor,
            WORKER_HARD_RSS_MB,
            WORKER_SOFT_RSS_MB,
            evaluate_ram_shed,
        )

        # 1. Fixed cap triggers ratio shedding; Unlimited disables ratio shedding completely
        shed_cap, pct_cap = evaluate_ram_shed(
            app_tree_gb=14.4,
            ram_cap_gb=16,
            ram_unlimited=False,
            reclaimable_gb=12.0,
            swap_percent=5.0,
            cur_shed=0,
        )
        self.assertEqual(shed_cap, 2)
        self.assertEqual(pct_cap, 90.0)

        shed_unlim, pct_unlim = evaluate_ram_shed(
            app_tree_gb=48.0,
            ram_cap_gb=16,
            ram_unlimited=True,
            reclaimable_gb=12.0,
            swap_percent=5.0,
            cur_shed=0,
        )
        self.assertEqual(shed_unlim, 0)
        self.assertIsNone(pct_unlim)

        # 2. Unlimited STILL enforces host reclaimable memory & swap emergency guards!
        self.assertEqual(
            evaluate_ram_shed(app_tree_gb=4.0, ram_cap_gb=16, ram_unlimited=True, reclaimable_gb=2.5, swap_percent=10.0)[0],
            1,
        )
        self.assertEqual(
            evaluate_ram_shed(app_tree_gb=4.0, ram_cap_gb=16, ram_unlimited=True, reclaimable_gb=1.8, swap_percent=10.0)[0],
            2,
        )
        self.assertEqual(
            evaluate_ram_shed(app_tree_gb=4.0, ram_cap_gb=16, ram_unlimited=True, reclaimable_gb=1.2, swap_percent=10.0)[0],
            3,
        )
        self.assertEqual(
            evaluate_ram_shed(app_tree_gb=4.0, ram_cap_gb=16, ram_unlimited=True, reclaimable_gb=12.0, swap_percent=90.0)[0],
            3,
        )
        # Hysteresis hold still applies on low reclaimable memory
        self.assertEqual(
            evaluate_ram_shed(app_tree_gb=4.0, ram_cap_gb=16, ram_unlimited=True, reclaimable_gb=3.4, swap_percent=10.0, cur_shed=1)[0],
            1,
        )

        # 3. Analysis CV FPS uses the >=24 GB higher tier when ram_unlimited=True even if ram_cap_gb==16
        ram_state = {"cap": 16, "unlimited": False}

        async def _noop_ev(_cid, _ev):
            return None

        sup = StreamSupervisor(
            orchestrator_port=18765,
            on_worker_event=_noop_ev,
            get_ram_cap_gb=lambda: ram_state["cap"],
            get_ram_unlimited=lambda: ram_state["unlimited"],
            get_analysis_mode=lambda: "full",
        )
        self.assertEqual(
            (sup._compute_target_cv_fps("hero", 0), sup._compute_target_cv_fps("medium", 0), sup._compute_target_cv_fps("compact", 0)),
            (6.0, 4.0, 3.0),
        )
        ram_state["unlimited"] = True
        self.assertEqual(
            (sup._compute_target_cv_fps("hero", 0), sup._compute_target_cv_fps("medium", 0), sup._compute_target_cv_fps("compact", 0)),
            (8.0, 5.0, 4.0),
        )

        # 4. Per-worker 600 MB GC trim and 950 MB hard leak-restart remain active under ram_unlimited=True
        import time
        from types import SimpleNamespace
        from backend.platform_hw import MemorySnapshot
        from backend.supervisor import ManagedSlot

        self.assertEqual(WORKER_SOFT_RSS_MB, 600.0)
        self.assertEqual(WORKER_HARD_RSS_MB, 950.0)

        fake_proc_gc = SimpleNamespace(returncode=None, pid=1111)
        fake_proc_oom = SimpleNamespace(returncode=None, pid=2222)
        slot_gc = ManagedSlot(
            channel_id="ch_gc", stream_url="https://ex/1", platform="youtube", size_tier="compact", language="en",
            proc=fake_proc_gc, last_telemetry_ts=time.monotonic(),  # type: ignore[arg-type]
        )
        slot_oom = ManagedSlot(
            channel_id="ch_oom", stream_url="https://ex/2", platform="youtube", size_tier="hero", language="en",
            proc=fake_proc_oom, last_telemetry_ts=time.monotonic(),  # type: ignore[arg-type]
        )
        sup.slots["ch_gc"] = slot_gc
        sup.slots["ch_oom"] = slot_oom
        sent_cmds: list[tuple[str, dict]] = []
        restarted: list[str] = []

        async def _fake_send(cid, cmd):
            sent_cmds.append((cid, cmd))
            return True

        async def _fake_term(slot):
            restarted.append(f"term:{slot.channel_id}")

        async def _fake_spawn(slot):
            restarted.append(f"spawn:{slot.channel_id}")
            return True

        sleep_calls = {"n": 0}

        async def _one_tick_sleep(_sec):
            sleep_calls["n"] += 1
            if sleep_calls["n"] > 1:
                raise asyncio.CancelledError()

        fake_snap = MemorySnapshot(
            total_gb=64.0, reclaimable_gb=20.0, used_gb=44.0, app_tree_gb=40.0,
            percent_used=68.8, probe_method="test", swap_percent=5.0,
        )
        with (
            mock.patch("backend.supervisor.asyncio.sleep", side_effect=_one_tick_sleep),
            mock.patch("backend.supervisor.probe_system_memory", return_value=fake_snap),
            mock.patch.object(sup, "_tree_rss_mb", side_effect=lambda pid: 700.0 if pid == 1111 else 990.0),
            mock.patch.object(sup, "send_command", side_effect=_fake_send),
            mock.patch.object(sup, "_terminate_slot_locked", side_effect=_fake_term),
            mock.patch.object(sup, "_spawn_locked", side_effect=_fake_spawn),
        ):
            asyncio.run(sup._watchdog_loop())

        self.assertEqual(sup.global_shed_level, 0)
        self.assertTrue(sup.last_memory_snapshot["ram_unlimited"])
        self.assertIsNone(sup.last_memory_snapshot["ram_cap_gb"])
        self.assertIsNone(sup.last_memory_snapshot["cap_ratio_pct"])
        self.assertIn(("ch_gc", {"cmd": "GC_TRIM"}), sent_cmds)
        self.assertEqual(restarted, ["term:ch_oom", "spawn:ch_oom"])
        self.assertEqual(slot_oom.restarts, 1)

        # 5. Orchestrator PUT /api/settings persists ram_unlimited + asr_engine + large-v3-turbo and syncs hub & supervisor
        import backend.orchestrator as orch_mod

        with tempfile.TemporaryDirectory(prefix="pp_settings_api_") as td:
            st = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "user_settings.json")
            orig_store_cls = orch_mod.LocalStore
            orig_global = orch_mod.state
            try:
                orch_mod.LocalStore = lambda *a, **kw: st  # type: ignore[assignment]
                app_state = orch_mod.AppState()
                app_state.supervisor.last_memory_snapshot = {
                    "app_tree_gb": 1.5,
                    "ram_cap_gb": 16,
                    "ram_unlimited": False,
                    "cap_ratio_pct": 9.4,
                }
                orch_mod.state = app_state
                with mock.patch.object(app_state, "sync_workers_to_visible", return_value=None), \
                     mock.patch.object(app_state, "broadcast_state", return_value=None):
                    updated = UserSettings(
                        ram_cap_gb=16,
                        ram_unlimited=True,
                        asr_engine="mlx-whisper",
                        whisper_model="large-v3-turbo",
                    )
                    res_dict = asyncio.run(orch_mod.api_update_settings(updated))
                self.assertTrue(res_dict["ram_unlimited"])
                self.assertEqual(res_dict["asr_engine"], "mlx-whisper")
                self.assertEqual(res_dict["whisper_model"], "large-v3-turbo")
                self.assertEqual(app_state.asr.requested_engine, "mlx-whisper")
                self.assertEqual(app_state.asr.model_name, "large-v3-turbo")
                self.assertTrue(app_state.supervisor.last_memory_snapshot["ram_unlimited"])
                self.assertIsNone(app_state.supervisor.last_memory_snapshot["ram_cap_gb"])
                self.assertIsNone(app_state.supervisor.last_memory_snapshot["cap_ratio_pct"])
                # Reload from disk confirms persistence
                reloaded = st.load_settings()
                self.assertTrue(reloaded.ram_unlimited)
                self.assertEqual(reloaded.asr_engine, "mlx-whisper")
                self.assertEqual(reloaded.whisper_model, "large-v3-turbo")
            finally:
                orch_mod.state = orig_global
                orch_mod.LocalStore = orig_store_cls  # type: ignore[assignment]
                st.close()

    def test_38_engine_switch_does_not_dispatch_stale_model(self):
        """A chunk that starts loading before an engine switch must not call the new backend on the old model."""
        import threading
        import numpy as np
        from backend.asr_hub import SharedASRHub

        cap = {
            "preferred": "faster-whisper",
            "available": ["faster-whisper", "mlx-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": True,
        }

        class OldFaster:
            def transcribe(self, audio, **kwargs):
                if "path_or_hf_repo" in kwargs:
                    raise TypeError("faster-whisper model got mlx kwargs")

                class Seg:
                    text = "hello market"
                    no_speech_prob = 0.0
                    compression_ratio = 1.0
                    avg_logprob = -0.2

                class Info:
                    language = "en"
                    language_probability = 0.9

                return [Seg()], Info()

        hub = SharedASRHub(model_name="base", engine="faster-whisper", cap=cap)
        hub._model = OldFaster()
        hub._backend_active = "faster-whisper"
        hub._active_engine = "faster-whisper"

        orig = hub._ensure_loaded
        gate = threading.Event()
        released = threading.Event()

        def loaded():
            model = orig()
            gate.set()
            released.wait(3)
            return model

        hub._ensure_loaded = loaded
        pcm = (np.sin(np.linspace(0, 40, 16000)) * 8000).astype(np.int16).tobytes()
        result = {}

        def worker():
            result["out"] = hub.transcribe_pcm16_sync(pcm, "en")

        t = threading.Thread(target=worker)
        t.start()
        self.assertTrue(gate.wait(3))
        cfg_done = threading.Event()

        def switch():
            hub.configure(engine="mlx-whisper")
            cfg_done.set()

        c = threading.Thread(target=switch)
        c.start()
        self.assertFalse(cfg_done.wait(0.4), "engine switch must wait until the in-flight chunk binds its model")
        released.set()
        t.join(4)
        c.join(4)
        self.assertEqual(result.get("out", {}).get("text"), "hello market")
        self.assertNotIn("error", result.get("out", {}))
        self.assertEqual(hub.requested_engine, "mlx-whisper")
        self.assertEqual(hub._pending_chunks, 0)



    def test_39_cold_model_load_is_not_treated_as_stale_queue(self):
        """A slow first model load must still transcribe; only waiting for the inference lock is queue wait."""
        import time
        import numpy as np
        from backend.asr_hub import SharedASRHub

        cap = {
            "preferred": "faster-whisper",
            "available": ["faster-whisper"],
            "device": "cpu",
            "compute_type": "int8",
            "apple_silicon": True,
        }

        class SlowLoadModel:
            def transcribe(self, audio, **kwargs):
                class Seg:
                    text = "cold load ok"
                    no_speech_prob = 0.0
                    compression_ratio = 1.0
                    avg_logprob = -0.2

                class Info:
                    language = "en"
                    language_probability = 0.9

                return [Seg()], Info()

        hub = SharedASRHub(model_name="large-v3-turbo", engine="faster-whisper", cap=cap)

        def slow_load():
            time.sleep(4.7)
            hub._model = SlowLoadModel()
            hub._backend_active = "faster-whisper(cpu)"
            hub._batched_model = None
            return hub._model

        hub._ensure_loaded = slow_load
        pcm = (np.sin(np.linspace(0, 40, 16000)) * 8000).astype(np.int16).tobytes()
        out = hub.transcribe_pcm16_sync(pcm, "en")
        self.assertEqual(out.get("text"), "cold load ok")
        self.assertNotEqual(out.get("dropped"), "stale_queue_timeout")
        self.assertLess(out.get("queue_wait_ms", 0), 1000)
        self.assertEqual(hub._pending_chunks, 0)

    def test_40_x_live_platform_probing_and_channel_import(self):
        import asyncio
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from fastapi import HTTPException

        from backend.discovery import classify_x_url, is_x_url, probe_x_live
        from backend.models_schema import CustomChannelCreate
        from backend.storage import LocalStore
        import backend.orchestrator as orch_mod

        # 1. URL classification across x.com / twitter.com variants
        self.assertTrue(is_x_url("https://x.com/i/broadcasts/1RDxlyAbCdEfG"))
        self.assertTrue(is_x_url("https://mobile.twitter.com/trader_joe/status/1899999999999999"))
        self.assertFalse(is_x_url("https://youtube.com/@x/live"))
        self.assertEqual(classify_x_url("https://x.com/i/broadcasts/1RDxlyAbCdEfG"), ("broadcast", "1RDxlyAbCdEfG"))
        self.assertEqual(classify_x_url("https://twitter.com/trader_joe/status/1899999999999999"), ("status", "1899999999999999"))
        self.assertEqual(classify_x_url("https://x.com/i/spaces/1abc234"), ("spaces", "1abc234"))
        self.assertEqual(classify_x_url("https://x.com/trader_joe"), ("profile", "trader_joe"))

        # 2. Fast rejection of X Spaces and bare profiles without spawning yt-dlp
        with mock.patch("backend.discovery.asyncio.create_subprocess_exec", side_effect=AssertionError("must not spawn")):
            r_sp = asyncio.run(probe_x_live("https://x.com/i/spaces/1abc234"))
            self.assertFalse(r_sp["is_live"])
            self.assertEqual(r_sp["error"], "x_spaces_audio_only_unsupported")
            r_pr = asyncio.run(probe_x_live("https://x.com/trader_joe"))
            self.assertFalse(r_pr["is_live"])
            self.assertEqual(r_pr["error"], "x_profile_url_requires_broadcast_or_status")

        # 3. Mocked yt-dlp probe for live, ended (was_live), login-required, and timeout cleanup
        class _FakeProc:
            def __init__(self, rc: int, out: bytes, err: bytes = b"", hang: bool = False):
                self.returncode = rc if not hang else None
                self._out = out
                self._err = err
                self._hang = hang
                self.killed = False
                self.waited = False

            async def communicate(self):
                if self._hang:
                    await asyncio.sleep(5.0)
                return (self._out, self._err)

            def kill(self):
                self.killed = True
                self.returncode = -9

            async def wait(self):
                self.waited = True
                return self.returncode

        live_json = json.dumps({
            "is_live": True,
            "live_status": "is_live",
            "title": "NVDA & NQ NY Open Live Tape",
            "uploader": "TraderJoe",
            "concurrent_view_count": 1420,
            "timestamp": 1760000000,
            "url": "https://prod-fastly.video.pscp.tv/live.m3u8",
        }).encode()
        ended_json = json.dumps({"is_live": False, "live_status": "was_live", "title": "Ended Stream"}).encode()

        with mock.patch("backend.discovery.detect_ytdlp_bin", return_value="/usr/bin/yt-dlp"):
            with mock.patch("backend.discovery.asyncio.create_subprocess_exec", return_value=_FakeProc(0, live_json)):
                r_live = asyncio.run(probe_x_live("https://x.com/i/broadcasts/1RDxlyAbCdEfG", cookies_from_browser="chrome"))
                self.assertTrue(r_live["is_live"])
                self.assertEqual(r_live["platform"], "x")
                self.assertEqual(r_live["viewer_count"], 1420)
                self.assertEqual(r_live["playback_url"], "https://prod-fastly.video.pscp.tv/live.m3u8")

            with mock.patch("backend.discovery.asyncio.create_subprocess_exec", return_value=_FakeProc(0, ended_json)):
                r_end = asyncio.run(probe_x_live("https://x.com/trader_joe/status/1899999999999999"))
                self.assertFalse(r_end["is_live"])
                self.assertEqual(r_end["error"], "x_broadcast_ended")

            with mock.patch("backend.discovery.asyncio.create_subprocess_exec", return_value=_FakeProc(1, b"", b"HTTP Error 403: login required")):
                r_auth = asyncio.run(probe_x_live("https://x.com/i/broadcasts/1RDxlyAbCdEfG"))
                self.assertFalse(r_auth["is_live"])
                self.assertEqual(r_auth["error"], "x_login_required_use_cookies")

            hanging_proc = _FakeProc(0, b"", hang=True)
            with mock.patch("backend.discovery.asyncio.create_subprocess_exec", return_value=hanging_proc):
                r_to = asyncio.run(probe_x_live("https://x.com/i/broadcasts/1RDxlyAbCdEfG", timeout_s=0.05))
                self.assertFalse(r_to["is_live"])
                self.assertEqual(r_to["error"], "x_probe_timeout")
                self.assertTrue(hanging_proc.killed and hanging_proc.waited)

        # 4. parse_channels_text infers X + HK/US/TW symbols cleanly
        parsed = orch_mod.parse_channels_text(
            "X Tape | https://x.com/i/broadcasts/1RDxlyAbCdEfG | NVDA | en\n"
            "HK Live | https://x.com/hk_trader/status/1899999999999999 | 0700.HK | yue\n"
            "https://x.com/i/spaces/1abc234\n"
        )
        self.assertEqual([p["platform"] for p in parsed], ["x", "x", "x"])
        self.assertEqual(parsed[0]["default_instruments"], ["NVDA"])
        self.assertEqual(parsed[1]["default_instruments"], ["0700.HK"])
        self.assertEqual(parsed[1]["language"], "yue")

        # 5. Legacy 4-platform filter_platforms migrates smoothly to include `x`; custom subset stays untouched
        with tempfile.TemporaryDirectory(prefix="pp_x_mig_") as td:
            sp = Path(td) / "user_settings.json"
            dbp = Path(td) / "test.db"
            sp.write_text(json.dumps({"filter_platforms": ["youtube", "kick", "twitch", "custom"]}), encoding="utf-8")
            st = LocalStore(db_path=dbp, settings_path=sp)
            try:
                self.assertIn("x", st.load_settings().filter_platforms)
            finally:
                st.close()

            sp.write_text(json.dumps({"filter_platforms": ["youtube", "twitch"]}), encoding="utf-8")
            st2 = LocalStore(db_path=dbp, settings_path=sp)
            try:
                self.assertEqual(st2.load_settings().filter_platforms, ["youtube", "twitch"])
            finally:
                st2.close()

            # Direct add rejects X Spaces with 400; bulk text import skips Spaces and imports valid X broadcast
            orig_store_cls = orch_mod.LocalStore
            orig_global = orch_mod.state
            st3 = LocalStore(db_path=Path(td) / "api.db", settings_path=Path(td) / "api_s.json")
            try:
                orch_mod.LocalStore = lambda *a, **kw: st3  # type: ignore[assignment]
                app_state = orch_mod.AppState()
                app_state.offline = True
                orch_mod.state = app_state
                with mock.patch.object(app_state, "sync_workers_to_visible", return_value=None), \
                     mock.patch.object(app_state, "broadcast_state", return_value=None):
                    with self.assertRaises(HTTPException) as ctx:
                        asyncio.run(
                            orch_mod.api_add_custom_channel(
                                CustomChannelCreate(name="BadSpace", url="https://x.com/i/spaces/1abc234", platform="x")
                            )
                        )
                    self.assertEqual(ctx.exception.status_code, 400)

                    class _Req:
                        async def json(self):
                            return {
                                "text": (
                                    "Valid X | https://x.com/i/broadcasts/1RDxlyAbCdEfG | NVDA | en\n"
                                    "Invalid Space | https://x.com/i/spaces/1abc234\n"
                                )
                            }

                    imp = asyncio.run(orch_mod.api_import_channels_text(_Req()))
                    self.assertEqual(imp["imported"], 1)
                    self.assertEqual(imp["skipped"], 1)
            finally:
                orch_mod.state = orig_global
                orch_mod.LocalStore = orig_store_cls  # type: ignore[assignment]
                st3.close()

    def test_41_all_asset_registry_watchlist_ocr_nlp_and_multi_source_oracle(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from unittest import mock

        from backend.fusion_engine import FusionEngine
        from backend.instrument_registry import InstrumentRegistry, normalize_symbol_code
        from backend.models_schema import CustomSymbolEntry, UserSettings
        from backend.prediction_oracle import LiveMarketQuoteFetcher
        from backend.screen_ocr import CrossPlatformScreenOCR
        from backend.storage import LocalStore
        import backend.orchestrator as orch_mod

        # 1. Symbol normalization across HK, TW, US, Crypto
        self.assertEqual(normalize_symbol_code("00700.hk"), ("0700.HK", "hk_stock"))
        self.assertEqual(normalize_symbol_code("HKEX:700"), ("0700.HK", "hk_stock"))
        self.assertEqual(normalize_symbol_code("2330.tw"), ("2330.TW", "intl_equity"))
        self.assertEqual(normalize_symbol_code("$nvda"), ("NVDA", "us_stock"))
        self.assertEqual(normalize_symbol_code("BTCUSDT.P"), ("BTC", "crypto"))
        self.assertEqual(normalize_symbol_code("HYPE-PERP"), ("HYPE", "crypto"))

        reg = InstrumentRegistry()
        fe = FusionEngine(registry=reg)
        ocr = CrossPlatformScreenOCR(registry=reg)

        # 2. Multi-asset speech parsing (US stocks, Options Calls/Puts, HK stocks, Crypto) + zero false positives!
        p_nvda = fe.parse_utterance("Bought 500 shares of NVDA right here", language="en")
        self.assertTrue(p_nvda["long_entry"])
        self.assertFalse(p_nvda["short_entry"])
        self.assertEqual(p_nvda["instrument"], "NVDA")
        self.assertEqual(p_nvda["size_str"], "500 shares")

        p_puts = fe.parse_utterance("Bought 10 QQQ puts right here", language="en")
        self.assertTrue(p_puts["short_entry"])
        self.assertFalse(p_puts["long_entry"])
        self.assertIsNone(p_puts["verbal_conflict"])
        self.assertEqual(p_puts["instrument"], "QQQ")

        p_calls = fe.parse_utterance("Grabbed 5 SPY 590 calls", language="en")
        self.assertTrue(p_calls["long_entry"])
        self.assertFalse(p_calls["short_entry"])
        self.assertEqual(p_calls["instrument"], "SPY")

        # Complex options seller strategies must NOT misclassify as simple directional LONG/SHORT!
        for complex_opt in ("Selling covered calls on TSLA", "Selling puts on NVDA for income"):
            pc = fe.parse_utterance(complex_opt, language="en")
            self.assertFalse(pc["long_entry"], complex_opt)
            self.assertFalse(pc["short_entry"], complex_opt)

        # HK stocks Cantonese/ZH
        p_hk_long = fe.parse_utterance("我買咗 200 股騰訊", language="yue")
        self.assertTrue(p_hk_long["long_entry"])
        self.assertEqual(p_hk_long["instrument"], "0700.HK")
        self.assertEqual(p_hk_long["size_str"], "200 股")

        p_hk_bear = fe.parse_utterance("我買咗熊證 0700.HK", language="yue")
        self.assertTrue(p_hk_bear["short_entry"])
        self.assertFalse(p_hk_bear["long_entry"])
        self.assertEqual(p_hk_bear["instrument"], "0700.HK")

        p_hk_short = fe.parse_utterance("沽咗 5 手美團", language="yue")
        self.assertTrue(p_hk_short["short_entry"])
        self.assertEqual(p_hk_short["instrument"], "3690.HK")

        # Ambiguity / false-positive shields (English words, Romance dia/sol, bare numbers!)
        self.assertIsNone(reg.detect_from_text("I flipped a coin and hurt my arm in the hood", is_speech=True, language="en")[0])
        self.assertIsNone(reg.detect_from_text("Gané $500 en el día bajo el sol", is_speech=True, language="es")[0])
        self.assertEqual(reg.detect_from_text("ES bounced from 6988 to 700", is_speech=True, language="en")[2], ["ES"])

        # 3. Watchlist hot-reload immediately updates NLP, OCR, Oracle, and Whisper prompt (including 1-letter `F` guard!)
        reg.set_custom_symbols([
            {"symbol": "RKLB", "label": "Rocket Lab", "aliases": ["rocket lab"]},
            {"symbol": "2330.TW", "label": "台積電", "aliases": ["台積電"]},
            {"symbol": "F", "label": "Ford", "aliases": ["ford motor"]},
        ])
        self.assertEqual(reg.detect_from_text("Long 200 shares of RKLB", is_speech=True, language="en")[0], "RKLB")
        self.assertEqual(reg.detect_from_text("買咗 2330.TW", is_speech=True, language="zh")[0], "2330.TW")
        self.assertIsNone(reg.detect_from_text("I bought a coffee in a hurry", is_speech=True, language="en")[0])
        self.assertEqual(reg.detect_from_text("Bought 200 shares of F", is_speech=True, language="en")[0], "F")
        self.assertEqual(reg.detect_from_text("Long $F breakout", is_speech=True, language="en")[0], "F")
        self.assertIn("RKLB", reg.build_whisper_prompt(language="en", market_profile="us_equity", channel_instruments=["NVDA"]))

        # 4. Multi-asset OCR: TradingView headers, HKEX, US stocks, Crypto exchanges, multi-currency PnL
        ocr_hk = ocr.parse_text_fields(t_dom="LONG 1000 0700.HK UP&L +HK$8,400", t_top="Futu 0700 · 15 · HKEX")
        self.assertEqual(ocr_hk["ticker"], "0700.HK")
        self.assertEqual(ocr_hk["screen_direction"], "LONG")
        self.assertEqual(ocr_hk["screen_position"], "+1000")
        self.assertEqual(ocr_hk["pnl_usd"], 8400.0)
        self.assertEqual(ocr_hk["platform_detected"], "Futu")

        ocr_us = ocr.parse_text_fields(t_dom="+500 NVDA", t_top="NVDA · 5 · NASDAQ")
        self.assertEqual(ocr_us["ticker"], "NVDA")
        self.assertEqual(ocr_us["screen_direction"], "LONG")
        self.assertEqual(ocr_us["screen_position"], "+500")

        ocr_tv_custom = ocr.parse_text_fields(t_dom="LONG 300 RKLB", t_top="RKLB · 5 · NASDAQ")
        self.assertEqual(ocr_tv_custom["ticker"], "RKLB")
        self.assertEqual(ocr_tv_custom["screen_direction"], "LONG")

        ocr_crypto = ocr.parse_text_fields(t_dom="+2.5 BTC UP&L +420.5 USDT", t_top="Binance BTCUSDT.P · 1 · BINANCE")
        self.assertEqual(ocr_crypto["platform_detected"], "Binance")
        self.assertEqual(ocr_crypto["ticker"], "BTC")
        self.assertEqual(ocr_crypto["pnl_usd"], 420.5)

        # 5. Multi-source Oracle quote routing & asset-class hit thresholds
        self.assertEqual(reg.get_binance_symbol("HYPE"), "HYPEUSDT")
        self.assertIsNone(reg.get_binance_symbol("NVDA"))
        self.assertEqual(reg.get_yahoo_symbol("NVDA"), "NVDA")
        self.assertEqual(reg.get_yahoo_symbol("00700.HK"), "0700.HK")
        self.assertEqual(reg.get_yahoo_symbol("2330.TW"), "2330.TW")
        self.assertEqual(reg.get_yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(reg.get_oracle_hit_threshold("EURUSD"), 0.06)
        self.assertEqual(reg.get_oracle_hit_threshold("NQ"), 0.08)
        self.assertEqual(reg.get_oracle_hit_threshold("NVDA"), 0.20)
        self.assertEqual(reg.get_oracle_hit_threshold("0700.HK"), 0.20)
        self.assertEqual(reg.get_oracle_hit_threshold("BTC"), 0.35)

        qf = LiveMarketQuoteFetcher(registry=reg)
        with (
            mock.patch.object(qf, "_fetch_binance", return_value=(24.5, False)) as m_bin,
            mock.patch.object(qf, "_fetch_yahoo", return_value=(140.25, False)) as m_yah,
        ):
            self.assertEqual(asyncio.run(qf.get_price("HYPE")), 24.5)
            m_bin.assert_awaited_once()
            self.assertEqual(asyncio.run(qf.get_price("NVDA")), 140.25)
            m_yah.assert_awaited_once()

        # 6. Orchestrator PUT /api/settings persists custom_symbols & hot-syncs registry/catalog
        with tempfile.TemporaryDirectory(prefix="pp_watch_api_") as td:
            st = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "user_settings.json")
            orig_store_cls = orch_mod.LocalStore
            orig_global = orch_mod.state
            try:
                orch_mod.LocalStore = lambda *a, **kw: st  # type: ignore[assignment]
                app_state = orch_mod.AppState()
                orch_mod.state = app_state
                with mock.patch.object(app_state, "sync_workers_to_visible", return_value=None), \
                     mock.patch.object(app_state, "broadcast_state", return_value=None):
                    updated = UserSettings(
                        custom_symbols=[CustomSymbolEntry(symbol="rklb", label="Rocket Lab", aliases=["rocket lab"])],
                        filter_asset_classes=["us_stock", "hk_stock"],
                    )
                    res_dict = asyncio.run(orch_mod.api_update_settings(updated))
                self.assertEqual(res_dict["custom_symbols"][0]["symbol"], "RKLB")
                self.assertEqual(res_dict["filter_asset_classes"], ["us_stock", "hk_stock"])
                self.assertIsNotNone(app_state.registry.get_entry("RKLB"))
                snap = app_state.build_state_payload()
                self.assertTrue(any(i["canonical"] == "RKLB" and i["custom"] for i in snap["instruments_catalog"]))
            finally:
                orch_mod.state = orig_global
                orch_mod.LocalStore = orig_store_cls  # type: ignore[assignment]
                st.close()

    def test_42_grok47_all_asset_and_x_audit_regressions(self) -> None:
        import asyncio
        import subprocess
        import tempfile
        from pathlib import Path
        from unittest import mock
        from fastapi import HTTPException
        from backend.instrument_registry import InstrumentRegistry
        from backend.fusion_engine import FusionEngine
        from backend.screen_ocr import CrossPlatformScreenOCR
        from backend.prediction_oracle import LiveMarketQuoteFetcher
        from backend.models_schema import CustomChannelCreate, CustomSymbolEntry, TileState, UserSettings
        from backend.storage import LocalStore
        import backend.orchestrator as orch_mod
        import backend.stream_worker as sw_mod

        reg = InstrumentRegistry()
        fusion = FusionEngine(registry=reg)
        ocr = CrossPlatformScreenOCR(registry=reg)

        # 1. Variant -> canonical asset class, Oracle hit threshold, Yahoo mapping & no duplicate custom MNQ row
        self.assertEqual(reg.get_asset_class("MNQ"), "futures")
        self.assertEqual(reg.get_asset_class("MES"), "futures")
        self.assertEqual(reg.get_oracle_hit_threshold("MNQ"), 0.08)
        self.assertEqual(reg.get_yahoo_symbol("MNQ"), "NQ=F")
        self.assertEqual(reg.get_yahoo_symbol("SPX"), "^GSPC")
        self.assertEqual(reg.get_yahoo_symbol("NDX"), "^NDX")
        reg.set_custom_symbols([{"symbol": "MNQ", "label": "Micro NQ"}])
        self.assertEqual([i["canonical"] for i in reg.instruments if i["canonical"] == "MNQ"], [])
        self.assertEqual(
            CustomChannelCreate(name="Fut", platform="youtube", url="https://youtube.com/@fut/live", default_instruments=["MNQ"]).default_instruments,
            ["NQ"],
        )

        # 2. Custom HK 4-digit regex `0001.HK`..`0009.HK` + bare crypto (`WIF`) & FX (`EURGBP`) inference
        reg.set_custom_symbols([
            {"symbol": "0001.HK", "label": "長和", "aliases": ["長和"]},
            {"symbol": "WIF"},
            {"symbol": "EURGBP"},
            {"symbol": "NEWXYZ", "asset_class": "crypto"},
        ])
        self.assertEqual(reg.detect_from_text("0001.HK", is_speech=False)[0], "0001.HK")
        self.assertEqual(reg.detect_from_text("HKEX:0001", is_speech=False)[0], "0001.HK")
        self.assertEqual(reg.detect_from_text("買咗 0001號", is_speech=True, language="yue")[0], "0001.HK")
        self.assertEqual(reg.get_asset_class("WIF"), "crypto")
        self.assertEqual(reg.get_binance_symbol("WIF"), "WIFUSDT")
        self.assertEqual(reg.get_asset_class("EURGBP"), "forex_cfd")
        self.assertEqual(reg.get_yahoo_symbol("EURGBP"), "EURGBP=X")
        self.assertEqual(reg.get_binance_symbol("NEWXYZ"), "NEWXYZUSDT")
        self.assertEqual(CustomSymbolEntry(symbol="00700.HK").symbol, "0700.HK")

        # 3. Speech ambiguity, options & Cantonese warrant guards
        self.assertIsNone(reg.detect_from_text("bought coin", is_speech=True, language="en")[0])
        self.assertIsNone(reg.detect_from_text("stopped at 21450 es", is_speech=True, language="en")[0])
        self.assertIsNone(reg.detect_from_text("price is 5840 es", is_speech=True, language="en")[0])
        self.assertEqual(reg.detect_from_text("bought 100 shares of coin", is_speech=True, language="en")[0], "COIN")
        self.assertFalse(fusion.parse_utterance("talking about in the money calls right now", language="en")["long_entry"])
        p_bear_w = fusion.parse_utterance("買入10股熊證", language="yue")
        self.assertTrue(p_bear_w["short_entry"])
        self.assertFalse(p_bear_w["long_entry"])
        p_bull_w = fusion.parse_utterance("買入10股牛證", language="yue")
        self.assertTrue(p_bull_w["long_entry"])
        self.assertFalse(p_bull_w["short_entry"])

        # 4. OCR ticker priority: TradingView header outranks unanchored DOM/bottom watchlist; unsigned prices never become unlabeled PnL
        ocr_tv = ocr.parse_text_fields(t_dom="SPY QQQ watchlist $46,921.50 HK$341.00", t_top="NVDA · 5 · NASDAQ")
        self.assertEqual(ocr_tv["ticker"], "NVDA")
        self.assertIsNone(ocr_tv["pnl_usd"])
        self.assertIsNone(ocr_tv["pnl_text"])
        ocr_tv2 = ocr.parse_text_fields(t_dom="", t_bottom="SPY", t_top="NVDA · 5 · NASDAQ")
        self.assertEqual(ocr_tv2["ticker"], "NVDA")

        # 5. Multi-currency PnL USD normalization: -HK$25 (~-$3.21 USD) does NOT trip RED_DAY; -HK$200 (~-$25.64 USD) DOES!
        ocr_small_hk = ocr.parse_text_fields(t_dom="POS FLAT DAY P&L -HK$25.00", t_top="Futu 0700 · 15 · HKEX")
        self.assertEqual(ocr_small_hk["day_pnl_currency"], "HKD")
        self.assertGreater(ocr_small_hk["day_pnl_usd_equiv"], -20.0)
        tile_hk = TileState(channel_id="ch_hk_pnl", channel_name="HK", active_host_name="HK", is_live=True, status="IN_TRADE", direction="LONG")
        fusion.apply_multimodal_update(tile_hk, UserSettings(), ocr_info=ocr_small_hk)
        self.assertEqual(tile_hk.status, "WATCHING")
        ocr_big_hk = ocr.parse_text_fields(t_dom="POS FLAT DAY P&L -HK$200.00", t_top="Futu 0700 · 15 · HKEX")
        self.assertLess(ocr_big_hk["day_pnl_usd_equiv"], -20.0)
        tile_hk.status = "IN_TRADE"
        fusion.apply_multimodal_update(tile_hk, UserSettings(), ocr_info=ocr_big_hk)
        self.assertEqual(tile_hk.status, "RED_DAY")

        # 6. Whisper non-English prompt never leaks English into ES/PT streams
        p_es_us = reg.build_whisper_prompt(language="es", market_profile="us_equity")
        self.assertIn("acciones", p_es_us.lower())
        self.assertNotIn("Live US stocks", p_es_us)
        p_pt_crypto = reg.build_whisper_prompt(language="pt", market_profile="crypto")
        self.assertIn("criptomoedas", p_pt_crypto.lower())
        self.assertNotIn("Live crypto spot", p_pt_crypto)

        # 7. Oracle transient error does NOT negative-cache; 404 DOES negative-cache and clears on watchlist update
        qf = LiveMarketQuoteFetcher(registry=reg)
        with mock.patch.object(qf, "_fetch_yahoo", side_effect=[(None, False), (145.5, False)]) as m_yah:
            self.assertIsNone(asyncio.run(qf.get_price("NVDA")))
            self.assertNotIn("NVDA", qf._miss_cache)
            self.assertEqual(asyncio.run(qf.get_price("NVDA")), 145.5)
            self.assertEqual(m_yah.await_count, 2)
        with mock.patch.object(qf, "_fetch_yahoo", return_value=(None, True)):
            self.assertIsNone(asyncio.run(qf.get_price("ZZZBAD")))
            self.assertIn("ZZZBAD", qf._miss_cache)
        reg.set_custom_symbols([{"symbol": "ZZZBAD"}])
        self.assertNotIn("ZZZBAD", qf._miss_cache)

        # 8. stream_worker kills yt-dlp child on TimeoutExpired
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["yt-dlp"], timeout=20.0)
        with mock.patch.object(sw_mod, "detect_ytdlp_bin", return_value="/usr/bin/yt-dlp"), \
             mock.patch.object(sw_mod.subprocess, "Popen", return_value=fake_proc):
            v_u, a_u, _, err = sw_mod.resolve_stream_media_url("https://x.com/i/broadcasts/1SlowLive", "", False)
            self.assertIsNone(v_u)
            self.assertIsNone(a_u)
            self.assertIn("timed out", err or "")
            fake_proc.kill.assert_called_once()
            fake_proc.wait.assert_called_once()

        # 9. Orchestrator: market_profile -> asset_class filter match, platform rewrite, duplicate URL 409
        with tempfile.TemporaryDirectory(prefix="pp_grok47_orch_") as td:
            st = LocalStore(db_path=Path(td) / "test.db", settings_path=Path(td) / "user_settings.json")
            orig_store_cls = orch_mod.LocalStore
            orig_global = orch_mod.state
            try:
                orch_mod.LocalStore = lambda *a, **kw: st  # type: ignore[assignment]
                app_state = orch_mod.AppState()
                app_state.offline = True
                orch_mod.state = app_state
                with mock.patch.object(app_state, "_sync_workers_locked", return_value=None), \
                     mock.patch.object(app_state, "broadcast_state", return_value=None):
                    ch_hk = asyncio.run(orch_mod.api_add_custom_channel(CustomChannelCreate(
                        name="HK Desk",
                        platform="youtube",
                        url="https://x.com/i/broadcasts/1HKLive",
                        language="yue",
                        market_profile="hk_equity",
                        default_instruments=[],
                    )))
                    ch_us = asyncio.run(orch_mod.api_add_custom_channel(CustomChannelCreate(
                        name="US Desk",
                        platform="youtube",
                        url="https://youtube.com/@usdesk/live",
                        language="en",
                        market_profile="us_equity",
                        default_instruments=[],
                    )))
                    # Platform auto-rewrote X URL from youtube -> x, persisted market_profile & empty default_instruments
                    self.assertEqual(ch_hk["mirrors"][0]["platform"], "x")
                    self.assertEqual(ch_hk["market_profile"], "hk_equity")
                    self.assertEqual(ch_hk["default_instruments"], [])
                    # Duplicate URL rejected with 409
                    with self.assertRaises(HTTPException) as dup_ctx:
                        asyncio.run(orch_mod.api_add_custom_channel(CustomChannelCreate(
                            name="HK Desk Retry",
                            platform="x",
                            url="https://x.com/i/broadcasts/1HKLive/",
                        )))
                    self.assertEqual(dup_ctx.exception.status_code, 409)

                # Tile asset_class never leaks `hk_equity`/`us_equity`, and asset-class filters match properly!
                hk_tile = app_state.tiles[ch_hk["id"]]
                us_tile = app_state.tiles[ch_us["id"]]
                hk_tile.is_live = True
                us_tile.is_live = True
                self.assertEqual(hk_tile.asset_class, "hk_stock")
                self.assertEqual(us_tile.asset_class, "us_stock")
                app_state.settings.filter_asset_classes = ["hk_stock"]
                self.assertTrue(app_state._passes_channel_filters(hk_tile, include_transient=True))
                self.assertFalse(app_state._passes_channel_filters(us_tile, include_transient=True))
                app_state.settings.filter_asset_classes = ["us_etf"]
                self.assertTrue(app_state._passes_channel_filters(us_tile, include_transient=True))
                self.assertFalse(app_state._passes_channel_filters(hk_tile, include_transient=True))
                snap = app_state.build_state_payload()
                self.assertEqual(app_state.tiles[ch_hk["id"]].asset_class, "hk_stock")
                self.assertEqual(app_state.tiles[ch_us["id"]].asset_class, "us_stock")
                self.assertTrue(any(i["canonical"] == "0700.HK" and i["zh_name"] == "騰訊" for i in snap["instruments_catalog"]))
            finally:
                orch_mod.state = orig_global
                orch_mod.LocalStore = orig_store_cls  # type: ignore[assignment]
                st.close()


if __name__ == "__main__":
    unittest.main()
