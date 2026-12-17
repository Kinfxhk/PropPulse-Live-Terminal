"""Local workspace contracts. Run with PROPPULSE_DATA_DIR set to an empty test folder."""
from __future__ import annotations

import os
import unittest
from datetime import datetime
from pathlib import Path

from backend import orchestrator as app


class WorkspaceTests(unittest.TestCase):
    def test_disposable_workspace(self):
        path = os.environ.get('PROPPULSE_DATA_DIR')
        if not path:
            self.skipTest('No isolated store requested')
        expected = Path(path).expanduser().resolve()
        self.assertEqual(app.state.store.db_path.parent, expected)
        self.assertEqual(app.state.store.settings_path.parent, expected)

    def test_default_catalog_is_empty_and_no_unconfirmed_live_streams(self):
        state = app.state.build_state_payload()
        self.assertIsNone(state['last_discovery_utc'])
        # Open-source GitHub default starts with zero hardcoded streamer links
        self.assertEqual(state['all_channels_summary'], [])
        self.assertEqual(state['visible_tiles'], [])

    def test_offline_preview_is_explicit_and_skips_network(self):
        if os.environ.get('PROPPULSE_OFFLINE') != '1':
            self.skipTest('Offline mode not requested')
        import asyncio
        from unittest.mock import patch
        with patch.object(app, 'scan_all_channels', side_effect=AssertionError('network scan')):
            self.assertTrue(app.state.build_state_payload().get('offline'))
            self.assertEqual(asyncio.run(app.state.run_discovery_cycle())['skipped'], 'offline')
