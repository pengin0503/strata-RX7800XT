"""Regression tests for the 6 cross-layer integration fixes in PR #24."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT / "tools"))

import strata_gate as SGATE  # noqa: E402
import strata_guard as SGUARD  # noqa: E402
import strata_tune as STUNE  # noqa: E402


class TestIntegrationFixes(unittest.TestCase):
    def test_strata_gate_baseline_only_and_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "baseline.json"
            rc = SGATE.main(["--baseline-only", "--out", str(out_path)])
            self.assertEqual(rc, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "baseline_only")
            self.assertAlmostEqual(data["baseline"]["s_40_40_20"], 1.0, places=4)
            self.assertIn("kld_deterministic", data)

    def test_strata_tune_run_cli_with_tuner_bridge_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_db = root / "state" / "strata_state.db"
            stop_flag = root / "state" / "STOP_REQUESTED.flag"
            profile = root / "state" / "ACTIVE.json"
            ledger = root / "docs" / "LEDGER.md"
            rc = STUNE.main([
                "run",
                "--minutes", "15",
                "--profile", str(profile),
                "--state-db", str(state_db),
                "--stop-flag", str(stop_flag),
                "--lever", "runtime_flags",
                "--ledger", str(ledger),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(state_db.exists())
            conn = sqlite3.connect(str(state_db))
            try:
                count = conn.execute("SELECT COUNT(*) FROM trials WHERE status = 'COMPLETE'").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 1)

    def test_unified_tmem_ladder_thresholds(self) -> None:
        # Canonical 4-state ladder: Green <= 84, Yellow >= 86, Orange >= 90, Red >= 94
        self.assertEqual(SGUARD.TMEM_YELLOW_C, 86.0)
        self.assertEqual(SGUARD.TMEM_ORANGE_C, 90.0)
        self.assertEqual(SGUARD.TMEM_RED_C, 94.0)
        self.assertEqual(STUNE.TMEM_ABORT_C, 94.0)

        for temp, expected in [(84.0, SGUARD.WatchState.S0_GREEN), (86.0, SGUARD.WatchState.S1_YELLOW), (90.0, SGUARD.WatchState.S2_ORANGE), (94.0, SGUARD.WatchState.S3_RED)]:
            snap = json.dumps({"dedicated_vram_mib": 12000, "shared_vram_mib": 0, "t_mem_c": temp, "pagefile_mib": 0, "io_read_mbps": 0})
            rep = SGUARD.run_watch(snap)
            self.assertEqual(rep.worst_state, expected, f"t_mem={temp}")

        # Verify health_tray.rs uses the exact same canonical thresholds
        rs = (STAGE_ROOT / "app/desktop/src-tauri/src/rx7800xt/health_tray.rs").read_text(encoding="utf-8")
        self.assertIn("if temp >= 94.0", rs)
        self.assertIn("if temp >= 90.0", rs)
        self.assertIn("if temp >= 86.0", rs)

    @unittest.skipUnless((STAGE_ROOT / "tools/SYNC-UPSTREAM-RX7800XT.ps1").is_file(),
                         "legacy Win11 sync script is not shipped")
    def test_sync_upstream_ps1_guards_audit_spills_stdin(self) -> None:
        ps1 = (STAGE_ROOT / "tools/SYNC-UPSTREAM-RX7800XT.ps1").read_text(encoding="utf-8")
        self.assertIn("llvm-readelf", ps1)
        self.assertIn("$notes | &", ps1)


if __name__ == "__main__":
    unittest.main()
