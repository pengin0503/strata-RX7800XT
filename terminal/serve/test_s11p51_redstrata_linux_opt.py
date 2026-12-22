#!/usr/bin/env python3
"""Wave s11p51 unit tests: RedStrata#1 Linux RX 7800 XT TTM stall elimination,
zram-aware swappiness diagnostics, and hipBLASLt 100500 calibrator self-test/dry-run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as serve_server  # noqa: E402
from strata_cli.launch import runner as launch_runner  # noqa: E402


class TestWaveS11P51RedStrataLinuxOpt(unittest.TestCase):
    def test_rx7800xt_linux_defaults_conversation_cache_zero(self) -> None:
        cfg = {"backend": "hip", "arch": "gfx1101", "env": {}}
        base_args = ["--native", "model.gguf", "--max-context", "131072"]
        with mock.patch.object(serve_server, "_is_rx7800xt_linux_hip_active", return_value=True), \
             mock.patch.object(serve_server, "engine_has_text", return_value=True), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_RX7800XT_AUTO_OPT", None)
            os.environ.pop("STRATA_DEFAULTS", None)
            out = serve_server._rx7800xt_linux_conversation_cache_args(cfg, base_args, "/bin/strata", announce=False)
        self.assertEqual(out[-2:], ["--conversation-cache-mib", "0"])

    def test_rx7800xt_linux_respects_explicit_conversation_cache_and_opt_out(self) -> None:
        cfg = {"backend": "hip", "arch": "gfx1101", "env": {}}
        explicit_args = ["--native", "model.gguf", "--conversation-cache-mib", "2048"]
        with mock.patch.object(serve_server, "_is_rx7800xt_linux_hip_active", return_value=True), \
             mock.patch.object(serve_server, "engine_has_text", return_value=True):
            out = serve_server._rx7800xt_linux_conversation_cache_args(cfg, explicit_args, "/bin/strata", announce=False)
        self.assertEqual(out, explicit_args)

        cfg_optout = {"backend": "hip", "arch": "gfx1101", "env": {"STRATA_RX7800XT_AUTO_OPT": "0"}}
        base_args = ["--native", "model.gguf"]
        with mock.patch.object(serve_server, "_is_rx7800xt_linux_hip_active", return_value=True), \
             mock.patch.object(serve_server, "engine_has_text", return_value=True):
            out2 = serve_server._rx7800xt_linux_conversation_cache_args(cfg_optout, base_args, "/bin/strata", announce=False)
        self.assertEqual(out2, base_args)

    def test_zram_swappiness_diagnostic(self) -> None:
        zram_swaps = "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0\tpartition\t16777212\t0\t100\n"
        # Low swappiness on zram triggers RedStrata#1 TTM stall warning
        res_low = launch_runner.check_linux_zram_swappiness(swaps_text=zram_swaps, swappiness=10)
        self.assertEqual(res_low["status"], "zram_low_swappiness_ttm_risk")
        self.assertIn("TTM", str(res_low["warning"]))

        # High swappiness (150) on zram is clean
        res_ok = launch_runner.check_linux_zram_swappiness(swaps_text=zram_swaps, swappiness=150)
        self.assertEqual(res_ok["status"], "ok")
        self.assertEqual(res_ok["warning"], "")

        # Disk swap with high swappiness flags SSD spill risk
        disk_swaps = "Filename\tType\tSize\tUsed\tPriority\n/swapfile\tfile\t8388604\t0\t-2\n"
        res_disk = launch_runner.check_linux_zram_swappiness(swaps_text=disk_swaps, swappiness=60)
        self.assertEqual(res_disk["status"], "disk_swap_high_swappiness")

    def test_hipblaslt_100500_calibrator_self_test_and_dry_run(self) -> None:
        script = REPO_ROOT / "tools" / "rx7800xt_hipblaslt_100500_calibrator.py"
        self.assertTrue(script.is_file())
        p1 = subprocess.run([sys.executable, str(script), "--self-test"], capture_output=True, text=True, check=False)
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertIn("ALL CHECKS PASSED", p1.stdout)

        p2 = subprocess.run(
            [sys.executable, str(script), "--profile", "all", "--tokens", "4096,8192", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        manifest = json.loads(p2.stdout)
        self.assertEqual(manifest["arch"], "gfx1101")
        self.assertEqual(manifest["hipblaslt_version"], 100500)
        self.assertEqual(manifest["workspace_mib"], 32)
        self.assertGreaterEqual(manifest["total_jobs"], 80)


if __name__ == "__main__":
    unittest.main()
