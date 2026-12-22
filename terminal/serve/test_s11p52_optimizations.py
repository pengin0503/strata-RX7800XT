#!/usr/bin/env python3
"""Wave s11p52 unit tests: hipBLASLt V2 fallback & CLI format, zram-aware Linux scripts,
128k-balanced profile & conversation-cache-mib=0, and Wave s11p52 safety invariants."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import hipblaslt_tuning  # noqa: E402


class TestWaveS11P52Optimizations(unittest.TestCase):
    def test_hipblaslt_v2_cross_version_rejects_future_and_v1_unknown_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v1_old = root / "gfx1101-hipblaslt-100500.txt"
            v1_old.write_text("# v1\nSTRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\n", encoding="utf-8")
            v2_future = root / "gfx1101-hipblaslt-100600.txt"
            v2_future.write_text("# v2\nSTRATA_HIPBLASLT_TUNING_V2 gfx1101 100600\n", encoding="utf-8")

            tables = hipblaslt_tuning.tables_in(root)
            # When runtime version is 100550, future V2 table 100600 must NOT be picked
            path, ver = hipblaslt_tuning._find_table_in(tables, "gfx1101", 100550)
            self.assertIsNone(path)
            self.assertIsNone(ver)

            # When version is None, V1 table alone must NOT be picked; only V2 is eligible
            tables_v1_only = {("gfx1101", 100500): v1_old}
            path_none, ver_none = hipblaslt_tuning._find_table_in(tables_v1_only, "gfx1101", None)
            self.assertIsNone(path_none)
            self.assertIsNone(ver_none)

            # With V2 table present and version None, V2 is selected
            path_v2, ver_v2 = hipblaslt_tuning._find_table_in(tables, "gfx1101", None)
            self.assertEqual(path_v2, v2_future)
            self.assertEqual(ver_v2, 100600)

    def test_tune_hipblaslt_and_gemm_hiplt_v2_wiring(self) -> None:
        tune_cpp = (REPO_ROOT / "terminal/tools/hip/tune_hipblaslt.cpp").read_text(encoding="utf-8")
        self.assertIn("--format", tune_cpp)
        self.assertIn("STRATA_HIPBLASLT_TUNING_V2 ", tune_cpp)

        gemm_inl = (REPO_ROOT / "engine/src/prefill/gemm_hiplt.inl").read_text(encoding="utf-8")
        self.assertIn("cross_version", gemm_inl)
        self.assertIn("actual_name.empty() && cross_version", gemm_inl)

    def test_linux_scripts_zram_swappiness_and_serve_profiles(self) -> None:
        serve_sh = (REPO_ROOT / "tools/SERVE-RX7800XT-LINUX.sh").read_text(encoding="utf-8")
        self.assertIn("128k-balanced|256k-coding|512k-zero-ssd|japanese-chat|baseline", serve_sh)
        self.assertGreaterEqual(serve_sh.count("--conversation-cache-mib 0"), 4)

        doctor_sh = (REPO_ROOT / "tools/ROCM-ENV-DOCTOR-LINUX.sh").read_text(encoding="utf-8")
        self.assertIn("has_zram_swap", doctor_sh)
        self.assertIn("swappiness >= 100", doctor_sh)

        desktop_sh = (REPO_ROOT / "tools/LAUNCH-STRATA-DESKTOP-LINUX.sh").read_text(encoding="utf-8")
        self.assertIn("--mock-proc-swaps", desktop_sh)
        self.assertIn("RedStrata#1 TTM-safe >= 100", desktop_sh)

        for rel in (
            "tools/ROCM-ENV-DOCTOR-LINUX.sh",
            "tools/LAUNCH-STRATA-DESKTOP-LINUX.sh",
            "tools/SERVE-RX7800XT-LINUX.sh",
        ):
            r = subprocess.run(["bash", "-n", str(REPO_ROOT / rel)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n failed for {rel}: {r.stderr}")

    def test_s11p52_glimmer_headers_and_e2e_keepalive_invariants(self) -> None:
        e2e_hip = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip").read_text(encoding="utf-8")
        self.assertNotIn("v_dot4_i32_i8", e2e_hip)
        self.assertNotIn("asm volatile", e2e_hip)
        self.assertIn("if (H <= 0 || H > 6656) return;", e2e_hip)
        self.assertIn("inv_sqrt_d_log2e", e2e_hip)

        runner_cpp = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
        self.assertIn("on_prefill_keepalive", runner_cpp)
        self.assertIn(": keepalive\\n\\n", runner_cpp)

        specter_hpp = (REPO_ROOT / "engine/src/glimmer/glimmer_dflash2_specter_cost_model.hpp").read_text(encoding="utf-8")
        self.assertIn("kDefaultEnableSpecterCostModel = false;", specter_hpp)

        quest_hpp = (REPO_ROOT / "engine/src/glimmer/glimmer_quest_page_pruner.hpp").read_text(encoding="utf-8")
        self.assertIn("kDefaultEnableQuestPagePrune = false;", quest_hpp)


if __name__ == "__main__":
    unittest.main()
