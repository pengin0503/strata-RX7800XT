"""Hardware-free tests for Phase C Wave 8-11 gate checker and Linux A/B runner."""

from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from phase_c_gate_checker import evaluate_phase_c_run  # noqa: E402

BENCH_SCRIPT = TOOLS_DIR / "BENCH-PHASE-C-WAVE8-11-LINUX.sh"


class PhaseCGateCheckerTests(unittest.TestCase):
    def _clean_record(self) -> dict:
        return {
            "os_profile": "linux-display",
            "pswpin_delta": 0,
            "pswpout_delta": 0,
            "pgmajfault_delta": 0,
            "delta_kld": 0.0,
            "vgpr_spill": 0,
            "peak_vram_mib": 14500.0,
            "needle_passed": 3,
            "needle_total": 3,
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
        }

    def test_clean_record_passes_all_gates(self) -> None:
        ok, fails, warns = evaluate_phase_c_run(self._clean_record(), stage="bit-exact")
        self.assertTrue(ok, msg=f"Unexpected failures: {fails}")
        self.assertEqual(warns, [])

    def test_swap_pgmajfault_or_drive_temp_fails_zero_ssd_gate(self) -> None:
        rec = self._clean_record()
        rec["pswpout_delta"] = 1
        ok, fails, _ = evaluate_phase_c_run(rec)
        self.assertFalse(ok)
        self.assertTrue(any("0-SSD" in f for f in fails))

        rec_maj = self._clean_record()
        rec_maj["pgmajfault_delta"] = 2
        ok_maj, fails_maj, _ = evaluate_phase_c_run(rec_maj)
        self.assertFalse(ok_maj)
        self.assertTrue(any("pgmajfault_delta" in f for f in fails_maj))

        rec2 = self._clean_record()
        rec2["env"]["STRATA_DRIVE_TEMP"] = "/tmp/spill"
        ok2, fails2, _ = evaluate_phase_c_run(rec2)
        self.assertFalse(ok2)
        self.assertTrue(any("STRATA_DRIVE_TEMP" in f for f in fails2))

    def test_schema_os_profile_aliases_prevent_false_win11_fallback(self) -> None:
        rec_disp = self._clean_record()
        rec_disp["os_profile"] = "ubuntu_2404_display"
        rec_disp["peak_vram_mib"] = 14700.0  # > win11 14336 ceiling, <= display 14848 ceiling
        ok_disp, fails_disp, _ = evaluate_phase_c_run(rec_disp, strict_peak_margin=True)
        self.assertTrue(ok_disp, msg=f"Unexpected failures: {fails_disp}")

        rec_hl = self._clean_record()
        rec_hl["os_profile"] = "ubuntu_2404_headless"
        rec_hl["peak_vram_mib"] = 15250.0  # <= headless 15360 ceiling
        ok_hl, fails_hl, _ = evaluate_phase_c_run(rec_hl, strict_peak_margin=True)
        self.assertTrue(ok_hl, msg=f"Unexpected failures: {fails_hl}")

    def test_stage_specific_kld_and_spill_gates(self) -> None:
        rec = self._clean_record()
        rec["delta_kld"] = 0.001
        ok_int8, fails_int8, _ = evaluate_phase_c_run(rec, stage="kv-int8")
        self.assertFalse(ok_int8)
        self.assertTrue(any("kv-int8" in f for f in fails_int8))

        ok_k8v4, _, _ = evaluate_phase_c_run(rec, stage="kv-k8v4")
        self.assertTrue(ok_k8v4)

        rec_spill = self._clean_record()
        rec_spill["vgpr_spill"] = 4
        ok_spill, fails_spill, _ = evaluate_phase_c_run(rec_spill)
        self.assertFalse(ok_spill)
        self.assertTrue(any("vgpr_spill" in f for f in fails_spill))

    def test_peak_vram_512mib_safety_margin_enforced(self) -> None:
        rec = self._clean_record()
        rec["peak_vram_mib"] = 15000.0  # > 15360 - 512 (14848)
        ok_strict, fails, _ = evaluate_phase_c_run(rec, strict_peak_margin=True)
        self.assertFalse(ok_strict)
        self.assertTrue(any("512 MiB" in f for f in fails))

        ok_warn, _, warns = evaluate_phase_c_run(rec, strict_peak_margin=False)
        self.assertTrue(ok_warn)
        self.assertEqual(len(warns), 1)

    def test_bench_script_syntax_and_dry_run(self) -> None:
        self.assertTrue(BENCH_SCRIPT.is_file())
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available on this host")

        syntax = subprocess.run([bash, "-n", str(BENCH_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

        dry = subprocess.run(
            [bash, str(BENCH_SCRIPT), "--suite", "all", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, msg=dry.stderr)
        self.assertIn("Qwen4-35B-A3B-PLE-Q5_1.gguf", dry.stdout)
        self.assertIn("kv-256k-k8v4-capped", dry.stdout)
        self.assertIn("frspec-48k-default", dry.stdout)
        self.assertIn("frspec-48k-ja-rebalanced", dry.stdout)
        self.assertIn("frspec-56k-ja-mall", dry.stdout)


if __name__ == "__main__":
    unittest.main()
