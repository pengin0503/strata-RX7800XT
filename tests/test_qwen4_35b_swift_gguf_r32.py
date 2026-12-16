"""Round 32 Ubuntu Linux Exclusive Slimming, 4-in-1 Fused PLE (gfx1101 + sm_86), and README tests."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestRound32LinuxExclusiveAndFusedPle(unittest.TestCase):
    def test_fused_ple_kernel_and_wiring(self):
        hpp = (ROOT / "engine/src/q4lite/q4_glue.hpp").read_text(encoding="utf-8")
        cu = (ROOT / "engine/src/q4lite/q4_glue.cu").read_text(encoding="utf-8")
        spec = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("bool ple_norm_gate_norm_fused(", hpp)
        self.assertIn("ple_norm_gate_norm_fused_w32_kernel", cu)
        self.assertIn("STRATA_Q4_FUSED_PLE", spec)
        self.assertIn("(fused_ple_env ? 32u : 0u)", spec)
        self.assertIn("(fused_ple_env ? 128u : 0u)", spec)

    def test_windows_only_artifacts_retired(self):
        retired = [
            "engine/src/platform/win11_wddm_fixed_arena.hpp",
            "tools/strata_win11_os_tune.ps1",
            "tools/win11_hwinfo_telemetry.py",
            "tools/packaging/build_cuda_windows.py",
            "terminal/tools/hip/build_windows.bat",
            "app/desktop/scripts/fetch-node.ps1",
        ]
        for rel in retired:
            self.assertFalse((ROOT / rel).exists(), f"Windows-only file should be removed: {rel}")

        arch = (ROOT / "engine/src/core/arch_defaults.cpp").read_text(encoding="utf-8")
        self.assertNotIn("apply_gfx1101_win11_wddm_guard", arch)
        self.assertIn("apply_gfx1101_linux_rocm_guard", arch)

    def test_cuda_sm86_and_cpu_fallbacks_preserved(self):
        # RTX 3060 (CUDA sm_86) and portable/AVX2 fallbacks remain intact
        self.assertTrue((ROOT / "engine/src/kernels/cpu/portable.cpp").exists())
        self.assertTrue((ROOT / "engine/src/kernels/cpu/iq_avx2.cpp").exists())
        q4_eng = (ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_Q4_TC_MIN_N", q4_eng)

    def test_readme_points_to_current_linux_setup_and_measurements(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        rocm_readme = (ROOT / "README-RX7800XT.md").read_text(encoding="utf-8")
        self.assertIn("Ubuntu 24.04.5 LTS", readme)
        self.assertIn("RTX 3060", readme)
        self.assertIn("docs/NEXT_ACTION.md#pre-flight-verification-commands-linux-strata", readme)
        self.assertIn("tools/BUILD-TAURI-DESKTOP-LINUX.sh", readme)
        self.assertIn("docs/RX7800XT_MEASURED_LEDGER.md", readme)
        self.assertIn("docs/SWIFT_Q4LITE_AB.md", readme)
        self.assertIn("](README.md)", rocm_readme)
        self.assertNotIn("| OS | Windows |", readme)
        # Fused PLE wiring is asserted in the engine, not in README prose.

    def test_shared_alignment_audit_p0_p1_p2_zero(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools/audit_shared_align.py"),
             str(ROOT / "engine/src/kernels"),
             str(ROOT / "engine/src/prefill"),
             str(ROOT / "engine/src/q4lite")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, f"audit_shared_align failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("P0=0", r.stdout)
        self.assertIn("P1=0", r.stdout)
        self.assertIn("P2=0", r.stdout)


if __name__ == "__main__":
    unittest.main()
