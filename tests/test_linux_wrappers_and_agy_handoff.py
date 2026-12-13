#!/usr/bin/env python3
"""Unit tests for Lane 10 Linux launch-only wrappers and agy Track 1-4 handoff runbook."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
HANDOFF_DOC = REPO_ROOT / "docs" / "agy" / "HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md"

WRAPPERS = [
    TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh",
    TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh",
    TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh",
]

EXPECTED_LANE_DELIVERABLES = [
    # Lane 1
    "tools/apply_track1_adversarial_hardening.py",
    "tests/test_track1_adversarial_hardening.py",
    # Lane 2
    "tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh",
    "tools/track1_ab_evaluator.py",
    "tests/test_track1_cumulative_kld_ab.py",
    # Lane 3
    "engine/src/mix/mix_composite_drafter.hpp",
    "tests/test_mix_composite_drafter.cpp",
    "tests/test_mix_composite_drafter.py",
    # Lane 4
    "engine/src/mix/mix_lossless_sampler.hpp",
    "tests/test_mix_lossless_sampler.cpp",
    "tests/test_mix_lossless_sampler.py",
    # Lane 5
    "engine/src/mix/mix_quality_guards.hpp",
    "tests/test_mix_quality_guards.cpp",
    "tests/test_mix_quality_guards.py",
    # Lane 6
    "engine/src/mix/mix_serve_session.hpp",
    "tests/test_mix_serve_session.cpp",
    "tests/test_mix_serve_session.py",
    # Lane 7
    "engine/src/mix/mix_longctx_yarn_leansparse.hpp",
    "tools/bilingual_needle_512k_suite.py",
    "tests/test_mix_longctx_yarn_leansparse.cpp",
    "tests/test_mix_longctx_yarn_leansparse.py",
    # Lane 8
    "tools/rocpd_compact_summarizer.py",
    "tools/m9_ja_lora_6axis_eval.py",
    "tests/test_rocpd_and_m9_harnesses.py",
    # Lane 9
    "configs/gfx1101_mix1_shape_lut.template.json",
    "tools/gfx1101_shape_lut_autotuner.py",
    "tests/test_gfx1101_shape_lut_autotuner.py",
    # Lane 10
    "tools/RUN-WITH-GFX1101-COMPUTE-PROFILE.sh",
    "tools/RUN-ROCPROFV3-GFX1101-M10-M13.sh",
    "tools/VERIFY-ROCM102-OVERLAY-RUNPATH.sh",
    "docs/agy/HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md",
    "tests/test_linux_wrappers_and_agy_handoff.py",
]


class TestLinuxWrappers(unittest.TestCase):
    def test_wrappers_exist_and_bash_syntax_ok(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        for script in WRAPPERS:
            with self.subTest(script=script.name):
                self.assertTrue(script.is_file(), f"Missing wrapper script: {script}")
                content = script.read_text(encoding="utf-8")
                self.assertIn("set -euo pipefail", content)
                res = subprocess.run(
                    [bash, "-n", str(script)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"bash -n failed for {script.name}: {res.stderr}")

    def test_wrappers_have_trap_exit_int_term(self) -> None:
        trap_re = re.compile(r"^\s*trap\s+\S+\s+EXIT\s+INT\s+TERM\b", re.MULTILINE)
        for script in WRAPPERS:
            with self.subTest(script=script.name):
                content = script.read_text(encoding="utf-8")
                self.assertRegex(
                    content,
                    trap_re,
                    f"{script.name} must register a trap for EXIT INT TERM",
                )

    def test_compute_profile_wrapper_dry_run_and_safety(self) -> None:
        script = TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh"
        content = script.read_text(encoding="utf-8")

        self.assertIn("pp_power_profile_mode", content)
        self.assertIn("power_dpm_force_performance_level", content)
        self.assertIn("energy_performance_preference", content)
        self.assertIn("1050 mV", content)
        self.assertNotIn("> /sys/class/drm", content)
        self.assertNotRegex(content, r"write_sysfs[^\n]*pp_od_clk_voltage")

        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        res = subprocess.run(
            [
                bash,
                str(script),
                "--dry-run",
                "--card",
                "card1",
                "--cores",
                "0-7",
                "--nice",
                "-10",
                "--",
                "echo",
                "ok",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"dry-run failed: {res.stderr}")
        self.assertIn("pp_power_profile_mode", res.stdout)
        self.assertIn("taskset -c 0-7 nice -n -10 echo ok", res.stdout)
        self.assertIn("Restore", res.stdout)
        self.assertIn("-> 0", res.stdout)
        self.assertIn("-> auto", res.stdout)

    def test_rocprofv3_wrapper_dry_run_all_modes(self) -> None:
        script = TOOLS_DIR / "RUN-ROCPROFV3-GFX1101-M10-M13.sh"
        content = script.read_text(encoding="utf-8")

        for counter in ("GL2C_HIT", "GL2C_MISS", "FETCH_SIZE", "WRITE_SIZE", "SQ_WAVES", "GRBM_COUNT"):
            self.assertIn(counter, content)
        self.assertIn("profile_standard", content)
        self.assertIn("--hip-trace --kernel-trace --stats --output-format rocpd", content)
        self.assertIn("rocpd_compact_summarizer.py", content)

        if os.name == "nt":
            self.skipTest("Linux bash wrapper checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        for mode in ("m10", "m13", "both"):
            with self.subTest(mode=mode):
                res = subprocess.run(
                    [
                        bash,
                        str(script),
                        "--dry-run",
                        "--mode",
                        mode,
                        "--out-dir",
                        str(Path(tempfile.gettempdir()) / "test_rocprofv3_out"),
                        "--",
                        "echo",
                        "bench",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"dry-run mode={mode} failed: {res.stderr}")
                self.assertIn("profile_standard", res.stdout)
                self.assertIn("rocpd_compact_summarizer.py", res.stdout)
                self.assertIn("-> auto", res.stdout)
                if mode in ("m10", "both"):
                    self.assertIn("GL2C_HIT GL2C_MISS FETCH_SIZE WRITE_SIZE SQ_WAVES GRBM_COUNT", res.stdout)
                if mode in ("m13", "both"):
                    self.assertIn("--hip-trace --kernel-trace --stats --output-format rocpd", res.stdout)

    def test_overlay_runpath_verifier_dry_run_and_readonly(self) -> None:
        script = TOOLS_DIR / "VERIFY-ROCM102-OVERLAY-RUNPATH.sh"
        content = script.read_text(encoding="utf-8")

        self.assertIn("readelf -d", content)
        self.assertIn("RUNPATH", content)
        self.assertIn("RPATH", content)
        self.assertIn("LD_LIBRARY_PATH", content)
        self.assertIn("HIPBLASLT_TENSILE_LIBPATH", content)
        self.assertIn("HIP_VISIBLE_DEVICES", content)
        self.assertIn("ROCR_VISIBLE_DEVICES", content)
        self.assertNotRegex(content, r"\b(rm|mv|cp|chmod|chown|tee|mkdir|ln)\b[^\n]*/opt/rocm")

        if os.name == "nt":
            self.skipTest("POSIX /bin/true check skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["ROCR_VISIBLE_DEVICES"] = "0"
        res = subprocess.run(
            [bash, str(script), "--dry-run", "--binary", "/bin/true"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"dry-run failed: {res.stderr}")
        self.assertIn("readelf -d /bin/true", res.stdout)
        self.assertIn("ldd /bin/true", res.stdout)
        self.assertIn("HIP_VISIBLE_DEVICES='0'", res.stdout)
        self.assertIn("ROCR_VISIBLE_DEVICES='0'", res.stdout)


class TestAgyHandoffDoc(unittest.TestCase):
    def test_handoff_doc_structure_and_invariants(self) -> None:
        self.assertTrue(HANDOFF_DOC.is_file(), f"Missing handoff doc: {HANDOFF_DOC}")
        text = HANDOFF_DOC.read_text(encoding="utf-8")

        self.assertIn("## Non-Negotiable Invariants & Architectural Rejections", text)
        self.assertIn("## Lane 1–10 Complete Deliverable Index", text)
        self.assertIn("## Real-HW One-Command A/B & Wiring Runbook", text)

        self.assertIn("MADV_HUGEPAGE", text)
        self.assertIn("CONFIG_READ_ONLY_THP_FOR_FS=n", text)
        self.assertIn("Tree-Verify", text)
        self.assertIn("GDN", text)
        self.assertIn("opt-in (default OFF)", text)
        self.assertIn("cumulative ΔKLD <= 0.01", text)
        self.assertIn("0-SSD", text)
        self.assertIn("1050 mV", text)

    def test_handoff_doc_references_all_lane_1_to_10_deliverables(self) -> None:
        text = HANDOFF_DOC.read_text(encoding="utf-8")
        for lane_num in range(1, 11):
            self.assertIn(f"Lane {lane_num}", text, f"Missing Lane {lane_num} in handoff doc")
        for track_num in range(1, 5):
            self.assertIn(f"Track {track_num}", text, f"Missing Track {track_num} in handoff doc")
        for rel_path in EXPECTED_LANE_DELIVERABLES:
            with self.subTest(path=rel_path):
                self.assertIn(rel_path, text, f"Handoff doc missing deliverable path: {rel_path}")
                self.assertTrue(
                    (REPO_ROOT / rel_path).is_file(),
                    f"Indexed deliverable missing on disk: {REPO_ROOT / rel_path}",
                )


if __name__ == "__main__":
    unittest.main()
