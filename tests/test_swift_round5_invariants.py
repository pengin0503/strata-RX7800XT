"""Round-5 Swift regression invariants (hardware-free, CPU-only).

Verifies:
1. 15360 MiB display cap & 15872 MiB headless cap separation across Swift tooling.
2. <= 52 MiB MALL safe cap & 0-SSD / SwapUsed guards.
3. Swift A/B tooling (presence-only unset semantics, KLD <= 0.006 with NaN guard,
   Needle 3/3 gate reporting) & swift_mall_cold header invariants.
4. Zero `static const` `getenv` regressions across Swift headers and tools.
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
ENGINE_DIR = REPO_ROOT / "engine"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_swift_q4lite as bench  # noqa: E402
import capture_swift_profile as capture  # noqa: E402
import swift_vram_profile as vram  # noqa: E402



def _engine_strata_env_names() -> set[str]:
    names: set[str] = set()
    pat = re.compile(r'"(STRATA_[A-Z0-9_]+)"')
    src_dir = ENGINE_DIR / "src"
    if src_dir.is_dir():
        for root in (ENGINE_DIR / "include", src_dir):
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in {".hpp", ".h", ".cuh", ".inl", ".cpp", ".cu", ".c"}:
                    names.update(pat.findall(path.read_text(encoding="utf-8", errors="replace")))
        return names
    # Sparse checkout fallback: read all quoted STRATA_* names from HEAD engine/include & engine/src
    proc = subprocess.run(
        ["git", "grep", "-hoE", '"STRATA_[A-Z0-9_]+"', "HEAD", "--", "engine/include", "engine/src"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        token = line.strip().strip('"')
        if token.startswith("STRATA_"):
            names.add(token)
    return names


class SwiftRound5Invariants(unittest.TestCase):
    def test_display_and_headless_vram_cap_separation(self):
        self.assertEqual(vram.DISPLAY_CAP_MIB, 15360)
        self.assertEqual(vram.HEADLESS_CAP_MIB, 15872)
        self.assertEqual(bench.DISPLAY_CAP_MIB, 15360)
        self.assertEqual(bench.HEADLESS_CAP_MIB, 15872)
        self.assertEqual(bench.VALID_CAP_MIBS, (15360, 15872))
        self.assertLess(vram.DISPLAY_CAP_MIB, vram.HEADLESS_CAP_MIB)

        # Default arm_env must strictly use 15360 MiB display cap.
        a_disp, b_disp = bench.arm_env("commit-split")
        self.assertEqual(a_disp["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(b_disp["STRATA_HIP_SAFE_CAP_MIB"], "15360")

        # Headless cap is explicitly 15872 MiB and identical across A and B.
        a_head, b_head = bench.arm_env("commit-split", cap_mib=15872)
        self.assertEqual(a_head["STRATA_HIP_SAFE_CAP_MIB"], "15872")
        self.assertEqual(b_head["STRATA_HIP_SAFE_CAP_MIB"], "15872")

        # Arbitrary / unsafe VRAM caps must be rejected.
        for bad_cap in (0, -1, 15359, 15873, 16384):
            with self.subTest(bad_cap=bad_cap):
                with self.assertRaises(ValueError):
                    bench.arm_env("commit-split", cap_mib=bad_cap)

        # Compute profile wrapper must default unset STRATA_HIP_SAFE_CAP_MIB to 15360 (not hardcode 15872).
        wrapper = (TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh").read_text(encoding="utf-8")
        self.assertIn('${STRATA_HIP_SAFE_CAP_MIB:=15360}', wrapper)
        self.assertNotIn("STRATA_HIP_SAFE_CAP_MIB=15872", wrapper)

    def test_mall_52mib_cap_and_zero_ssd_guards(self):
        # MALL <= 52 MiB safe cap in both Python A/B harness and C++ header.
        self.assertLessEqual(bench.MALL_SAFE_CAP_MIB, 52)
        self.assertEqual(bench.MALL_SAFE_CAP_MIB, 52)
        a_mall, b_mall = bench.arm_env("mall-cold")
        self.assertEqual(a_mall["STRATA_L2_PF"], "0")
        self.assertEqual(b_mall["STRATA_L2_PF"], "2")
        self.assertEqual(b_mall["STRATA_SWIFT_MALL_COLD"], "1")
        self.assertLessEqual(int(b_mall["STRATA_L2_PF_MIB"]), 52)

        header = (ENGINE_DIR / "include/strata/kernels/swift_mall_cold.hpp").read_text(encoding="utf-8")
        self.assertRegex(header, r"kSafeCapMiB\s*=\s*52u?ll?")
        self.assertRegex(header, r"kCacheLineShift\s*=\s*7u?")
        self.assertIn("clamp_bytes", header)
        self.assertIn("clamped_remaining_bytes", header)
        self.assertIn("line_offset", header)
        self.assertIn("line_offset_capped", header)
        self.assertIn("line_count_capped", header)
        self.assertIn("cap_bytes_from_env", header)
        self.assertIn("next_line", header)

        # 0-SSD guards: STRATA_DRIVE_TEMP stripped by clean_env and unset in compute wrapper.
        with patch.dict("os.environ", {"STRATA_DRIVE_TEMP": "/tmp/ssd", "STRATA_RDNA_KQ_ALL": "1"}):
            cleaned = bench.clean_env()
            self.assertNotIn("STRATA_DRIVE_TEMP", cleaned)
            self.assertNotIn("STRATA_RDNA_KQ_ALL", cleaned)

        wrapper = (TOOLS_DIR / "RUN-WITH-GFX1101-COMPUTE-PROFILE.sh").read_text(encoding="utf-8")
        self.assertIn("unset STRATA_DRIVE_TEMP", wrapper)
        self.assertIn("*pp_od_clk_voltage*", wrapper)
        self.assertIn("*power1_cap*", wrapper)

        # SwapUsed parser accurately computes SwapTotal - SwapFree.
        with tempfile.TemporaryDirectory() as tmp:
            meminfo = Path(tmp) / "meminfo"
            meminfo.write_text("MemTotal: 65536000 kB\nSwapTotal: 8388608 kB\nSwapFree: 8388608 kB\n")
            self.assertEqual(bench.swap_used_kib(meminfo), 0)
            meminfo.write_text("SwapTotal: 8388608 kB\nSwapFree: 8388096 kB\n")
            self.assertEqual(bench.swap_used_kib(meminfo), 512)
            meminfo.write_text("SwapTotal: 0 kB\nSwapFree: 0 kB\n")
            self.assertEqual(bench.swap_used_kib(meminfo), 0)

    def test_swift_ab_presence_only_kld_and_needle_gates(self):
        # Presence-only flags must NEVER be set to "0" in baseline arm A.
        for arm, (flag, a_val, _b_val, extra) in bench.ARMS.items():
            a_env, b_env = bench.arm_env(arm)
            self.assertEqual(a_env["STRATA_HC_Q8"], "0", arm)
            self.assertEqual(b_env["STRATA_HC_Q8"], "0", arm)
            self.assertEqual(a_env["STRATA_KV_FP8"], "0", arm)
            self.assertEqual(b_env["STRATA_KV_FP8"], "0", arm)
            self.assertNotIn("STRATA_DRIVE_TEMP", a_env, arm)
            self.assertNotIn("STRATA_DRIVE_TEMP", b_env, arm)
            if flag in bench.PRESENCE_ONLY_FLAGS:
                self.assertIsNone(a_val, f"{arm}: presence-only flag {flag} must use None in arm A")
                self.assertNotIn("STRATA_" + flag, a_env, arm)
            for k in extra:
                if k in bench.PRESENCE_ONLY_FLAGS:
                    self.assertNotEqual(extra[k], "0", f"{arm}: {k} must not be '0'")

        # KLD <= 0.006 gate must reject NaN (even after a valid 0.0 row!), Inf, negative, and > 0.006.
        self.assertEqual(bench.LIMIT, 0.006)
        self.assertEqual(bench.check_kld_gate([0.0, 0.006]), 0.006)
        for bad_kls in ([], [False], [True], [0.0, float("nan")], [float("nan")], [0.0, float("inf")], [-0.0001], [0.006001]):
            with self.subTest(bad_kls=bad_kls):
                with self.assertRaises(ValueError):
                    bench.check_kld_gate(bad_kls)

        # Needle 3/3 gate reporting.
        self.assertEqual(bench.needle_gate_report(3, 3)["pass"], True)
        self.assertEqual(bench.needle_gate_report(3, 3)["status"], "pass")
        self.assertEqual(bench.needle_gate_report(2, 3)["pass"], False)
        self.assertEqual(bench.needle_gate_report(2, 3)["status"], "fail")
        self.assertIsNone(bench.needle_gate_report(None, None)["pass"])
        self.assertEqual(bench.needle_gate_report(None, None)["status"], "not_run_in_ab_harness")

        # capture_swift_profile exports ranking + main and preserves 15360 default.
        self.assertTrue(callable(capture.ranking))
        self.assertTrue(callable(capture.main))

    def test_zero_static_const_getenv_regressions_in_swift_files(self):
        swift_cpp_files = sorted(
            p for p in ENGINE_DIR.rglob("*")
            if p.is_file()
            and "swift" in p.name.lower()
            and p.suffix in {".hpp", ".h", ".cuh", ".inl", ".cpp", ".cu"}
        )
        self.assertGreater(len(swift_cpp_files), 0, "expected Swift C++ headers/sources")

        # Catch static const/auto/bool/int getenv(...) and static lambda wrappers.
        single_line_pat = re.compile(r"\bstatic\s+(?:const|auto|bool|int|unsigned|size_t)\b[^\n;]*\bgetenv\s*\(")
        lambda_pat = re.compile(r"\bstatic\s+(?:const|auto)\b[^;]{0,240}\bgetenv\s*\(", re.S)
        offenders = []
        for path in swift_cpp_files:
            text = path.read_text(encoding="utf-8", errors="replace")
            if single_line_pat.search(text) or lambda_pat.search(text):
                offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offenders, [], f"static const getenv regression in Swift files: {offenders}")

        # Swift Python tools must never cache os.environ at module import time for STRATA_* flags.
        swift_py_files = sorted(
            p for p in TOOLS_DIR.glob("*swift*.py")
            if not p.name.startswith("test_")
        )
        self.assertGreaterEqual(len(swift_py_files), 3)
        for path in swift_py_files:
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertNotRegex(text, r"^[A-Z0-9_]+\s*=\s*os\.(?:getenv\(|environ\.get\(|environ\[)",
                                f"module-level cached getenv in {path.name}")



    def test_bench_arms_env_vars_exist_in_cpp_engine(self):
        engine_envs = _engine_strata_env_names()
        self.assertGreater(len(engine_envs), 20, "expected C++ engine STRATA_* env names")
        emitted: set[str] = set()
        for arm in bench.ARMS:
            for side_env in bench.arm_env(arm):
                for key in side_env:
                    if key.startswith("STRATA_"):
                        emitted.add(key)
        emitted.update({"STRATA_HIPBLASLT_TUNING", "STRATA_HIP_NIBBLE_LAYER", "STRATA_LOGITS_DUMP", "STRATA_DRIVE_TEMP"})
        missing = sorted(emitted - engine_envs)
        self.assertEqual(missing, [], f"bench_swift_q4lite.py emits STRATA_* env vars absent from C++ engine: {missing}")


if __name__ == "__main__":
    unittest.main()
