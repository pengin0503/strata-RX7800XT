#!/usr/bin/env python3
"""Hardware-free unit and integration tests for the RX 7800 XT fast build loop.

Written with stdlib unittest.TestCase so it runs cleanly under both `pytest`
and `python3 -m unittest` (including Gate 9 of tools/ci_hardware_free_all.py).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_build_loop_timer as timer  # noqa: E402


def _fake_which(available: dict[str, str]):
    def _which(name: str) -> str | None:
        return available.get(name)

    return _which


def _fake_run_ok(stdout_map: dict[str, str] | None = None):
    stdout_map = stdout_map or {}

    def _run(cmd, **_kwargs):
        key = cmd[0] if isinstance(cmd, list) and cmd else str(cmd)
        out = stdout_map.get(key, "")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    return _run


class TestRx7800XtFastBuildLoop(unittest.TestCase):
    def test_cli_argument_parsing_defaults_and_repeatable_targets(self) -> None:
        parser = timer.build_arg_parser()
        args = parser.parse_args(
            [
                "--target",
                "strata",
                "--target",
                "hip_pf_cover_test",
                "--precheck",
                "--dry-run",
                "--no-ccache",
                "--jobs",
                "12",
            ]
        )
        self.assertEqual(args.targets, ["strata", "hip_pf_cover_test"])
        self.assertTrue(args.precheck)
        self.assertTrue(args.dry_run)
        self.assertTrue(args.no_ccache)
        self.assertEqual(args.jobs, 12)
        self.assertEqual(args.gpu_targets, "gfx1101")
        self.assertEqual(args.build_type, "Release")

    def test_generator_and_fast_linker_detection_with_fallbacks(self) -> None:
        self.assertEqual(
            timer.detect_generator(which=_fake_which({"ninja": "/usr/bin/ninja"})),
            "Ninja",
        )
        self.assertEqual(
            timer.detect_generator(which=_fake_which({})),
            "Unix Makefiles",
        )
        self.assertEqual(
            timer.detect_fast_linker(
                which=_fake_which({"mold": "/usr/bin/mold", "ld.lld": "/usr/bin/ld.lld"})
            ),
            ("mold", "-fuse-ld=mold"),
        )
        self.assertEqual(
            timer.detect_fast_linker(which=_fake_which({"ld.lld": "/usr/bin/ld.lld"})),
            ("lld", "-fuse-ld=lld"),
        )
        self.assertEqual(
            timer.detect_fast_linker(which=_fake_which({}), rocm_path="/nonexistent"),
            ("default", None),
        )

    def test_cache_key_verification_requires_hipcc_and_valid_target(self) -> None:
        ok_rep = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=["FAST_HIP_BUILD=1"],
            hipcc_version_override="HIP version: 10.2.0-rocm",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertTrue(ok_rep.verified)
        self.assertEqual(ok_rep.cache_mode, "verified:ccache")
        self.assertEqual(len(ok_rep.fingerprint_sha256), 64)

        changed_rep = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=["FAST_HIP_BUILD=0"],
            hipcc_version_override="HIP version: 10.2.0-rocm",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertTrue(changed_rep.verified)
        self.assertNotEqual(changed_rep.fingerprint_sha256, ok_rep.fingerprint_sha256)

        no_hipcc = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=[],
            hipcc_version_override="unavailable",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertFalse(no_hipcc.verified)
        self.assertEqual(no_hipcc.cache_mode, "disabled:unverified-key")

        generic_rep = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx11-generic",
            build_type="Release",
            extra_flags=[],
            hipcc_version_override="HIP version: 10.2.0-rocm",
            which=_fake_which({"sccache": "/usr/bin/sccache"}),
        )
        self.assertFalse(generic_rep.verified)
        self.assertEqual(generic_rep.cache_mode, "disabled:unverified-key")

        disabled_rep = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=[],
            disable_cache=True,
            hipcc_version_override="HIP version: 10.2.0-rocm",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertFalse(disabled_rep.verified)
        self.assertEqual(disabled_rep.cache_mode, "disabled:no-ccache")

    def test_target_scoped_command_construction_and_launcher_gating(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            verified_rep = timer.compute_and_verify_cache_key(
                rocm_path="/opt/rocm",
                gpu_targets="gfx1101",
                build_type="Release",
                extra_flags=[],
                hipcc_version_override="HIP version: 10.2.0",
                which=_fake_which({"sccache": "/usr/bin/sccache"}),
            )
            cfg_verified = timer.build_configure_command(
                repo_root=REPO_ROOT,
                build_dir=tmp_path / "b",
                generator="Ninja",
                linker_flag="-fuse-ld=mold",
                cache_report=verified_rep,
                rocm_path="/opt/rocm",
                gpu_targets="gfx1101",
                build_type="Release",
                fast_hip_build=True,
                znver5=True,
                build_tests=True,
                extra_cmake_args=["-DFOO=BAR"],
            )
            self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/sccache", cfg_verified)
            self.assertIn("-DCMAKE_HIP_COMPILER_LAUNCHER=/usr/bin/sccache", cfg_verified)
            self.assertIn("-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=mold", cfg_verified)
            self.assertIn("-DSTRATA_HIP_FAST_BUILD=ON", cfg_verified)
            self.assertIn("-DSTRATA_HOST_ZEN5=ON", cfg_verified)
            self.assertIn("-DSTRATA_BUILD_TESTS=ON", cfg_verified)
            self.assertIn("-DFOO=BAR", cfg_verified)

            unverified_rep = timer.compute_and_verify_cache_key(
                rocm_path="/opt/rocm",
                gpu_targets="gfx1101",
                build_type="Release",
                extra_flags=[],
                hipcc_version_override="unavailable",
                which=_fake_which({"sccache": "/usr/bin/sccache"}),
            )
            cfg_unverified = timer.build_configure_command(
                repo_root=REPO_ROOT,
                build_dir=tmp_path / "b",
                generator="Unix Makefiles",
                linker_flag=None,
                cache_report=unverified_rep,
                rocm_path="/opt/rocm",
                gpu_targets="gfx1101",
                build_type="Release",
                fast_hip_build=True,
                znver5=False,
                build_tests=False,
                extra_cmake_args=[],
            )
            self.assertEqual([arg for arg in cfg_unverified if "COMPILER_LAUNCHER" in arg],
                             [f"-DCMAKE_{lang}_COMPILER_LAUNCHER=" for lang in ("C", "CXX", "HIP")])

            bld = timer.build_compile_command(
                build_dir=tmp_path / "b",
                jobs=8,
                targets=["strata", "hip_pf_cover_test", "strata"],
            )
            self.assertEqual(
                bld,
                [
                    "cmake",
                    "--build",
                    str(tmp_path / "b"),
                    "-j",
                    "8",
                    "--target",
                    "strata",
                    "hip_pf_cover_test",
                ],
            )

    def test_telemetry_parsers_ccache_delta_recompiled_binary_sizes_and_swap(self) -> None:
        # 1. ccache_delta
        delta = timer.compute_ccache_delta(
            {"tool": "ccache", "hits": 10, "misses": 5},
            {"tool": "ccache", "hits": 13, "misses": 6},
        )
        self.assertEqual(
            delta,
            {"tool": "ccache", "hits_delta": 3, "misses_delta": 1, "hit_rate_pct": 75.0},
        )
        self.assertIsNone(timer.compute_ccache_delta(None, {"hits": 1, "misses": 0}))
        zero_delta = timer.compute_ccache_delta(
            {"tool": "ccache", "hits": 5, "misses": 2},
            {"tool": "ccache", "hits": 5, "misses": 2},
        )
        self.assertEqual(zero_delta["hit_rate_pct"], None)

        # 2. object_files_recompiled (Ninja & Makefiles; ignores Linking lines)
        ninja_out = "\n".join(
            [
                "[1/4] Building CXX object engine/src/foo.cpp.o",
                "[2/4] Building HIP object engine/src/bar.cu.o",
                "[3/4] Building C object engine/src/baz.c.o",
                "[4/4] Linking CXX executable strata",
            ]
        )
        self.assertEqual(timer.count_recompiled_objects(ninja_out), 3)

        make_out = "\n".join(
            [
                "[ 33%] Building CXX object CMakeFiles/strata.dir/a.cpp.o",
                "[ 66%] Building HIP object CMakeFiles/strata.dir/b.cu.o",
                "[100%] Linking CXX executable strata",
            ]
        )
        self.assertEqual(timer.count_recompiled_objects(make_out), 2)

        # 3. target_binary_sizes_bytes & swap_used_kb
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            (tmp_path / "strata").write_bytes(b"x" * 4096)
            (tmp_path / "bin").mkdir()
            (tmp_path / "bin" / "strata-nemochonk").write_bytes(b"y" * 2048)
            sizes = timer.collect_target_binary_sizes(tmp_path, ["strata", "strata-nemochonk", "missing"])
            self.assertEqual(sizes, {"strata": 4096, "strata-nemochonk": 2048})

            fake_meminfo = tmp_path / "meminfo"
            fake_meminfo.write_text(
                "MemTotal: 32000000 kB\nSwapTotal: 1024 kB\nSwapFree: 768 kB\n",
                encoding="utf-8",
            )
            self.assertEqual(timer.read_swap_used_kb(fake_meminfo), 256)
            self.assertIsNone(timer.read_swap_used_kb(tmp_path / "nope"))

    def test_cold_vs_warm_timing_ledger_telemetry_and_build_to_board_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            build_dir = tmp_path / "build-fast"
            ledger = tmp_path / "ledger.jsonl"
            fake_meminfo = tmp_path / "meminfo"
            fake_meminfo.write_text("SwapTotal: 0 kB\nSwapFree: 0 kB\n", encoding="utf-8")

            fake_which = _fake_which(
                {
                    "ninja": "/usr/bin/ninja",
                    "mold": "/usr/bin/mold",
                    "ccache": "/usr/bin/ccache",
                }
            )
            ccache_calls = {"n": 0}

            def _mock_run(cmd, **_kwargs):
                if cmd[0] == "git":
                    return subprocess.CompletedProcess(cmd, 0, stdout="90d708a\n", stderr="")
                if cmd[0] == "/usr/bin/ccache" and "--print-stats" in cmd:
                    ccache_calls["n"] += 1
                    # Before: 10 hits / 2 misses; After: 13 hits / 3 misses -> +3h/+1m (75.0%)
                    if ccache_calls["n"] % 2 == 1:
                        out = "direct_cache_hit\t10\npreprocessed_cache_hit\t0\ncache_miss\t2\n"
                    else:
                        out = "direct_cache_hit\t13\npreprocessed_cache_hit\t0\ncache_miss\t3\n"
                    return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
                if cmd[0] == "cmake" and "--build" in cmd:
                    build_dir.mkdir(parents=True, exist_ok=True)
                    (build_dir / "strata").write_bytes(b"ELF" + b"\x00" * 1021)
                    out = (
                        "[1/3] Building CXX object a.cpp.o\n"
                        "[2/3] Building HIP object b.cu.o\n"
                        "[3/3] Linking CXX executable strata\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            parser = timer.build_arg_parser()

            # 1. Cold run -> configures + builds + writes .strata_last_build_meta.json
            args_cold = parser.parse_args(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--build-dir",
                    str(build_dir),
                    "--ledger",
                    str(ledger),
                    "--target",
                    "strata",
                    "--hipcc-version-override",
                    "HIP version: 10.2.0",
                ]
            )
            rc_cold, entry_cold = timer.run_build_loop(
                args_cold, which=fake_which, run_cmd=_mock_run, meminfo_path=fake_meminfo
            )
            self.assertEqual(rc_cold, 0)
            self.assertFalse(entry_cold["warm_build"])
            self.assertEqual(entry_cold["cache_mode"], "verified:ccache")
            self.assertEqual(entry_cold["git_commit"], "90d708a")
            self.assertEqual(entry_cold["object_files_recompiled"], 2)
            self.assertEqual(entry_cold["target_binary_sizes_bytes"], {"strata": 1024})
            self.assertEqual(
                entry_cold["ccache_delta"],
                {"tool": "ccache", "hits_delta": 3, "misses_delta": 1, "hit_rate_pct": 75.0},
            )
            self.assertEqual(entry_cold["swap_delta_kb"], 0)
            self.assertGreaterEqual(entry_cold["host_peak_rss_mib"], 0.0)

            # Verify automatic build-to-board handoff file
            meta_path = build_dir / timer.LAST_BUILD_META_FILENAME
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["git_commit"], "90d708a")
            self.assertEqual(meta["targets"], ["strata"])
            self.assertEqual(meta["target_binary_artifacts"]["strata"]["path"],"strata")
            self.assertEqual(meta["target_binary_artifacts"]["strata"]["identity"][2],1024)
            self.assertFalse(meta["warm_build"])
            self.assertLessEqual(meta["build_started_epoch"], meta["build_finished_epoch"])
            self.assertEqual(meta["object_files_recompiled"], 2)
            self.assertEqual(meta["target_binary_sizes_bytes"], {"strata": 1024})

            # Verify format_summary includes new telemetry fields
            summary = timer.format_summary(entry_cold, ledger)
            self.assertIn("recompiled=2", summary)
            self.assertIn("ccache_hit_rate=75.0%", summary)
            self.assertIn("peak_rss_mib=", summary)

            # Simulate CMake having written CMakeCache.txt on the cold run
            (build_dir / "CMakeCache.txt").write_text("# mock cache\n", encoding="utf-8")

            # 2. Warm run -> skips configure, updates .strata_last_build_meta.json with warm_build=True
            args_warm = parser.parse_args(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--build-dir",
                    str(build_dir),
                    "--ledger",
                    str(ledger),
                    "--target",
                    "strata",
                    "--hipcc-version-override",
                    "HIP version: 10.2.0",
                ]
            )
            rc_warm, entry_warm = timer.run_build_loop(
                args_warm, which=fake_which, run_cmd=_mock_run, meminfo_path=fake_meminfo
            )
            self.assertEqual(rc_warm, 0)
            self.assertTrue(entry_warm["warm_build"])
            self.assertFalse(any(cmd[0] == "cmake" and "-S" in cmd for cmd in entry_warm["commands"]))
            meta_warm = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertTrue(meta_warm["warm_build"])

            # 3. --clean-check --dry-run does NOT emit .strata_last_build_meta.json in clean-check dir
            args_cc = parser.parse_args(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--build-dir",
                    str(build_dir),
                    "--ledger",
                    str(ledger),
                    "--clean-check",
                    "--dry-run",
                    "--target",
                    "strata",
                    "--hipcc-version-override",
                    "HIP version: 10.2.0",
                ]
            )
            rc_cc, entry_cc = timer.run_build_loop(
                args_cc, which=fake_which, run_cmd=_mock_run, meminfo_path=fake_meminfo
            )
            self.assertEqual(rc_cc, 0)
            self.assertTrue(entry_cc["clean_check"])
            self.assertFalse(entry_cc["warm_build"])
            self.assertIsNone(entry_cc["last_build_meta"])
            self.assertFalse((Path(f"{build_dir}-clean-check") / timer.LAST_BUILD_META_FILENAME).exists())

            records = [
                json.loads(ln)
                for ln in ledger.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(records), 3)
            required_keys = {
                "configure_s",
                "build_s",
                "precheck_s",
                "total_s",
                "cache_mode",
                "warm_build",
                "targets",
                "git_commit",
                "ccache_stats_before",
                "ccache_stats_after",
                "ccache_delta",
                "object_files_recompiled",
                "target_binary_sizes_bytes",
                "host_peak_rss_mib",
                "swap_delta_kb",
                "last_build_meta",
            }
            for rec in records:
                self.assertTrue(required_keys.issubset(rec.keys()))

    def test_precheck_failure_stops_before_gpu_build_and_skips_handoff_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            build_dir = tmp_path / "build-fast"
            ledger = tmp_path / "ledger.jsonl"
            fake_which = _fake_which({"ninja": "/usr/bin/ninja"})

            def _fail_ctest(cmd, **_kwargs):
                if cmd and cmd[0] == "ctest":
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="host test failed")
                if cmd and cmd[0] == "git":
                    return subprocess.CompletedProcess(cmd, 0, stdout="90d708a\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            parser = timer.build_arg_parser()
            args = parser.parse_args(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--build-dir",
                    str(build_dir),
                    "--ledger",
                    str(ledger),
                    "--precheck",
                    "--no-ccache",
                ]
            )
            rc, entry = timer.run_build_loop(args, which=fake_which, run_cmd=_fail_ctest)
            self.assertEqual(rc, 1)
            self.assertEqual(entry["status"], "precheck_failed")
            self.assertIsNone(entry["last_build_meta"])
            self.assertFalse((build_dir / timer.LAST_BUILD_META_FILENAME).exists())
            self.assertFalse(any(str(build_dir) in cmd for cmd in entry["commands"]))

    def test_verify_cache_key_cli_mode(self) -> None:
        parser = timer.build_arg_parser()
        args_ok = parser.parse_args(
            [
                "--verify-cache-key",
                "--hipcc-version-override",
                "HIP version: 10.2.0",
            ]
        )
        rc_ok, rep_ok = timer.run_build_loop(
            args_ok,
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
            run_cmd=_fake_run_ok(),
        )
        self.assertEqual(rc_ok, 0)
        self.assertTrue(rep_ok["verified"])

        args_bad = parser.parse_args(
            [
                "--verify-cache-key",
                "--no-ccache",
            ]
        )
        rc_bad, rep_bad = timer.run_build_loop(
            args_bad,
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
            run_cmd=_fake_run_ok(),
        )
        self.assertEqual(rc_bad, 1)
        self.assertFalse(rep_bad["verified"])

    def test_shell_wrapper_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            build_dir = tmp_path / "sh-dry-run"
            ledger = tmp_path / "sh-ledger.jsonl"
            proc = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "FAST-BUILD-RX7800XT-LINUX.sh"),
                    "--dry-run",
                    "--precheck",
                    "--build-dir",
                    str(build_dir),
                    "--ledger",
                    str(ledger),
                    "--target",
                    "strata",
                    "--target",
                    "hip_pf_cover_test",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("[DRY-RUN]", proc.stdout)
            self.assertIn("[RX7800XT-FAST-BUILD]", proc.stdout)
            self.assertIn("recompiled=0", proc.stdout)
            self.assertIn("peak_rss_mib=", proc.stdout)
            self.assertTrue(ledger.is_file())
            rec = json.loads(ledger.read_text(encoding="utf-8").strip())
            self.assertTrue(rec["dry_run"])
            self.assertEqual(rec["targets"], ["strata", "hip_pf_cover_test"])
            self.assertEqual(rec["status"], "dry_run")


    def test_adversarial_count_recompiled_objects_ansi_cr_and_no_false_positives(self) -> None:
        ansi_make = (
            "\x1b[32m[ 33%] Building CXX object CMakeFiles/strata.dir/a.cpp.o\x1b[0m\n"
            "\x1b[32m[ 66%] Building HIP object CMakeFiles/strata.dir/b.cu.o\x1b[0m\n"
            "\x1b[32m[100%] Linking CXX executable strata\x1b[0m\n"
        )
        self.assertEqual(timer.count_recompiled_objects(ansi_make), 2)

        cr_ninja = (
            "[1/3] Building CXX object a.cpp.o\r"
            "[2/3] Building HIP object b.cu.o\r"
            "[3/3] Linking CXX executable strata\n"
        )
        self.assertEqual(timer.count_recompiled_objects(cr_ninja), 2)

        false_positives = (
            "[1/2] building cxx object lowercase_note\n"
            "warning: [1/2] Building CXX object\n"
            "[2/2] Linking CXX executable strata\n"
        )
        self.assertEqual(timer.count_recompiled_objects(false_positives), 0)

    def test_adversarial_cache_key_hip_clang_path_fgpu_rdc_and_ccache_env(self) -> None:
        rep_a = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            hip_clang_path="/opt/rocm-10.2/llvm/bin",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=[],
            hipcc_version_override="HIP version: 10.2.0",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        rep_b = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            hip_clang_path="/opt/rocm-10.3/llvm/bin",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=[],
            hipcc_version_override="HIP version: 10.2.0",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertTrue(rep_a.verified)
        self.assertTrue(rep_b.verified)
        self.assertNotEqual(rep_a.fingerprint_sha256, rep_b.fingerprint_sha256)

        rdc_rep = timer.compute_and_verify_cache_key(
            rocm_path="/opt/rocm",
            gpu_targets="gfx1101",
            build_type="Release",
            extra_flags=["-DCMAKE_HIP_FLAGS=-fgpu-rdc"],
            hipcc_version_override="HIP version: 10.2.0",
            which=_fake_which({"ccache": "/usr/bin/ccache"}),
        )
        self.assertFalse(rdc_rep.verified)
        self.assertEqual(rdc_rep.cache_mode, "disabled:unverified-key")
        self.assertIn("-fgpu-rdc", rdc_rep.reason)

        env = timer.sanitized_build_env(rep_a)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", env)
        self.assertNotIn("GPU_MAX_HW_QUEUES", env)
        self.assertNotIn("CCACHE_EXTRAFILES", env)
        self.assertEqual(env["CCACHE_COMPILERCHECK"], "content")
        self.assertIn(rep_a.fingerprint_sha256, env["CCACHE_NAMESPACE"])

    def test_adversarial_failed_build_invalidates_stale_handoff_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            build_dir = tmp_path / "build-fast"
            ledger = tmp_path / "ledger.jsonl"
            fake_which = _fake_which({"ninja": "/usr/bin/ninja"})
            should_fail = {"flag": False}

            def _mock_run(cmd, **_kwargs):
                if cmd and cmd[0] == "git":
                    return subprocess.CompletedProcess(cmd, 0, stdout="dc7cab5\n", stderr="")
                if cmd and cmd[0] == "cmake" and "--build" in cmd:
                    if should_fail["flag"]:
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="compile error")
                    build_dir.mkdir(parents=True, exist_ok=True)
                    (build_dir / "strata").write_bytes(b"ELF")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[1/1] Building CXX object a.o\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            parser = timer.build_arg_parser()
            args = parser.parse_args(
                [
                    "--repo-root", str(REPO_ROOT),
                    "--build-dir", str(build_dir),
                    "--ledger", str(ledger),
                    "--no-ccache",
                ]
            )
            rc1, _ = timer.run_build_loop(args, which=fake_which, run_cmd=_mock_run)
            self.assertEqual(rc1, 0)
            meta_path = build_dir / timer.LAST_BUILD_META_FILENAME
            self.assertTrue(meta_path.is_file())

            should_fail["flag"] = True
            rc2, entry2 = timer.run_build_loop(args, which=fake_which, run_cmd=_mock_run)
            self.assertEqual(rc2, 1)
            self.assertEqual(entry2["status"], "build_failed")
            self.assertIsNone(entry2["last_build_meta"])
            self.assertFalse(meta_path.exists())

    def test_adversarial_build_tests_toggle_triggers_reconfigure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            build_dir = tmp_path / "build-fast"
            ledger = tmp_path / "ledger.jsonl"
            fake_which = _fake_which({"ninja": "/usr/bin/ninja"})
            parser = timer.build_arg_parser()

            args1 = parser.parse_args(
                [
                    "--repo-root", str(REPO_ROOT),
                    "--build-dir", str(build_dir),
                    "--ledger", str(ledger),
                    "--no-ccache",
                    "--target", "strata",
                ]
            )
            rc1, _ = timer.run_build_loop(args1, which=fake_which, run_cmd=_fake_run_ok())
            self.assertEqual(rc1, 0)
            (build_dir / "CMakeCache.txt").write_text("# mock\n", encoding="utf-8")

            # Switching to a test target enables STRATA_BUILD_TESTS=ON and must reconfigure.
            args2 = parser.parse_args(
                [
                    "--repo-root", str(REPO_ROOT),
                    "--build-dir", str(build_dir),
                    "--ledger", str(ledger),
                    "--no-ccache",
                    "--target", "hip_pf_cover_test",
                ]
            )
            rc2, entry2 = timer.run_build_loop(args2, which=fake_which, run_cmd=_fake_run_ok())
            self.assertEqual(rc2, 0)
            self.assertTrue(any(cmd[0] == "cmake" and "-S" in cmd and "-DSTRATA_BUILD_TESTS=ON" in cmd for cmd in entry2["commands"]))

    def test_adversarial_clean_target_safety_and_spaces_in_paths(self) -> None:
        self.assertIsNotNone(timer.validate_clean_target(Path("/"), REPO_ROOT))
        self.assertIsNotNone(timer.validate_clean_target(REPO_ROOT, REPO_ROOT))
        self.assertIsNotNone(timer.validate_clean_target(REPO_ROOT.parent, REPO_ROOT))
        self.assertIsNone(timer.validate_clean_target(REPO_ROOT / "build-safe-test", REPO_ROOT))

        parser = timer.build_arg_parser()
        args_bad = parser.parse_args(
            [
                "--repo-root", str(REPO_ROOT),
                "--build-dir", str(REPO_ROOT),
                "--clean",
                "--no-ledger",
                "--no-ccache",
            ]
        )
        rc, entry = timer.run_build_loop(args_bad, which=_fake_which({}), run_cmd=_fake_run_ok())
        self.assertEqual(rc, 1)
        self.assertEqual(entry["status"], "invalid_clean_target")

        with tempfile.TemporaryDirectory() as td:
            spaced_dir = Path(td) / "build dir with spaces"
            proc = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "FAST-BUILD-RX7800XT-LINUX.sh"),
                    "--dry-run",
                    "--no-ledger",
                    "--build-dir",
                    str(spaced_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("'"+str(spaced_dir)+"'", proc.stdout)

    def test_adversarial_build_strata_linux_rocm102_guards(self) -> None:
        script = TOOLS_DIR / "BUILD-STRATA-LINUX-ROCM102.sh"
        for bad_args in (
            ["--clean", "--build-dir", "/"],
            ["--clean", "--build-dir", str(REPO_ROOT)],
            ["--jobs", "0"],
            ["--jobs", "abc"],
            ["--build-dir", "--clean"],
            ["--build-dir="],
        ):
            proc = subprocess.run(
                ["bash", str(script), "--dry-run", *bad_args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"Expected failure for {bad_args}, got 0: {proc.stdout}")

        with tempfile.TemporaryDirectory() as td:
            spaced = Path(td) / "rocm build dir"
            proc = subprocess.run(
                ["bash", str(script), "--dry-run", "--clean", "--build-dir", str(spaced)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("DAMDGPU_TARGETS=gfx1101", proc.stdout)

    def test_adversarial_cmake_presets_and_fast_incremental_guards(self) -> None:
        presets = json.loads((REPO_ROOT / "engine" / "CMakePresets.json").read_text(encoding="utf-8"))
        by_name = {p["name"]: p for p in presets["configurePresets"]}
        fast = by_name["rx7800xt-fast-incremental"]["cacheVariables"]
        self.assertEqual(fast["GPU_TARGETS"], "gfx1101")
        self.assertEqual(fast["AMDGPU_TARGETS"], "gfx1101")
        self.assertEqual(fast["CMAKE_HIP_ARCHITECTURES"], "gfx1101")

        fib = (REPO_ROOT / "engine" / "cmake" / "FastIncrementalBuild.cmake").read_text(encoding="utf-8")
        self.assertIn("ENV{HIPFLAGS}", fib)
        self.assertIn("STRATA_HIP_FAST_BUILD AND STRATA_FAST_LLD_EXECUTABLE", fib)
        self.assertIn("^[1-9][0-9]*$", fib)

if __name__ == "__main__":
    unittest.main()
