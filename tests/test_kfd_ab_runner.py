import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools/RUN-KFD-2GPU-AB-LINUX.sh"
BENCH = REPO_ROOT / "tools/kfd_unified_bench.py"


class TestKfdAbRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata kfd test ")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.models = self.work / "custom models"
        self.native_build = self.work / "native build"
        self.hsaco_build = self.work / "offline build"
        self.reports = self.work / "benchmark reports"
        self.env = {
            **os.environ,
            "STRATA_GLIMMER_MODEL_DIR": str(self.models),
            "STRATA_KFD_BUILD_DIR": str(self.native_build),
            "STRATA_KFD_HSACO_BUILD_DIR": str(self.hsaco_build),
        }

    def run_wrapper(self, *args):
        return subprocess.run(
            ["bash", str(RUNNER), "--out-dir", str(self.reports), *args],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def check_option(self, command, flag, value):
        self.assertIn(flag, command)
        self.assertEqual(command[command.index(flag) + 1], str(value))

    def test_dry_runs_forward_every_suite_to_the_unified_bench_cli(self):
        iq3s = self.models / "KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf"
        q4km = self.models / "KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf"
        df2_q4 = self.models / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        df2_q8 = self.models / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        q4km_pair = [
            (iq3s, df2_q4, "off", "q4km_2gpu_vs_iq3s_1gpu_base.json"),
            (q4km, df2_q4, "cuda", "q4km_2gpu_vs_iq3s_1gpu_cand.json"),
        ]
        df2_pair = [
            (q4km, df2_q4, "cuda", "df2_q8_vs_q4k_q4km_2gpu_base.json"),
            (q4km, df2_q8, "cuda", "df2_q8_vs_q4k_q4km_2gpu_cand.json"),
        ]
        serve = [(q4km, df2_q4, "auto", "serve_prefix_reuse.json")]
        suites = {
            "q4km-vs-iq3s": q4km_pair,
            "quick-ab": [
                (iq3s, df2_q4, "off", "iq3s_2gpu_vs_1gpu_base.json"),
                (iq3s, df2_q4, "cuda", "iq3s_2gpu_vs_1gpu_cand.json"),
            ],
            "df2-q8-vs-q4": df2_pair,
            "serve-bench": serve,
            "full": q4km_pair + df2_pair + serve,
        }
        # Compare mode parses the actual CLI arguments and returns without touching hardware.
        fixture = self.work / "synthetic report.json"
        fixture.write_text("{}\n", encoding="utf-8")
        for mode, expected in suites.items():
            with self.subTest(mode=mode):
                wrap = ["--include-wrap"] if mode == "full" else []
                result = self.run_wrapper(
                    "--mode", mode, "--dry-run", "--skip-build", "--isolated",
                    "--variant", "prefill128", "--ctx", "8192", *wrap,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                commands = [shlex.split(line[2:]) for line in result.stdout.splitlines() if line.startswith("+ ")]
                bench_commands = [cmd for cmd in commands if "--compare-ab" not in cmd]
                self.assertEqual(len(bench_commands), len(expected))
                for command, (model, draft, gpu2, report) in zip(bench_commands, expected):
                    self.assertEqual(command[:2], ["python3", str(BENCH)])
                    parsed = subprocess.run(
                        [sys.executable, *command[1:], "--compare-ab", str(fixture), str(fixture)],
                        cwd=self.work, capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(parsed.returncode, 0, parsed.stderr)
                    self.check_option(command, "--binary", self.native_build / "strata-glimmer-kfd")
                    self.check_option(command, "--hsaco-dir", self.hsaco_build / "hsaco")
                    self.check_option(command, "--model", model)
                    self.check_option(command, "--draft-model", draft)
                    self.check_option(command, "--gpu2", gpu2)
                    self.check_option(command, "--ctx", 8192)
                    self.check_option(command, "--variant", "prefill128")
                    self.check_option(command, "--output", self.reports / report)
                    self.assertIn("--isolated", command)
                    self.assertEqual("--include-wrap" in command, bool(wrap))
                    self.assertEqual("--serve-bench" in command, report == "serve_prefix_reuse.json")
                compare_commands = [cmd for cmd in commands if "--compare-ab" in cmd]
                self.assertEqual(len(compare_commands), len(expected) // 2)
                for compare, base, cand in zip(compare_commands, expected[::2], expected[1::2]):
                    diff = base[3].removesuffix("_base.json") + "_ab_diff.md"
                    self.assertEqual(compare, [
                        "python3", str(BENCH), "--compare-ab", str(self.reports / base[3]),
                        str(self.reports / cand[3]), "|", "tee", str(self.reports / diff),
                    ])
                self.assertFalse(self.reports.exists())

    def test_unsupported_options_are_rejected_before_building(self):
        for flag, value, explanation in [
            ("--max-tokens", "256", "fixed"),
            ("--port", "18088", "automatically"),
        ]:
            with self.subTest(flag=flag):
                result = self.run_wrapper("--dry-run", flag, value)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(flag, result.stderr)
                self.assertIn(explanation, result.stderr)
                self.assertNotIn("+ cmake", result.stdout)
                self.assertFalse(self.reports.exists())

    def test_cached_native_build_is_reconfigured_for_cuda_ab(self):
        for directory in (self.native_build, self.hsaco_build):
            directory.mkdir()
            (directory / "CMakeCache.txt").touch()
        result = self.run_wrapper("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [shlex.split(line[2:]) for line in result.stdout.splitlines() if line.startswith("+ cmake ")]
        self.assertEqual(len(commands), 4)
        for configure, build, directory, target, cuda in [
            (commands[0], commands[2], self.hsaco_build, "glimmer_hsaco_offline", "OFF"),
            (commands[1], commands[3], self.native_build, "strata-glimmer-kfd", "ON"),
        ]:
            self.check_option(configure, "-S", REPO_ROOT / "engine/src/kfd_native")
            self.check_option(configure, "-B", directory)
            self.assertIn(f"-DSTRATA_KFD_ENABLE_CUDA_SM86={cuda}", configure)
            self.assertNotIn("-G", configure)
            self.check_option(build, "--build", directory)
            self.check_option(build, "--target", target)
        self.assertFalse(self.reports.exists())

    def test_shared_middle_uses_only_the_previous_arm_report(self):
        proc = self.run_wrapper("--mode", "full", "--share-middle", "--dry-run", "--skip-build")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cmds = [shlex.split(line[2:]) for line in proc.stdout.splitlines() if line.startswith("+ ")]
        suites = [c for c in cmds if "--compare-ab" not in c]
        diffs = [c for c in cmds if "--compare-ab" in c]
        self.assertEqual(len(suites), 4)
        self.assertEqual(len(diffs), 2)
        self.assertEqual(diffs[0][4], diffs[1][3])  # first candidate is second baseline

    def test_invalid_campaigns_do_not_build(self):
        for args in (("--ctx", "0"), ("--variant", "bogus"), ("--share-middle",)):
            proc = self.run_wrapper(*args)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("+ cmake", proc.stdout)
        self.install_hardware_stub()
        missing = self.models / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        missing.unlink()
        proc = self.run_wrapper("--mode", "full")
        self.assertIn(str(missing), proc.stderr)
        self.assertNotIn("+ cmake", proc.stdout)
        self.assertNotIn("Baseline ===", proc.stdout)

    def test_alias_build_directories_and_job_limits(self):
        self.env["CMAKE_BUILD_PARALLEL_LEVEL"] = "2"
        proc = self.run_wrapper("--dry-run")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.count("-j2"), 2)
        self.env["STRATA_KFD_HSACO_BUILD_DIR"] = str(self.native_build / ".." / self.native_build.name)
        proc = self.run_wrapper("--dry-run")
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("+ cmake", proc.stdout)

    def install_hardware_stub(self):
        # The real wrapper runs, and the real comparator consumes reports from the stub.
        for name in ("KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf",
                     "KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf",
                     "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                     "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"):
            path = self.models / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        bin_dir = self.work / "bin"
        bin_dir.mkdir()
        python_stub = bin_dir / "python3"
        python_stub.write_text(
            """#!/usr/bin/env bash
set -eu
if [[ "$2" == --compare-ab ]]; then
  exec "$STRATA_TEST_PYTHON" "$@"
fi
if [[ -v GPU_MAX_HW_QUEUES || -v HSA_OVERRIDE_GFX_VERSION || -v STRATA_DRIVE_TEMP ]]; then
  exit 8
fi
while [[ $# -gt 0 ]]; do
  if [[ "$1" == --output ]]; then
    if [[ "$2" == *_cand.json && "${STRATA_TEST_FAIL_CAND:-0}" == 1 ]]; then
      exit 9
    fi
    printf '%s\\n' '{"variant": "synthetic"}' > "$2"
    exit 0
  fi
  shift
done
exit 10
""",
            encoding="utf-8",
        )
        python_stub.chmod(0o700)
        self.env.update({
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "STRATA_TEST_PYTHON": sys.executable,
            "GPU_MAX_HW_QUEUES": "5",
            "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
            "STRATA_DRIVE_TEMP": str(self.work / "scratch"),
        })

    def test_successful_pair_keeps_json_and_writes_markdown_diff(self):
        self.install_hardware_stub()
        result = self.run_wrapper("--mode", "quick-ab", "--skip-build")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.reports / "iq3s_2gpu_vs_1gpu_base.json").is_file())
        self.assertTrue((self.reports / "iq3s_2gpu_vs_1gpu_cand.json").is_file())
        diff = (self.reports / "iq3s_2gpu_vs_1gpu_ab_diff.md").read_text(encoding="utf-8")
        self.assertIn("KFD A/B Summary", diff)

    def test_failed_candidate_does_not_compare_with_an_older_report(self):
        self.install_hardware_stub()
        self.env["STRATA_TEST_FAIL_CAND"] = "1"
        self.reports.mkdir()
        old_candidate = self.reports / "iq3s_2gpu_vs_1gpu_cand.json"
        old_candidate.write_text("{}\n", encoding="utf-8")
        result = self.run_wrapper("--mode", "quick-ab", "--skip-build")
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        self.assertFalse((self.reports / "iq3s_2gpu_vs_1gpu_ab_diff.md").exists())


if __name__ == "__main__":
    unittest.main()
