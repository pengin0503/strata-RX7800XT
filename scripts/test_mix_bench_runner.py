"""Host-only runner checks, with a stand-in for mix_main.cpp's one-row logits dump."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import bench_mix_lora as bench


class MixRunner(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.exe = self.root / "strata-mix"
        self.exe.write_text(f"#!{sys.executable}\n" + r"""
import os, struct, sys
from pathlib import Path
argv = sys.argv
mode = os.getenv("FAKE_CASE", "") if "--lora" in argv else ""
print("PRE-LOAD VRAM: used=1080 MiB")
if mode != "no_vram":
    print("POST-INIT VRAM: used=13500 MiB")
print("Decode  : 64 toks (63 steps) in 500.0 ms (7.94 ms/tok, 126.00 tok/s)")
if mode != "no_swap_evidence":
    print("0-SSD   : pswpin_delta=0, pswpout_delta=" + ("1" if mode == "swap" else "0"))
if "--dump-logits" in argv:
    path = Path(argv[argv.index("--dump-logits") + 1])
    if mode == "require_memfd":
        assert str(path).startswith("/proc/self/fd/") and "memfd:" in os.readlink(path)
    if mode != "missing":
        path.write_bytes(b"bad" if mode == "short" else struct.pack("<2f", 2., 1.))
sys.exit(17 if mode == "fail" else 0)
""")
        self.exe.chmod(0o755)
        self.cases = bench.build_case_list(["test=adapter.gguf"])

    def suite(self, mode, **kwargs):
        return bench.run_benchmark_suite(
            self.cases, binary_path=str(self.exe), model_path="model.mix",
            base_env={"FAKE_CASE": mode, "STRATA_API_KEY": "do-not-publish"}, **kwargs,
        )

    def test_stale_partial_or_failed_dump_never_published_or_reused(self):
        for mode in ("missing", "short", "fail", ""):
            with self.subTest(mode=mode):
                old = self.root / "test.logits.bin"
                old.write_bytes(struct.pack("<2f", 10., -10.))
                report = self.suite(mode, logits_dir=str(self.root))
                case = report["cases"][1]
                if mode:
                    self.assertTrue(case["error"])
                    self.assertIsNone(case["logits_comparison"])
                    self.assertEqual(old.read_bytes(), struct.pack("<2f", 10., -10.))
                else:
                    self.assertIsNone(case["error"])
                    self.assertEqual(case["logits_comparison"]["kld"], 0.)
                    self.assertEqual(old.read_bytes(), struct.pack("<2f", 2., 1.))
                self.assertNotIn("do-not-publish", json.dumps(report))
                self.assertFalse(any(p.is_dir() for p in self.root.iterdir()))

    @unittest.skipUnless(hasattr(os, "memfd_create") and Path("/proc/self/fd").is_dir(), "Linux memfd")
    def test_default_keeps_logits_in_memory(self):
        case = self.suite("require_memfd")["cases"][1]
        self.assertEqual(case["returncode"], 0, case["error"])
        self.assertEqual(case["logits_comparison"]["kld"], 0.)

    def test_sandbox_fallback_and_sweep_failure(self):
        with patch.object(os, "memfd_create", side_effect=OSError, create=True):
            case = self.suite("")["cases"][1]
            self.assertEqual(case["logits_comparison"]["kld"], 0.)
        with patch.dict(os.environ, FAKE_CASE="swap"), redirect_stdout(io.StringIO()) as output:
            rc = bench.main(["--binary", str(self.exe), "--case", "test=adapter.gguf",
                             "--sweep-scales", "0.5,1.0", "--json"])
        payload = json.loads(output.getvalue())
        self.assertNotEqual(rc, 0)
        self.assertIn("swap", payload["errors"][0])
        self.assertNotIn("pareto_sweep", payload)

    def test_inherited_environment_and_profile_cannot_bypass_hardware_settings(self):
        case = bench.BenchCase("test", extra_env=(("GPU_MAX_HW_QUEUES", "8"),
                                                 ("STRATA_MIX_PREFILL_CHUNK", "99999")))
        plan = bench.build_bench_command(
            case, binary_path=str(self.exe), model_path="model.mix",
            base_env={"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "STRATA_DRIVE_TEMP": "/tmp/spill"},
        )
        for key in ("GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION", "STRATA_DRIVE_TEMP"):
            self.assertNotIn(key, plan.env)
            self.assertIn(key, plan.unset_env)
        self.assertEqual(int(plan.env["STRATA_MIX_PREFILL_CHUNK"]), plan.budget.prefill_chunk)

    def test_prompt_accepts_ids_or_file_and_rejects_text_before_build(self):
        ids = self.root / "ids.txt"
        ids.write_text("11,22")
        for prompt, expected in (("11, 22", ["--ids", "11,22"]), (str(ids), ["--ids-file", str(ids)])):
            plan = bench.build_bench_command(
                self.cases[0], binary_path=str(self.exe), model_path="model.mix", prompt=prompt
            )
            pos = plan.argv.index(expected[0])
            self.assertEqual(plan.argv[pos:pos + 2], expected)
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.suite("", prompt="こんにちは", dry_run=True)
        with patch.object(bench.subprocess, "run") as run, redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit) as exit_code:
            bench.main(["--auto-tune-super-lora", "--prompt", "こんにちは"])
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("token IDs", err.getvalue())
        run.assert_not_called()

    def test_large_uniform_logits_shift_is_distribution_invariant(self):
        self.assertAlmostEqual(bench.compute_logits_kld([1.e30] * 3, [0.] * 3).kld, 0.)

    def test_autotune_requires_all_results_and_no_swap(self):
        run = subprocess.run

        def no_build(argv, **kwargs):
            if "build-super-lora" in argv:
                return subprocess.CompletedProcess(argv, 0)
            self.assertEqual(argv[0], str(self.exe))
            return run(argv, **kwargs)

        for mode in ("missing", "fail", "no_vram", "swap", "no_swap_evidence", ""):
            with self.subTest(mode=mode), patch.dict(os.environ, FAKE_CASE=mode), \
                    patch.object(bench.subprocess, "run", side_effect=no_build), redirect_stdout(io.StringIO()) as output:
                rc = bench.main(["--auto-tune-super-lora", "--binary", str(self.exe), "--json"])
                payload = json.loads(output.getvalue())
                if mode:
                    self.assertNotEqual(rc, 0)
                    self.assertTrue(payload["errors"])
                    self.assertNotIn("pareto", payload)
                else:
                    self.assertEqual(rc, 0)
                    self.assertTrue(payload["pareto"]["winner"])


if __name__ == "__main__":
    unittest.main()
