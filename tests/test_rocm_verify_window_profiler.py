"""Hardware-free unit tests for tools/rocm_verify_window_profiler.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import rocm_verify_window_profiler as profiler  # noqa: E402


class TestRocmVerifyWindowProfiler(unittest.TestCase):
    """CI-safe tests covering --print-cmd, --parse-csv, and --scratch-csv."""

    def test_print_cmd_outputs_valid_rocprofv3_invocation(self) -> None:
        """--print-cmd emits rocprofv3 with --scratch-memory-trace, --stats, and cap check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                mock.patch.dict(
                    "os.environ",
                    {"STRATA_HIP_SAFE_CAP_MIB": "15872"},
                    clear=True,
                ),
                redirect_stdout(stdout_buf),
                redirect_stderr(stderr_buf),
            ):
                rc = profiler.main(
                    [
                        "--print-cmd",
                        "--display-mode",
                        "headless",
                        "--out-dir",
                        tmpdir,
                        "--command",
                        "./build/strata_bench --verify-rounds 10",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            out = stdout_buf.getvalue().strip()
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15872", out)
            self.assertIn("rocprofv3", out)
            self.assertIn("--kernel-trace", out)
            self.assertIn("--hip-trace", out)
            self.assertIn("--scratch-memory-trace", out)
            self.assertIn("--stats", out)
            self.assertIn("--output-format csv pftrace", out)
            self.assertIn(tmpdir, out)
            self.assertIn("-- ./build/strata_bench --verify-rounds 10", out)

    def test_hip_safe_cap_checks_headless_and_display_limits(self) -> None:
        """STRATA_HIP_SAFE_CAP_MIB validates headless (15872) and display (15360) caps."""
        headless_ok = profiler.check_hip_safe_cap(
            mode="headless", env={"STRATA_HIP_SAFE_CAP_MIB": "15872"}
        )
        self.assertTrue(headless_ok.ok)
        self.assertEqual(headless_ok.effective_mib, 15872)

        display_ok = profiler.check_hip_safe_cap(
            mode="display", env={"STRATA_HIP_SAFE_CAP_MIB": "15360"}
        )
        self.assertTrue(display_ok.ok)
        self.assertEqual(display_ok.effective_mib, 15360)

        display_over = profiler.check_hip_safe_cap(
            mode="display", env={"STRATA_HIP_SAFE_CAP_MIB": "15872"}
        )
        self.assertFalse(display_over.ok)
        self.assertIsNotNone(display_over.warning)

    def test_parse_csv_buckets_and_json_output(self) -> None:
        """--parse-csv buckets GDN/QSA/MoE/lm_head_LoRA/MTP/Other and sums to 100%."""
        csv_content = "\n".join(
            [
                "Name,Calls,TotalDurationNs",
                "gdn_chunk_delta_kernel,30,30000000",
                "qsa_flash_attn_decode_kernel,10,20000000",
                "fused_moe_down_proj_kernel,40,35000000",
                "lm_head_lora_proj_b_kernel,10,10000000",
                "mtp_verify_draft_kernel,10,20000000",
                "rmsnorm_misc_kernel,20,5000000",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "run_kernel_stats.csv"
            csv_path.write_text(csv_content, encoding="utf-8")

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = profiler.main(
                    [
                        "--parse-csv",
                        str(csv_path),
                        "--rounds",
                        "10",
                        "--json",
                    ]
                )

            self.assertEqual(rc, 0)
            data = json.loads(stdout_buf.getvalue())
            self.assertEqual(data["rounds"], 10)
            self.assertAlmostEqual(data["total_ms_per_round"], 12.0, places=4)
            self.assertAlmostEqual(data["buckets"]["GDN"]["ms_per_round"], 3.0, places=4)
            self.assertAlmostEqual(data["buckets"]["QSA"]["ms_per_round"], 2.0, places=4)
            self.assertAlmostEqual(data["buckets"]["MoE"]["ms_per_round"], 3.5, places=4)
            self.assertAlmostEqual(data["buckets"]["lm_head_LoRA"]["ms_per_round"], 1.0, places=4)
            self.assertAlmostEqual(data["buckets"]["MTP"]["ms_per_round"], 2.0, places=4)
            self.assertAlmostEqual(data["buckets"]["Other"]["ms_per_round"], 0.5, places=4)
            self.assertTrue(data["mtp_pass"])

            pct_sum = sum(b["pct_of_round"] for b in data["buckets"].values())
            self.assertAlmostEqual(pct_sum, 100.0, places=2)

            md = profiler.format_markdown_report(data)
            self.assertIn("| Bucket | ms/round | % of round | Calls |", md)
            self.assertIn("11.86–12.01 ms/round", md)

    def test_scratch_csv_pass_and_fail(self) -> None:
        """--scratch-csv passes on 0 rows and fails on non-zero allocation."""
        kernel_csv_content = "KernelName,Calls,DurationNs\ngdn_state_vec2,1,1000000\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kcsv = tmp / "k_kernel_stats.csv"
            kcsv.write_text(kernel_csv_content, encoding="utf-8")

            clean_scratch = tmp / "clean_scratch_memory_trace.csv"
            clean_scratch.write_text("Operation,AllocationSize\n", encoding="utf-8")
            report_pass = profiler.parse_kernel_stats_csv(
                kcsv, rounds=1, scratch_csv=clean_scratch
            )
            self.assertIs(report_pass["scratch_spill_pass"], True)
            self.assertEqual(report_pass["scratch_total_bytes"], 0)

            spilled_scratch = tmp / "spilled_scratch_memory_trace.csv"
            spilled_scratch.write_text(
                "Operation,AllocationSize\nALLOC,65536\n", encoding="utf-8"
            )
            report_fail = profiler.parse_kernel_stats_csv(
                kcsv, rounds=1, scratch_csv=spilled_scratch
            )
            self.assertIs(report_fail["scratch_spill_pass"], False)
            self.assertEqual(report_fail["scratch_total_bytes"], 65536)

    def test_exact_totals_and_ranked_kernel_hotspots(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "stats.csv"
            path.write_text("Name,Calls,DurationNs\nother,2,9007199254740993\n"
                            "gdn_x,1,100\ngdn_x,3,200\n", encoding="utf-8")
            report = profiler.parse_kernel_stats_csv(path)
            self.assertEqual(report["total_ns"], 9007199254741293)
            self.assertEqual(report["top_kernels"][1]["name"], "gdn_x")
            self.assertEqual(report["top_kernels"][1]["calls"], 4)
            self.assertEqual(report["top_kernels"][1]["total_ns"], 300)
            self.assertEqual(report["unique_kernels"], 2)
            self.assertIn("aggregate", report["timing_semantics"])

    def test_bad_or_empty_data_cannot_look_like_fast_result(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "stats.csv"
            for csv_data in ("Name,Calls,DurationNs\n", "Name,Calls,DurationNs\nx,1,nan\n",
                             "Name,Calls,DurationNs\nx,1,-4\n", "Name,Calls,DurationNs\nx,2\n",
                             "Name,Calls,DurationNs,Duration Ns\nx,1,2,3\n",
                             "Name,Calls,AverageDurationNs\nx,1,2\n",
                             "Name,Calls,DurationNs\nx,0,9\n", "Name,Calls,DurationNs\nx,1,0\n",
                             "Name,Calls,DurationNs\nx,1,1_2\n"):
                path.write_text(csv_data, encoding="utf-8")
                with self.subTest(csv_data=csv_data), self.assertRaises(ValueError):
                    profiler.parse_kernel_stats_csv(path)

    def test_scratch_missing_or_invalid_is_not_zero_spill(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scratch.csv"
            for csv_data in ("", "Operation,Size\nALLOC,nan\n", "Operation,Size\nALLOC,-1\n",
                             "Operation\nALLOC\n", "Operation,Size\nALLOC,\n", "Operation,Size\nFREE\n", "Operation,Size\n,0\n"):
                path.write_text(csv_data, encoding="utf-8")
                with self.subTest(csv_data=csv_data):
                    try:
                        report = profiler.parse_scratch_csv(path)
                    except ValueError:
                        continue
                    self.assertFalse(report.spill_pass)

    def test_elapsed_time_not_implied_by_sum_of_overlapping_kernels(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "stats.csv"
            path.write_text("Name,Calls,DurationUs\nnew_attention,2,0.125\n", encoding="utf-8")
            report = profiler.parse_kernel_stats_csv(path)
            self.assertEqual(report["total_ns"], 125)
            self.assertIn("not wall", report["timing_semantics"])
            self.assertIn("not wall", profiler.format_markdown_report(report))

    def test_run_never_uses_stale_or_unpaired_rocprof_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stale = root / "prior_kernel_stats.csv"
            stale.write_text("Name,Calls,TotalDurationNs\nold,1,100\n", encoding="utf-8")
            (root / "prior_scratch_memory_trace.csv").write_text("Operation,AllocationSize\n", encoding="utf-8")
            args = ["--run", "--out-dir", td, "--command", "./probe", "--json"]
            with mock.patch.object(profiler.subprocess, "run", return_value=mock.Mock(returncode=0)), redirect_stderr(io.StringIO()):
                self.assertNotEqual(profiler.main(args), 0)
            def launch(argv, **kw):
                directory=Path(argv[argv.index("--output-directory")+1])
                self.assertNotEqual(directory,root)
                (directory / "new_kernel_stats.csv").write_text("Name,Calls,TotalDurationNs\nlatest,1,200\n", encoding="utf-8")
                return mock.Mock(returncode=0)
            out = io.StringIO()
            with mock.patch.object(profiler.subprocess, "run", side_effect=launch), redirect_stdout(out):
                self.assertEqual(profiler.main(args), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["total_ns"],200)
            self.assertIsNone(report["scratch_spill_pass"])
            self.assertEqual(len(list(root.glob("run-*"))),2)
            self.assertIn("not a wall-clock",report["win11_anchor"]["comparison_scope"])


if __name__ == "__main__":
    unittest.main()
