#!/usr/bin/env python3
"""Unit tests for tools/rx7800xt_single_gpu_sprint.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_single_gpu_sprint as sprint  # noqa: E402


def _sample_ab_report(*, all_gates_passed: bool = True) -> dict:
    return {
        "schema_version": "1.0.0",
        "mode": "execute",
        "summary": {
            "baseline_output_sha256": "a" * 64,
            "baseline_decode_tok_s_median": 42.5,
            "baseline_prefill_tok_s_median": 510.0,
            "all_bit_exact": all_gates_passed,
            "all_zero_ssd": True,
            "all_gates_passed": all_gates_passed,
            "arms": [
                {
                    "arm": {"name": "baseline"},
                    "decode_tok_s_median": 42.5,
                    "decode_tok_s_delta_pct": 0.0,
                    "bit_exact_ok": True,
                    "zero_ssd_ok": True,
                    "verdict": "BASELINE",
                    "gate_failures": [],
                },
                {
                    "arm": {"name": "mmvq_il_rdna3"},
                    "decode_tok_s_median": 45.2,
                    "decode_tok_s_delta_pct": 6.3529,
                    "bit_exact_ok": all_gates_passed,
                    "zero_ssd_ok": True,
                    "verdict": "PROMOTE" if all_gates_passed else "REJECT",
                    "gate_failures": [] if all_gates_passed else ["BIT_EXACT_MISMATCH"],
                },
            ],
        },
    }


class TestPresetMapping(unittest.TestCase):
    def test_sprint_preset_mapping(self) -> None:
        preset = sprint.resolve_cmake_preset("sprint")
        self.assertEqual(preset, "hip-linux-gfx1101-zen5-sprint")
        self.assertEqual(
            sprint.resolve_engine_binary(preset),
            "engine/build/hip-linux-gfx1101-zen5-sprint/strata",
        )

    def test_release_preset_mapping(self) -> None:
        preset = sprint.resolve_cmake_preset("release")
        self.assertEqual(preset, "hip-linux-gfx1101-zen5-release")
        self.assertEqual(
            sprint.resolve_engine_binary(preset),
            "engine/build/hip-linux-gfx1101-zen5-release/strata",
        )

    def test_invalid_preset_raises(self) -> None:
        with self.assertRaises(ValueError):
            sprint.resolve_cmake_preset("unknown")


class TestDryRunAndPlan(unittest.TestCase):
    def test_dry_run_default_sprint_plan_and_zero_execution(self) -> None:
        calls: List[Tuple[Tuple[str, ...], Path]] = []

        def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
            calls.append((tuple(cmd), cwd))
            return 0

        buf = io.StringIO()
        repo_root = Path("/tmp/fake_strata_repo")
        rc = sprint.main(
            ["--model", "/models/qwen.gguf", "--dry-run"],
            repo_root=repo_root,
            runner=fake_runner,
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])

        out = buf.getvalue()
        self.assertIn("[DRY-RUN]", out)
        self.assertIn("hip-linux-gfx1101-zen5-sprint", out)
        self.assertIn("python3 tools/ci_hardware_free_all.py --changed-only", out)
        self.assertIn("cmake --preset hip-linux-gfx1101-zen5-sprint -S engine", out)
        self.assertIn("cmake --build --preset hip-linux-gfx1101-zen5-sprint", out)
        self.assertIn("engine/build/hip-linux-gfx1101-zen5-sprint/strata", out)
        self.assertIn("--sprint", out)
        self.assertIn("--preset-arms sprint", out)
        self.assertIn("--out-json /tmp/rx7800xt_sprint_ab.json", out)

    def test_dry_run_release_preset_and_bench_overrides(self) -> None:
        buf = io.StringIO()
        rc = sprint.main(
            [
                "--model",
                "/models/m.mix",
                "--preset",
                "release",
                "--arms",
                "baseline,mmvq_il_rdna3",
                "--runs",
                "2",
                "--out-json",
                "/tmp/custom_ab.json",
                "--dry-run",
            ],
            repo_root=Path("/tmp/fake_strata_repo"),
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("cmake --preset hip-linux-gfx1101-zen5-release -S engine", out)
        self.assertIn("cmake --build --preset hip-linux-gfx1101-zen5-release", out)
        self.assertIn("--engine engine/build/hip-linux-gfx1101-zen5-release/strata", out)
        self.assertIn("--arms baseline,mmvq_il_rdna3", out)
        self.assertNotIn("--preset-arms", out)
        self.assertIn("--runs 2", out)
        self.assertIn("--out-json /tmp/custom_ab.json", out)

    def test_dry_run_without_model_succeeds(self) -> None:
        buf = io.StringIO()
        rc = sprint.main(
            ["--dry-run"],
            repo_root=Path("/tmp/fake_strata_repo"),
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        self.assertIn("/path/to/model.mix", buf.getvalue())

    def test_missing_model_without_skip_bench_errors(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            sprint.main([], repo_root=Path("/tmp/fake_strata_repo"))
        self.assertEqual(ctx.exception.code, 2)

    def test_invalid_runs_errors(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            sprint.main(
                ["--model", "/m.gguf", "--runs", "0", "--dry-run"],
                repo_root=Path("/tmp/fake_strata_repo"),
            )
        self.assertEqual(ctx.exception.code, 2)


class TestAutoResumeDetection(unittest.TestCase):
    def test_auto_resume_detects_existing_out_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "existing_ab.json"
            out_json.write_text("{}", encoding="utf-8")

            steps, _, meta = sprint.build_execution_plan(
                model="/models/m.gguf",
                auto_resume=True,
                out_json=str(out_json),
                repo_root=Path(tmpdir),
                python_executable="python3",
            )
            self.assertTrue(meta["auto_resumed"])
            self.assertEqual(meta["resume_path"], str(out_json))
            bench_step = [s for s in steps if s.stage_id == "bench"][0]
            self.assertIn("--resume", bench_step.command)
            idx = bench_step.command.index("--resume")
            self.assertEqual(bench_step.command[idx + 1], str(out_json))

    def test_auto_resume_skips_when_out_json_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_json = Path(tmpdir) / "does_not_exist.json"
            steps, _, meta = sprint.build_execution_plan(
                model="/models/m.gguf",
                auto_resume=True,
                out_json=str(missing_json),
                repo_root=Path(tmpdir),
                python_executable="python3",
            )
            self.assertFalse(meta["auto_resumed"])
            self.assertIsNone(meta["resume_path"])
            bench_step = [s for s in steps if s.stage_id == "bench"][0]
            self.assertNotIn("--resume", bench_step.command)

    def test_explicit_resume_overrides_auto_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "existing_ab.json"
            out_json.write_text("{}", encoding="utf-8")
            explicit = str(Path(tmpdir) / "custom_resume.json")

            steps, _, meta = sprint.build_execution_plan(
                model="/models/m.gguf",
                resume=explicit,
                auto_resume=True,
                out_json=str(out_json),
                repo_root=Path(tmpdir),
                python_executable="python3",
            )
            self.assertFalse(meta["auto_resumed"])
            self.assertEqual(meta["resume_path"], explicit)
            bench_step = [s for s in steps if s.stage_id == "bench"][0]
            idx = bench_step.command.index("--resume")
            self.assertEqual(bench_step.command[idx + 1], explicit)


class TestSkipFlags(unittest.TestCase):
    def test_skip_ci(self) -> None:
        steps, skipped, _ = sprint.build_execution_plan(
            model="/models/m.gguf",
            skip_ci=True,
            repo_root=Path("/tmp/fake_repo"),
            python_executable="python3",
        )
        self.assertEqual(skipped, ["ci"])
        self.assertEqual([s.stage_id for s in steps], ["build_configure", "build_compile", "bench"])

    def test_skip_build(self) -> None:
        steps, skipped, _ = sprint.build_execution_plan(
            model="/models/m.gguf",
            skip_build=True,
            repo_root=Path("/tmp/fake_repo"),
            python_executable="python3",
        )
        self.assertEqual(skipped, ["build_configure", "build_compile"])
        self.assertEqual([s.stage_id for s in steps], ["ci", "bench"])

    def test_skip_bench_allows_omitting_model(self) -> None:
        calls: List[Tuple[str, ...]] = []

        def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
            calls.append(tuple(cmd))
            return 0

        buf = io.StringIO()
        rc = sprint.main(
            ["--skip-bench"],
            repo_root=Path("/tmp/fake_repo"),
            runner=fake_runner,
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        self.assertIn("SKIPPED", buf.getvalue())

    def test_skip_all_stages(self) -> None:
        calls: List[Tuple[str, ...]] = []

        def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
            calls.append(tuple(cmd))
            return 0

        buf = io.StringIO()
        rc = sprint.main(
            ["--skip-ci", "--skip-build", "--skip-bench"],
            repo_root=Path("/tmp/fake_repo"),
            runner=fake_runner,
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])


class TestEndToEndMockedExecution(unittest.TestCase):
    def test_end_to_end_success_and_summary_verdict_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            out_json = repo_root / "ab_out.json"
            recorded: List[Tuple[Tuple[str, ...], Path]] = []

            def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
                recorded.append((tuple(cmd), cwd))
                if "tools/bench_rx7800xt_upstream_optin_ab.py" in cmd:
                    out_json.write_text(
                        json.dumps(_sample_ab_report(all_gates_passed=True)),
                        encoding="utf-8",
                    )
                return 0

            buf = io.StringIO()
            rc = sprint.main(
                [
                    "--model",
                    "/models/qwen.gguf",
                    "--preset",
                    "sprint",
                    "--preset-arms",
                    "r47",
                    "--out-json",
                    str(out_json),
                ],
                repo_root=repo_root,
                runner=fake_runner,
                python_executable="python3",
                out_stream=buf,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded), 4)
            # Verify exact working directories
            self.assertEqual(recorded[0][1], repo_root.resolve())
            self.assertEqual(recorded[1][1], repo_root.resolve())
            self.assertEqual(recorded[2][1], repo_root.resolve() / "engine")
            self.assertEqual(recorded[3][1], repo_root.resolve())
            # Verify preset-arms passed through
            self.assertIn("--preset-arms", recorded[3][0])
            self.assertIn("r47", recorded[3][0])

            out = buf.getvalue()
            self.assertIn("Stage 4: RX 7800 XT Single-GPU Sprint Summary", out)
            self.assertIn("Total wall time", out)
            self.assertIn("A/B Verdict Table:", out)
            self.assertIn("mmvq_il_rdna3", out)
            self.assertIn("PROMOTE", out)
            self.assertIn("+6.35%", out)

    def test_nonzero_exit_in_ci_stops_pipeline_and_propagates(self) -> None:
        calls: List[Tuple[str, ...]] = []

        def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
            calls.append(tuple(cmd))
            return 3

        buf = io.StringIO()
        rc = sprint.main(
            ["--model", "/models/qwen.gguf"],
            repo_root=Path("/tmp/fake_repo"),
            runner=fake_runner,
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 3)
        self.assertEqual(len(calls), 1)
        out = buf.getvalue()
        self.assertIn("FAIL", out)
        self.assertIn("Stage 4: RX 7800 XT Single-GPU Sprint Summary", out)

    def test_nonzero_exit_in_build_stops_before_bench(self) -> None:
        calls: List[Tuple[str, ...]] = []

        def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
            calls.append(tuple(cmd))
            if cmd[:2] == ("cmake", "--build"):
                return 4
            return 0

        buf = io.StringIO()
        rc = sprint.main(
            ["--model", "/models/qwen.gguf"],
            repo_root=Path("/tmp/fake_repo"),
            runner=fake_runner,
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 4)
        self.assertEqual(len(calls), 3)
        self.assertIn("FAIL", buf.getvalue())

    def test_nonzero_exit_in_bench_still_prints_verdict_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            out_json = repo_root / "ab_fail.json"

            def fake_runner(cmd: Sequence[str], cwd: Path) -> int:
                if "tools/bench_rx7800xt_upstream_optin_ab.py" in cmd:
                    out_json.write_text(
                        json.dumps(_sample_ab_report(all_gates_passed=False)),
                        encoding="utf-8",
                    )
                    return 1
                return 0

            buf = io.StringIO()
            rc = sprint.main(
                [
                    "--model",
                    "/models/qwen.gguf",
                    "--skip-ci",
                    "--skip-build",
                    "--out-json",
                    str(out_json),
                ],
                repo_root=repo_root,
                runner=fake_runner,
                python_executable="python3",
                out_stream=buf,
            )
            self.assertEqual(rc, 1)
            out = buf.getvalue()
            self.assertIn("REJECT", out)
            self.assertIn("BIT_EXACT_MISMATCH", out)



class TestBaselineCacheAndSharedHelpers(unittest.TestCase):
    def test_baseline_cache_and_screen_min_gain_forwarded_to_bench(self) -> None:
        buf = io.StringIO()
        rc = sprint.main(
            [
                "--model", "/models/qwen.gguf",
                "--baseline-cache", "/tmp/rx7800xt_base_cache.json",
                "--screen-min-gain-pct", "0.25",
                "--dry-run",
            ],
            repo_root=Path("/tmp/fake_strata_repo"),
            python_executable="python3",
            out_stream=buf,
        )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Baseline Cache: /tmp/rx7800xt_base_cache.json", out)
        self.assertIn("--baseline-cache /tmp/rx7800xt_base_cache.json", out)
        self.assertIn("--screen-min-gain-pct 0.25", out)

    def test_shared_verdict_table_helper_imported_from_bench(self) -> None:
        import bench_rx7800xt_upstream_optin_ab as bench

        self.assertIs(sprint._format_ab_verdict_table, bench.format_ab_verdict_table)
        self.assertIs(sprint.load_ab_report, bench.load_json_dict)

if __name__ == "__main__":
    unittest.main()
