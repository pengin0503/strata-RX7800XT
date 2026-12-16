#!/usr/bin/env python3
"""Unit tests for r20_roofline_counter_inverter.py (Lane 09)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

# Ensure sibling import works whether invoked from repo root or tools/
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import r20_roofline_counter_inverter as inv


class TestCalibrationGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = inv.CalibrationSpec(
            agent="gfx1101",
            clock_profile="high",
            emp_dram_bw_gbs=540.0,
            emp_mall_bw_gbs=2200.0,
            emp_fp16_tflops=58.0,
            launch_overhead_us=3.5,
        )

    def test_exact_match_passes(self) -> None:
        warnings = inv.validate_calibration_match(self.cal, "gfx1101", "high")
        self.assertEqual(warnings, [])

    def test_case_insensitive_match_passes(self) -> None:
        warnings = inv.validate_calibration_match(self.cal, "GFX1101", "HIGH")
        self.assertEqual(warnings, [])

    def test_agent_mismatch_raises(self) -> None:
        with self.assertRaises(inv.CalibrationMismatchError) as ctx:
            inv.validate_calibration_match(self.cal, "gfx1100", "high")
        self.assertIn("GPU agent mismatch", str(ctx.exception))

    def test_clock_profile_mismatch_raises(self) -> None:
        with self.assertRaises(inv.CalibrationMismatchError) as ctx:
            inv.validate_calibration_match(self.cal, "gfx1101", "auto")
        self.assertIn("clock_profile mismatch", str(ctx.exception))

    def test_missing_metadata_raises(self) -> None:
        with self.assertRaises(inv.CalibrationMismatchError):
            inv.validate_calibration_match(self.cal, "", "high")
        with self.assertRaises(inv.CalibrationMismatchError):
            inv.validate_calibration_match(self.cal, "gfx1101", "")

    def test_allow_mismatch_returns_warnings(self) -> None:
        warnings = inv.validate_calibration_match(
            self.cal, "gfx1100", "auto", allow_mismatch=True
        )
        self.assertEqual(len(warnings), 2)


class TestRooflineClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = inv.CalibrationSpec(
            agent="gfx1101",
            clock_profile="high",
            emp_dram_bw_gbs=540.0,
            emp_mall_bw_gbs=2200.0,
            emp_fp16_tflops=58.0,
            launch_overhead_us=3.5,
        )

    def test_conditional_time_formula(self) -> None:
        # 540 MB at 540 GB/s -> 1000 us; 29 GFLOPs at 58 TFLOP/s -> 500 us
        cond, t_dram, t_comp = inv.compute_conditional_time_us(
            dram_bytes=540_000_000.0,
            fp16_ops=29e9,
            calibration=self.cal,
        )
        self.assertAlmostEqual(t_dram, 1000.0, places=6)
        self.assertAlmostEqual(t_comp, 500.0, places=6)
        self.assertAlmostEqual(cond, 1000.0, places=6)

        # Compute dominant: 54 MB -> 100 us; 58 GFLOPs at 58 TFLOP/s -> 1000 us
        cond2, t_dram2, t_comp2 = inv.compute_conditional_time_us(
            dram_bytes=54_000_000.0,
            fp16_ops=58e9,
            calibration=self.cal,
        )
        self.assertAlmostEqual(t_dram2, 100.0, places=6)
        self.assertAlmostEqual(t_comp2, 1000.0, places=6)
        self.assertAlmostEqual(cond2, 1000.0, places=6)

    def test_dram_bound_blocks_micro_tuning_when_saturated(self) -> None:
        # MoE stage achieving 480 GB/s (88.9% of 540 GB/s emp ceiling)
        sc = inv.StageCounters(
            stage="MoE",
            duration_us=2500.0,
            dram_bytes=1_200_000_000.0,
            fp16_ops=4.0e9,
            mall_hits=100_000,
            mall_misses=900_000,
            kernel_launches=20,
        )
        res = inv.analyze_stage(sc, self.cal)
        self.assertEqual(res.classification, "DRAM_BOUND")
        self.assertTrue(res.block_micro_tuning)
        self.assertEqual(res.policy_action, "BLOCK_MICRO_TUNING_REQUIRE_BYTE_REDUCTION")
        self.assertAlmostEqual(res.achieved_dram_bw_gbs, 480.0, places=4)
        self.assertIn("DEAD-END MICRO-TUNING BLOCKED", res.warning)

    def test_compute_bound_classification(self) -> None:
        # Prefill QSA/GEMM stage: 45 GFLOPs in 1000 us -> 45 TFLOP/s (77.6% emp FP16)
        sc = inv.StageCounters(
            stage="QSA",
            duration_us=1000.0,
            dram_bytes=40_000_000.0,
            fp16_ops=45e9,
            mall_hits=400_000,
            mall_misses=600_000,
            kernel_launches=8,
        )
        res = inv.analyze_stage(sc, self.cal)
        self.assertEqual(res.classification, "COMPUTE_BOUND")
        self.assertFalse(res.block_micro_tuning)
        self.assertEqual(res.policy_action, "ALLOW_COMPUTE_OR_ALGORITHMIC_OPT")
        self.assertAlmostEqual(res.achieved_fp16_tflops, 45.0, places=4)
        self.assertGreater(res.t_compute_us, res.t_dram_us)

    def test_mall_bound_classification(self) -> None:
        # HC stage resident in 64 MiB MALL: 88% hit rate, 1500 GB/s MALL traffic, low DRAM
        sc = inv.StageCounters(
            stage="HC",
            duration_us=150.0,
            dram_bytes=12_000_000.0,
            mall_bytes=225_000_000.0,
            mall_hits=880_000,
            mall_misses=120_000,
            fp16_ops=0.5e9,
            kernel_launches=4,
            working_set_bytes=32 * 1024 * 1024,
        )
        res = inv.analyze_stage(sc, self.cal)
        self.assertEqual(res.classification, "MALL_BOUND")
        self.assertFalse(res.block_micro_tuning)
        self.assertFalse(res.mall_spill_risk)
        self.assertAlmostEqual(res.mall_hit_rate, 0.88, places=4)

    def test_launch_bound_classification(self) -> None:
        # MTP stage with 30 tiny dispatches: 30 * 3.5 = 105 us out of 150 us (70% launch overhead)
        sc = inv.StageCounters(
            stage="MTP",
            duration_us=150.0,
            dram_bytes=10_000_000.0,
            mall_bytes=8_000_000.0,
            fp16_ops=0.1e9,
            kernel_launches=30,
        )
        res = inv.analyze_stage(sc, self.cal)
        self.assertEqual(res.classification, "LAUNCH_BOUND")
        self.assertFalse(res.block_micro_tuning)
        self.assertEqual(res.policy_action, "FUSE_KERNELS_OR_CAPTURE_HIP_GRAPH")
        self.assertAlmostEqual(res.launch_overhead_ratio, 0.70, places=4)


class TestTargetInversionMath(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = inv.CalibrationSpec(
            agent="gfx1101",
            clock_profile="high",
            emp_dram_bw_gbs=540.0,
            emp_mall_bw_gbs=2200.0,
            emp_fp16_tflops=58.0,
            launch_overhead_us=3.5,
        )

    def test_t1_260_tok_s_inversion_requires_byte_cut(self) -> None:
        # Budget = 1e6 / 260 = 3846.1538 us/tok
        # Emp BW ceiling = 540 GB/s * 3846.1538 us = 2,076,923,076.92 B (~2.077 GB/tok)
        # Current = 2.6 GB/tok -> requires ~523.08 MB/tok cut (~20.12%)
        res = inv.invert_target_throughput(
            regime="T1",
            target_tok_s=260.0,
            total_duration_us=5200.0,
            total_dram_bytes=2_600_000_000.0,
            total_fp16_ops=10e9,
            tokens_per_step=1.0,
            calibration=self.cal,
        )
        expected_budget_us = 1e6 / 260.0
        expected_max_bytes = 540.0 * 1e3 * expected_budget_us
        expected_cut = 2_600_000_000.0 - expected_max_bytes

        self.assertAlmostEqual(res.target_time_per_tok_us, expected_budget_us, places=4)
        self.assertAlmostEqual(res.emp_bw_max_bytes_per_tok, expected_max_bytes, places=1)
        self.assertAlmostEqual(res.required_byte_cut_bytes, expected_cut, places=1)
        self.assertAlmostEqual(
            res.required_byte_cut_pct, (expected_cut / 2_600_000_000.0) * 100.0, places=4
        )
        self.assertTrue(res.byte_reduction_mandatory)
        self.assertAlmostEqual(
            res.theoretical_max_tok_s_current_bytes_emp,
            (540.0 * 1e9) / 2_600_000_000.0,
            places=4,
        )

    def test_t3_1000_tok_s_inversion_with_multi_token_step(self) -> None:
        # T3 (1,000 tok/s) -> 1000 us/tok -> emp ceiling = 540 MB/tok
        # With tokens_per_step = 4 and total_dram_bytes = 2.16 GB -> 540 MB/tok (exact fit)
        res = inv.invert_target_throughput(
            regime="T3",
            target_tok_s=1000.0,
            total_duration_us=4400.0,
            total_dram_bytes=2_160_000_000.0,
            total_fp16_ops=20e9,
            tokens_per_step=4.0,
            calibration=self.cal,
        )
        self.assertAlmostEqual(res.target_time_per_tok_us, 1000.0, places=6)
        self.assertAlmostEqual(res.emp_bw_max_bytes_per_tok, 540_000_000.0, places=1)
        self.assertAlmostEqual(res.required_byte_cut_bytes, 0.0, places=6)
        self.assertFalse(res.byte_reduction_mandatory)
        self.assertIn("FEASIBLE AT CURRENT BYTE VOLUME", res.verdict)

    def test_prefill_12000_tok_s_inversion(self) -> None:
        # Prefill 12,000 tok/s -> 83.3333 us/tok -> emp ceiling = 45 MB/tok
        # Batch of 512 tokens transferring 30 GB -> 58.59375 MB/tok -> must cut 13.59375 MB/tok
        res = inv.invert_target_throughput(
            regime="PREFILL",
            target_tok_s=12000.0,
            total_duration_us=60_000.0,
            total_dram_bytes=30_000_000_000.0,
            total_fp16_ops=2.0e12,
            tokens_per_step=512.0,
            calibration=self.cal,
        )
        self.assertAlmostEqual(res.emp_bw_max_bytes_per_tok, 45_000_000.0, places=1)
        self.assertAlmostEqual(res.current_dram_bytes_per_tok, 30_000_000_000.0 / 512.0, places=2)
        self.assertTrue(res.byte_reduction_mandatory)
        self.assertGreater(res.required_byte_cut_pct, 23.0)


class TestEndToEndAndCLI(unittest.TestCase):
    def test_rocprof_ea_rdwr_and_route_stats_merge(self) -> None:
        cal = inv.CalibrationSpec(agent="gfx1101", clock_profile="peak")
        profile = {
            "agent": "gfx1101",
            "clock_profile": "peak",
            "stages": [
                {
                    "stage": "GDN",
                    "duration_us": 500.0,
                    "ea_rdreq_bytes": 180_000_000,
                    "ea_wrreq_bytes": 40_000_000,
                    "flops": 1.0e9,
                    "dispatches": 10,
                }
            ],
        }
        route_stats = {
            "regime": "T1",
            "accepted_tokens": 1.0,
            "stages": {
                "Target Head": {
                    "duration_us": 350.0,
                    "dram_bytes": 170_000_000,
                    "fp16_ops": 0.6e9,
                    "kernel_launches": 4,
                }
            },
        }
        report = inv.run_inversion(cal, profile, route_stats)
        self.assertEqual(len(report.stages), 2)
        self.assertEqual(report.stages[0].dram_bytes, 220_000_000.0)
        self.assertEqual(report.stages[1].stage, "Target Head")
        self.assertTrue(report.calibration_guard_passed)

    def test_cli_demo_json_and_fail_on_blocked(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = inv.main(["--demo", "--format", "json", "--fail-on-blocked"])
        self.assertEqual(rc, 2)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload["stages"]), 6)
        self.assertTrue(payload["global_micro_tuning_blocked"])
        self.assertIn("MoE", payload["blocked_stages"])

    def test_cli_calibration_mismatch_returns_exit_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            prof_path = Path(tmp) / "prof.json"
            cal_path.write_text(
                json.dumps({"agent": "gfx1101", "clock_profile": "high"}),
                encoding="utf-8",
            )
            prof_path.write_text(
                json.dumps(
                    {
                        "agent": "gfx1101",
                        "clock_profile": "auto",
                        "stages": [
                            {
                                "stage": "MoE",
                                "duration_us": 1000.0,
                                "dram_bytes": 400_000_000,
                                "fp16_ops": 1e9,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            err = io.StringIO()
            with redirect_stderr(err):
                rc = inv.main(["--profile", str(prof_path), "--calibration", str(cal_path)])
            self.assertEqual(rc, 3)
            self.assertIn("clock_profile mismatch", err.getvalue())


if __name__ == "__main__":
    unittest.main()
