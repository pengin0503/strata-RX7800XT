"""Unit tests for tools/r24_gpu_mcu_roofline_ledger.py."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest

LANE_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LANE_ROOT / "tools"))

import r24_gpu_mcu_roofline_ledger as ledger  # noqa: E402


class TestR24GpuMcuRooflineLedger(unittest.TestCase):
    def test_five_scenarios_and_both_bandwidth_modes(self) -> None:
        data = ledger.build_ledger("both")
        self.assertEqual(data["schema"], "r24.gpu_mcu.roofline_ledger.v1")
        self.assertIn("THEORETICAL MODEL CEILINGS", data["disclaimer"])
        self.assertIn("ABBA RECEIPTS", data["disclaimer"])

        evals = data["evaluations"]
        self.assertIn("empirical_540gbs", evals)
        self.assertIn("raw_624gbs", evals)
        self.assertEqual(len(evals["empirical_540gbs"]), 5)
        self.assertEqual(len(evals["raw_624gbs"]), 5)

        expected_ids = {
            "t1_decode",
            "t3_spec_decode",
            "batch_decode_c8",
            "prefill_8k",
            "decode_32k",
        }
        actual_ids = {row["scenario_id"] for row in evals["empirical_540gbs"]}
        self.assertEqual(actual_ids, expected_ids)

    def test_honest_prefill_8k_exclusive_29wgp_penalty(self) -> None:
        prefill_spec = next(s for s in ledger.SCENARIOS if s.scenario_id == "prefill_8k")
        ev = ledger.evaluate_scenario(
            prefill_spec, ledger.RX7800XT_EMPIRICAL_BW_GB_S, "empirical_540gbs"
        )
        self.assertEqual(ev.regime, "compute_bound")
        self.assertAlmostEqual(
            ev.exclusive_29wgp.compute_core_penalty_pct, -3.3333333333, places=4
        )
        # Net delta on Exclusive 29 WGP must honestly reflect ~-3.33% compute penalty
        self.assertLess(ev.exclusive_29wgp.delta_vs_baseline_pct, -3.20)
        self.assertGreater(ev.exclusive_29wgp.delta_vs_baseline_pct, -3.45)
        # Shared-WGP0 preserves 30 WGP and clearly beats Exclusive 29 WGP on Prefill 8K
        self.assertGreater(
            ev.shared_wgp0_30wgp.throughput_tok_s, ev.exclusive_29wgp.throughput_tok_s
        )
        self.assertIn("Shared-WGP0", ev.recommended_mode)
        self.assertIn("Bypass", ev.recommended_mode)

    def test_non_double_counted_overhead_savings_and_roofline_ceiling(self) -> None:
        for bw, mode in (
            (ledger.RX7800XT_EMPIRICAL_BW_GB_S, "empirical_540gbs"),
            (ledger.RX7800XT_RAW_BW_GB_S, "raw_624gbs"),
        ):
            for s in ledger.SCENARIOS:
                ev = ledger.evaluate_scenario(s, bw, mode)
                base_budget = s.host_roundtrip_us + s.barrier_bubble_us + s.moe_waste_us

                for arch in (ev.baseline, ev.exclusive_29wgp, ev.shared_wgp0_30wgp):
                    # Exact additive decomposition without double-counting
                    self.assertAlmostEqual(
                        arch.host_rt_saved_us
                        + arch.barrier_saved_us
                        + arch.moe_waste_saved_us,
                        arch.total_overhead_saved_us,
                        places=6,
                    )
                    self.assertLessEqual(arch.total_overhead_saved_us, base_budget + 1e-9)
                    self.assertGreaterEqual(arch.residual_overhead_us, -1e-9)
                    # Roofline bound: step time >= max(compute, bw) and effective BW <= ceiling
                    self.assertGreaterEqual(arch.step_time_us, arch.roofline_floor_us - 1e-9)
                    self.assertLessEqual(arch.effective_bw_gb_s, bw + 1e-6)

    def test_track_b_speculative_decode_gains_and_track_a_isolation(self) -> None:
        t3_spec = next(s for s in ledger.SCENARIOS if s.scenario_id == "t3_spec_decode")
        ev_t3 = ledger.evaluate_scenario(
            t3_spec, ledger.RX7800XT_EMPIRICAL_BW_GB_S, "empirical_540gbs"
        )
        self.assertEqual(ev_t3.track, "track_b")
        expected_r24_acc = (
            t3_spec.spec_base_accepted_tokens
            + t3_spec.spec_dyn_k_gain_tokens
            + t3_spec.spec_top2_tree_gain_tokens
            + t3_spec.spec_shadow_ngram_gain_tokens
        )
        self.assertAlmostEqual(
            ev_t3.exclusive_29wgp.effective_tokens_per_step, expected_r24_acc, places=6
        )
        self.assertGreater(
            ev_t3.exclusive_29wgp.throughput_tok_s, ev_t3.baseline.throughput_tok_s
        )
        self.assertGreater(ev_t3.exclusive_29wgp.spec_verify_overhead_us, 0.0)

        for s in ledger.SCENARIOS:
            if s.scenario_id != "t3_spec_decode":
                self.assertEqual(s.track, "track_a")
                self.assertEqual(s.spec_dyn_k_gain_tokens, 0.0)
                self.assertEqual(s.spec_top2_tree_gain_tokens, 0.0)
                self.assertEqual(s.spec_shadow_ngram_gain_tokens, 0.0)

    def test_cli_markdown_and_json_outputs(self) -> None:
        script = str(LANE_ROOT / "tools" / "r24_gpu_mcu_roofline_ledger.py")
        md_res = subprocess.run(
            [sys.executable, script, "--format", "markdown", "--bandwidth-mode", "both"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("THEORETICAL MODEL CEILINGS", md_res.stdout)
        self.assertIn("540 GB/s", md_res.stdout)
        self.assertIn("624 GB/s", md_res.stdout)
        self.assertIn("Prefill 8K", md_res.stdout)

        json_res = subprocess.run(
            [sys.executable, script, "--format", "json", "--bandwidth-mode", "empirical"],
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(json_res.stdout)
        self.assertEqual(parsed["schema"], "r24.gpu_mcu.roofline_ledger.v1")
        self.assertIn("empirical_540gbs", parsed["evaluations"])
        self.assertNotIn("raw_624gbs", parsed["evaluations"])


if __name__ == "__main__":
    unittest.main()
