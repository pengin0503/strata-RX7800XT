#!/usr/bin/env python3
"""Unit tests for R22 Lane 09: tools/r22_abba_hardware_runner.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

# Ensure sibling import works regardless of working directory.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import r22_abba_hardware_runner as runner  # noqa: E402


class TestFlagCatalogAndSuites(unittest.TestCase):
    def test_catalog_covers_r20_r21_r22_flags(self) -> None:
        rounds = {f.round_id for f in runner.FLAG_CATALOG}
        self.assertIn("R20", rounds)
        self.assertIn("R21", rounds)
        self.assertIn("R22", rounds)

        r20_count = sum(1 for f in runner.FLAG_CATALOG if f.round_id == "R20")
        r21_count = sum(1 for f in runner.FLAG_CATALOG if f.round_id == "R21")
        r22_count = sum(1 for f in runner.FLAG_CATALOG if f.round_id == "R22")
        self.assertGreaterEqual(r20_count, 8)
        self.assertGreaterEqual(r21_count, 9)
        self.assertGreaterEqual(r22_count, 9)

    def test_catalog_unique_arm_ids_and_env_vars(self) -> None:
        arm_ids = [f.arm_id for f in runner.FLAG_CATALOG]
        env_vars = [f.env_var for f in runner.FLAG_CATALOG]
        self.assertEqual(len(arm_ids), len(set(arm_ids)))
        self.assertEqual(len(env_vars), len(set(env_vars)))

    def test_suite_selection(self) -> None:
        r20_a = runner.get_suite_arms("r20-track-a")
        r21_a = runner.get_suite_arms("r21-track-a")
        r22_a = runner.get_suite_arms("r22-track-a")
        all_a = runner.get_suite_arms("all-track-a")
        all_b = runner.get_suite_arms("all-track-b")

        self.assertTrue(all(f.track == "A" and f.round_id == "R20" for f in r20_a))
        self.assertTrue(all(f.track == "A" and f.round_id == "R21" for f in r21_a))
        self.assertTrue(all(f.track == "A" and f.round_id == "R22" for f in r22_a))
        self.assertEqual(len(all_a), len(r20_a) + len(r21_a) + len(r22_a))
        self.assertTrue(all(f.track == "B" for f in all_b))
        self.assertGreaterEqual(len(all_b), 5)

        with self.assertRaises(ValueError):
            runner.get_suite_arms("nonexistent-suite")


class TestABBASchedulingAndDriftCancellation(unittest.TestCase):
    def test_abba_schedule_structure_and_symmetry(self) -> None:
        sched = runner.build_abba_schedule(repeats=3, warmup_per_arm=1)
        warmups = [s for s in sched if s.is_warmup]
        measured = [s for s in sched if not s.is_warmup]

        self.assertEqual(len(warmups), 2)
        self.assertEqual([w.arm for w in warmups], ["A", "B"])
        self.assertEqual(len(measured), 12)
        self.assertEqual([m.arm for m in measured], ["A", "B", "B", "A"] * 3)

        # In every block, mean trial index of A == mean trial index of B
        for blk in range(3):
            blk_slots = [m for m in measured if m.block_index == blk]
            mean_a = sum(s.trial_index for s in blk_slots if s.arm == "A") / 2.0
            mean_b = sum(s.trial_index for s in blk_slots if s.arm == "B") / 2.0
            self.assertEqual(mean_a, mean_b)

    def test_abba_cancels_pure_linear_thermal_drift(self) -> None:
        # Zero noise, zero speedup, strong thermal clock droop (-2.5 tok/s per trial).
        # Naive AAAA-BBBB would falsely show a huge regression; ABBA cancels it cleanly.
        arm = runner.ArmConfig(
            name="r22-gdn-mfma-recurrence",
            env_overrides={"STRATA_R22_GDN_MFMA_RECURRENCE": "1"},
            track="A",
            flag_ids=("r22-gdn-mfma-recurrence",),
        )
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0)
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                baseline_tok_s=60.0,
                speedup_pct=0.0,
                linear_drift_tok_s_per_trial=-2.5,
                noise_std_tok_s=0.0,
                seed=42,
            )
        )
        receipt = runner.run_abba_experiment(arm, gate, sim, repeats=3, base_env={})
        stats = receipt["statistics"]

        self.assertAlmostEqual(stats["block_mean_pct"], 0.0, places=4)
        self.assertAlmostEqual(stats["block_median_pct"], 0.0, places=4)
        self.assertAlmostEqual(stats["paired_mean_delta_tok_s"], 0.0, places=4)
        self.assertAlmostEqual(stats["linear_drift_tok_s_per_trial"], -2.5, places=3)
        self.assertEqual(receipt["verdict"], runner.VERDICT_HOLD)

    def test_invalid_repeats_rejected(self) -> None:
        with self.assertRaises(ValueError):
            runner.build_abba_schedule(repeats=0)


class TestPreflightAndEnvSanitization(unittest.TestCase):
    def test_env_sanitization_enforces_safe_cap_and_strips_forbidden(self) -> None:
        arm = runner.ArmConfig(
            name="r22-hip-graph-decode-loop",
            env_overrides={"STRATA_R22_HIP_GRAPH_DECODE_LOOP": "1"},
        )
        base_env = {
            "GPU_MAX_HW_QUEUES": "8",
            "STRATA_R22_HIP_GRAPH_DECODE_LOOP": "1",  # ambient contamination
            "PATH": "/usr/bin",
        }
        headless_gate = runner.GateConfig(mode="headless")
        env_a = runner.prepare_trial_env(base_env, arm, "A", headless_gate)
        env_b = runner.prepare_trial_env(base_env, arm, "B", headless_gate)

        self.assertNotIn("GPU_MAX_HW_QUEUES", env_a)
        self.assertNotIn("GPU_MAX_HW_QUEUES", env_b)
        self.assertEqual(env_a["STRATA_HIP_SAFE_CAP_MIB"], "15872")
        self.assertEqual(env_b["STRATA_HIP_SAFE_CAP_MIB"], "15872")
        self.assertEqual(env_a["STRATA_R22_HIP_GRAPH_DECODE_LOOP"], "0")
        self.assertEqual(env_b["STRATA_R22_HIP_GRAPH_DECODE_LOOP"], "1")

        display_gate = runner.GateConfig(mode="display")
        env_disp = runner.prepare_trial_env(base_env, arm, "B", display_gate)
        self.assertEqual(env_disp["STRATA_HIP_SAFE_CAP_MIB"], "15360")

    def test_preflight_rejects_ambient_cap_above_display_limit(self) -> None:
        arm = runner.ArmConfig(
            name="r20-gdn-compact-q8",
            env_overrides={"STRATA_R20_GDN_COMPACT_Q8": "1"},
        )
        gate = runner.GateConfig(mode="display", track="A")
        violations = runner.run_preflight_gates(
            arm, gate, repeats=2, base_env={"STRATA_HIP_SAFE_CAP_MIB": "15872"}
        )
        codes = {v.code for v in violations}
        self.assertIn("SAFE_CAP_EXCEEDS_MODE_LIMIT", codes)

    def test_preflight_rejects_track_b_flag_in_track_a(self) -> None:
        arm = runner.ArmConfig(
            name="r22-adaptive-kv-prune",
            env_overrides={"STRATA_R22_ADAPTIVE_KV_PRUNE": "1"},
        )
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0)
        violations = runner.run_preflight_gates(arm, gate, repeats=2, base_env={})
        codes = {v.code for v in violations}
        self.assertIn("TRACK_A_ISOLATION_VIOLATION", codes)

    def test_preflight_rejects_lossy_q8_stacked_with_exact_q8(self) -> None:
        arm = runner.ArmConfig(
            name="bad-q8-stack",
            env_overrides={
                "STRATA_HC_Q8": "1",
                "STRATA_R20_GDN_COMPACT_Q8": "1",
            },
            track="B",
        )
        gate = runner.GateConfig(mode="headless", track="B", kld_tolerance=0.01)
        violations = runner.run_preflight_gates(arm, gate, repeats=2, base_env={})
        codes = {v.code for v in violations}
        self.assertIn("MUTUAL_EXCLUSION_VIOLATION", codes)

    def test_preflight_rejects_nonzero_kld_tolerance_on_track_a(self) -> None:
        arm = runner.ArmConfig(
            name="r21-router-w32-top8",
            env_overrides={"STRATA_R21_ROUTER_W32_TOP8": "1"},
        )
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.005)
        violations = runner.run_preflight_gates(arm, gate, repeats=2, base_env={})
        codes = {v.code for v in violations}
        self.assertIn("TRACK_A_NONZERO_KLD_TOLERANCE", codes)

    def test_preflight_rejects_forbidden_env_in_arm_overrides(self) -> None:
        arm = runner.ArmConfig(
            name="forbidden-arm",
            env_overrides={"GPU_MAX_HW_QUEUES": "4"},
        )
        gate = runner.GateConfig(mode="headless", track="A")
        violations = runner.run_preflight_gates(arm, gate, repeats=2, base_env={})
        codes = {v.code for v in violations}
        self.assertIn("FORBIDDEN_ENV_VAR", codes)


class TestPostflightGatesAndVerdicts(unittest.TestCase):
    def _make_track_a_arm(self) -> runner.ArmConfig:
        return runner.ArmConfig(
            name="r22-moe-persistent-dispatch",
            env_overrides={"STRATA_R22_MOE_PERSISTENT_DISPATCH": "1"},
            track="A",
            flag_ids=("r22-moe-persistent-dispatch",),
        )

    def test_promote_verdict_on_clean_gain(self) -> None:
        arm = self._make_track_a_arm()
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0)
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                baseline_tok_s=50.0,
                speedup_pct=6.5,
                linear_drift_tok_s_per_trial=-0.25,
                noise_std_tok_s=0.1,
                candidate_vram_mib=15100.0,
                candidate_ssd_spill_bytes=0,
                candidate_delta_kld=0.0,
                seed=1234,
            )
        )
        receipt = runner.run_abba_experiment(arm, gate, sim, repeats=3, base_env={})
        self.assertEqual(receipt["verdict"], runner.VERDICT_PROMOTE)
        self.assertEqual(receipt["exit_code"], runner.EXIT_PROMOTE)
        self.assertTrue(receipt["gates"]["preflight_passed"])
        self.assertTrue(receipt["gates"]["postflight_passed"])
        self.assertGreater(receipt["statistics"]["ci95_low_pct"], 0.0)
        self.assertGreater(receipt["statistics"]["paired_median_pct"], 5.0)

    def test_hold_verdict_in_noise_band(self) -> None:
        arm = self._make_track_a_arm()
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0)
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                baseline_tok_s=50.0,
                speedup_pct=0.5,
                linear_drift_tok_s_per_trial=0.0,
                noise_std_tok_s=0.2,
                seed=99,
            )
        )
        receipt = runner.run_abba_experiment(arm, gate, sim, repeats=2, base_env={})
        self.assertEqual(receipt["verdict"], runner.VERDICT_HOLD)
        self.assertEqual(receipt["exit_code"], runner.EXIT_HOLD)

    def test_reject_verdict_on_performance_regression(self) -> None:
        arm = self._make_track_a_arm()
        gate = runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0)
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                baseline_tok_s=50.0,
                speedup_pct=-4.0,
                linear_drift_tok_s_per_trial=0.0,
                noise_std_tok_s=0.1,
                seed=77,
            )
        )
        receipt = runner.run_abba_experiment(arm, gate, sim, repeats=2, base_env={})
        self.assertEqual(receipt["verdict"], runner.VERDICT_REJECT)
        self.assertEqual(receipt["exit_code"], runner.EXIT_REJECT_PERF)
        self.assertIn("MEDIAN_REGRESSION", receipt["reason_codes"])

    def test_reject_on_vram_cap_exceeded_headless_and_display(self) -> None:
        arm = self._make_track_a_arm()

        # 15600 MiB passes headless (15872) but FAILS display (15360)
        sim_headless = runner.SimulatedExecutor(
            runner.SimulationProfile(speedup_pct=5.0, candidate_vram_mib=15600.0, seed=10)
        )
        r_headless = runner.run_abba_experiment(
            arm, runner.GateConfig(mode="headless", track="A"), sim_headless, repeats=2, base_env={}
        )
        self.assertEqual(r_headless["verdict"], runner.VERDICT_PROMOTE)

        sim_display = runner.SimulatedExecutor(
            runner.SimulationProfile(speedup_pct=5.0, candidate_vram_mib=15600.0, seed=10)
        )
        r_display = runner.run_abba_experiment(
            arm, runner.GateConfig(mode="display", track="A"), sim_display, repeats=2, base_env={}
        )
        self.assertEqual(r_display["verdict"], runner.VERDICT_REJECT)
        self.assertEqual(r_display["exit_code"], runner.EXIT_REJECT_GATE)
        self.assertIn("VRAM_CAP_EXCEEDED", r_display["reason_codes"])

    def test_reject_on_ssd_spill(self) -> None:
        arm = self._make_track_a_arm()
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                speedup_pct=8.0,
                candidate_ssd_spill_bytes=4096,
                seed=21,
            )
        )
        receipt = runner.run_abba_experiment(
            arm, runner.GateConfig(mode="headless", track="A"), sim, repeats=2, base_env={}
        )
        self.assertEqual(receipt["verdict"], runner.VERDICT_REJECT)
        self.assertEqual(receipt["exit_code"], runner.EXIT_REJECT_GATE)
        self.assertIn("SSD_SPILL_DETECTED", receipt["reason_codes"])

    def test_track_a_rejects_any_nonzero_kld_while_track_b_allows_within_tolerance(self) -> None:
        # Track A: even 1e-6 KLD must REJECT
        arm_a = self._make_track_a_arm()
        sim_a = runner.SimulatedExecutor(
            runner.SimulationProfile(speedup_pct=6.0, candidate_delta_kld=1e-6, seed=31)
        )
        r_a = runner.run_abba_experiment(
            arm_a, runner.GateConfig(mode="headless", track="A", kld_tolerance=0.0), sim_a, repeats=2, base_env={}
        )
        self.assertEqual(r_a["verdict"], runner.VERDICT_REJECT)
        self.assertIn("KLD_DRIFT_TRACK_A", r_a["reason_codes"])

        # Track B: 0.005 <= 0.01 tolerance -> PROMOTE
        arm_b = runner.ArmConfig(
            name="r22-adaptive-kv-prune",
            env_overrides={"STRATA_R22_ADAPTIVE_KV_PRUNE": "1"},
            track="B",
            flag_ids=("r22-adaptive-kv-prune",),
        )
        sim_b_ok = runner.SimulatedExecutor(
            runner.SimulationProfile(speedup_pct=7.0, candidate_delta_kld=0.005, seed=32)
        )
        r_b_ok = runner.run_abba_experiment(
            arm_b,
            runner.GateConfig(mode="headless", track="B", kld_tolerance=0.01, min_needle_score=0.95),
            sim_b_ok,
            repeats=2,
            base_env={},
        )
        self.assertEqual(r_b_ok["verdict"], runner.VERDICT_PROMOTE)

        # Track B: 0.02 > 0.01 tolerance -> REJECT
        sim_b_bad = runner.SimulatedExecutor(
            runner.SimulationProfile(speedup_pct=7.0, candidate_delta_kld=0.02, seed=32)
        )
        r_b_bad = runner.run_abba_experiment(
            arm_b,
            runner.GateConfig(mode="headless", track="B", kld_tolerance=0.01),
            sim_b_bad,
            repeats=2,
            base_env={},
        )
        self.assertEqual(r_b_bad["verdict"], runner.VERDICT_REJECT)
        self.assertIn("KLD_DRIFT_TRACK_B", r_b_bad["reason_codes"])

    def test_postflight_catches_slot_mismatch_and_inactive_b_receipts(self) -> None:
        arm = self._make_track_a_arm()
        sim = runner.SimulatedExecutor(
            runner.SimulationProfile(
                speedup_pct=5.0,
                expert_cache_slots=32,
                candidate_expert_cache_slots=64,
                candidate_dispatch_receipts=0,
                seed=55,
            )
        )
        receipt = runner.run_abba_experiment(
            arm,
            runner.GateConfig(mode="headless", track="A", require_b_dispatch_receipt=True),
            sim,
            repeats=2,
            base_env={},
        )
        self.assertEqual(receipt["verdict"], runner.VERDICT_REJECT)
        self.assertIn("EXPERT_CACHE_SLOT_MISMATCH", receipt["reason_codes"])
        self.assertIn("INACTIVE_CANDIDATE_FLAG", receipt["reason_codes"])


class TestBootstrapDeterminismAndOutputs(unittest.TestCase):
    def test_shared_resamples_keep_both_previous_intervals(self) -> None:
        datasets = ((), (5.0,), (0.1, 0.2, -3.125, 4.5),
                    tuple((j % 11 - 4) / 7 for j in range(89)))
        for a in datasets:
            b = tuple(x * 4.25 - 0.001 for x in a)
            for seed in (0, 7, 42):
                expected = tuple(runner.deterministic_bootstrap_ci(row, seed=seed, resamples=43)
                                 for row in (a, b))
                self.assertEqual(runner._bootstrap_intervals((a, b), seed=seed, resamples=43,
                                                             ci_level=0.95), expected)

    def test_deterministic_bootstrap_ci_reproducible(self) -> None:
        samples = [3.1, 4.2, 3.8, 4.5, 3.9, 4.0]
        ci1 = runner.deterministic_bootstrap_ci(samples, resamples=1000, seed=20261216)
        ci2 = runner.deterministic_bootstrap_ci(samples, resamples=1000, seed=20261216)
        self.assertEqual(ci1, ci2)
        self.assertLess(ci1[0], ci1[1])
        self.assertGreater(ci1[0], 3.0)
        self.assertLess(ci1[1], 4.6)

    def test_subprocess_executor_with_python_mock_command(self) -> None:
        arm = runner.ArmConfig(
            name="r21-hip-graph-supernode",
            env_overrides={"STRATA_R21_HIP_GRAPH_SUPERNODE": "1"},
            track="A",
        )
        gate = runner.GateConfig(mode="headless", track="A")
        # Real subprocess invocation using python3 -c to print JSON telemetry
        cmd = (
            f"{sys.executable} -c \""
            "import json, os; "
            "b = os.environ.get('STRATA_R21_HIP_GRAPH_SUPERNODE') == '1'; "
            "print(json.dumps({"
            "'decode_tok_s': 56.0 if b else 50.0, "
            "'peak_vram_mib': 14800.0, "
            "'ssd_spill_bytes': 0, "
            "'delta_kld': 0.0, "
            "'expert_cache_slots': 32, "
            "'b_only_dispatch_receipts': 64 if b else 0"
            "}))\""
        )
        executor = runner.SubprocessExecutor(cmd)
        receipt = runner.run_abba_experiment(arm, gate, executor, repeats=2, base_env={})
        self.assertEqual(receipt["verdict"], runner.VERDICT_PROMOTE)
        self.assertAlmostEqual(receipt["statistics"]["paired_median_pct"], 12.0, places=3)

    def test_cli_dry_run_writes_json_and_markdown_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "receipt.json"
            md_path = Path(tmpdir) / "summary.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = runner.main(
                    [
                        "--arm",
                        "r22-gdn-mfma-recurrence",
                        "--mode",
                        "headless",
                        "--repeats",
                        "2",
                        "--dry-run",
                        "--sim-speedup-pct",
                        "5.5",
                        "--json-out",
                        str(json_path),
                        "--md-out",
                        str(md_path),
                    ]
                )
            self.assertEqual(rc, runner.EXIT_PROMOTE)
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], runner.SCHEMA_VERSION)
            self.assertEqual(loaded["verdict"], runner.VERDICT_PROMOTE)
            self.assertEqual(loaded["execution_evidence"], "simulated")
            self.assertFalse(loaded["promotion_allowed"])
            self.assertEqual(loaded["target"]["safe_cap_mib"], 15872)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("r22-gdn-mfma-recurrence", md_text)
            self.assertIn("simulated screening only", md_text)
            self.assertNotIn("**PROMOTE**", md_text)

    def test_cli_list_flags_and_suite_dry_run(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = runner.main(["--list-flags", "--format", "json"])
        self.assertEqual(rc, 0)
        catalog = json.loads(buf.getvalue())
        self.assertGreaterEqual(len(catalog), 26)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = runner.main(
                [
                    "--suite",
                    "r22-track-a",
                    "--dry-run",
                    "--repeats",
                    "1",
                    "--sim-speedup-pct",
                    "4.5",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(rc2, runner.EXIT_PROMOTE)
        suite_payload = json.loads(buf2.getvalue())
        self.assertEqual(suite_payload["suite"], "r22-track-a")
        self.assertGreaterEqual(suite_payload["count"], 8)
        self.assertTrue(all(r["verdict"] == "PROMOTE" for r in suite_payload["receipts"]))


if __name__ == "__main__":
    unittest.main()
