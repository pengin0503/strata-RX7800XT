#!/usr/bin/env python3
"""Unit tests for Track 1 single-shot cumulative delta-KLD & Zero-Code A/B harness."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
HARNESS_SH = TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh"
EVALUATOR_PY = TOOLS_DIR / "track1_ab_evaluator.py"

sys.path.insert(0, str(TOOLS_DIR))
import track1_ab_evaluator as evaluator  # noqa: E402


def _base_passing_record() -> dict:
    return {
        "arm": "arm1_cum_kld",
        "reference": {
            "mode": "exact",
            "all_off": True,
            "tok_per_s": 50.0,
            "avg_power_w": 200.0,
        },
        "env": {
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
            "STRATA_ATTN_RDNA3_DPP": "1",
        },
        "vmstat": {
            "pswpin_delta": 0,
            "pswpout_delta": 0,
            "pgmajfault_delta": 0,
        },
        "delta_kld": 0.0045,
        "tok_per_s": 54.0,
        "avg_power_w": 205.0,
        "needle_256k_q4_0": {
            "context_len": 262144,
            "kv_type": "q4_0",
            "passed": 3,
            "total": 3,
        },
    }


class TestTrack1CumulativeKldAndZeroCodeAB(unittest.TestCase):
    def test_harness_bash_syntax(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash harness checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        proc = subprocess.run(
            [bash, "-n", str(HARNESS_SH)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_harness_dry_run_exits_zero_and_compact_json(self) -> None:
        if os.name == "nt":
            self.skipTest("Linux bash harness checks skipped on Windows")
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        proc = subprocess.run(
            [bash, str(HARNESS_SH), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        output = proc.stdout.strip()
        self.assertLessEqual(len(output), 1600)
        payload = json.loads(output)
        self.assertEqual(payload["schema"], "BENCHMARK_RECORD_SCHEMA")
        self.assertEqual(payload["schema_version"], "1.4.0")
        self.assertEqual(payload["verdict"], "ACCEPT")
        self.assertEqual(payload["jpy_kwh"], 31.0)
        self.assertEqual(len(payload["arms"]), 5)

    def test_accept_passing_record(self) -> None:
        res = evaluator.evaluate_record(_base_passing_record())
        self.assertEqual(res["verdict"], "ACCEPT")
        self.assertEqual(res["schema"], "BENCHMARK_RECORD_SCHEMA")
        self.assertEqual(res["schema_version"], "1.4.0")
        self.assertTrue(all(res["gates"].values()))
        compact = evaluator.format_compact_json(res)
        self.assertLessEqual(len(compact), 1600)

    def test_reject_cumulative_delta_kld_above_threshold(self) -> None:
        rec = _base_passing_record()
        rec["delta_kld"] = 0.0101
        res = evaluator.evaluate_record(rec)
        self.assertEqual(res["verdict"], "REJECT")
        self.assertFalse(res["gates"]["kld_ok"])
        self.assertTrue(any("cumulative_delta_kld" in r for r in res["reasons"]))

    def test_reject_hard_lock_violations(self) -> None:
        for key, bad_val in (
            ("STRATA_HC_Q8", "1"),
            ("STRATA_KV_FP8", "1"),
            ("STRATA_DRIVE_TEMP", "/tmp/strata_swap"),
        ):
            rec = _base_passing_record()
            rec["env"][key] = bad_val
            res = evaluator.evaluate_record(rec)
            self.assertEqual(res["verdict"], "REJECT", msg=f"Expected REJECT for {key}={bad_val}")
            self.assertFalse(res["gates"]["hard_locks_ok"])

    def test_reject_zero_ssd_violations(self) -> None:
        for field in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta"):
            rec = _base_passing_record()
            rec["vmstat"][field] = 1
            res = evaluator.evaluate_record(rec)
            self.assertEqual(res["verdict"], "REJECT", msg=f"Expected REJECT for {field}=1")
            self.assertFalse(res["gates"]["zero_ssd_ok"])
            self.assertTrue(any("zero_ssd_violation" in r for r in res["reasons"]))

    def test_reject_256k_q4_0_needle_below_3_of_3(self) -> None:
        rec = _base_passing_record()
        rec["needle_256k_q4_0"]["passed"] = 2
        res = evaluator.evaluate_record(rec)
        self.assertEqual(res["verdict"], "REJECT")
        self.assertFalse(res["gates"]["needle_256k_q4_0_ok"])
        self.assertTrue(any("needle_256k_q4_0_failed" in r for r in res["reasons"]))

    def test_block_4k_kld_extrapolation(self) -> None:
        rec = _base_passing_record()
        rec["extrapolated_from_4k"] = True
        res = evaluator.evaluate_record(rec)
        self.assertEqual(res["verdict"], "BLOCKED")
        self.assertFalse(res["gates"]["needle_256k_q4_0_ok"])
        self.assertIn("4k_kld_extrapolation_blocked", res["reasons"])

    def test_hsa_enable_interrupt_0_power_and_efficiency_gate(self) -> None:
        # Passes when both tok/s AND tok/J improve/hold vs baseline (50 tok/s, 200 W -> 0.25 tok/J)
        rec_ok = _base_passing_record()
        rec_ok["env"]["HSA_ENABLE_INTERRUPT"] = "0"
        rec_ok["tok_per_s"] = 56.0
        rec_ok["avg_power_w"] = 210.0  # 0.2667 tok/J >= 0.25 tok/J
        res_ok = evaluator.evaluate_record(rec_ok)
        self.assertEqual(res_ok["verdict"], "ACCEPT")
        self.assertAlmostEqual(res_ok["metrics"]["tok_j"], 56.0 / 210.0, places=4)
        expected_jpy = round((31.0 / 3.6) / (56.0 / 210.0), 2)
        self.assertEqual(res_ok["metrics"]["jpy_1m"], expected_jpy)

        # Rejects when tok/s rises slightly but power spikes so tok/J regresses
        rec_bad = copy.deepcopy(rec_ok)
        rec_bad["tok_per_s"] = 52.0
        rec_bad["avg_power_w"] = 250.0  # 0.208 tok/J < 0.25 tok/J
        res_bad = evaluator.evaluate_record(rec_bad)
        self.assertEqual(res_bad["verdict"], "REJECT")
        self.assertFalse(res_bad["gates"]["hsa_int0_eff_ok"])
        self.assertIn("hsa_int0_tok_j_regression", res_bad["reasons"])

        # Blocks when avg_power_w is missing under HSA_ENABLE_INTERRUPT=0
        rec_missing = copy.deepcopy(rec_ok)
        rec_missing["avg_power_w"] = None
        res_missing = evaluator.evaluate_record(rec_missing)
        self.assertEqual(res_missing["verdict"], "BLOCKED")
        self.assertFalse(res_missing["gates"]["hsa_int0_eff_ok"])

    def test_dead_end_when_no_gain(self) -> None:
        rec = _base_passing_record()
        rec["tok_per_s"] = 49.5
        rec["avg_power_w"] = 205.0
        res = evaluator.evaluate_record(rec)
        self.assertEqual(res["verdict"], "DEAD_END")
        self.assertIn("no_tok_s_or_tok_j_gain", res["reasons"])

    def test_compact_json_size_limit_under_stress(self) -> None:
        huge = {
            "schema": "BENCHMARK_RECORD_SCHEMA",
            "schema_version": "1.4.0",
            "track": "track1",
            "verdict": "REJECT",
            "reasons": [f"very_long_reason_string_{i}_" + ("x" * 120) for i in range(25)],
            "arms": [{"arm": f"arm_{i}", "verdict": "REJECT", "extra": "y" * 200} for i in range(15)],
        }
        compact = evaluator.format_compact_json(huge)
        self.assertLessEqual(len(compact), 1600)
        parsed = json.loads(compact)
        self.assertIn(parsed["verdict"], evaluator.VALID_VERDICTS)

    def test_evaluator_cli_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(EVALUATOR_PY), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        output = proc.stdout.strip()
        self.assertLessEqual(len(output), 1600)
        parsed = json.loads(output)
        self.assertEqual(parsed["verdict"], "ACCEPT")


if __name__ == "__main__":
    unittest.main()
