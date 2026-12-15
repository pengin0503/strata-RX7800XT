#!/usr/bin/env python3
"""Hardware-free unit tests for tools/bench_rx7800xt_upstream_optin_ab.py.

Tests:
  - Dry-run plan generation (arms, paired schedule, env flags, wave32 build option, JSON output)
  - Metric parsing and median tok/s aggregation + delta calculation
  - Bit-exact SHA-256 parity gate failure detection (candidate mismatch & baseline non-determinism)
  - 0-SSD (/proc/vmstat pswpin/pswpout == 0) gate failure detection and vmstat parsing
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_rx7800xt_upstream_optin_ab as bench  # noqa: E402


def _make_mix_stdout(output_text: str, prefill_tok_s: float, decode_tok_s: float) -> str:
    return (
        f"{output_text}\n"
        "--- METRICS ---\n"
        f"Prefill : 64 toks in 12.8 ms (0.20 ms/tok, {prefill_tok_s:.1f} tok/s)\n"
        f"Decode  : 64 toks (63 steps) in 1000.0 ms (15.87 ms/tok, {decode_tok_s:.2f} tok/s)\n"
    )


class TestDryRunPlanGeneration(unittest.TestCase):
    def test_dry_run_default_four_arms_and_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "plan.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "3",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))

            self.assertEqual(data["mode"], "dry_run")
            self.assertEqual(data["config"]["runs"], 3)
            self.assertEqual(data["config"]["cmake_wave32_flag"], "-DSTRATA_HIP_WAVE32_KERNELS=ON")
            self.assertEqual(data["total_invocations"], 12)

            arm_names = [a["name"] for a in data["arms"]]
            self.assertEqual(
                arm_names,
                [
                    "baseline",
                    "mmvq_il",
                    "pcie_fast_link",
                    "combo_mmvq_il_pcie_fast_link",
                ],
            )
            arm_map = {a["name"]: a for a in data["arms"]}
            self.assertEqual(
                arm_map["baseline"]["env_overrides"],
                {"STRATA_HIP_MMVQ_IL": "0", "STRATA_PCIE_FAST_LINK": "0"},
            )
            self.assertEqual(
                arm_map["mmvq_il"]["env_overrides"],
                {"STRATA_HIP_MMVQ_IL": "1", "STRATA_PCIE_FAST_LINK": "0"},
            )
            self.assertEqual(
                arm_map["pcie_fast_link"]["env_overrides"],
                {"STRATA_HIP_MMVQ_IL": "0", "STRATA_PCIE_FAST_LINK": "1"},
            )
            self.assertEqual(
                arm_map["combo_mmvq_il_pcie_fast_link"]["env_overrides"],
                {"STRATA_HIP_MMVQ_IL": "1", "STRATA_PCIE_FAST_LINK": "1"},
            )

            # Verify paired interleaved ordering: run 1 has all 4 arms, then run 2, then run 3
            schedule = data["paired_schedule"]
            self.assertEqual([s["run_index"] for s in schedule[:4]], [1, 1, 1, 1])
            self.assertEqual([s["arm_name"] for s in schedule[:4]], arm_names)
            self.assertEqual([s["run_index"] for s in schedule[8:]], [3, 3, 3, 3])

    def test_dry_run_with_wave32_engine_adds_wave32_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "plan_w32.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--wave32-engine",
                    "/opt/strata/strata-mix-wave32",
                    "--runs",
                    "2",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["total_invocations"], 12)  # 6 arms * 2 runs
            arm_names = [a["name"] for a in data["arms"]]
            self.assertIn("wave32_kernels", arm_names)
            self.assertIn("wave32_kernels_combo", arm_names)


class TestMetricParsingAndMedianAggregation(unittest.TestCase):
    def test_parse_mix_metrics_and_sha256_excludes_metrics_block(self) -> None:
        out_a = _make_mix_stdout("The answer is 42.", prefill_tok_s=1200.5, decode_tok_s=62.50)
        out_b = _make_mix_stdout("The answer is 42.", prefill_tok_s=1350.0, decode_tok_s=68.25)

        metrics_a = bench.parse_engine_metrics(out_a)
        self.assertEqual(metrics_a["prefill_tok_s"], 1200.5)
        self.assertEqual(metrics_a["decode_tok_s"], 62.50)

        # Output SHA256 must match despite differing timing numbers
        self.assertEqual(bench.compute_output_sha256(out_a), bench.compute_output_sha256(out_b))

    def test_paired_median_aggregation_and_promote_verdicts(self) -> None:
        # Three runs per arm with noisy outliers so median differs from mean
        rates_by_key: Dict[Tuple[str, str], List[float]] = {
            ("0", "0"): [60.0, 62.0, 58.0],  # median = 60.0
            ("1", "0"): [63.0, 66.0, 64.0],  # median = 64.0 (+6.6667%)
            ("0", "1"): [60.1, 60.2, 60.0],  # median = 60.1 (+0.1667% -> HOLD)
            ("1", "1"): [66.0, 69.0, 67.5],  # median = 67.5 (+12.5%)
        }
        call_counts: Dict[Tuple[str, str], int] = {k: 0 for k in rates_by_key}

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            self.assertNotIn("STRATA_DRIVE_TEMP", env)
            key = (env["STRATA_HIP_MMVQ_IL"], env["STRATA_PCIE_FAST_LINK"])
            idx = call_counts[key]
            call_counts[key] += 1
            tok_s = rates_by_key[key][idx]
            stdout = _make_mix_stdout("Deterministic RX7800XT output", 1000.0, tok_s)
            return 0, stdout, "", 123.4

        def zero_vmstat(_path: Path) -> bench.VmstatSnapshot:
            return bench.VmstatSnapshot(pswpin=100, pswpout=200, pgmajfault=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "ab_pass.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "3",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=zero_vmstat,
            )
            self.assertEqual(rc, 0)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            summary = report["summary"]
            self.assertTrue(summary["all_gates_passed"])
            self.assertTrue(summary["all_bit_exact"])
            self.assertTrue(summary["all_zero_ssd"])
            self.assertEqual(summary["baseline_decode_tok_s_median"], 60.0)

            arms_by_name = {a["arm"]["name"]: a for a in summary["arms"]}
            self.assertEqual(arms_by_name["baseline"]["verdict"], bench.VERDICT_BASELINE)
            self.assertEqual(arms_by_name["mmvq_il"]["decode_tok_s_median"], 64.0)
            self.assertAlmostEqual(arms_by_name["mmvq_il"]["decode_tok_s_delta"], 4.0)
            self.assertAlmostEqual(arms_by_name["mmvq_il"]["decode_tok_s_delta_pct"], 6.6667, places=3)
            self.assertEqual(arms_by_name["mmvq_il"]["verdict"], bench.VERDICT_PROMOTE)

            self.assertEqual(arms_by_name["pcie_fast_link"]["decode_tok_s_median"], 60.1)
            self.assertEqual(arms_by_name["pcie_fast_link"]["verdict"], bench.VERDICT_HOLD)

            self.assertEqual(arms_by_name["combo_mmvq_il_pcie_fast_link"]["decode_tok_s_median"], 67.5)
            self.assertAlmostEqual(
                arms_by_name["combo_mmvq_il_pcie_fast_link"]["decode_tok_s_delta_pct"], 12.5
            )
            self.assertEqual(arms_by_name["combo_mmvq_il_pcie_fast_link"]["verdict"], bench.VERDICT_PROMOTE)


class TestBitExactGateFailureDetection(unittest.TestCase):
    def test_candidate_hash_mismatch_fails_gate_and_returns_nonzero(self) -> None:
        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            if env["STRATA_HIP_MMVQ_IL"] == "1" and env["STRATA_PCIE_FAST_LINK"] == "0":
                text = "DIVERGED OUTPUT TOKEN"
            else:
                text = "EXACT BASELINE OUTPUT"
            return 0, _make_mix_stdout(text, 1000.0, 65.0), "", 100.0

        def zero_vmstat(_path: Path) -> bench.VmstatSnapshot:
            return bench.VmstatSnapshot(pswpin=0, pswpout=0, pgmajfault=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "bit_exact_fail.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "2",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=zero_vmstat,
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            summary = report["summary"]
            self.assertFalse(summary["all_gates_passed"])
            self.assertFalse(summary["all_bit_exact"])
            self.assertTrue(summary["all_zero_ssd"])

            arms_by_name = {a["arm"]["name"]: a for a in summary["arms"]}
            mmvq = arms_by_name["mmvq_il"]
            self.assertFalse(mmvq["bit_exact_ok"])
            self.assertEqual(mmvq["verdict"], bench.VERDICT_REJECT)
            self.assertTrue(any("BIT_EXACT_MISMATCH" in f for f in mmvq["gate_failures"]))

    def test_baseline_nondeterminism_fails_gate(self) -> None:
        counter = {"n": 0}

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            if env["STRATA_HIP_MMVQ_IL"] == "0" and env["STRATA_PCIE_FAST_LINK"] == "0":
                counter["n"] += 1
                text = f"baseline run {counter['n']}"
            else:
                text = "baseline run 1"
            return 0, _make_mix_stdout(text, 1000.0, 60.0), "", 100.0

        def zero_vmstat(_path: Path) -> bench.VmstatSnapshot:
            return bench.VmstatSnapshot(pswpin=0, pswpout=0, pgmajfault=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "base_nondet.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "2",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=zero_vmstat,
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            arms_by_name = {a["arm"]["name"]: a for a in report["summary"]["arms"]}
            self.assertFalse(arms_by_name["baseline"]["bit_exact_ok"])
            self.assertEqual(arms_by_name["baseline"]["verdict"], bench.VERDICT_REJECT)
            self.assertTrue(
                any("BASELINE_NON_DETERMINISTIC" in f for f in arms_by_name["baseline"]["gate_failures"])
            )


class TestZeroSsdGateFailureDetection(unittest.TestCase):
    def test_read_vmstat_parses_file_and_rejects_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vm = Path(tmpdir) / "vmstat"
            vm.write_text("nr_free_pages 12345\npswpin 42\npswpout 7\npgmajfault 99\n", encoding="utf-8")
            snap = bench.read_vmstat(vm)
            self.assertEqual(snap.pswpin, 42)
            self.assertEqual(snap.pswpout, 7)
            self.assertEqual(snap.pgmajfault, 99)

            bad_vm = Path(tmpdir) / "bad_vmstat"
            bad_vm.write_text("nr_free_pages 12345\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                bench.read_vmstat(bad_vm)

    def test_pswpin_delta_nonzero_fails_zero_ssd_gate(self) -> None:
        # Simulate swap-in during pcie_fast_link arm
        snapshots = iter(
            [
                # baseline before/after
                bench.VmstatSnapshot(10, 20, 0),
                bench.VmstatSnapshot(10, 20, 0),
                # mmvq_il before/after
                bench.VmstatSnapshot(10, 20, 0),
                bench.VmstatSnapshot(10, 20, 0),
                # pcie_fast_link before/after -> pswpin increases by 4!
                bench.VmstatSnapshot(10, 20, 0),
                bench.VmstatSnapshot(14, 20, 0),
                # combo before/after
                bench.VmstatSnapshot(14, 20, 0),
                bench.VmstatSnapshot(14, 20, 0),
            ]
        )

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            return 0, _make_mix_stdout("EXACT", 1000.0, 62.0), "", 100.0

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "zero_ssd_in_fail.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "1",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=lambda _p: next(snapshots),
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            summary = report["summary"]
            self.assertFalse(summary["all_gates_passed"])
            self.assertTrue(summary["all_bit_exact"])
            self.assertFalse(summary["all_zero_ssd"])

            arms_by_name = {a["arm"]["name"]: a for a in summary["arms"]}
            pcie = arms_by_name["pcie_fast_link"]
            self.assertFalse(pcie["zero_ssd_ok"])
            self.assertEqual(pcie["pswpin_delta_total"], 4)
            self.assertEqual(pcie["pswpout_delta_total"], 0)
            self.assertEqual(pcie["verdict"], bench.VERDICT_REJECT)
            self.assertTrue(any("ZERO_SSD_VIOLATION" in f for f in pcie["gate_failures"]))

    def test_pswpout_delta_nonzero_fails_zero_ssd_gate(self) -> None:
        # Simulate swap-out during combo arm
        snapshots = iter(
            [
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 0, 0),
                # combo before/after -> pswpout increases by 2!
                bench.VmstatSnapshot(0, 0, 0),
                bench.VmstatSnapshot(0, 2, 0),
            ]
        )

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            return 0, _make_mix_stdout("EXACT", 1000.0, 68.0), "", 100.0

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "zero_ssd_out_fail.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--runs",
                    "1",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=lambda _p: next(snapshots),
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            arms_by_name = {a["arm"]["name"]: a for a in report["summary"]["arms"]}
            combo = arms_by_name["combo_mmvq_il_pcie_fast_link"]
            self.assertFalse(combo["zero_ssd_ok"])
            self.assertEqual(combo["pswpout_delta_total"], 2)
            self.assertEqual(combo["verdict"], bench.VERDICT_REJECT)
            self.assertTrue(any("ZERO_SSD_VIOLATION" in f for f in combo["gate_failures"]))


if __name__ == "__main__":
    unittest.main()
