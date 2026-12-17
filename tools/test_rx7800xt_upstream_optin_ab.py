#!/usr/bin/env python3
"""Hardware-free unit tests for tools/bench_rx7800xt_upstream_optin_ab.py and --sprint workflows.

Tests:
  - Dry-run plan generation (all 11 default arms, paired schedule, env flags, wave32 build option, JSON output)
  - Metric parsing and median tok/s aggregation + delta calculation
  - Bit-exact SHA-256 parity gate failure detection (candidate mismatch & baseline non-determinism)
  - 0-SSD (/proc/vmstat pswpin/pswpout == 0) gate failure detection and vmstat parsing
  - --sprint mode (1/10th physical-machine time defaults + explicit CLI overrides)
  - --preset-arms {all,sprint,r47} and --arms CSV filtering
  - --early-prune (bit-exact mismatch, SSD spill, non-zero exit, decode regression > prune-regress-pct)
  - --resume <prior-report.json> (matching env skips re-run; mismatched env re-runs; dry-run schedule)
  - rx7800xt_first_boot_ab.py --sprint convenience mode vs default behavior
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
import rx7800xt_first_boot_ab as first_boot_ab  # noqa: E402


EXPECTED_ALL_ARMS = [
    "baseline",
    "mmvq_il",
    "pcie_fast_link",
    "combo_mmvq_il_pcie_fast_link",
    "q8_inplace",
    "bf16_short_w32",
    "mmvq_il_rdna3",
    "suffix_prefill_overlap",
    "qsa_verify_fused",
    "spec_sampling_coupling",
    "turboquant_kv",
]


def _make_mix_stdout(output_text: str, prefill_tok_s: float, decode_tok_s: float) -> str:
    return (
        f"{output_text}\n"
        "--- METRICS ---\n"
        f"Prefill : 64 toks in 12.8 ms (0.20 ms/tok, {prefill_tok_s:.1f} tok/s)\n"
        f"Decode  : 64 toks (63 steps) in 1000.0 ms (15.87 ms/tok, {decode_tok_s:.2f} tok/s)\n"
    )


def _zero_vmstat(_path: Path) -> bench.VmstatSnapshot:
    return bench.VmstatSnapshot(pswpin=0, pswpout=0, pgmajfault=0)


def _env_key(env: Mapping[str, str]) -> Tuple[str, ...]:
    return tuple(env.get(k, "0") for k in bench.CONTROLLED_ENV_KEYS)


def _base_env_dict(**overrides: str) -> Dict[str, str]:
    d = {k: "0" for k in bench.CONTROLLED_ENV_KEYS}
    d.update(overrides)
    return d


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
            self.assertEqual(data["total_invocations"], 33)  # 11 default arms * 3 runs

            arm_names = [a["name"] for a in data["arms"]]
            self.assertEqual(arm_names, EXPECTED_ALL_ARMS)
            arm_map = {a["name"]: a for a in data["arms"]}
            self.assertEqual(arm_map["baseline"]["env_overrides"], _base_env_dict())
            self.assertEqual(
                arm_map["mmvq_il"]["env_overrides"],
                _base_env_dict(STRATA_HIP_MMVQ_IL="1"),
            )
            self.assertEqual(
                arm_map["pcie_fast_link"]["env_overrides"],
                _base_env_dict(STRATA_PCIE_FAST_LINK="1"),
            )
            self.assertEqual(
                arm_map["combo_mmvq_il_pcie_fast_link"]["env_overrides"],
                _base_env_dict(STRATA_HIP_MMVQ_IL="1", STRATA_PCIE_FAST_LINK="1"),
            )

            # Verify paired interleaved ordering: run 1 has all 11 arms, then run 2, then run 3
            schedule = data["paired_schedule"]
            self.assertEqual([s["run_index"] for s in schedule[:11]], [1] * 11)
            self.assertEqual([s["arm_name"] for s in schedule[:11]], arm_names)
            self.assertEqual([s["run_index"] for s in schedule[22:]], [3] * 11)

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
            self.assertEqual(data["total_invocations"], 26)  # 13 arms * 2 runs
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
        rates_by_env: Dict[Tuple[str, ...], List[float]] = {
            _env_key(_base_env_dict()): [60.0, 62.0, 58.0],  # baseline median = 60.0
            _env_key(_base_env_dict(STRATA_HIP_MMVQ_IL="1")): [63.0, 66.0, 64.0],  # median = 64.0 (+6.6667%)
            _env_key(_base_env_dict(STRATA_PCIE_FAST_LINK="1")): [60.1, 60.2, 60.0],  # median = 60.1 (+0.1667% -> HOLD)
            _env_key(_base_env_dict(STRATA_HIP_MMVQ_IL="1", STRATA_PCIE_FAST_LINK="1")): [
                66.0,
                69.0,
                67.5,
            ],  # median = 67.5 (+12.5%)
        }
        call_counts: Dict[Tuple[str, ...], int] = {}

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            self.assertNotIn("STRATA_DRIVE_TEMP", env)
            key = _env_key(env)
            idx = call_counts.get(key, 0)
            call_counts[key] = idx + 1
            rates = rates_by_env.get(key)
            tok_s = rates[idx] if rates is not None else 60.0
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
                vmstat_reader=_zero_vmstat,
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
        baseline_key = _env_key(_base_env_dict())

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            if _env_key(env) == baseline_key:
                counter["n"] += 1
                text = f"baseline run {counter['n']}"
            else:
                text = "baseline run 1"
            return 0, _make_mix_stdout(text, 1000.0, 60.0), "", 100.0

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
                vmstat_reader=_zero_vmstat,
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
        # Simulate swap-in during pcie_fast_link arm (3rd arm -> calls 5 and 6)
        call_idx = {"n": 0}
        state = {"in": 10, "out": 20}

        def vmstat_reader(_p: Path) -> bench.VmstatSnapshot:
            call_idx["n"] += 1
            if call_idx["n"] == 6:  # after pcie_fast_link
                state["in"] += 4
            return bench.VmstatSnapshot(state["in"], state["out"], 0)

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
                vmstat_reader=vmstat_reader,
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
        # Simulate swap-out during combo arm (4th arm -> calls 7 and 8)
        call_idx = {"n": 0}
        state = {"in": 0, "out": 0}

        def vmstat_reader(_p: Path) -> bench.VmstatSnapshot:
            call_idx["n"] += 1
            if call_idx["n"] == 8:  # after combo_mmvq_il_pcie_fast_link
                state["out"] += 2
            return bench.VmstatSnapshot(state["in"], state["out"], 0)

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
                vmstat_reader=vmstat_reader,
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            arms_by_name = {a["arm"]["name"]: a for a in report["summary"]["arms"]}
            combo = arms_by_name["combo_mmvq_il_pcie_fast_link"]
            self.assertFalse(combo["zero_ssd_ok"])
            self.assertEqual(combo["pswpout_delta_total"], 2)
            self.assertEqual(combo["verdict"], bench.VERDICT_REJECT)
            self.assertTrue(any("ZERO_SSD_VIOLATION" in f for f in combo["gate_failures"]))


class TestSprintPresetAndArmsFiltering(unittest.TestCase):
    def test_sprint_mode_defaults_and_10x_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "sprint.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--sprint",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            cfg = data["config"]
            self.assertTrue(cfg["sprint"])
            self.assertEqual(cfg["runs"], 1)
            self.assertEqual(cfg["max_tokens"], 32)
            self.assertEqual(cfg["timeout_s"], 60.0)
            self.assertTrue(cfg["early_prune"])
            self.assertEqual(cfg["preset_arms"], "sprint")

            arm_names = [a["name"] for a in data["arms"]]
            self.assertEqual(
                arm_names,
                ["baseline", "qsa_verify_fused", "spec_sampling_coupling", "q8_inplace"],
            )
            self.assertEqual(data["total_invocations"], 4)
            # Decode token budget: 4*1*32 = 128 vs default 11*3*64 = 2112 (16.5x reduction)
            for step in data["paired_schedule"]:
                self.assertIn("--max-tokens", step["command"])
                idx = step["command"].index("--max-tokens")
                self.assertEqual(step["command"][idx + 1], "32")

    def test_sprint_allows_explicit_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "sprint_override.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--sprint",
                    "--runs",
                    "2",
                    "--max-tokens",
                    "48",
                    "--timeout-s",
                    "120",
                    "--preset-arms",
                    "r47",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            cfg = data["config"]
            self.assertTrue(cfg["sprint"])
            self.assertEqual(cfg["runs"], 2)
            self.assertEqual(cfg["max_tokens"], 48)
            self.assertEqual(cfg["timeout_s"], 120.0)
            self.assertTrue(cfg["early_prune"])
            self.assertEqual(cfg["preset_arms"], "r47")
            self.assertEqual(data["total_invocations"], 10)  # 5 r47 arms * 2 runs

    def test_preset_arms_r47_and_sprint_subsets(self) -> None:
        all_arms = bench.build_arm_specs("/opt/strata/strata-mix")
        self.assertEqual(len(all_arms), 11)

        sprint_arms = bench.select_arm_specs(all_arms, preset_arms="sprint")
        self.assertEqual(
            [a.name for a in sprint_arms],
            ["baseline", "qsa_verify_fused", "spec_sampling_coupling", "q8_inplace"],
        )

        r47_arms = bench.select_arm_specs(all_arms, preset_arms="r47")
        self.assertEqual(
            [a.name for a in r47_arms],
            [
                "baseline",
                "suffix_prefill_overlap",
                "qsa_verify_fused",
                "spec_sampling_coupling",
                "turboquant_kv",
            ],
        )

    def test_custom_arms_csv_auto_prepends_baseline_and_rejects_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "custom_arms.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--arms",
                    "q8_inplace,turboquant_kv,q8_inplace",
                    "--runs",
                    "2",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                [a["name"] for a in data["arms"]],
                ["baseline", "q8_inplace", "turboquant_kv"],
            )
            self.assertEqual(data["total_invocations"], 6)

            with self.assertRaises(SystemExit) as ctx:
                bench.main(
                    [
                        "--model",
                        "/models/qwen4.mix",
                        "--arms",
                        "nonexistent_arm",
                        "--dry-run",
                    ]
                )
            self.assertEqual(ctx.exception.code, 2)


class TestEarlyPrune(unittest.TestCase):
    def test_early_prune_skips_remaining_runs_on_all_four_triggers(self) -> None:
        # Test all 4 early-prune triggers in a single 3-run paired execution:
        #   - mmvq_il: bit_exact mismatch on run 1 -> pruned
        #   - pcie_fast_link: SSD spill (pswpin +2) on run 1 -> pruned
        #   - q8_inplace: non-zero exit code on run 1 -> pruned
        #   - bf16_short_w32: decode regression -3.33% (< -1.5%) on run 1 -> pruned
        #   - qsa_verify_fused: healthy +5.0% -> runs all 3 runs!
        #   - spec_sampling_coupling: slight -0.83% (within 1.5%) -> runs all 3 runs!
        arm_calls: Dict[str, int] = {}
        current_arm = {"name": ""}
        swap_in = {"val": 0}

        def identify_arm(env: Mapping[str, str]) -> str:
            for k, name in (
                ("STRATA_HIP_MMVQ_IL", "mmvq_il"),
                ("STRATA_PCIE_FAST_LINK", "pcie_fast_link"),
                ("STRATA_Q8_INPLACE", "q8_inplace"),
                ("STRATA_HIP_BF16_SHORT_W32", "bf16_short_w32"),
                ("STRATA_QSA_VERIFY_FUSED", "qsa_verify_fused"),
                ("STRATA_SPEC_SAMPLING_COUPLING", "spec_sampling_coupling"),
            ):
                if env.get(k) == "1":
                    return name
            return "baseline"

        def mock_runner(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            name = identify_arm(env)
            current_arm["name"] = name
            arm_calls[name] = arm_calls.get(name, 0) + 1

            if name == "q8_inplace":
                return 2, "", "HIP launch failure", 50.0
            if name == "mmvq_il":
                return 0, _make_mix_stdout("WRONG TOKENS", 1000.0, 63.0), "", 100.0
            if name == "pcie_fast_link":
                swap_in["val"] += 2
                return 0, _make_mix_stdout("EXACT", 1000.0, 61.0), "", 100.0
            if name == "bf16_short_w32":
                return 0, _make_mix_stdout("EXACT", 1000.0, 58.0), "", 100.0  # -3.33% vs 60.0
            if name == "qsa_verify_fused":
                return 0, _make_mix_stdout("EXACT", 1000.0, 63.0), "", 100.0  # +5.0%
            if name == "spec_sampling_coupling":
                return 0, _make_mix_stdout("EXACT", 1000.0, 59.5), "", 100.0  # -0.83% (not pruned)
            return 0, _make_mix_stdout("EXACT", 1000.0, 60.0), "", 100.0

        def vmstat_reader(_p: Path) -> bench.VmstatSnapshot:
            return bench.VmstatSnapshot(pswpin=swap_in["val"], pswpout=0, pgmajfault=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "early_prune.json"
            rc = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--arms",
                    "mmvq_il,pcie_fast_link,q8_inplace,bf16_short_w32,qsa_verify_fused,spec_sampling_coupling",
                    "--runs",
                    "3",
                    "--early-prune",
                    "--prune-regress-pct",
                    "1.5",
                    "--out-json",
                    str(out_json),
                ],
                runner=mock_runner,
                vmstat_reader=vmstat_reader,
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            arms_by_name = {a["arm"]["name"]: a for a in report["summary"]["arms"]}

            # Pruned arms ran only once (saved 2 runs each = 8 runs skipped!)
            for pruned_name, expected_substr in (
                ("mmvq_il", "BIT_EXACT_MISMATCH"),
                ("pcie_fast_link", "ZERO_SSD_VIOLATION"),
                ("q8_inplace", "NONZERO_EXIT_CODE"),
                ("bf16_short_w32", "DECODE_REGRESSION"),
            ):
                self.assertEqual(arm_calls[pruned_name], 1, f"{pruned_name} should only run once")
                self.assertEqual(arms_by_name[pruned_name]["runs_completed"], 1)
                self.assertTrue(arms_by_name[pruned_name]["pruned_early"])
                self.assertIn(expected_substr, arms_by_name[pruned_name]["prune_reason"])

            # Non-pruned arms completed all 3 runs
            for kept_name in ("baseline", "qsa_verify_fused", "spec_sampling_coupling"):
                self.assertEqual(arm_calls[kept_name], 3, f"{kept_name} should run all 3 runs")
                self.assertEqual(arms_by_name[kept_name]["runs_completed"], 3)
                self.assertFalse(arms_by_name[kept_name]["pruned_early"])
                self.assertIsNone(arms_by_name[kept_name]["prune_reason"])

            self.assertEqual(arms_by_name["qsa_verify_fused"]["verdict"], bench.VERDICT_PROMOTE)
            self.assertEqual(arms_by_name["bf16_short_w32"]["verdict"], bench.VERDICT_ROLLBACK)


class TestResumeFromPriorReport(unittest.TestCase):
    def test_resume_skips_completed_matching_env_and_reruns_mismatched_env(self) -> None:
        phase1_calls: List[str] = []

        def identify_arm(env: Mapping[str, str]) -> str:
            for k, name in (
                ("STRATA_SUFFIX_PREFILL_OVERLAP", "suffix_prefill_overlap"),
                ("STRATA_QSA_VERIFY_FUSED", "qsa_verify_fused"),
                ("STRATA_SPEC_SAMPLING_COUPLING", "spec_sampling_coupling"),
                ("STRATA_TURBOQUANT_KV", "turboquant_kv"),
                ("STRATA_Q8_INPLACE", "q8_inplace"),
            ):
                if env.get(k) == "1":
                    return name
            return "baseline"

        def runner_phase1(
            cmd: Sequence[str],
            env: Mapping[str, str],
            timeout_s: float,
        ) -> Tuple[int, str, str, float]:
            name = identify_arm(env)
            phase1_calls.append(name)
            tok_s = 60.0 if name == "baseline" else 64.0
            return 0, _make_mix_stdout("EXACT", 1000.0, tok_s), "", 100.0

        with tempfile.TemporaryDirectory() as tmpdir:
            prior_json = Path(tmpdir) / "phase1_sprint.json"
            rc1 = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--preset-arms",
                    "sprint",
                    "--runs",
                    "2",
                    "--out-json",
                    str(prior_json),
                ],
                runner=runner_phase1,
                vmstat_reader=_zero_vmstat,
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(len(phase1_calls), 8)  # 4 sprint arms * 2 runs

            # Tamper with spec_sampling_coupling's env_overrides in prior report to simulate env drift
            prior_data = json.loads(prior_json.read_text(encoding="utf-8"))
            for obs in prior_data["observations"]:
                if obs["arm_name"] == "spec_sampling_coupling":
                    obs["env_overrides"]["STRATA_Q8_INPLACE"] = "1"
            prior_json.write_text(json.dumps(prior_data, indent=2), encoding="utf-8")

            # Now run r47 preset resuming from prior_json:
            #   - baseline: matching env -> SKIPPED (resumed)
            #   - qsa_verify_fused: matching env -> SKIPPED (resumed)
            #   - spec_sampling_coupling: mismatched env -> RE-RUN!
            #   - suffix_prefill_overlap: not in prior -> RUN!
            #   - turboquant_kv: not in prior -> RUN!
            phase2_calls: List[str] = []

            def runner_phase2(
                cmd: Sequence[str],
                env: Mapping[str, str],
                timeout_s: float,
            ) -> Tuple[int, str, str, float]:
                name = identify_arm(env)
                phase2_calls.append(name)
                return 0, _make_mix_stdout("EXACT", 1000.0, 63.0), "", 100.0

            resumed_json = Path(tmpdir) / "phase2_r47.json"
            rc2 = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--preset-arms",
                    "r47",
                    "--runs",
                    "2",
                    "--resume",
                    str(prior_json),
                    "--out-json",
                    str(resumed_json),
                ],
                runner=runner_phase2,
                vmstat_reader=_zero_vmstat,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(
                sorted(set(phase2_calls)),
                ["spec_sampling_coupling", "suffix_prefill_overlap", "turboquant_kv"],
            )
            self.assertEqual(len(phase2_calls), 6)  # 3 arms * 2 runs (4 runs saved!)

            resumed_report = json.loads(resumed_json.read_text(encoding="utf-8"))
            self.assertEqual(resumed_report["summary"]["resumed_arms"], ["baseline", "qsa_verify_fused"])
            arms_by_name = {a["arm"]["name"]: a for a in resumed_report["summary"]["arms"]}
            self.assertTrue(arms_by_name["baseline"]["resumed"])
            self.assertTrue(arms_by_name["qsa_verify_fused"]["resumed"])
            self.assertFalse(arms_by_name["spec_sampling_coupling"]["resumed"])
            self.assertFalse(arms_by_name["suffix_prefill_overlap"]["resumed"])
            self.assertFalse(arms_by_name["turboquant_kv"]["resumed"])
            self.assertTrue(resumed_report["summary"]["all_gates_passed"])

            # Verify --dry-run + --resume accurately reports remaining invocations only
            dry_resume_json = Path(tmpdir) / "dry_resume.json"
            rc3 = bench.main(
                [
                    "--model",
                    "/models/qwen4.mix",
                    "--engine",
                    "/opt/strata/strata-mix",
                    "--preset-arms",
                    "r47",
                    "--runs",
                    "2",
                    "--resume",
                    str(prior_json),
                    "--dry-run",
                    "--out-json",
                    str(dry_resume_json),
                ]
            )
            self.assertEqual(rc3, 0)
            dry_data = json.loads(dry_resume_json.read_text(encoding="utf-8"))
            self.assertEqual(dry_data["resumed_arms"], ["baseline", "qsa_verify_fused"])
            self.assertEqual(dry_data["total_invocations"], 6)


class TestFirstBootAbSprintMode(unittest.TestCase):
    def test_first_boot_ab_sprint_cuts_budget_and_preserves_default(self) -> None:
        default_sim = first_boot_ab.build_hardware_free_simulation(target_step="W32_SWIZZLE_LDS_GEMV")
        sprint_sim = first_boot_ab.build_hardware_free_simulation(
            target_step="W32_SWIZZLE_LDS_GEMV", sprint=True
        )

        self.assertFalse(default_sim["run_budget"]["sprint"])
        self.assertEqual(default_sim["run_budget"]["repeats"], 3)
        self.assertEqual(default_sim["run_budget"]["turns_per_task"], 20)
        self.assertEqual(default_sim["run_budget"]["tokens_per_turn"], 512)
        self.assertEqual(default_sim["run_budget"]["total_tokens_per_arm"], 30720)

        self.assertTrue(sprint_sim["run_budget"]["sprint"])
        self.assertEqual(sprint_sim["run_budget"]["repeats"], 1)
        self.assertEqual(sprint_sim["run_budget"]["turns_per_task"], 4)
        self.assertEqual(sprint_sim["run_budget"]["tokens_per_turn"], 256)
        self.assertEqual(sprint_sim["run_budget"]["total_tokens_per_arm"], 1024)

        # Verify PowerShell & Linux ROCm commands include sprint flags only when sprint=True
        ps_def = first_boot_ab.build_powershell_commands("W32_SWIZZLE_LDS_GEMV")
        ps_spr = first_boot_ab.build_powershell_commands("W32_SWIZZLE_LDS_GEMV", sprint=True)
        self.assertIn("--ctx 262144", ps_def["baseline"])
        self.assertNotIn("--repeats", ps_def["baseline"])
        self.assertIn("--ctx 32768", ps_spr["baseline"])
        self.assertIn("--repeats 1 --turns 4 --max-tokens 256", ps_spr["baseline"])
        self.assertIn("--sprint", ps_spr["evaluate"])

        lx_def = first_boot_ab.build_linux_rocm_commands("W32_SWIZZLE_LDS_GEMV")
        lx_spr = first_boot_ab.build_linux_rocm_commands("W32_SWIZZLE_LDS_GEMV", sprint=True)
        self.assertIn("--ctx 262144", lx_def["candidate"])
        self.assertIn("--ctx 32768", lx_spr["candidate"])
        self.assertIn("--repeats 1 --turns 4 --max-tokens 256", lx_spr["candidate"])

        # CLI --sprint --dry-run --json-out
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "fb_sprint.json"
            rc = first_boot_ab.main(
                ["--dry-run", "--sprint", "--step", "W32_SWIZZLE_LDS_GEMV", "--json-out", str(out_path)]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["run_budget"]["sprint"])
            self.assertEqual(payload["ab_results"][0]["economics"]["turns_per_task"], 4)
            self.assertEqual(payload["ab_results"][0]["economics"]["tokens_per_turn"], 256)


if __name__ == "__main__":
    unittest.main()
