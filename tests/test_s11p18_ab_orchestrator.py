#!/usr/bin/env python3
"""Unit tests for Session 11 Part 18 (Wave 4) RX 7800 XT A/B orchestrator (Swift + Glimmer only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "rx7800xt_s11p18_ab_orchestrator.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_s11p18_ab_orchestrator as orch  # noqa: E402


class TestS11P18AbOrchestrator(unittest.TestCase):
    def test_all_8_arms_present_and_zero_mix(self) -> None:
        arms = orch.select_arms("all")
        self.assertEqual(len(arms), 8)
        orch.assert_no_mix_references(arms)

        by_id = {a.arm_id: a for a in arms}
        expected_ids = {
            "swift_kq_t26_head2bit_w4",
            "swift_moe_q81_parity_w4",
            "swift_pf_gdn_kvq_w4",
            "swift_longctx_sdma_trim_w4",
            "swift_hipgraph_contract_w4",
            "glimmer_global_sk16_w4",
            "glimmer_multilora_w4",
            "glimmer_draft_w4",
        }
        self.assertEqual(set(by_id.keys()), expected_ids)

        # Verify exact opt-in env toggle mapping
        self.assertEqual(
            by_id["swift_kq_t26_head2bit_w4"].env_toggles,
            (("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["swift_moe_q81_parity_w4"].env_toggles,
            (("STRATA_SWIFT_MOE_Q81_PARITY_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["swift_pf_gdn_kvq_w4"].env_toggles,
            (("STRATA_PF_GDN_KVQ_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["swift_longctx_sdma_trim_w4"].env_toggles,
            (("STRATA_SWIFT_LONGCTX_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["swift_hipgraph_contract_w4"].env_toggles,
            (("STRATA_SWIFT_GRAPH_GUARD_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["glimmer_global_sk16_w4"].env_toggles,
            (("STRATA_GLIMMER_GLOBAL_Q8_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["glimmer_multilora_w4"].env_toggles,
            (("STRATA_GLIMMER_MULTILORA_W4", "0", "1"),),
        )
        self.assertEqual(
            by_id["glimmer_draft_w4"].env_toggles,
            (("STRATA_GLIMMER_DRAFT_W4", "0", "1"),),
        )

        # Verify exact RX7800XT_MEASURED_LEDGER.md baselines
        self.assertEqual(by_id["swift_kq_t26_head2bit_w4"].baseline_tok_s, 224.76)
        self.assertEqual(by_id["swift_kq_t26_head2bit_w4"].baseline_ms, 14.42)
        self.assertEqual(by_id["swift_moe_q81_parity_w4"].baseline_tok_s, 224.76)
        self.assertEqual(by_id["swift_pf_gdn_kvq_w4"].baseline_tok_s, 4866.41)
        self.assertEqual(by_id["swift_pf_gdn_kvq_w4"].baseline_ms, 1683.0)
        self.assertEqual(by_id["swift_longctx_sdma_trim_w4"].secondary_baseline_tok_s, 129.34)
        self.assertEqual(by_id["swift_hipgraph_contract_w4"].baseline_tok_s, 224.76)
        self.assertEqual(by_id["glimmer_global_sk16_w4"].baseline_tok_s, 58.22)
        self.assertEqual(by_id["glimmer_global_sk16_w4"].secondary_baseline_ms, 52.74)
        self.assertEqual(by_id["glimmer_multilora_w4"].baseline_tok_s, 58.22)
        self.assertEqual(by_id["glimmer_draft_w4"].baseline_tok_s, 84.16)
        self.assertEqual(by_id["glimmer_draft_w4"].baseline_ms, 54.53)

        swift_arms = orch.select_arms("swift")
        glimmer_arms = orch.select_arms("glimmer")
        self.assertEqual(len(swift_arms), 5)
        self.assertEqual(len(glimmer_arms), 3)

    def test_mix_and_strata_mix_rejected(self) -> None:
        for bad in ("mix", "strata-mix"):
            with self.assertRaises(orch.InvariantViolationError) as ctx:
                orch.select_arms(bad)
            self.assertEqual(ctx.exception.code, "FORBIDDEN_ENGINE_MIX")

        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--engine", "mix", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error_code"], "FORBIDDEN_ENGINE_MIX")

    def test_kv_fp8_hc_q8_and_gpu_max_hw_queues_blocked(self) -> None:
        with self.assertRaises(orch.InvariantViolationError) as ctx1:
            orch.enforce_locked_env({"STRATA_KV_FP8": "1", "STRATA_HC_Q8": "0"}, {"STRATA_SWIFT_KQ_T26_HEAD2BIT_W4": "1"})
        self.assertEqual(ctx1.exception.code, "INVARIANT_STRATA_KV_FP8")

        with self.assertRaises(orch.InvariantViolationError) as ctx2:
            orch.enforce_locked_env({"STRATA_KV_FP8": "0", "STRATA_HC_Q8": "1"}, {"STRATA_SWIFT_KQ_T26_HEAD2BIT_W4": "1"})
        self.assertEqual(ctx2.exception.code, "INVARIANT_STRATA_HC_Q8")

        with self.assertRaises(orch.InvariantViolationError) as ctx3:
            orch.enforce_locked_env({"GPU_MAX_HW_QUEUES": "2"}, {"STRATA_SWIFT_KQ_T26_HEAD2BIT_W4": "1"})
        self.assertEqual(ctx3.exception.code, "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

        with self.assertRaises(orch.InvariantViolationError) as ctx4:
            orch.enforce_locked_env({}, {"GPU_MAX_HW_QUEUES": "1"})
        self.assertEqual(ctx4.exception.code, "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

        # Verify CLI also fails when GPU_MAX_HW_QUEUES is set in environment
        bad_env = dict(os.environ)
        bad_env["GPU_MAX_HW_QUEUES"] = "4"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--engine", "all", "--json"],
            capture_output=True,
            text=True,
            env=bad_env,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error_code"], "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

        ok_env = orch.enforce_locked_env({}, {"STRATA_GLIMMER_GLOBAL_Q8_W4": "1", "STRATA_GLIMMER_DRAFT_W4": "1"})
        self.assertEqual(ok_env["STRATA_KV_FP8"], "0")
        self.assertEqual(ok_env["STRATA_HC_Q8"], "0")
        self.assertEqual(ok_env["STRATA_GLIMMER_GLOBAL_Q8_W4"], "1")
        self.assertEqual(ok_env["STRATA_GLIMMER_DRAFT_W4"], "1")
        self.assertNotIn("GPU_MAX_HW_QUEUES", ok_env)

    def test_swap_delta_check_and_vmstat_reader(self) -> None:
        self.assertEqual(orch.check_swap_delta((0, 0), (0, 0)), (0, 0))
        with self.assertRaises(orch.InvariantViolationError) as ctx_in:
            orch.check_swap_delta((5, 5), (6, 5))
        self.assertEqual(ctx_in.exception.code, "SWAP_DELTA_NONZERO")
        with self.assertRaises(orch.InvariantViolationError) as ctx_out:
            orch.check_swap_delta((5, 5), (5, 9))
        self.assertEqual(ctx_out.exception.code, "SWAP_DELTA_NONZERO")

        with tempfile.TemporaryDirectory() as tmp:
            vm = Path(tmp) / "vmstat"
            vm.write_text("nr_free_pages 12345\npswpin 42\npswpout 7\n", encoding="utf-8")
            self.assertEqual(orch.read_vmstat_swap(vm), (42, 7))

    def test_scr_audit_parser_accepts_zero_rejects_nonzero(self) -> None:
        clean_notes = """
        .name: swift_kq_t26_head2bit_w4
        .private_segment_fixed_size: 0
        .name: glimmer_draft_w4
        scratch_size: 0
        """
        res_clean = orch.parse_llvm_readelf_notes_scr(clean_notes)
        self.assertTrue(res_clean.ok)
        self.assertEqual(res_clean.kernels_checked, 2)
        self.assertEqual(res_clean.max_scratch_bytes, 0)

        spill_notes = """
        .name: bad_spill_kernel
        .private_segment_fixed_size: 32
        """
        res_spill = orch.parse_llvm_readelf_notes_scr(spill_notes)
        self.assertFalse(res_spill.ok)
        self.assertEqual(res_spill.max_scratch_bytes, 32)
        self.assertEqual(res_spill.offenders[0]["kernel"], "bad_spill_kernel")

    def test_token_hash_parity(self) -> None:
        h_a = orch.hash_token_ids([1, 2, 3, 4])
        h_b = orch.hash_token_ids([1, 2, 3, 4])
        h_c = orch.hash_token_ids([1, 2, 3, 5])
        self.assertTrue(orch.verify_token_hash_parity(h_a, h_b, "swift_kq_t26_head2bit_w4"))
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.verify_token_hash_parity(h_a, h_c, "swift_kq_t26_head2bit_w4")
        self.assertEqual(ctx.exception.code, "TOKEN_HASH_MISMATCH")

    def test_auto_delta_computation_and_apply_measurements(self) -> None:
        plan = orch.build_plan(engine="swift", base_env={})
        orch.apply_measurements(
            plan,
            {
                "swift_pf_gdn_kvq_w4": {
                    "control_tok_s": 4866.41,
                    "candidate_tok_s": 5109.73,
                    "control_ms": 1683.0,
                    "candidate_ms": 1602.8,
                    "swap_before": [10, 20],
                    "swap_after": [10, 20],
                    "scr_max_bytes": 0,
                    "control_token_ids": [1, 2, 3],
                    "candidate_token_ids": [1, 2, 3],
                }
            },
        )
        arm = next(a for a in plan if a.arm_id == "swift_pf_gdn_kvq_w4")
        self.assertEqual(arm.status, "PASS")
        self.assertEqual(arm.delta_vs_baseline_tok_s, 243.32)
        self.assertEqual(arm.delta_vs_baseline_pct, 5.0)
        self.assertEqual(arm.delta_vs_baseline_ms, -80.2)
        self.assertEqual(arm.swap_delta, [0, 0])
        self.assertEqual(arm.scr_max_bytes, 0)
        self.assertTrue(arm.token_parity_ok)

    def test_apply_measurements_rejects_nonzero_scr(self) -> None:
        plan = orch.build_plan(engine="glimmer", base_env={})
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.apply_measurements(
                plan,
                {
                    "glimmer_draft_w4": {
                        "control_tok_s": 84.16,
                        "candidate_tok_s": 86.00,
                        "scr_max_bytes": 8,
                    }
                },
            )
        self.assertEqual(ctx.exception.code, "SCR_AUDIT_FAILED")

    def test_cli_dry_run_json_out_and_no_fabricated_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "s11p18.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--engine",
                    "all",
                    "--json",
                    "--json-out",
                    str(json_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json_out.is_file())
            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(data["ok"])
            self.assertEqual(data["arm_count"], 8)
            self.assertIn("GPU_MAX_HW_QUEUES", data["forbidden_env_vars"])
            for arm in data["arms"]:
                self.assertIsNone(arm["control_tok_s"])
                self.assertIsNone(arm["candidate_tok_s"])
                self.assertIsNone(arm["control_ms"])
                self.assertIsNone(arm["candidate_ms"])
                self.assertIsNone(arm["delta_vs_baseline_tok_s"])
                self.assertNotEqual(arm["engine"], "mix")

    def test_cli_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--self-test", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["checks_passed"], data["checks_total"])


if __name__ == "__main__":
    unittest.main()
