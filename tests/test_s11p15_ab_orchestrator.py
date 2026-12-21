#!/usr/bin/env python3
"""Unit tests for Session 11 Part 15 RX 7800 XT A/B orchestrator (Glimmer + Swift only)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "rx7800xt_s11p15_ab_orchestrator.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_s11p15_ab_orchestrator as orch  # noqa: E402


class TestS11P15AbOrchestrator(unittest.TestCase):
    def test_all_8_arms_present_and_zero_mix(self) -> None:
        arms = orch.select_arms("all")
        self.assertEqual(len(arms), 8)
        orch.assert_no_mix_references(arms)

        by_env = {a.env_var: a for a in arms}
        expected_envs = {
            "STRATA_PF_H11P_W2",
            "STRATA_PF_GDN_WMMA_DV_SPLIT",
            "STRATA_PF_GR_UPMIX_4S",
            "STRATA_PF_FUSE_QKVZ",
            "STRATA_SWIFT_1M_PLAN",
            "STRATA_GLIMMER_PF64_W2",
            "STRATA_GLIMMER_DF2_DRAFT_FUSE",
            "STRATA_GLIMMER_LORA_PACKED",
        }
        self.assertEqual(set(by_env.keys()), expected_envs)
        self.assertEqual(by_env["STRATA_SWIFT_1M_PLAN"].modes, ("M1_K256", "M2_248K"))

        swift_arms = orch.select_arms("swift")
        glimmer_arms = orch.select_arms("glimmer")
        self.assertEqual(len(swift_arms), 5)
        self.assertEqual(len(glimmer_arms), 3)

    def test_mix_engine_rejected(self) -> None:
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.select_arms("mix")
        self.assertEqual(ctx.exception.code, "FORBIDDEN_ENGINE_MIX")

    def test_kv_fp8_and_hc_q8_invariants_blocked(self) -> None:
        with self.assertRaises(orch.InvariantViolationError) as ctx1:
            orch.enforce_locked_env({"STRATA_KV_FP8": "1", "STRATA_HC_Q8": "0"}, "STRATA_PF_H11P_W2", "1")
        self.assertEqual(ctx1.exception.code, "INVARIANT_STRATA_KV_FP8")

        with self.assertRaises(orch.InvariantViolationError) as ctx2:
            orch.enforce_locked_env({"STRATA_KV_FP8": "0", "STRATA_HC_Q8": "1"}, "STRATA_PF_H11P_W2", "1")
        self.assertEqual(ctx2.exception.code, "INVARIANT_STRATA_HC_Q8")

        ok_env = orch.enforce_locked_env({}, "STRATA_PF_H11P_W2", "1")
        self.assertEqual(ok_env["STRATA_KV_FP8"], "0")
        self.assertEqual(ok_env["STRATA_HC_Q8"], "0")
        self.assertEqual(ok_env["STRATA_PF_H11P_W2"], "1")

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
        .name: swift_pf_h11p_w2
        .private_segment_fixed_size: 0
        .name: glimmer_pf64_w2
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
        self.assertTrue(orch.verify_token_hash_parity(h_a, h_b, "swift_pf_h11p_w2"))
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.verify_token_hash_parity(h_a, h_c, "swift_pf_h11p_w2")
        self.assertEqual(ctx.exception.code, "TOKEN_HASH_MISMATCH")

    def test_cli_dry_run_json_and_no_fabricated_metrics(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--engine", "all", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["arm_count"], 8)
        for arm in data["arms"]:
            self.assertIsNone(arm["control_tok_s"])
            self.assertIsNone(arm["candidate_tok_s"])
            self.assertIsNone(arm["control_ms"])
            self.assertIsNone(arm["candidate_ms"])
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
