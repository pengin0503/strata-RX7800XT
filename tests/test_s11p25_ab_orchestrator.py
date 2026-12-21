#!/usr/bin/env python3
"""Unit tests for Session 11 Part 25 (Wave 11 — caldera + crucible-strix-halo + Avalon Cross-Repo SOTA Edition) RX 7800 XT A/B orchestrator."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "rx7800xt_s11p25_ab_orchestrator.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_s11p25_ab_orchestrator as orch  # noqa: E402


class TestS11P25AbOrchestrator(unittest.TestCase):
    def test_wave11_8_arms_default_on_and_zero_mix(self) -> None:
        arms = orch.select_arms("all", include_cumulative=False)
        self.assertEqual(len(arms), 8)
        orch.assert_no_mix_references(arms)

        actual_vars = {a.env_var for a in arms}
        expected_vars = {
            "STRATA_SWIFT_W11_VEC4_MOE_COMBINE",
            "STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER",
            "STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE",
            "STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL",
            "STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA",
            "STRATA_W11_LDS_ONLY_BARRIER_SHUF_T",
            "STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA",
            "STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE",
        }
        self.assertEqual(actual_vars, expected_vars)
        for arm in arms:
            self.assertTrue(arm.default_on, f"{arm.arm_id} should be default_on=True")
            self.assertEqual(arm.wave, 11)
            self.assertEqual(arm.env_toggles[0][1], "0")
            self.assertEqual(arm.env_toggles[0][2], "1")
            self.assertIn(
                arm.source_repo,
                ("yassinsolim/caldera", "jaedync/crucible-strix-halo", "freriadoc/Avalon"),
            )

        self.assertEqual(len(orch.select_arms("swift")), 6)
        self.assertEqual(len(orch.select_arms("glimmer")), 2)

    def test_cumulative_55_arms_and_ablation_matrix(self) -> None:
        self.assertEqual(len(orch.WAVE5_ARMS), 8)
        self.assertEqual(len(orch.WAVE6_ARMS), 8)
        self.assertEqual(len(orch.WAVE7_ARMS), 7)
        self.assertEqual(len(orch.WAVE8_ARMS), 8)
        self.assertEqual(len(orch.WAVE9_ARMS), 8)
        self.assertEqual(len(orch.WAVE10_ARMS), 8)
        self.assertEqual(len(orch.AB_ARMS), 8)
        cum = orch.select_arms("all", include_cumulative=True)
        self.assertEqual(len(cum), 55)
        orch.assert_no_mix_references(cum)

        pairs = orch.build_cumulative_pairs(engine="all", base_env={})
        self.assertEqual(len(pairs), 2)
        self.assertEqual(sum(p["arm_count"] for p in pairs), 55)
        for p in pairs:
            self.assertEqual(p["waves"], [5, 6, 7, 8, 9, 10, 11])
            self.assertEqual(p["all_off_env"]["STRATA_KV_FP8"], "0")
            self.assertEqual(p["all_off_env"]["STRATA_HC_Q8"], "0")
            self.assertEqual(p["all_on_env"]["STRATA_KV_FP8"], "0")
            self.assertEqual(p["all_on_env"]["STRATA_HC_Q8"], "0")
            self.assertNotIn("GPU_MAX_HW_QUEUES", p["all_on_env"])
            for v in p["env_vars"]:
                self.assertEqual(p["all_off_env"][v], "0")
                self.assertEqual(p["all_on_env"][v], "1")

        ablation = orch.build_ablation_matrix(engine="all", base_env={})
        self.assertEqual(len(ablation), 55)
        for row in ablation:
            self.assertEqual(row["leave_one_out_value"], "0")
            self.assertEqual(row["all_on_value"], "1")
            self.assertEqual(row["other_arms_on_count"], 54)
            self.assertIsNone(row["loo_tok_s"])
            self.assertIsNone(row["all_on_tok_s"])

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

    def test_locked_env_invariants_enforced(self) -> None:
        with self.assertRaises(orch.InvariantViolationError) as ctx1:
            orch.enforce_locked_env({"STRATA_KV_FP8": "1"}, {})
        self.assertEqual(ctx1.exception.code, "INVARIANT_STRATA_KV_FP8")

        with self.assertRaises(orch.InvariantViolationError) as ctx2:
            orch.enforce_locked_env({"STRATA_HC_Q8": "1"}, {})
        self.assertEqual(ctx2.exception.code, "INVARIANT_STRATA_HC_Q8")

        with self.assertRaises(orch.InvariantViolationError) as ctx3:
            orch.enforce_locked_env({"GPU_MAX_HW_QUEUES": "4"}, {})
        self.assertEqual(ctx3.exception.code, "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

        with self.assertRaises(orch.InvariantViolationError) as ctx4:
            orch.enforce_locked_env({}, {"GPU_MAX_HW_QUEUES": "2"})
        self.assertEqual(ctx4.exception.code, "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

        bad_env = dict(os.environ)
        bad_env["GPU_MAX_HW_QUEUES"] = "4"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--json-plan", "--engine", "all"],
            capture_output=True,
            text=True,
            env=bad_env,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error_code"], "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES")

    def test_swap_delta_and_scr_audit(self) -> None:
        self.assertEqual(orch.check_swap_delta((0, 0), (0, 0)), (0, 0))
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.check_swap_delta((1, 2), (1, 3))
        self.assertEqual(ctx.exception.code, "SWAP_DELTA_NONZERO")

        ok_res = orch.parse_llvm_readelf_notes_scr(".name: k1\n.private_segment_fixed_size: 0\n")
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.max_scratch_bytes, 0)

        bad_res = orch.parse_llvm_readelf_notes_scr(".name: k_bad\n.private_segment_fixed_size: 24\n")
        self.assertFalse(bad_res.ok)
        self.assertEqual(bad_res.max_scratch_bytes, 24)

    def test_rdna3_disasm_audit(self) -> None:
        valid = "\n".join([
            "v_dual_fmamk_f32 v0, v1, 0x3f800000, v2 :: v_dual_mov_b32 v3, v4",
            "v_dot4_i32_iu8 v5, v6, v7, v5",
            "v_wmma_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]",
            "v_pk_fma_f16 v12, v13, v14, v12",
            "ds_swizzle_b32 v15, v16 offset:swizzle(QUAD_PERM,1,0,3,2)",
            "v_bfe_u32 v17, v18, 0, 4",
            "v_perm_b32 v19, v20, v21, v22",
            "v_exp_f32 v23, v24",
            "v_rsq_f32 v25, v26",
        ])
        self.assertTrue(orch.audit_rdna3_asm_disasm(valid).ok)
        bad = orch.audit_rdna3_asm_disasm(valid + "\nv_dot4_i32_i8 v27, v28, v29, v27\n")
        self.assertFalse(bad.ok)
        self.assertIn("v_dot4_i32_i8", bad.forbidden_hits)

    def test_token_hash_parity_and_measurements_delta(self) -> None:
        h1 = orch.hash_token_ids([10, 20, 30])
        h2 = orch.hash_token_ids([10, 20, 30])
        h3 = orch.hash_token_ids([10, 20, 31])
        self.assertTrue(orch.verify_token_hash_parity(h1, h2, "w11_lds_only_barrier_shuf_t"))
        with self.assertRaises(orch.InvariantViolationError) as ctx:
            orch.verify_token_hash_parity(h1, h3, "w11_lds_only_barrier_shuf_t")
        self.assertEqual(ctx.exception.code, "TOKEN_HASH_MISMATCH")

        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata"
            binary.write_bytes(b"fixture binary")
            prompt = Path(tmp) / "prompt.ids"
            prompt.write_bytes(b"10 20 30")
            model = Path(tmp) / "swift.gguf"
            model.touch()
            plan = orch.build_plan(engine="swift", base_env={}, swift_bin=str(binary),
                                   swift_model=str(model), prompt_file=str(prompt))
            arm = next(a for a in plan if a.arm_id == "w11_lds_only_barrier_shuf_t")
            binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
            prompt_sha = hashlib.sha256(prompt.read_bytes()).hexdigest()
            receipt = {
                "control_tok_s": 4866.41, "candidate_tok_s": 5109.73,
                "control_ms": 1683.0, "candidate_ms": 1602.8,
                "swap_before": [0, 0], "swap_after": [0, 0],
                "swap_used_kib_before": 0, "swap_used_kib_after": 0,
                "scr_max_bytes": 0, "scr_kernels_checked": 1,
                "scr_binary_sha256": binary_sha,
            }
            for side in ("control", "candidate"):
                receipt[f"{side}_token_ids"] = list(range(orch.AB_OUTPUT_TOKENS))
                receipt[f"{side}_binary_sha256"] = binary_sha
                receipt[f"{side}_prompt_sha256"] = prompt_sha
                receipt[f"{side}_argv_sha256"] = arm.argv_sha256
                receipt[f"{side}_exit_code"] = 0
            for field, value in (
                ("control_tok_s", float("nan")), ("candidate_tok_s", 0),
                ("candidate_token_ids", []), ("control_token_ids", [0]),
                ("swap_after", [0]), ("scr_kernels_checked", 0),
                ("scr_binary_sha256", "0" * 64), ("candidate_prompt_sha256", "0" * 64),
                ("candidate_argv_sha256", "0" * 64), ("control_exit_code", 2),
            ):
                with self.subTest(field=field), self.assertRaises(orch.InvariantViolationError):
                    orch.apply_measurements(plan, {arm.arm_id: dict(receipt, **{field: value})})
                self.assertEqual(arm.status, "PLANNED")
            orch.apply_measurements(plan, {arm.arm_id: receipt})
            self.assertEqual(arm.status, "PASS")
            self.assertEqual(arm.delta_vs_control_tok_s, 243.32)
            self.assertEqual(arm.delta_vs_control_pct, 5.0)
            self.assertEqual(arm.swap_delta, [0, 0])
            self.assertTrue(arm.token_parity_ok)

    def test_plan_matches_native_cli_and_passes_glimmer_text_not_path(self) -> None:
        swift = orch.build_arm_command("swift", default_context=4096)
        swift_src = (REPO_ROOT / "engine/src/program/generate.cpp").read_text()
        self.assertNotIn("--ctx", swift)
        for flag in ("--native", "--tokens-file", "--max-context", "--max-new"):
            self.assertIn(flag, swift)
            self.assertIn(f'a == "{flag}"', swift_src)
        glimmer_src = (REPO_ROOT / "engine/src/glimmer/glimmer_main.cpp").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "with spaces.txt"
            prompt = "日本語で strata-mix と比較。\r\n二行目"
            p.write_bytes(prompt.encode())
            plan = orch.build_plan(engine="glimmer", base_env={}, prompt_file=str(p))
            cmd = plan[0].control_cmd
            self.assertEqual(cmd[0], "build-glimmer-ninja/strata-glimmer")
            self.assertEqual(cmd[cmd.index("--prompt") + 1], prompt)
            for flag in ("--run-gpu", "--dflash-model", "--max-tokens", "--ctx", "--prompt"):
                self.assertIn(flag, cmd)
                self.assertIn(f'arg == "{flag}"', glimmer_src)

    def test_empty_receipt_is_rejected_by_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty-receipt.json"
            path.write_text('{"glimmer_w11_dflash2_flat_qsa": {}}')
            proc = subprocess.run([sys.executable, str(SCRIPT_PATH), "--engine", "glimmer",
                                   "--measurements-json", str(path), "--json"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(json.loads(proc.stdout)["error_code"], "INCOMPLETE_MEASUREMENT")
        self.assertFalse(orch.parse_llvm_readelf_notes_scr("no device code notes").ok)

    def test_cli_json_plan_integrates_rocm_verify_and_no_fabricated_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "s11p25_plan.json"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--json-plan", "--engine", "all", "--json-out", str(json_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json_out.is_file())
            data = json.loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["wave11_arm_count"], 8)
            self.assertEqual(data["cumulative_arm_count"], 55)
            self.assertEqual(data["ablation_count"], 55)
            self.assertEqual(
                data["rocm_verify_plan"]["command"],
                ["python3", "tools/rx7800xt_rocm102_asm_verify.py", "--rocm-compile"],
            )
            for arm in data["arms"]:
                self.assertIsNone(arm["control_tok_s"])
                self.assertIsNone(arm["candidate_tok_s"])
                self.assertNotEqual(arm["engine"], "mix")

    def test_cli_dry_run_and_self_test(self) -> None:
        proc_dry = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--engine", "all", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_dry.returncode, 0, proc_dry.stderr)
        dry_data = json.loads(proc_dry.stdout)
        self.assertTrue(dry_data["ok"])
        self.assertEqual(dry_data["mode"], "dry-run")
        self.assertEqual(dry_data["cumulative_arm_count"], 55)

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
