#!/usr/bin/env python3
"""Adversarial hardware-free tests for HIP prototypes, gfx1101 shape LUT autotuner,
and RDNA3 roofline auditor.

Covers degenerate-shape edge cases (M=1, N=1, K=0, unaligned K), VRAM > 16 GiB
guards, Tree-Verify 61.4 MiB GDN guard, and W32 wavefront invariants.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_rdna3_roofline as roofline  # noqa: E402
import gfx1101_shape_lut_autotuner as autotuner  # noqa: E402
import verify_hip_prototypes as hip_gate  # noqa: E402


class TestDegenerateShapesAndAutotuner(unittest.TestCase):
    """Degenerate matrix shapes (M=1, N=1, K=0, unaligned K) in gfx1101_shape_lut_autotuner."""

    def test_k_zero_and_non_positive_dims_raise_value_error(self) -> None:
        for n, k in ((1, 0), (0, 1), (0, 0), (4096, -1), (-1, 4096)):
            with self.subTest(n=n, k=k):
                with self.assertRaises(ValueError):
                    autotuner.generate_candidate_space(n=n, k=k)

    def test_classify_non_positive_grid_or_params_raise(self) -> None:
        for kwargs in (
            {"grid_x": 0},
            {"grid_x": -1},
            {"grid_x": 1, "cu_count": 0},
            {"grid_x": 1, "rows_per_block": 0},
            {"grid_x": 1, "split_k": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    autotuner.classify_60cu_tail_effect(**kwargs)

    def test_m_equals_1_lut_lookup_and_fallback(self) -> None:
        lut_payload = {
            "schema_version": autotuner.SCHEMA_VERSION,
            "arch": autotuner.GFX1101_ARCH,
            "cu_count": autotuner.GFX1101_CU_COUNT,
            "rocm_version": autotuner.ROCM_VERSION,
            "model_signature": "qwen4-35b-a3b-iq3xxs",
            "defaults": {"nwarps": 4, "rows_per_block": 4, "split_k": 1, "waves_per_eu": 0},
            "shapes": [
                {
                    "shape_id": "m1_decode",
                    "op_name": "mmvq_q4",
                    "kernel_family": "mix1",
                    "n": 1,
                    "k": 4096,
                    "m_range": [1, 1],
                    "launch": {"nwarps": 2, "rows_per_block": 1, "split_k": 2, "waves_per_eu": 2},
                }
            ],
        }
        valid, errors = autotuner.validate_lut_data(lut_payload)
        self.assertTrue(valid, msg=f"Unexpected validation errors: {errors}")

        with tempfile.TemporaryDirectory() as tmpdir:
            lut_path = Path(tmpdir) / "m1_lut.json"
            lut_path.write_text(json.dumps(lut_payload), encoding="utf-8")
            res = autotuner.load_runtime_lut(lut_path=lut_path)
            self.assertTrue(res.loaded)
            self.assertEqual(
                res.lookup_launch(op_name="mmvq_q4", n=1, k=4096, m=1),
                {"nwarps": 2, "rows_per_block": 1, "split_k": 2, "waves_per_eu": 2},
            )
            # m=2 is outside m_range=[1, 1], so it must fall back to defaults
            self.assertEqual(
                res.lookup_launch(op_name="mmvq_q4", n=1, k=4096, m=2),
                lut_payload["defaults"],
            )

    def test_n_equals_1_unfiltered_candidates_have_grid_x_1(self) -> None:
        cands = autotuner.generate_candidate_space(n=1, k=4096, filter_tail_effect=False)
        self.assertGreater(len(cands), 0)
        self.assertTrue(all(c.grid_x == 1 for c in cands))
        self.assertTrue(all(c.total_workgroups == c.split_k for c in cands))

    @unittest.expectedFailure
    def test_n_equals_1_filter_tail_effect_should_not_return_empty_list(self) -> None:
        # BUG: With N=1, all split_k in (1,2,4) yield total_wg in (1,2,4) which satisfies
        # 1 <= (total_wg % 60) <= 20 and total_wg < 180, so filter_tail_effect=True returns [].
        cands = autotuner.generate_candidate_space(n=1, k=4096, filter_tail_effect=True)
        self.assertGreater(len(cands), 0, "filter_tail_effect=True returned empty list for N=1")

    @unittest.expectedFailure
    def test_n_equals_1_grid_x_1_should_classify_as_underfilled_not_tail_effect(self) -> None:
        # BUG: grid_x=1 (1/60th of GPU) is classified as 'tail_effect' instead of 'underfilled'.
        rep = autotuner.classify_60cu_tail_effect(grid_x=1, cu_count=60, rows_per_block=1, split_k=1)
        self.assertEqual(rep.classification, "underfilled")

    @unittest.expectedFailure
    def test_unaligned_tiny_k_should_not_emit_k_per_split_zero(self) -> None:
        # BUG: K=3 with split_k=4 produces k_per_split = 3 // 4 = 0 as an emitted candidate.
        cands = autotuner.generate_candidate_space(n=4096, k=3)
        self.assertTrue(
            all(c.k_per_split > 0 for c in cands),
            f"Found zero-work split_k candidate: {[c for c in cands if c.k_per_split == 0]}",
        )

    def test_validate_lut_data_should_reject_malformed_m_range(self) -> None:
        # Regression check: validate_lut_data rejects malformed m_range.
        bad_lut = {
            "schema_version": autotuner.SCHEMA_VERSION,
            "arch": autotuner.GFX1101_ARCH,
            "cu_count": autotuner.GFX1101_CU_COUNT,
            "rocm_version": autotuner.ROCM_VERSION,
            "model_signature": "bad-m-range",
            "shapes": [
                {
                    "shape_id": "s0",
                    "op_name": "mmvq",
                    "kernel_family": "mix1",
                    "n": 64,
                    "k": 128,
                    "m_range": ["bad", "range"],
                    "launch": {"nwarps": 4, "rows_per_block": 4, "split_k": 1},
                }
            ],
        }
        valid, _errors = autotuner.validate_lut_data(bad_lut)
        self.assertFalse(valid, "validate_lut_data accepted non-integer m_range")


class TestVramOver16GiBGuards(unittest.TestCase):
    """VRAM > 16 GiB (16384 MiB) guards across OS profiles."""

    def test_mix_s_vram_over_16gib_triggers_spill_and_pragmatic_relaxation(self) -> None:
        for os_name in autotuner.OS_PROFILES:
            plan = autotuner.plan_mix_s_budget(os_name, vram_core_gib=17.0)
            self.assertTrue(plan.spill_warning, msg=f"{os_name} failed to flag spill_warning")
            self.assertLess(plan.vram_headroom_mib, 0.0)
            self.assertEqual(plan.zero_ssd_status, "PRAGMATIC_RELAXATION")
            self.assertEqual(plan.placement, "partial_offload_or_nvme")

    def test_dense_27b_vram_over_16gib_triggers_spill_warning(self) -> None:
        for os_name in autotuner.OS_PROFILES:
            plan = autotuner.plan_dense_27b_budget(os_name, weights_gib=17.0, quant_label="Q4_K_M+")
            self.assertTrue(plan.spill_warning)
            self.assertEqual(plan.placement, "vram_with_ram_spill")
            self.assertGreater(plan.ram_weights_gib, 0.0)

    def test_non_finite_or_negative_vram_inputs_raise_value_error(self) -> None:
        for bad_val in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    autotuner.plan_mix_s_budget("ubuntu_2404_display", vram_core_gib=bad_val)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    autotuner.plan_qwen4_flash_budget("ubuntu_2404_display", total_model_gib=bad_val)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    autotuner.plan_dense_27b_budget("ubuntu_2404_display", weights_gib=bad_val)  # type: ignore[arg-type]

    @unittest.expectedFailure
    def test_mix_s_total_vram_with_kv_over_16gib_should_not_report_0ssd_100pct_vram(self) -> None:
        # BUG: On ubuntu_2404_headless (vram_safe_mib=15360), vram_core_gib=15.0 (15360 MiB)
        # + 128K KV (983.04 MiB) + 512 MiB scratch = 16855.04 MiB (> 16 GiB physical VRAM),
        # yet line 565 only checks vram_weights_mib <= profile.vram_safe_mib and reports 0-SSD.
        plan = autotuner.plan_mix_s_budget(
            "ubuntu_2404_headless", vram_core_gib=15.0, ram_ple_gib=14.31, context_k=128
        )
        self.assertGreater(plan.vram_total_used_mib, 16.0 * 1024.0)
        self.assertEqual(plan.zero_ssd_status, "PRAGMATIC_RELAXATION")

    @unittest.expectedFailure
    def test_qwen4_flash_kv_over_16gib_should_trigger_spill_warning(self) -> None:
        # BUG: plan_qwen4_flash_budget hardcodes spill_warning=False even when
        # kv_and_runtime_mib=17000.0 (> 16 GiB) and vram_headroom_mib < 0.
        plan = autotuner.plan_qwen4_flash_budget(
            "ubuntu_2404_display", total_model_gib=40.0, kv_and_runtime_mib=17000.0
        )
        self.assertTrue(plan.spill_warning)


class TestW32WavefrontAndRooflineInvariants(unittest.TestCase):
    """W32 wavefront invariants, 24-VGPR cliffs, LDS conflicts, and roofline edge cases."""

    def test_gfx1101_w32_hardware_constants(self) -> None:
        hw = roofline.GFX1101
        self.assertEqual(hw.wave_size, 32)
        self.assertEqual(hw.lds_banks, 32)
        self.assertEqual(hw.simds_per_cu, 2)
        self.assertEqual(hw.max_waves_per_simd, 16)
        self.assertEqual(hw.max_waves_per_cu, 32)
        self.assertEqual(hw.max_waves_per_wgp, 64)
        self.assertEqual(hw.vram_bytes, 16 * 1024 * 1024 * 1024)
        self.assertEqual(hw.mall_bytes, 64 * 1024 * 1024)

    def test_w32_occupancy_degenerate_single_thread_and_vgpr_cliffs(self) -> None:
        occ_1t = roofline.compute_vgpr_occupancy(96, threads_per_wg=1)
        self.assertEqual(occ_1t.waves_per_wg, 1)
        self.assertEqual(occ_1t.active_waves_per_simd, 16)
        self.assertFalse(occ_1t.spill_risk)

        occ_129 = roofline.compute_vgpr_occupancy(129, threads_per_wg=256)
        self.assertEqual(occ_129.waves_per_wg, 8)
        self.assertTrue(occ_129.spill_risk)
        self.assertEqual(occ_129.vgprs_allocated, 144)

        with self.assertRaises(ValueError):
            roofline.compute_vgpr_occupancy(0)
        with self.assertRaises(ValueError):
            roofline.compute_vgpr_occupancy(64, threads_per_wg=0)
        with self.assertRaises(ValueError):
            roofline.compute_vgpr_occupancy(64, lds_bytes_per_wg=-1)

    def test_w32_dpp_vs_lds_reduction_invariants(self) -> None:
        res = roofline.compare_wave32_dpp_vs_lds_reduction(4)
        self.assertEqual(res["dpp_lds_bytes"], 0)
        self.assertEqual(res["dpp_barriers"], 0)
        self.assertGreater(res["cycle_speedup"], 1.0)
        self.assertEqual(res["delta_kld"], 0.0)
        with self.assertRaises(ValueError):
            roofline.compare_wave32_dpp_vs_lds_reduction(0)

    def test_mall_residency_zero_footprint_no_zero_division(self) -> None:
        res = roofline.model_mall_residency(0.0, 0.0, use_dlc_bypass=True)
        self.assertEqual(res["overall_residency_pct"], 100.0)
        self.assertEqual(res["hot_residency_pct"], 100.0)

    def test_static_audit_catches_wave64_and_unaligned_shared(self) -> None:
        bad_src = """
        add_compile_options(-mwavefrontsize64)
        __shared__ float smem[256];
        __device__ void f(float4* out) { out[0] = make_float4(0,0,0,0); }
        """
        findings = roofline.audit_source_text(bad_src, filename="bad_w32.cuh")
        rule_ids = {f.rule_id for f in findings if f.severity == "P0"}
        self.assertIn("GFX1101_FORBIDDEN_WAVE64", rule_ids)
        self.assertIn("GFX1101_SHARED_UNALIGNED_16B", rule_ids)

    @unittest.expectedFailure
    def test_occupancy_single_wave_cu_lds_should_not_truncate_to_zero(self) -> None:
        # BUG: lds_bytes_per_wg=40000 (> 32 KiB, <= 64 KiB) with threads_per_wg=32 (1 wave)
        # gives wgs_per_cu=1 -> lds_waves_per_cu=1 -> lds_waves_per_simd = 1 // 2 = 0.
        occ = roofline.compute_vgpr_occupancy(64, lds_bytes_per_wg=40000, threads_per_wg=32)
        self.assertGreater(occ.active_waves_per_simd, 0)

    @unittest.expectedFailure
    def test_vgprs_above_256_hardware_limit_should_raise(self) -> None:
        # BUG: vgprs=300 silently clamps to 256 instead of raising ValueError.
        with self.assertRaises(ValueError):
            roofline.compute_vgpr_occupancy(300)

    def test_wmma_prefill_tiers_zero_flops_should_raise_value_error(self) -> None:
        # Zero FLOPs must be rejected before division.
        with self.assertRaises(ValueError):
            roofline.model_wmma_prefill_tiers(flops_per_tok_gflops=0.0)


class TestHipPrototypesAndTreeVerify614MiBGuard(unittest.TestCase):
    """HIP prototype gate hygiene, opt-in guards, and Tree-Verify 61.4 MiB GDN guard."""

    def test_all_shipped_hip_prototypes_pass_gate(self) -> None:
        patches = TOOLS_DIR / "patches"
        universal = hip_gate.verify_directory(
            patches / "hip_prototypes", require_all_9=True, enforce_tiers=True, forbid_new_tier_b=True
        )
        specific = hip_gate.verify_directory(patches / "qwen4_specific_prototypes", enforce_tiers=True)
        for report in (universal, specific):
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["p0_findings"], 0)
        # The universal inventory grows; every new file must still pass the same gate.
        self.assertGreaterEqual(universal["files_checked"], 11)
        self.assertEqual(specific["files_checked"], 5)
        self.assertEqual(specific["tier_counts"]["B"], 5)

    def test_tier_s_round32_qwen4_leak_is_rejected(self) -> None:
        auditor = hip_gate.load_roofline_auditor()
        with tempfile.TemporaryDirectory() as tmpdir:
            hdr = Path(tmpdir) / "universal_leak_test.hpp"
            hdr.write_text(
                "#pragma once\n"
                "// @strata-tier: S\n"
                "#define STRATA_UNIVERSAL_TEST 0\n"
                "static constexpr int kBad = 248058;\n",
                encoding="utf-8",
            )
            res = hip_gate.verify_file(hdr, auditor=auditor, enforce_tiers=True)
            self.assertFalse(res["passed"])
            codes = {v["code"] for v in res["violations"]}
            self.assertIn("TIER_S_QWEN4_LEAK", codes)

    @unittest.expectedFailure
    def test_opt_in_guard_should_accept_0u_and_reject_0x1(self) -> None:
        # BUG: _RE_OPT_IN_OFF requires trailing whitespace/EOL after '0' (rejects '0u'),
        # and _RE_OPT_IN_ON matches [1-9][0-9]* so it misses hex '0x1'.
        auditor = hip_gate.load_roofline_auditor()
        with tempfile.TemporaryDirectory() as tmpdir:
            hdr_0u = Path(tmpdir) / "guard_0u.cuh"
            hdr_0u.write_text("#pragma once\n#define STRATA_GFX1101_TEST 0u\n", encoding="utf-8")
            res_0u = hip_gate.verify_file(hdr_0u, auditor=auditor)
            self.assertTrue(res_0u["passed"], msg=f"0u guard rejected: {res_0u['violations']}")

            hdr_hex = Path(tmpdir) / "guard_0x1.cuh"
            hdr_hex.write_text(
                "#pragma once\n#define STRATA_GFX1101_OK 0\n#define STRATA_GFX1101_HEX 0x1\n",
                encoding="utf-8",
            )
            res_hex = hip_gate.verify_file(hdr_hex, auditor=auditor)
            self.assertFalse(res_hex["passed"], "0x1 default-ON guard was not rejected")

    @unittest.expectedFailure
    def test_tree_verify_61_4_mib_gdn_guard_in_static_audit_and_hip_gate(self) -> None:
        # GAP: Neither audit_rdna3_roofline.audit_source_text nor verify_hip_prototypes
        # enforces the 61.4 MiB GDN Tree-Verify rejection guard (STRATA_TREE_VERIFY=1 /
        # enable_tree_verify / ubtree_verify alongside 30-layer GDN state).
        bad_gdn_tree = """
        #pragma once
        #define STRATA_RX7800XT_GDN_TREE_TEST 0
        #define STRATA_TREE_VERIFY 1
        // 61.4 MiB 30-layer GDN recurrent state cannot fork for Tree-Verify
        constexpr bool enable_tree_verify = true;
        """
        findings = roofline.audit_source_text(bad_gdn_tree, filename="gdn_tree_bad.cuh")
        p0_rules = [f for f in findings if f.severity == "P0"]
        self.assertGreater(
            len(p0_rules),
            0,
            "audit_source_text failed to flag Tree-Verify on 61.4 MiB GDN state as P0",
        )


if __name__ == "__main__":
    unittest.main()
