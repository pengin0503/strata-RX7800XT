#!/usr/bin/env python3
"""Unit test suite for tools/universal_rx7800xt_packer.py (stdlib only)."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import universal_rx7800xt_packer as packer


class TestHardwareAndRooflineInvariants(unittest.TestCase):
    def test_headless_rx7800xt_budget_constants(self) -> None:
        hw = packer.DEFAULT_HW
        self.assertAlmostEqual(hw.vram_cap_gib, 15.50, places=6)
        self.assertAlmostEqual(hw.vram_cap_mib, 15872.0, places=6)
        self.assertAlmostEqual(hw.ram_cap_gib, 25.50, places=6)
        self.assertAlmostEqual(hw.vram_peak_bw_gbs, 624.0, places=6)
        self.assertAlmostEqual(hw.ram_bw_gbs, 55.0, places=6)
        self.assertAlmostEqual(hw.wmma_peak_tflops, 74.6, places=6)
        self.assertAlmostEqual(hw.ridge_point_flops_per_byte, 74600.0 / 624.0, places=4)

    def test_parse_ctx_tokens(self) -> None:
        self.assertEqual(packer.parse_ctx_tokens("128K"), 131072)
        self.assertEqual(packer.parse_ctx_tokens("256k"), 262144)
        self.assertEqual(packer.parse_ctx_tokens("512K"), 524288)
        self.assertEqual(packer.parse_ctx_tokens("1M"), 1048576)
        self.assertEqual(packer.parse_ctx_tokens(262144), 262144)
        with self.assertRaises(ValueError):
            packer.parse_ctx_tokens(0)

    def test_win11_env_guardrails(self) -> None:
        spec = packer.MODEL_CATALOG["qwen4-35b-a3b"]
        v = packer.pack_model(spec, "IQ3_XXS", 262144, kv_format="k8v4", ple_quant="Q5_1")
        self.assertEqual(v.recommended_env["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(v.recommended_env["STRATA_HIP_VMM"], "0")
        for forbidden in packer.UNSET_ENV_GUARDRAILS:
            self.assertNotIn(forbidden, v.recommended_env)
            self.assertIn(forbidden, v.unset_env_vars)


class TestQwen4Packing(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = packer.MODEL_CATALOG["qwen4-35b-a3b"]

    def test_iq3_xxs_with_ple_q5_1_passes_zero_ssd(self) -> None:
        v = packer.pack_model(self.spec, "IQ3_XXS", 262144, kv_format="k8v4", ple_quant="Q5_1")
        self.assertEqual(v.verdict, "PASS")
        self.assertTrue(v.zero_ssd_ok)
        self.assertLessEqual(v.vram_used_gib, 14.50)
        self.assertLessEqual(v.ram_used_gib, 25.50)
        self.assertEqual(v.ssd_spill_gib, 0.0)
        self.assertGreater(v.moe_pin.residency_pct, 90.0)
        self.assertGreater(v.roofline.decode_toks_roofline_peak, v.roofline.decode_toks_sustained)

    def test_compact_and_iq2_s_pass_512k_with_ple_q4_and_q5_1(self) -> None:
        for quant in ("IQ2_S", "Compact"):
            for ple in ("Q4", "Q5_1"):
                v = packer.pack_model(self.spec, quant, 524288, kv_format="block_gtq_3.5b", ple_quant=ple)
                self.assertEqual(v.verdict, "PASS", f"{quant}+{ple} should pass at 512K")
                self.assertTrue(v.zero_ssd_ok)
                self.assertEqual(v.moe_pin.residency_pct, 100.0)
                self.assertTrue(any("KLD_POLICY_WARNING" in w for w in v.warnings))

    def test_strict_kld_gate_blocks_iq2_s_and_compact(self) -> None:
        v = packer.pack_model(self.spec, "IQ2_S", 262144, ple_quant="Q5_1", strict_kld_gate=True)
        self.assertEqual(v.verdict, "FAIL")
        self.assertTrue(any("KLD_POLICY_WARNING" in viol for viol in v.violations))

    def test_ple_q8_0_triggers_ram_overflow_fail_at_512k(self) -> None:
        # 20.27 GiB PLE + 2.45 GiB OS + 512K KV + cold experts > 25.50 GiB RAM cap
        v = packer.pack_model(self.spec, "IQ3_XXS", 524288, kv_format="k8v4", ple_quant="Q8_0")
        self.assertEqual(v.verdict, "FAIL")
        self.assertFalse(v.ram_ok)
        self.assertFalse(v.zero_ssd_ok)
        self.assertGreater(v.ssd_spill_gib, 0.0)
        self.assertTrue(any("RAM_CAP_EXCEEDED" in viol for viol in v.violations))

    def test_nonuniform_moe_pinning_properties(self) -> None:
        plan = packer.allocate_moe_slots(self.spec, 8000)
        self.assertEqual(plan.pinned_slots, 8000)
        self.assertEqual(plan.cold_slots, 10240 - 8000)
        self.assertEqual(sum(plan.layer_slots), 8000)
        # Zipf hit rate must strictly exceed uniform residency fraction (8000/10240 = 0.78125)
        self.assertGreater(plan.expected_vram_hit_rate, 8000 / 10240.0)
        # Early layers (0..2, weight 1.35) get more slots than QSA donor layers (i%4==3, weight 0.90)
        self.assertGreater(plan.layer_slots[0], plan.layer_slots[3])


class TestGemma4Packing(unittest.TestCase):
    def test_gemma4_12b_unified_100_pct_vram_resident(self) -> None:
        spec = packer.MODEL_CATALOG["gemma4-12b-unified"]
        v = packer.pack_model(spec, "Q4_0", 262144, kv_format="q8_0")
        self.assertEqual(v.verdict, "PASS")
        self.assertEqual(v.placement_mode, "100%_VRAM_ALL_RESIDENT")
        self.assertEqual(v.ram_weights_gib, 0.0)
        self.assertEqual(v.roofline.decode_bottleneck, "VRAM_BW")
        self.assertEqual(v.roofline.prefill_bottleneck, "WMMA_COMPUTE")

    def test_gemma4_26b_a4b_moe_hybrid_zero_ssd(self) -> None:
        spec = packer.MODEL_CATALOG["gemma4-26b-a4b"]
        for cap in (14.50, 15.00, 15.50):
            with self.subTest(vram_cap_gib=cap):
                hw = packer.HardwareBudget(vram_cap_gib=cap)
                v_q4 = packer.pack_model(spec, "Q4_0", 262144, kv_format="q8_0", hw=hw)
                self.assertEqual(v_q4.verdict, "PASS")
                self.assertEqual(v_q4.placement_mode, "MOE_HYBRID_VRAM_HOT_EXPERTS")
                self.assertLessEqual(v_q4.vram_used_gib, cap)
                self.assertLessEqual(v_q4.ram_used_gib, 25.50)
                self.assertLess(v_q4.kv.total_kv_mib / 1024.0, 2.0)

        v_q8 = packer.pack_model(spec, "Q8_0", 131072, kv_format="q8_0")
        self.assertEqual(v_q8.verdict, "PASS")
        self.assertGreater(v_q8.ram_weights_gib, 0.0)

    def test_gemma4_31b_dense_tiers(self) -> None:
        spec = packer.MODEL_CATALOG["gemma4-31b-dense"]
        low = packer.HardwareBudget(vram_cap_gib=14.50)
        v_iq3 = packer.pack_model(spec, "IQ3_S", 131072, kv_format="k8v4", hw=low)
        self.assertEqual(v_iq3.verdict, "PASS")
        self.assertLessEqual(v_iq3.vram_used_gib, 14.50)

        v_q4 = packer.pack_model(spec, "Q4_0", 131072, kv_format="q8_0")
        self.assertEqual(v_q4.verdict, "PASS")
        self.assertEqual(v_q4.placement_mode, "DENSE_LAYER_SPLIT_DDR5")
        self.assertEqual(v_q4.roofline.decode_bottleneck, "RAM_BW")
        self.assertLess(v_q4.roofline.decode_toks_sustained, v_iq3.roofline.decode_toks_sustained)

        # The 256K Q8_0 request needs the extra half GiB on the headless card.
        for cap in (14.50, 15.00, 15.50):
            with self.subTest(vram_cap_gib=cap):
                v_q8 = packer.pack_model(spec, "Q8_0", 262144, kv_format="q8_0",
                                         hw=packer.HardwareBudget(vram_cap_gib=cap))
                self.assertEqual(v_q8.verdict, "PASS" if cap == 15.50 else "FAIL")
                self.assertEqual(v_q8.zero_ssd_ok, cap == 15.50)
                self.assertLessEqual(v_q8.vram_used_gib, cap)


class TestGemma5MoeTemplate(unittest.TestCase):
    def test_parameter_bounds_enforced(self) -> None:
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(total_params_b=20.0)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(total_params_b=50.0)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(active_params_b=2.5)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(active_params_b=4.5)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(native_ctx=65536)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(native_ctx=2097152)
        with self.assertRaises(ValueError):
            packer.build_gemma5_moe_spec(kv_mode="mla")

    def test_hybrid_swa_vs_gqa_kv_scaling_128k_to_1m(self) -> None:
        hybrid = packer.build_gemma5_moe_spec(total_params_b=35.0, active_params_b=3.5, kv_mode="hybrid_swa")
        gqa = packer.build_gemma5_moe_spec(total_params_b=35.0, active_params_b=3.5, kv_mode="gqa")

        _, _, h_1m = packer.compute_kv_mib(hybrid, 1048576, "k8v4")
        _, _, g_1m = packer.compute_kv_mib(gqa, 1048576, "k8v4")
        self.assertLess(h_1m, g_1m * 0.25)

        v_hybrid_1m = packer.pack_model(hybrid, "IQ3_XXS", 1048576, kv_format="k8v4")
        self.assertEqual(v_hybrid_1m.verdict, "PASS")
        self.assertTrue(v_hybrid_1m.zero_ssd_ok)

        # Pure GQA at 1M k8v4 produces massive KV (~65 GiB) -> must FAIL 0-SSD
        v_gqa_1m = packer.pack_model(gqa, "IQ3_XXS", 1048576, kv_format="k8v4")
        self.assertEqual(v_gqa_1m.verdict, "FAIL")
        self.assertFalse(v_gqa_1m.zero_ssd_ok)

    def test_optional_ple_and_fp8_capability_advisory(self) -> None:
        spec_ple = packer.build_gemma5_moe_spec(
            total_params_b=40.0, active_params_b=4.0, kv_mode="hybrid_swa", ple_params_b=16.0
        )
        v_q4_ple = packer.pack_model(spec_ple, "IQ3_XXS", 262144, kv_format="k8v4", ple_quant="Q4")
        self.assertTrue(any("PLE_FLOOR_WARNING" in w for w in v_q4_ple.warnings))

        v_fp8 = packer.pack_model(spec_ple, "FP8", 131072, kv_format="k8v4", ple_quant="none")
        self.assertTrue(any("FP8_NATIVE_WMMA_UNAVAILABLE" in w for w in v_fp8.warnings))
        self.assertFalse(any("REJECTED_ON_GFX1101" in viol for viol in v_fp8.violations))


class TestCliInterface(unittest.TestCase):
    def test_explicit_new_model_geometry_and_exact_short_context(self):
        import tempfile
        from pathlib import Path
        from dataclasses import asdict,replace
        spec=replace(packer.MODEL_CATALOG["gemma4-12b-unified"],key="future",name="Future",family="future")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"geometry.json";p.write_text(json.dumps(asdict(spec)))
            buf=io.StringIO()
            with redirect_stdout(buf):
                rc=packer.main(["--model","future","--spec-json",str(p),"--quant","Q4_0","--ctx","512t","--kv","q8_0","--json"])
            self.assertEqual(rc,0)
            result=json.loads(buf.getvalue())
            self.assertEqual(result["model_key"],"future")
            self.assertEqual(result["ctx_tokens"],512)
            self.assertEqual(packer.parse_ctx_tokens("512"),512*1024)

    def test_cli_json_output_and_exit_codes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = packer.main(["--model", "gemma4-12b-unified", "--quant", "Q4_0", "--ctx", "256K", "--kv", "q8_0", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["verdict"], "PASS")
        self.assertTrue(payload["zero_ssd_ok"])

        buf_g5 = io.StringIO()
        with redirect_stdout(buf_g5):
            rc_g5 = packer.main([
                "--model", "gemma5-moe-template",
                "--gemma5-total-b", "32",
                "--gemma5-active-b", "3.5",
                "--gemma5-kv-mode", "hybrid_swa",
                "--gemma5-ple-b", "12",
                "--vram-cap-gib", "14.50",
                "--quant", "IQ3_XXS",
                "--ple", "Q5_1",
                "--ctx", "512K",
                "--json",
            ])
        self.assertEqual(rc_g5, 0)
        payload_g5 = json.loads(buf_g5.getvalue())
        self.assertEqual(payload_g5["verdict"], "PASS")
        self.assertLessEqual(payload_g5["vram_used_gib"], 14.50)
        self.assertLessEqual(payload_g5["ram_used_gib"], 25.50)

        # With the GPU driving the display, this config returns exit code 2.
        buf_fail = io.StringIO()
        with redirect_stdout(buf_fail):
            rc_fail = packer.main(["--model", "gemma4-31b-dense", "--quant", "Q8_0", "--ctx", "256K",
                                   "--vram-cap-gib", "15", "--json"])
        self.assertEqual(rc_fail, 2)


class TestDualGpu28GbPacker(unittest.TestCase):
    def test_qwen4_35b_a3b_q4_ple_100pct_rtx3060_vram_resident(self) -> None:
        spec = packer.MODEL_CATALOG["qwen4-35b-a3b"]
        plan = packer.pack_model_dual_gpu(spec, "IQ3_XXS", 262144, kv_format="k8v4", ple_quant="Q4")
        self.assertEqual(plan.verdict, "PASS")
        self.assertTrue(plan.zero_ssd_ok)
        self.assertEqual(plan.ple_placement, "RTX3060_VRAM_100%_RESIDENT")
        self.assertEqual(plan.ple_ram_mib, 0.0)
        self.assertLessEqual(plan.amd_vram_used_mib, 15872.0)
        self.assertLessEqual(plan.nv_vram_used_mib, 12157.0)
        self.assertEqual(plan.ssd_spill_mib, 0.0)

    def test_optional_secondary_without_usable_scratch_does_not_reject_primary_fit(self):
        spec=packer.MODEL_CATALOG["gemma4-12b-unified"]
        p=packer.pack_model_dual_gpu(spec,"Q4_0",4096,kv_format="q8_0",nv_vram_cap_mib=0)
        self.assertEqual(p.verdict,"PASS")
        self.assertEqual(p.nv_vram_used_mib,0)

    def test_explicit_weight_first_tier_budget_and_actual_primary_kv_capacity(self):
        spec=packer.MODEL_CATALOG["qwen4-35b-a3b"]
        ple=packer.pack_model_dual_gpu(spec,"IQ3_XXS",262144,kv_format="k8v4",ple_quant="Q4")
        weights=packer.pack_model_dual_gpu(spec,"IQ3_XXS",262144,kv_format="k8v4",ple_quant="Q4",
                                          residency_priority="weights")
        self.assertGreaterEqual(weights.nv_weights_mib,ple.nv_weights_mib)
        self.assertLessEqual(weights.ple_nv_vram_mib,ple.ple_nv_vram_mib)
        self.assertLessEqual(weights.nv_vram_used_mib,weights.nv_vram_cap_mib)
        from dataclasses import replace
        # The entire AMD-only KV state cannot be placed across combined VRAM slots.
        small=replace(packer.MODEL_CATALOG["gemma4-12b-unified"],
                      global_kv_layers=4,global_kv_heads=4,global_head_dim=256)
        plan=packer.pack_model_dual_gpu(small,"Q4_0",1048576,kv_format="fp16",
                                      hw=packer.HardwareBudget(vram_cap_gib=4),nv_vram_cap_mib=30000)
        self.assertGreater(plan.kv_ram_mib,0)
        self.assertEqual(plan.kv_vram_mib,0)

    def test_reverse_expert_allocator_matches_original_stable_selection(self):
        import heapq
        from dataclasses import replace
        spec=replace(packer.MODEL_CATALOG["qwen4-35b-a3b"],n_moe_layers=7,experts_per_layer=31)
        z,w=packer._default_zipf_scores(spec),packer._default_layer_weights(spec)
        for clamped in range(1,spec.total_routed_experts):
            floor=min(4,clamped//spec.n_moe_layers)
            slots=[floor]*spec.n_moe_layers
            heap=[(-w[i]*z[i][floor],i) for i in range(spec.n_moe_layers)]
            heapq.heapify(heap)
            for _ in range(clamped-floor*spec.n_moe_layers):
                _,i=heapq.heappop(heap);slots[i]+=1
                if slots[i]<spec.experts_per_layer:
                    heapq.heappush(heap,(-w[i]*z[i][slots[i]],i))
            self.assertEqual(packer.allocate_moe_slots(spec,clamped).layer_slots,tuple(slots))

    def test_muse_glimmer_q4km_256k_fp16_kv_and_dflash2_q8_0(self) -> None:
        spec = packer.MODEL_CATALOG["muse-glimmer-1.5-30b"]
        # Q4_K_M + DFlash-2 INT4-Q4_K + 256K uncompressed FP16 KV
        plan_q4 = packer.pack_model_dual_gpu(spec, "Q4_K_M", 262144, kv_format="fp16")
        self.assertEqual(plan_q4.verdict, "PASS")
        self.assertEqual(plan_q4.strategy, "FFN_COLUMN_SPLIT_2GPU")
        self.assertEqual(plan_q4.ram_weights_mib, 0.0)
        self.assertEqual(plan_q4.kv_ram_mib, 0.0)
        self.assertGreater(plan_q4.nv_weights_mib, 5000.0)
        # Q4_K_M + DFlash-2 Q8_0 (2891 MiB) + 256K uncompressed FP16 KV
        plan_q8 = packer.pack_model_dual_gpu(spec, "Q4_K_M", 262144, kv_format="fp16", dflash2_override_mib=2891.0)
        self.assertEqual(plan_q8.verdict, "PASS")
        self.assertEqual(plan_q8.ram_weights_mib, 0.0)
        self.assertLessEqual(plan_q8.nv_vram_used_mib, 12157.0)

    def test_gemma4_31b_dense_q4_and_26b_q8_0_fit_28gb_vram(self) -> None:
        p31 = packer.pack_model_dual_gpu(packer.MODEL_CATALOG["gemma4-31b-dense"], "Q4_0", 262144, kv_format="q8_0")
        self.assertEqual(p31.verdict, "PASS")
        self.assertEqual(p31.ram_weights_mib, 0.0)
        self.assertEqual(p31.strategy, "FFN_COLUMN_SPLIT_2GPU")

        p26 = packer.pack_model_dual_gpu(packer.MODEL_CATALOG["gemma4-26b-a4b"], "Q8_0", 131072, kv_format="q8_0")
        self.assertEqual(p26.verdict, "PASS")
        self.assertEqual(p26.ram_weights_mib, 0.0)
        self.assertEqual(p26.strategy, "MOE_EXPERT_SPLIT_2GPU")

    def test_cli_gpu2_rtx3060_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = packer.main([
                "--model", "qwen4-35b-a3b",
                "--quant", "IQ3_XXS",
                "--ple", "Q4",
                "--ctx", "256K",
                "--kv", "k8v4",
                "--gpu2", "rtx3060",
                "--json",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["verdict"], "PASS")
        self.assertEqual(payload["ple_placement"], "RTX3060_VRAM_100%_RESIDENT")


if __name__ == "__main__":
    unittest.main()
