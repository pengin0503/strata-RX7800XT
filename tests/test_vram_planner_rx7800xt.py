#!/usr/bin/env python3
"""Direct unit tests for tools/vram_planner_rx7800xt.py.

Round 1 prior coverage was limited to fuzz/property invariants in
tools/test_formal_invariants.py; these tests pin exact KV/PLE/weight
arithmetic, dense/MoE routing boundaries, warnings and env output.
run_self_test() is intentionally not called: its stale SAFE_HIP_CAP_MIB
assertion (14848 vs the current 15872 constant) is reported separately.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import vram_planner_rx7800xt as vp  # noqa: E402


def synth_spec(**kwargs: object) -> vp.ModelSpec:
    defaults = dict(
        key="synth", name="Synth", family="synth", is_moe=False,
        n_layers=2, global_kv_layers=2, global_kv_heads=4,
        runtime_scratch_gib=0.0,
    )
    defaults.update(kwargs)
    return vp.ModelSpec(**defaults)


class TestComputeKvGib(unittest.TestCase):
    def test_exact_global_kv_arithmetic(self) -> None:
        spec = synth_spec()
        # 2 layers * 1024 tokens * 4 heads * 1024 B(fp16,d256) = 2**23 B = 1/128 GiB
        self.assertEqual(vp.compute_kv_gib(spec, 1024, "fp16"), 1.0 / 128.0)
        self.assertEqual(vp.compute_kv_gib(spec, 0, "fp16"), 0.0)
        self.assertEqual(vp.compute_kv_gib(synth_spec(global_k_eq_v=True), 1024, "fp16"), 1.0 / 256.0)
        self.assertEqual(vp.compute_kv_gib(synth_spec(global_head_dim=512), 1024, "fp16"), 1.0 / 64.0)
        # Exact real-model figures: 16 * 131072 * 4 * {1024, 544} bytes
        q27 = vp.MODELS["qwen4-27b"]
        self.assertEqual(vp.compute_kv_gib(q27, 131072, "fp16"), 8.0)
        self.assertEqual(vp.compute_kv_gib(q27, 131072, "q8_0"), 4.25)
        self.assertEqual(vp.compute_kv_gib(vp.MODELS["qwen4-35b-a3b"], 131072, "q8_0"), 1.328125)

    def test_swa_window_caps_at_swa_window(self) -> None:
        spec = synth_spec(swa_kv_layers=1, swa_window=1024, swa_kv_heads=2, swa_head_dim=256)
        # ctx=2048: global 2*2048*4*1024 B = 16 MiB, SWA capped at 1024*1024*2 B = 2 MiB
        self.assertEqual(vp.compute_kv_gib(spec, 2048, "fp16"), (16 + 2) / 1024.0)
        # ctx=1024: global 8 MiB, SWA 2 MiB; ctx=512: global 4 MiB, SWA 1 MiB
        self.assertEqual(vp.compute_kv_gib(spec, 1024, "fp16"), 10.0 / 1024.0)
        self.assertEqual(vp.compute_kv_gib(spec, 512, "fp16"), 5.0 / 1024.0)
        # gemma4 SWA: increasing ctx past the 1024-token window only changes global KV
        g12 = vp.MODELS["gemma4-12b"]
        a = vp.compute_kv_gib(g12, 1024, "q8_0")
        b = vp.compute_kv_gib(g12, 8192, "q8_0")
        expected_delta = (8 * (8192 - 1024) * 544 * (512.0 / 256.0) * 1 * 0.5) / (1024.0 ** 3)
        self.assertAlmostEqual(b - a, expected_delta, places=12)

    def test_rejects_invalid_context_and_kv_format(self) -> None:
        spec = synth_spec()
        for ctx in (-1, True, False):
            with self.subTest(ctx=ctx):
                with self.assertRaises(ValueError):
                    vp.compute_kv_gib(spec, ctx, "fp16")
        for fmt in ("int8", "FP16", "", None):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError):
                    vp.compute_kv_gib(spec, 1024, fmt)


class TestPleAndWeights(unittest.TestCase):
    def test_ple_min_bits_clamp_and_sanitization(self) -> None:
        spec = vp.MODELS["qwen4-35b-a3b"]  # ple_params_b=20.5, ple_min_bits=2.10
        self.assertEqual(vp.compute_ple_gib(spec, 4.0), 20.5e9 * (4.0 / 8.0) / (1024.0 ** 3))
        self.assertEqual(vp.compute_ple_gib(spec, 2.0), vp.compute_ple_gib(spec, 2.10))
        expected_min = 20.5e9 * (2.10 / 8.0) / (1024.0 ** 3)
        for bad in (float("nan"), float("inf"), -1.0, None, True, False, "4"):
            with self.subTest(bad=bad):
                self.assertEqual(vp.compute_ple_gib(spec, bad), expected_min)
        self.assertEqual(vp.compute_ple_gib(vp.MODELS["qwen4-4b"], 8.0), 0.0)

    def test_estimate_bpw_lookup_regex_and_clamping(self) -> None:
        cases = {
            "bf16": 16.0, "  FP8 ": 8.5, "Q6_K": 6.56, "IQ3_XXS": 3.06,
            "TQ1_0": 1.69, "Surgery-GGUF": 4.75,
            "NariQ-2.5bpw": 2.5, "3.0BPW": 3.0, "Q4_K_M 3.0bpw": 3.0,
            "0.2bpw": 1.0, "64.0bpw": 32.0, "Q8_0_Q4_K_M": 8.5,
        }
        for quant, expected in cases.items():
            with self.subTest(quant=quant):
                self.assertEqual(vp._estimate_bpw(quant), expected)

    def test_resolve_weights_known_vs_derived(self) -> None:
        spec = vp.MODELS["qwen4-27b"]  # first quant: NariQ-2.5bpw -> 7.86 GiB
        self.assertEqual(vp._resolve_weights_gib(spec, "IQ3_S"), 11.27)
        # 7.86 * (6.56 / 2.50) = 20.62464 -> 20.62
        self.assertEqual(vp._resolve_weights_gib(spec, "Q6_K"), 20.62)
        self.assertEqual(vp._resolve_weights_gib(spec, "Q8_0"), round(7.86 * (8.5 / 2.5), 2))


class TestPlanDeployment(unittest.TestCase):
    def test_dense_all_resident_exact_totals_and_env(self) -> None:
        r = vp.plan_deployment("qwen4-4b", "Q4_K_M", 131072, "q8_0")
        self.assertEqual(r["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertEqual((r["weights_gib"], r["kv_gib"], r["ple_ram_gib"]), (2.51, 2.125, 0.0))
        self.assertEqual((r["vram_used_gib"], r["ram_used_gib"]), (5.386, 0.0))
        self.assertTrue(r["zero_ssd_io_verified"])
        self.assertFalse(r["iq2_blocked"])
        self.assertIsNone(r["ple_bits"])
        self.assertEqual(r["est_base_decode_tps"], 157.8)
        self.assertEqual(r["warnings"], [])
        self.assertEqual(r["recommended_env"], {
            "HIP_VISIBLE_DEVICES": "0", "STRATA_HIP_GRAPH": "0",
            "STRATA_PARTIAL_PIN_GIB": "13.42", "STRATA_PLE_RAM_NOPIN": "0",
            "STRATA_V8_MULTIMODEL": "1",
        })
        self.assertNotIn("GPU_MAX_HW_QUEUES", r["recommended_env"])

    def test_dense_kv_to_ram_boundary(self) -> None:
        # cap=10.0 GiB: weights(8.88)+fixed(0.751)=9.631 <= 10, KV(17.0) pushes to RAM
        r = vp.plan_deployment("qwen4-9b", "Q8_0", 1048576, "q8_0", vram_cap_mib=10240)
        self.assertEqual(r["mode"], "WEIGHTS_IN_VRAM_PINNED_DDR5_KV")
        self.assertEqual((r["vram_used_gib"], r["ram_used_gib"]), (9.631, 17.0))
        self.assertTrue(r["zero_ssd_io_verified"])
        self.assertIsNone(r["est_base_decode_tps"])
        self.assertEqual(r["recommended_env"]["STRATA_PARTIAL_PIN_GIB"], "8.92")
        # Just above the boundary (cap=9.5 GiB -> 9.631 > 9.5) switches to partial layer split
        r2 = vp.plan_deployment("qwen4-9b", "Q8_0", 1048576, "q8_0", vram_cap_mib=9728)
        self.assertEqual(r2["mode"], "PARTIAL_LAYER_SPLIT_DDR5_ZERO_SSD")
        self.assertEqual(r2["vram_used_gib"], round(9.5 - 1.08, 2))
        self.assertEqual(r2["ram_used_gib"], 26.631 - round(9.5 - 1.08, 2))

    def test_dense_partial_split_and_sidecar_overhead(self) -> None:
        r = vp.plan_deployment("qwen4-9b", "Q8_0", 1048576, "q8_0", vram_cap_mib=8192)
        self.assertEqual(r["mode"], "PARTIAL_LAYER_SPLIT_DDR5_ZERO_SSD")
        self.assertEqual((r["vram_used_gib"], r["ram_used_gib"]), (6.92, 19.711))
        self.assertEqual(r["recommended_env"]["STRATA_PARTIAL_PIN_GIB"], "6.92")
        self.assertTrue(any("Dense layer spill" in w for w in r["warnings"]))
        r2 = vp.plan_deployment("qwen4-4b", "Q4_K_M", 131072, "q8_0", co_resident_4b=True)
        self.assertEqual(round(r2["vram_used_gib"] - 5.386, 3), 3.04)

    def test_moe_hybrid_ram_overflow_and_vram_exceeded(self) -> None:
        common = dict(model_key="qwen4-35b-a3b", quant="UD-Q4_K_M",
                      ctx_tokens=131072, kv_fmt="q8_0", co_resident_4b=True)
        r = vp.plan_deployment(**common, ple_bits=2.10)
        self.assertEqual(r["mode"], "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD")
        self.assertEqual((r["kv_gib"], r["ple_ram_gib"]), (1.328, 5.012))
        self.assertEqual((r["vram_used_gib"], r["ram_used_gib"]), (15.5, 16.995))
        self.assertTrue(r["zero_ssd_io_verified"])
        self.assertEqual(r["ple_bits"], 2.1)
        self.assertEqual(r["recommended_env"]["STRATA_PLE_RAM_NOPIN"], "1")

        over = vp.plan_deployment(**common, ple_bits=8.0)
        self.assertEqual(over["mode"], "MOE_RAM_OVERFLOW_ENABLE_NGQ2_PLE")
        self.assertEqual((over["vram_used_gib"], over["ram_used_gib"]), (15.5, 31.075))
        self.assertFalse(over["zero_ssd_io_verified"])
        self.assertTrue(any("Host RAM > 25.5 GiB" in w for w in over["warnings"]))

        exceeded = vp.plan_deployment(**common, ple_bits=2.10, vram_cap_mib=4096)
        self.assertEqual(exceeded["mode"], "VRAM_EXCEEDED_REDUCE_KV_OR_SIDECAR")
        self.assertEqual((exceeded["vram_used_gib"], exceeded["ram_used_gib"]), (4.0, 28.495))
        self.assertFalse(exceeded["zero_ssd_io_verified"])
        self.assertTrue(any("exceeds 4096 MiB" in w for w in exceeded["warnings"]))

    def test_warnings_and_heterogeneous_secondary_gpu(self) -> None:
        fp8 = vp.plan_deployment("qwen4-4b", "FP8", 131072, "q8_0")
        self.assertTrue(any("FP8_NATIVE_WMMA_UNAVAILABLE" in w for w in fp8["warnings"]))
        iq2 = vp.plan_deployment("qwen4-35b-a3b", "UD-IQ2_XXS", 131072, "q8_0")
        self.assertFalse(iq2["iq2_blocked"])
        self.assertTrue(any("IQ2_QUALITY_UNVERIFIED" in w for w in iq2["warnings"]))
        hetero = vp.plan_deployment("qwen4-4b", "Q4_K_M", 131072, "q8_0", secondary_gpu_vram_gib=11.0)
        self.assertEqual(hetero["combined_vram_cap_gib"], 26.5)
        self.assertEqual(hetero["secondary_gpu_vram_gib"], 11.0)
        self.assertEqual(hetero["recommended_env"]["STRATA_PARTIAL_PIN_GIB"], "13.42")
        self.assertEqual(hetero["recommended_env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertTrue(any("HETEROGENEOUS_MULTI_GPU" in w for w in hetero["warnings"]))

    def test_explicit_future_model_geometry_and_physical_budget(self):
        spec=vp.ModelSpec("future","Future","generic",False,32,16,4,1.0)
        good=vp.plan_deployment("future","future-wire",1024,"q8_0",model_spec=spec,weight_gib=26,
                                secondary_gpu_vram_gib=11,host_ram_gib=8)
        self.assertEqual(good["weight_source"],"explicit")
        self.assertTrue(good["zero_ssd_capacity_estimate"])
        self.assertFalse(good["actual_zero_ssd_io_verified"])
        self.assertEqual(good["recommended_env"]["STRATA_PARTIAL_PIN_GIB"],"8")
        bad=vp.plan_deployment("future","future-wire",1024,"q8_0",model_spec=spec,weight_gib=40,
                               secondary_gpu_vram_gib=11,host_ram_gib=8)
        self.assertFalse(bad["zero_ssd_capacity_estimate"])

    def test_validation_rejects_bad_arguments(self) -> None:
        good = dict(model_key="qwen4-4b", quant="Q4_K_M", ctx_tokens=131072, kv_fmt="q8_0")
        bad_kwargs = [
            {"model_key": "unknown"},
            {"ctx_tokens": -1}, {"ctx_tokens": True},
            {"vram_cap_mib": 0}, {"vram_cap_mib": -1}, {"vram_cap_mib": True},
            {"secondary_gpu_vram_gib": -0.1}, {"secondary_gpu_vram_gib": float("nan")},
            {"secondary_gpu_vram_gib": float("inf")}, {"secondary_gpu_vram_gib": True},
            {"quant": ""}, {"quant": "   "}, {"quant": None},
            {"kv_fmt": "unknown"},
        ]
        for patch in bad_kwargs:
            with self.subTest(patch=patch):
                with self.assertRaises(ValueError):
                    vp.plan_deployment(**(good | patch))

    def test_ple_sanitization_in_plan_output(self) -> None:
        base = dict(model_key="qwen4-35b-a3b", quant="UD-IQ3_XXS",
                    ctx_tokens=131072, kv_fmt="q8_0")
        r = vp.plan_deployment(**base, ple_bits=float("nan"))
        self.assertEqual(r["ple_bits"], 2.1)
        self.assertAlmostEqual(r["ple_ram_gib"], vp.compute_ple_gib(vp.MODELS["qwen4-35b-a3b"], 2.1), places=3)
        self.assertFalse(math.isnan(r["vram_used_gib"]))
        r2 = vp.plan_deployment(**base, ple_bits=6.0)
        self.assertEqual(r2["ple_bits"], 6.0)


if __name__ == "__main__":
    unittest.main()
