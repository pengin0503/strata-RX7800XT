#!/usr/bin/env python3
"""Comprehensive unit tests for tools/nemochonk_rx7800xt_planner.py."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import nemochonk_rx7800xt_planner as planner


class TestCppParityConstantsAndCodecMath(unittest.TestCase):
    def test_architectural_constants_match_hpp(self) -> None:
        self.assertEqual(planner.MODEL_NAME, "NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(len(planner.HYBRID_PATTERN), 72)
        self.assertEqual(planner.HYBRID_PATTERN.count("M"), 32)
        self.assertEqual(planner.HYBRID_PATTERN.count("*"), 8)
        self.assertEqual(planner.HYBRID_PATTERN.count("E"), 28)
        self.assertEqual(planner.HYBRID_PATTERN.count("-"), 4)
        self.assertEqual(planner.NUM_SUBLAYERS, 72)
        self.assertEqual(planner.MAX_POSITION_EMBEDDINGS, 1048576)
        self.assertEqual(planner.MOE_NUM_ROUTED_EXPERTS, 512)
        self.assertEqual(planner.MOE_TOP_K, 10)
        self.assertEqual(planner.TOTAL_PARAMS, 95_200_000_000)
        self.assertEqual(planner.ACTIVE_PARAMS, 6_700_000_000)
        self.assertEqual(planner.ROUTED_EXPERT_PARAMS, 72_352_000_000)
        self.assertEqual(planner.TRUNK_AND_SHARED_PARAMS, 22_848_000_000)
        self.assertEqual(planner.PARAMS_PER_EXPERT_SLOT * 512, planner.ROUTED_EXPERT_PARAMS)

        # Exact DSA FP8 KV + Indexer constants
        self.assertEqual(planner.DSA_FP8_KV_BYTES_PER_LAYER_PER_TOKEN, 640)
        self.assertEqual(planner.DSA_FP8_KV_BYTES_PER_TOKEN, 5120)
        # Exact GDP recurrent state constants
        self.assertEqual(planner.GDP_STATE_BYTES_PER_LAYER, 811_008)
        self.assertEqual(planner.GDP_TOTAL_STATE_BYTES, 25_952_256)

    def test_builtin_codec_table_complete(self) -> None:
        reg = planner.QuantCodecRegistry()
        expected = {
            "BF16",
            "FP16",
            "MXFP8",
            "Q8_0",
            "MXFP4",
            "Q4_K_M",
            "BlockGTQ_3_5b",
            "IQ3_M",
            "IQ3_S",
            "IQ3_XS",
            "IQ3_XXS",
            "BlockGTQ_3_0b",
            "BlockGTQ_2_75b",
            "IQ2_M",
            "IQ2_S",
            "IQ2_XS",
            "IQ2_XXS",
        }
        self.assertEqual(set(reg.list_names()), expected)
        self.assertAlmostEqual(reg.require("MXFP4").effective_bpw, 4.25, places=6)
        self.assertAlmostEqual(reg.require("MXFP8").effective_bpw, 8.25, places=6)
        self.assertAlmostEqual(reg.require("Q8_0").effective_bpw, 8.5, places=6)
        self.assertFalse(reg.require("IQ2_S").reasoning_quality_safe)
        self.assertFalse(reg.require("IQ2_XS").reasoning_quality_safe)
        self.assertFalse(reg.require("IQ2_XXS").reasoning_quality_safe)
        self.assertTrue(reg.require("IQ2_M").reasoning_quality_safe)

    def test_packed_weight_bytes_exact_cpp20_formula(self) -> None:
        reg = planner.QuantCodecRegistry()
        # 0 params -> 0 bytes
        self.assertEqual(planner.packed_weight_bytes(0, reg.require("MXFP4")), 0)

        # Single non-aligned param in MXFP4: 1 block of 32 weights ->
        # payload = ceil(32 * 4000 / 8000) = 16 B, scale = 1 B -> 17 B -> aligned to 64 B
        self.assertEqual(planner.packed_weight_bytes(1, reg.require("MXFP4")), 64)

        # Exact MXFP4 on 128 params: 4 blocks -> payload = 64 B + scale = 4 B = 68 B -> aligned to 128 B
        self.assertEqual(planner.packed_weight_bytes(128, reg.require("MXFP4")), 128)

        # Exact BF16 on trunk params: 22_848_000_000 * 2 B = 45_696_000_000 B (already 64B aligned)
        self.assertEqual(
            planner.packed_weight_bytes(planner.TRUNK_AND_SHARED_PARAMS, reg.require("BF16")),
            45_696_000_000,
        )

        # Exact IQ2_XXS on 257 params: 2 blocks of 256 = 512 padded params
        # milli_bits = 512 * 2063 = 1_056_256 -> ceil(1_056_256 / 8000) = 133 B -> 64B aligned = 192 B
        self.assertEqual(planner.packed_weight_bytes(257, reg.require("IQ2_XXS")), 192)


class TestOneMillionContextDsaKv(unittest.TestCase):
    def test_1m_context_fp8_dsa_kv_exact_5_gib(self) -> None:
        reg = planner.QuantCodecRegistry()
        _, budget = planner.resolve_hardware_profile("ubuntu_rocm102")
        plan = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ2_M",
            hot_expert_codec="IQ2_M",
            cold_expert_codec="IQ2_M",
            hot_experts_per_layer=0,
            context_tokens=1048576,
            fp8_dsa_kv=True,
        )
        res = planner.evaluate_zero_ssd_plan(reg, plan, budget)
        self.assertTrue(res.valid)
        self.assertEqual(res.dsa_kv_bytes, 5 * 1024 * 1024 * 1024)
        self.assertEqual(res.dsa_kv_bytes, 5_368_709_120)

    def test_1m_context_fp16_dsa_kv_exact_10_gib_with_warning(self) -> None:
        reg = planner.QuantCodecRegistry()
        _, budget = planner.resolve_hardware_profile("ubuntu_rocm102")
        plan = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ2_M",
            hot_expert_codec="IQ2_M",
            cold_expert_codec="IQ2_M",
            hot_experts_per_layer=0,
            context_tokens=1048576,
            fp8_dsa_kv=False,
        )
        res = planner.evaluate_zero_ssd_plan(reg, plan, budget)
        self.assertTrue(res.valid)
        self.assertEqual(res.dsa_kv_bytes, 10 * 1024 * 1024 * 1024)
        self.assertTrue(any("FP16 DSA KV" in w for w in res.warnings))


class TestZeroSsdBoundaryAndHardwareProfiles(unittest.TestCase):
    def test_zero_ssd_exact_vram_and_ram_boundaries(self) -> None:
        reg = planner.QuantCodecRegistry()
        plan = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ3_XS",
            hot_expert_codec="IQ3_XS",
            cold_expert_codec="IQ3_XXS",
            hot_experts_per_layer=16,
            context_tokens=131072,
        )
        probe_budget = planner.ResidencyBudget(100 * planner.GIB, 100 * planner.GIB)
        probe = planner.evaluate_zero_ssd_plan(reg, plan, probe_budget)
        self.assertTrue(probe.valid)

        # Exact fit passes with 0 spill
        exact_budget = planner.ResidencyBudget(probe.total_vram_bytes, probe.total_ram_bytes)
        res_pass = planner.evaluate_zero_ssd_plan(reg, plan, exact_budget)
        self.assertTrue(res_pass.fits_vram)
        self.assertTrue(res_pass.fits_ram)
        self.assertTrue(res_pass.zero_ssd_feasible)
        self.assertEqual(res_pass.ssd_spill_bytes, 0)

        # 1 byte short on VRAM fails with exact 1-byte spill
        vram_short = planner.ResidencyBudget(probe.total_vram_bytes - 1, probe.total_ram_bytes)
        res_vram_fail = planner.evaluate_zero_ssd_plan(reg, plan, vram_short)
        self.assertFalse(res_vram_fail.fits_vram)
        self.assertTrue(res_vram_fail.fits_ram)
        self.assertFalse(res_vram_fail.zero_ssd_feasible)
        self.assertEqual(res_vram_fail.ssd_spill_bytes, 1)

        # 1 byte short on RAM fails with exact 1-byte spill
        ram_short = planner.ResidencyBudget(probe.total_vram_bytes, probe.total_ram_bytes - 1)
        res_ram_fail = planner.evaluate_zero_ssd_plan(reg, plan, ram_short)
        self.assertTrue(res_ram_fail.fits_vram)
        self.assertFalse(res_ram_fail.fits_ram)
        self.assertFalse(res_ram_fail.zero_ssd_feasible)
        self.assertEqual(res_ram_fail.ssd_spill_bytes, 1)

    def test_ubuntu_vs_windows_budgets_and_overrides(self) -> None:
        reg = planner.QuantCodecRegistry()
        u_prof, u_budget = planner.resolve_hardware_profile("ubuntu_rocm102")
        w_prof, w_budget = planner.resolve_hardware_profile("windows_wddm")

        # VRAM usable 14.5 -> 15.5 GiB (total 42.5 -> 43.5 GiB) from commit 2a76d38
        # and docs/NEXT_ACTION.md / AGENTS.md headless ROCm 10.2 budget.
        self.assertAlmostEqual(u_prof.total_zero_ssd_budget_gib, 43.5, places=4)
        self.assertAlmostEqual(w_prof.total_zero_ssd_budget_gib, 37.7, places=4)
        self.assertEqual(u_prof.vram_bw_gbps, 624.0)
        self.assertEqual(u_prof.ram_bw_gbps, 75.0)

        u_128k = planner.find_best_zero_ssd_plan(reg, u_prof, u_budget, context_tokens=131072)
        w_128k = planner.find_best_zero_ssd_plan(reg, w_prof, w_budget, context_tokens=131072)
        self.assertIsNotNone(u_128k)
        self.assertIsNotNone(w_128k)
        assert u_128k is not None and w_128k is not None
        self.assertTrue(u_128k.evaluation.zero_ssd_feasible)
        self.assertTrue(w_128k.evaluation.zero_ssd_feasible)
        self.assertGreater(u_128k.plan.hot_experts_per_layer, w_128k.plan.hot_experts_per_layer)

        # Ubuntu fits 1M quality-safe; Windows 13.2 GiB VRAM cannot fit quality-safe 1M without unsafe/custom quant
        u_1m = planner.find_best_zero_ssd_plan(reg, u_prof, u_budget, context_tokens=1048576)
        w_1m_safe = planner.find_best_zero_ssd_plan(reg, w_prof, w_budget, context_tokens=1048576)
        w_1m_unsafe = planner.find_best_zero_ssd_plan(
            reg, w_prof, w_budget, context_tokens=1048576, allow_quality_unsafe=True
        )
        self.assertIsNotNone(u_1m)
        self.assertIsNone(w_1m_safe)
        self.assertIsNotNone(w_1m_unsafe)
        assert w_1m_unsafe is not None
        self.assertTrue(w_1m_unsafe.evaluation.reasoning_quality_warning)

        # Custom overrides work
        c_prof, c_budget = planner.resolve_hardware_profile("windows_wddm", vram_gib=24.0, ram_gib=48.0)
        self.assertAlmostEqual(c_prof.total_zero_ssd_budget_gib, 72.0, places=4)
        c_1m = planner.find_best_zero_ssd_plan(reg, c_prof, c_budget, context_tokens=1048576)
        self.assertIsNotNone(c_1m)
        assert c_1m is not None
        self.assertGreater(c_1m.plan.hot_experts_per_layer, 100)


class TestFutureQuantExtensibilityAndJsonRegistry(unittest.TestCase):
    def test_custom_quant_cli_spec_parsing_and_optimization(self) -> None:
        reg = planner.QuantCodecRegistry()
        spec1 = reg.register_custom_spec("Ternary_1_58b:1.58:64:0:false")
        self.assertEqual(spec1.name, "Ternary_1_58b")
        self.assertEqual(spec1.bits_per_weight_x1000, 1580)
        self.assertEqual(spec1.block_size, 64)
        self.assertEqual(spec1.scale_bytes_per_block, 0)
        self.assertFalse(spec1.reasoning_quality_safe)

        spec2 = reg.register_custom_spec("FutureSafe_2_4b:2.40:64:0:true")
        self.assertTrue(spec2.reasoning_quality_safe)

        spec3 = reg.register_custom_spec("NVFP4_Future:4.0:16:1")
        self.assertAlmostEqual(spec3.effective_bpw, 4.5, places=6)
        self.assertTrue(spec3.reasoning_quality_safe)

        # FutureSafe_2_4b enables Windows 1M quality-safe 0-SSD!
        w_prof, w_budget = planner.resolve_hardware_profile("windows_wddm")
        w_1m = planner.find_best_zero_ssd_plan(reg, w_prof, w_budget, context_tokens=1048576)
        self.assertIsNotNone(w_1m)
        assert w_1m is not None
        self.assertEqual(w_1m.plan.trunk_codec, "FutureSafe_2_4b")
        self.assertTrue(w_1m.evaluation.zero_ssd_feasible)
        self.assertFalse(w_1m.evaluation.reasoning_quality_warning)

    def test_json_registry_loading_both_schemas(self) -> None:
        payload_obj = {
            "codecs": [
                {
                    "name": "BlockGTQ_2_65b",
                    "bits_per_weight": 2.65,
                    "block_size": 64,
                    "scale_bytes_per_block": 0,
                    "reasoning_quality_safe": True,
                }
            ]
        }
        payload_list = [
            {
                "name": "Sub2Bit_Exp",
                "bits_per_weight_x1000": 1850,
                "block_size": 128,
                "scale_bytes_per_block": 2,
                "reasoning_quality_safe": False,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "reg_obj.json"
            p2 = Path(td) / "reg_list.json"
            p1.write_text(json.dumps(payload_obj), encoding="utf-8")
            p2.write_text(json.dumps(payload_list), encoding="utf-8")

            reg = planner.QuantCodecRegistry()
            loaded1 = reg.load_json_registry(p1)
            loaded2 = reg.load_json_registry(p2)
            self.assertEqual(len(loaded1), 1)
            self.assertEqual(len(loaded2), 1)
            self.assertEqual(reg.require("BlockGTQ_2_65b").bits_per_weight_x1000, 2650)
            self.assertEqual(reg.require("Sub2Bit_Exp").bits_per_weight_x1000, 1850)
            self.assertFalse(reg.require("Sub2Bit_Exp").reasoning_quality_safe)


class TestRooflineQualityWarningsAndValidation(unittest.TestCase):
    def test_roofline_hot_experts_and_mtp_speedup(self) -> None:
        reg = planner.QuantCodecRegistry()
        prof, budget = planner.resolve_hardware_profile("ubuntu_rocm102")

        p_cold = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ3_XS",
            hot_expert_codec="IQ3_XS",
            cold_expert_codec="IQ3_XXS",
            hot_experts_per_layer=0,
            context_tokens=131072,
        )
        p_warm = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ3_XS",
            hot_expert_codec="IQ3_XS",
            cold_expert_codec="IQ3_XXS",
            hot_experts_per_layer=48,
            context_tokens=131072,
        )
        ev_cold = planner.evaluate_zero_ssd_plan(reg, p_cold, budget)
        ev_warm = planner.evaluate_zero_ssd_plan(reg, p_warm, budget)
        r_cold = planner.estimate_roofline_tok_s(reg, p_cold, ev_cold, prof, mtp_k=0)
        r_warm = planner.estimate_roofline_tok_s(reg, p_warm, ev_warm, prof, mtp_k=0)
        r_mtp1 = planner.estimate_roofline_tok_s(reg, p_warm, ev_warm, prof, mtp_k=1)
        r_mtp2 = planner.estimate_roofline_tok_s(reg, p_warm, ev_warm, prof, mtp_k=2)

        self.assertEqual(r_cold.hot_hit_rate, 0.0)
        self.assertGreater(r_warm.hot_hit_rate, 0.2)
        self.assertGreater(r_warm.base_tok_s, r_cold.base_tok_s)
        self.assertEqual(r_warm.mtp_speedup, 1.0)
        self.assertGreater(r_mtp1.effective_tok_s, r_warm.base_tok_s)
        self.assertGreater(r_mtp2.effective_tok_s, r_mtp1.effective_tok_s)

    def test_quality_cliff_warning_and_operational_checklist(self) -> None:
        reg = planner.QuantCodecRegistry()
        _, budget = planner.resolve_hardware_profile("ubuntu_rocm102")
        plan = planner.HeterogeneousQuantPlan(
            trunk_codec="IQ2_XXS",
            hot_expert_codec="IQ2_XXS",
            cold_expert_codec="IQ2_XXS",
            hot_experts_per_layer=32,
            context_tokens=131072,
        )
        res = planner.evaluate_zero_ssd_plan(reg, plan, budget)
        self.assertTrue(res.reasoning_quality_warning)
        self.assertTrue(any("QUALITY CLIFF" in w and "IQ2_XXS" in w for w in res.warnings))

        checklist_text = " ".join(item["requirement"] for item in planner.operational_checklist())
        self.assertIn("qscale_weight", checklist_text)
        self.assertIn("top_p=1.0", checklist_text)
        self.assertIn("min_p=0.005", checklist_text)
        self.assertIn("max_tokens >= 4096", checklist_text)

    def test_nan_inf_negative_and_invalid_input_guards(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0):
            with self.assertRaises(ValueError):
                planner.resolve_hardware_profile("ubuntu_rocm102", vram_gib=bad)
            with self.assertRaises(ValueError):
                planner.resolve_hardware_profile("ubuntu_rocm102", ram_gib=bad)

        with self.assertRaises(ValueError):
            planner.parse_custom_quant_spec("BadNaN:nan")
        with self.assertRaises(ValueError):
            planner.parse_custom_quant_spec("BadInf:inf")
        with self.assertRaises(ValueError):
            planner.parse_custom_quant_spec("BadNeg:-2.5")
        with self.assertRaises(ValueError):
            planner.parse_custom_quant_spec("BadBlock:3.0:0")
        with self.assertRaises(ValueError):
            planner.parse_custom_quant_spec("BadScale:3.0:64:-1")
        with self.assertRaises(ValueError):
            planner.HeterogeneousQuantPlan(context_tokens=-1)
        with self.assertRaises(ValueError):
            planner.HeterogeneousQuantPlan(hot_experts_per_layer=-5)
        with self.assertRaises(ValueError):
            planner.compute_mtp_speedup(1, float("nan"))

        # Out-of-bounds C++ parity error states
        reg = planner.QuantCodecRegistry()
        _, budget = planner.resolve_hardware_profile("ubuntu_rocm102")
        bad_hot = planner.evaluate_zero_ssd_plan(
            reg, planner.HeterogeneousQuantPlan(hot_experts_per_layer=513), budget
        )
        self.assertFalse(bad_hot.valid)
        bad_ctx = planner.evaluate_zero_ssd_plan(
            reg, planner.HeterogeneousQuantPlan(context_tokens=1048577), budget
        )
        self.assertFalse(bad_ctx.valid)
        bad_codec = planner.evaluate_zero_ssd_plan(
            reg, planner.HeterogeneousQuantPlan(trunk_codec="NON_EXISTENT"), budget
        )
        self.assertFalse(bad_codec.valid)


class TestCliOutput(unittest.TestCase):
    def test_cli_json_and_human_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = planner.main(
                [
                    "--profile",
                    "ubuntu_rocm102",
                    "--contexts",
                    "32K,128K,1M",
                    "--custom-quant",
                    "FutureQ3_1b:3.10:64:0:true",
                    "--mtp-k",
                    "2",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["model"], "NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(data["hardware_profile"]["name"], "ubuntu_rocm102")
        self.assertEqual(len(data["plans"]), 3)
        by_ctx = {row["context_label"]: row for row in data["plans"]}
        self.assertEqual(by_ctx["1M"]["memory"]["dsa_kv_bytes"], 5 * 1024 ** 3)
        self.assertTrue(by_ctx["1M"]["zero_ssd_feasible"])
        self.assertEqual(by_ctx["1M"]["roofline"]["mtp_k"], 2)
        self.assertIn("FutureQ3_1b", {c["name"] for c in data["registered_codecs"]})

        # Human-readable table output
        buf_txt = io.StringIO()
        with contextlib.redirect_stdout(buf_txt):
            rc_txt = planner.main(["--profile", "windows_wddm", "--contexts", "128K,1M"])
        self.assertEqual(rc_txt, 0)
        txt = buf_txt.getvalue()
        self.assertIn("NemoChonk-Nano-95B-A7B-Preview", txt)
        self.assertIn("Operational Checklist:", txt)
        self.assertIn("qscale_weight", txt)

        # Invalid CLI argument returns non-zero cleanly
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_err = planner.main(["--vram-gib", "nan"])
        self.assertEqual(rc_err, 2)
        self.assertIn("error:", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
