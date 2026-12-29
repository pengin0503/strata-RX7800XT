#!/usr/bin/env python3
"""Unit tests verifying NemoChonk-Nano-95B-A7B registration & reuse in Strata's shared RX 7800 XT tools."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Optional, Tuple
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import day0_universal_eval_harness as harness
import universal_rx7800xt_packer as packer


class _FakeMemoryProbe(harness.Win11SystemMemoryProbe):
    def __init__(self, ram_mib: Optional[float], pagefile_pct: Optional[float]) -> None:
        self._ram_mib = ram_mib
        self._pf_pct = pagefile_pct

    def sample_ram_and_pagefile(self) -> Tuple[Optional[float], Optional[float]]:
        return self._ram_mib, self._pf_pct


class TestNemoChonkSharedPackerReuse(unittest.TestCase):
    def test_preset_registered_with_expected_architecture_and_backcompat(self) -> None:
        for legacy_key in (
            "qwen4-35b-a3b",
            "gemma4-26b-a4b",
            "gemma4-12b-unified",
            "gemma4-31b-dense",
            "gemma5-moe-template",
        ):
            self.assertIn(legacy_key, packer.MODEL_CATALOG)

        self.assertIn("nemochonk_nano_95b_a7b", packer.MODEL_CATALOG)
        spec = packer.MODEL_CATALOG["nemochonk_nano_95b_a7b"]
        self.assertTrue(spec.is_moe)
        self.assertEqual(spec.family, "nemochonk")
        self.assertAlmostEqual(spec.total_params_b, 95.0)
        self.assertAlmostEqual(spec.active_params_b, 7.0)
        self.assertEqual(spec.n_layers, 40)
        self.assertEqual(spec.global_kv_layers, 8)
        self.assertEqual(spec.global_kv_heads, 1)
        self.assertEqual(spec.global_head_dim, 256)
        self.assertEqual(spec.n_moe_layers, 28)
        self.assertEqual(spec.experts_per_layer, 512)
        self.assertEqual(spec.active_experts_per_tok, 10)
        self.assertEqual(spec.native_ctx, 1048576)
        self.assertTrue(spec.has_gdn)
        self.assertTrue(spec.has_sparse_indexer)
        for q in ("IQ3_XXS", "IQ2_S", "Q4_K"):
            self.assertIn(q, spec.quants)

    def test_iq3_xxs_and_iq2_s_zero_ssd_feasible_on_rx7800xt(self) -> None:
        spec = packer.MODEL_CATALOG["nemochonk_nano_95b_a7b"]

        v_iq3 = packer.pack_model(spec, "IQ3_XXS", 262144, kv_format="k8v4", strict_kld_gate=True)
        self.assertEqual(v_iq3.verdict, "PASS")
        self.assertTrue(v_iq3.zero_ssd_ok)
        self.assertTrue(v_iq3.vram_ok)
        self.assertTrue(v_iq3.ram_ok)
        # Cap update 14.50 -> 15.50 GiB (14,848 -> 15,872 MiB) from commit 2a76d38,
        # docs/AGENTS.md and docs/NEXT_ACTION.md (headless ROCm 10.2 budget).
        self.assertLessEqual(v_iq3.vram_used_gib, 15.50)
        self.assertLessEqual(v_iq3.ram_used_gib, 25.50)
        self.assertEqual(v_iq3.ssd_spill_gib, 0.0)
        self.assertGreater(v_iq3.moe_pin.pinned_slots, 0)
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_TRUNK_BLOCKS"], "40")
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_GDP_LAYERS"], "32")
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_DSA_LAYERS"], "8")
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_MOE_EXPERTS"], "512")
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_MOE_TOPK"], "10")
        self.assertEqual(v_iq3.recommended_env["STRATA_NEMOCHONK_SHARED_EXPERTS"], "1")

        # IQ2_S fits 0-SSD all the way to 1M native context via NOSI hot VRAM + cold RAM
        v_iq2_1m = packer.pack_model(spec, "IQ2_S", 1048576, kv_format="k8v4")
        self.assertEqual(v_iq2_1m.verdict, "PASS")
        self.assertTrue(v_iq2_1m.zero_ssd_ok)
        self.assertEqual(v_iq2_1m.kv.kv_placement, "NOSI_HOT_VRAM_COLD_RAM")
        self.assertTrue(any("KLD_POLICY_WARNING" in w for w in v_iq2_1m.warnings))

        v_iq2_strict = packer.pack_model(spec, "IQ2_S", 262144, kv_format="k8v4", strict_kld_gate=True)
        self.assertEqual(v_iq2_strict.verdict, "FAIL")
        self.assertTrue(any("KLD_POLICY_WARNING" in viol for viol in v_iq2_strict.violations))

    def test_q4_k_flags_32gb_ram_overflow_and_passes_on_64gb_ram(self) -> None:
        spec = packer.MODEL_CATALOG["nemochonk_nano_95b_a7b"]

        v_32g = packer.pack_model(spec, "Q4_K", 262144, kv_format="k8v4")
        self.assertEqual(v_32g.verdict, "FAIL")
        self.assertFalse(v_32g.ram_ok)
        self.assertFalse(v_32g.zero_ssd_ok)
        self.assertGreater(v_32g.ssd_spill_gib, 0.0)
        self.assertTrue(any("RAM_CAP_EXCEEDED" in viol for viol in v_32g.violations))

        hw_64g = packer.HardwareBudget(ram_cap_gib=48.0, total_system_ram_gib=64.0)
        v_64g = packer.pack_model(spec, "Q4_K", 262144, kv_format="k8v4", hw=hw_64g)
        self.assertEqual(v_64g.verdict, "PASS")
        self.assertTrue(v_64g.zero_ssd_ok)

    def test_packer_cli_json_supports_nemochonk_preset(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = packer.main([
                "--model", "nemochonk_nano_95b_a7b",
                "--quant", "IQ3_XXS",
                "--ctx", "256K",
                "--kv", "k8v4",
                "--json",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["model_key"], "nemochonk_nano_95b_a7b")
        self.assertEqual(payload["verdict"], "PASS")
        self.assertTrue(payload["zero_ssd_ok"])
        self.assertLessEqual(payload["vram_used_gib"], 15.50)
        self.assertLessEqual(payload["ram_used_gib"], 25.50)


class TestNemoChonkSharedDay0EvalHarnessReuse(unittest.TestCase):
    def test_preset_and_day0_eval_profile_registered_with_backcompat(self) -> None:
        for legacy_key in ("qwen4-35b-a3b-iq3xxs", "gemma5-27b-q4km", "dense-14b-q4km", "custom"):
            self.assertIn(legacy_key, harness.MODEL_PRESETS)

        self.assertIn("nemochonk_nano_95b_a7b", harness.MODEL_PRESETS)
        spec = harness.MODEL_PRESETS["nemochonk_nano_95b_a7b"]
        self.assertAlmostEqual(spec.total_params_b, 95.0)
        self.assertAlmostEqual(spec.active_params_b, 7.0)
        self.assertEqual(spec.chat_template, "mistral_v15")
        self.assertEqual(spec.think_tag, "[THINK]")
        self.assertEqual(spec.tool_call_format, "[TOOL_CALLS]<name>[ARGS]")
        self.assertEqual(spec.eval_suites, ("japanese", "code", "long_context"))

        self.assertIn("nemochonk_nano_95b_a7b", harness.DAY0_EVAL_PROFILES)
        profile = harness.DAY0_EVAL_PROFILES["nemochonk_nano_95b_a7b"]
        self.assertEqual(profile["chat_template"], "mistral_v15")
        self.assertEqual(profile["think_tag"], "[THINK]")
        self.assertEqual(profile["tool_call_format"], "[TOOL_CALLS]<name>[ARGS]")
        self.assertEqual(profile["eval_suites"], ("japanese", "code", "long_context"))
        self.assertEqual(profile["architecture_blocks"]["total_trunk_blocks"], 40)
        self.assertEqual(profile["architecture_blocks"]["gdp_layers"], 32)
        self.assertEqual(profile["architecture_blocks"]["dsa_layers"], 8)

    def test_roofline_and_cli_end_to_end_for_nemochonk(self) -> None:
        spec = harness.MODEL_PRESETS["nemochonk_nano_95b_a7b"]
        meas = harness.BenchmarkMeasurement(
            decode_tok_s=42.5,
            prefill_tok_s=2800.0,
            tokens_out=512,
            peak_vram_mib=14200.0,
            peak_ram_mib=24800.0,
        )
        rf = harness.evaluate_roofline(spec, meas)
        self.assertEqual(rf["hardware"]["peak_bw_gb_s"], 624.0)
        self.assertEqual(rf["hardware"]["fp16_wmma_peak_tflops"], 74.6)
        self.assertEqual(rf["model_workload"]["decode_regime"], "memory_bandwidth_bound")
        self.assertGreater(rf["decode"]["ar_peak_ceiling_tok_s"], 150.0)
        self.assertAlmostEqual(rf["prefill"]["peak_wmma_ceiling_tok_s"], 74600.0 / 14.0, places=1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_json = root / "nemochonk_day0.json"
            out_md = root / "nemochonk_day0.md"
            rc = harness.main(
                [
                    "--preset", "nemochonk_nano_95b_a7b",
                    "--decode-tok-s", "42.5",
                    "--prefill-tok-s", "2800.0",
                    "--tokens-out", "512",
                    "--kld-value", "0.0007",
                    "--peak-vram-mib", "14200",
                    "--peak-ram-mib", "24800",
                    "--fail-on-reject",
                    "--out-json", str(out_json),
                    "--out-md", str(out_md),
                    "--quiet",
                ],
                memory_probe=_FakeMemoryProbe(ram_mib=24800.0, pagefile_pct=1.0),
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"]["status"], harness.VERDICT_PASS_GOLD)
            self.assertTrue(rep["wddm_compliance"]["passed"])
            self.assertEqual(rep["model"]["chat_template"], "mistral_v15")
            self.assertEqual(rep["model"]["think_tag"], "[THINK]")
            self.assertEqual(rep["model"]["tool_call_format"], "[TOOL_CALLS]<name>[ARGS]")
            self.assertEqual(rep["model"]["eval_suites"], ["japanese", "code", "long_context"])

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("NemoChonk-Nano-95B-A7B", md)
            self.assertIn("mistral_v15", md)
            self.assertIn("[THINK]", md)
            self.assertIn("[TOOL_CALLS]<name>[ARGS]", md)
            self.assertIn("japanese, code, long_context", md)


if __name__ == "__main__":
    unittest.main()
