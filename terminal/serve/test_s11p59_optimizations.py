"""Wave s11p59 unit tests: GSQ-RCO preflight env recommendations, HIP ABI bridges, and runner wiring."""

from __future__ import annotations

import pathlib
import re
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import gguf_preflight  # noqa: E402


class TestWaveS11P59Optimizations(unittest.TestCase):
    def test_preflight_recommend_gsq_rco_default_off(self) -> None:
        rec = gguf_preflight.recommend_gsq_rco_runtime_env(
            ["IQ1_S", "IQ2_XXS", "Q2_0", "IQ4_XS", "Q4_K"],
            "BF16",
            vram_gib=16.0,
        )
        self.assertTrue(rec["default_off"])
        self.assertEqual(rec["recommended_env"]["STRATA_GLIMMER_GSQ_RCO_MIXED"], "1")
        self.assertEqual(rec["recommended_env"]["STRATA_GLIMMER_EMBD_CPU"], "1")
        self.assertEqual(rec["recommended_env"]["STRATA_GLIMMER_LMHEAD_W3"], "1")
        # Default-OFF safety: effective_env must stay "0" unless opt_in=True.
        for flag in gguf_preflight.GSQ_RCO_OPT_IN_FLAGS:
            self.assertEqual(rec["effective_env"][flag], "0")

    def test_preflight_recommend_opt_in_and_uniform_negative(self) -> None:
        rec_on = gguf_preflight.recommend_gsq_rco_runtime_env(
            ["IQ1_M", "Q2_K", "IQ4_XS"],
            "BF16",
            vram_gib=16.0,
            opt_in=True,
        )
        self.assertFalse(rec_on["default_off"])
        self.assertEqual(rec_on["effective_env"]["STRATA_GLIMMER_GSQ_RCO_MIXED"], "1")
        self.assertEqual(rec_on["effective_env"]["STRATA_GLIMMER_EMBD_CPU"], "1")
        self.assertEqual(rec_on["effective_env"]["STRATA_GLIMMER_LMHEAD_W3"], "1")

        # Uniform IQ3_XXS + Q8_0 + Q4_K with Q4_K embd: neither GSQ_RCO_MIXED nor EMBD_CPU recommended.
        rec_uniform = gguf_preflight.recommend_gsq_rco_runtime_env(
            ["IQ3_XXS", "Q8_0", "Q4_K"],
            "Q4_K",
            vram_gib=16.0,
            opt_in=True,
        )
        self.assertEqual(rec_uniform["recommended_env"]["STRATA_GLIMMER_GSQ_RCO_MIXED"], "0")
        self.assertEqual(rec_uniform["recommended_env"]["STRATA_GLIMMER_EMBD_CPU"], "0")

    def test_hip_abi_bridges_and_zero_raw_vdot4(self) -> None:
        df2_hpp = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp").read_text(encoding="utf-8")
        df2_hip = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text(encoding="utf-8")
        gsq_hpp = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp").read_text(encoding="utf-8")

        for sym in (
            "launch_gsq_rco_gemv_wave32",
            "launch_gsq_rco_gemm_wave32",
            "launch_lmhead_quant_fused_softcap_argmax_w3",
        ):
            self.assertIn(sym, df2_hpp)
            self.assertIn(sym, df2_hip)
        self.assertIn("gemm_mixed_host_ref", gsq_hpp)
        self.assertIn("GGML_COMMON_DECL_HIP", df2_hip)
        # Strip comments before verifying zero raw v_dot4_i32_i8 inline ASM.
        code_only = re.sub(r"//.*", "", gsq_hpp)
        self.assertNotIn("v_dot4_i32_i8", code_only)

    def test_runner_e2e_wiring_and_hip_graph_guard(self) -> None:
        runner = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "glimmer_cpu_embd_lookup.hpp"', runner)
        # GPU-resident, opt-in-capable capture must keep the supported input
        # encodings. Future verified encodings may be added, not vetoed by this test.
        expr = re.search(r"use_hip_graph_\s*=\s*graph_env_on\s*&&\s*!embd_cpu_resident_\s*&&\s*\(([^;]+)\)\s*;", runner)
        self.assertIsNotNone(expr, "main graph must remain gated by GPU-resident embedding and graph policy")
        terms = expr.group(1).split("||")
        self.assertTrue(all(re.fullmatch(r"\s*qtype_tok_embd_\s*==\s*\d+U\s*", term) for term in terms))
        allowed = {int(re.search(r"(\d+)U", term).group(1)) for term in terms}
        self.assertLessEqual({8, 12, 14, 21, 30}, allowed)
        self.assertIn("upload_cpu_embd_row(", runner)
        self.assertIn("dispatch_gemv_mixed_f32(", runner)
        self.assertIn("dispatch_proj_batched_by_qtype(", runner)
        self.assertIn("try_lmhead_quant_argmax_single(", runner)
        self.assertIn("try_lmhead_quant_argmax_batched(", runner)
        self.assertIn("lw.can_fuse_kv()", runner)
        self.assertIn("lw.can_fuse_qg()", runner)

    def test_lean4_s11p59_proofs_present_and_clean(self) -> None:
        lean_text = (REPO_ROOT / "proofs/lean/StrataSpeedQualityS11P59Proofs.lean").read_text(encoding="utf-8")
        cleaned = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
        cleaned = re.sub(r"--.*", "", cleaned)
        self.assertNotRegex(cleaned, r"\b(?:sorry|admit|axiom)\b")
        theorems = re.findall(r"\btheorem\s+[A-Za-z0-9_]+", cleaned)
        self.assertGreaterEqual(len(theorems), 20)


if __name__ == "__main__":
    unittest.main()
