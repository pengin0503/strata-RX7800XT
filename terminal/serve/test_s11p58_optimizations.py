#!/usr/bin/env python3
"""Wave s11p58 unit tests: GSQ-RCO Wave32 HIP dispatch, quantized LM-Head,
per-tensor Tile16 repack & sibling fusion guards, and CPU-resident token_embd wiring."""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestS11P58Optimizations(unittest.TestCase):
    def test_gsq_rco_mixed_has_all_8_wave32_kernels_and_unified_launcher(self) -> None:
        src = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp").read_text(
            encoding="utf-8"
        )
        for sym in (
            "struct GsqRcoDispatchSpec",
            "gsq_rco_mixed_dispatch_spec",
            "gsq_rco_gemv_q2_0_wave32_kernel",
            "gsq_rco_gemv_q2_k_wave32_kernel",
            "gsq_rco_gemv_iq2_xxs_wave32_kernel",
            "gsq_rco_gemv_iq2_xs_wave32_kernel",
            "gsq_rco_gemv_iq2_s_wave32_kernel",
            "gsq_rco_gemv_iq1_s_wave32_kernel",
            "gsq_rco_gemv_iq1_m_wave32_kernel",
            "gsq_rco_gemv_iq4_xs_wave32_kernel",
            "launch_gsq_rco_gemv_wave32",
            "iq1s_grid_gpu",
        ):
            self.assertIn(sym, src, f"Missing symbol {sym}")
        code_only = re.sub(r"//.*", "", src)
        self.assertNotIn("v_dot4_i32_i8", code_only)
        self.assertNotIn("static float*", code_only)

    def test_lmhead_w3_has_host_and_hip_quantized_softcap_argmax(self) -> None:
        src = (REPO_ROOT / "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp").read_text(
            encoding="utf-8"
        )
        for sym in (
            "dequant_lmhead_row_dot_f32_host",
            "lmhead_quant_fused_softcap_argmax_w3_host",
            "lmhead_quant_fused_softcap_argmax_tile_w3_kernel",
            "launch_lmhead_quant_fused_softcap_argmax_w3",
            "LmHeadQuantW3::kIQ4XS",
            "LmHeadQuantW3::kIQ3S",
            "LmHeadQuantW3::kQ3K",
        ):
            self.assertIn(sym, src, f"Missing symbol {sym}")

    def test_e2e_runner_per_tensor_qtype_repack_fusion_and_embd_cpu_opt_in(self) -> None:
        src = (REPO_ROOT / "engine/src/glimmer/glimmer_e2e_runner.cpp").read_text(encoding="utf-8")
        for sym in (
            "can_fuse_qg()",
            "can_fuse_kv()",
            "can_fuse_ffn_gu()",
            "STRATA_GLIMMER_EMBD_CPU",
            "embd_cpu_resident_",
            "is_uniform_iq3xxs_q4k_",
            "repack_by_qtype",
        ):
            self.assertIn(sym, src, f"Missing symbol {sym}")

    def test_streaming_bridge_and_loader_cpu_resident_embd_wiring(self) -> None:
        bridge = (REPO_ROOT / "engine/src/glimmer/glimmer_gguf_streaming_bridge.hpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("bool cpu_resident = false;", bridge)
        self.assertIn("uint64_t total_cpu_ram_bytes = 0ULL;", bridge)
        self.assertIn("bool cpu_resident_embd = false", bridge)

        planner = (REPO_ROOT / "engine/src/glimmer/glimmer_memory_planner.hpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("Residency resolved_token_embd = Residency::kGpuVram;", planner)

        loader = (REPO_ROOT / "engine/src/glimmer/glimmer_weight_loader.hpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("plan.resolved_token_embd == mem::Residency::kPinnedHostRam", loader)

    def test_lean_s11p58_proofs_has_20_theorems_and_zero_sorry(self) -> None:
        lean_path = REPO_ROOT / "proofs/lean/StrataSpeedQualityS11P58Proofs.lean"
        self.assertTrue(lean_path.is_file())
        raw = lean_path.read_text(encoding="utf-8")
        self.assertNotIn("import ", raw)
        theorems = re.findall(r"(?m)^\s*theorem\s+[A-Za-z0-9_']+", raw)
        self.assertGreaterEqual(len(theorems), 20)
        for forbidden in ("sorry", "admit", "axiom "):
            self.assertNotIn(forbidden, re.sub(r"/-.*?-/", "", raw, flags=re.S))


if __name__ == "__main__":
    unittest.main()
