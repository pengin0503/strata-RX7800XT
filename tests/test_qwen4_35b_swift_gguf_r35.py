import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestQwen435BSwiftGgufR35(unittest.TestCase):
    """Round 35 invariants: 10-lane native Swift IQ3/QSA/MMVQ/Verify/GDN/Core/q4lite/Zen5 optimizations on base 672890b."""

    def test_lane1_iq3_decode_grouped_nt_and_wave32(self):
        lds = (ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text(encoding="utf-8")
        amd = (ROOT / "engine/src/kernels/cuda/iq_kernels_amd_lds.cuh").read_text(encoding="utf-8")
        grp = (ROOT / "engine/src/kernels/cuda/iq_kernels_grouped.cuh").read_text(encoding="utf-8")
        self.assertIn("STRATA_LDS_DEFAULT_NT", lds)
        self.assertIn("wave32_reduce_sum_f32", lds)
        self.assertIn("iq_amd_nt_b2", amd)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", amd)
        self.assertIn("kGrpNtLoad", grp)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", grp)

    def test_lane2_qsa_decode_and_select_wave32(self):
        dec_k = (ROOT / "engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh").read_text(encoding="utf-8")
        dec_cu = (ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        sel_cu = (ROOT / "engine/src/kernels/cuda/qsa_select.cu").read_text(encoding="utf-8")
        topk = (ROOT / "engine/src/kernels/cuda/qsa_select_topk_kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("wave32_reduce_sum_f32", dec_k)
        self.assertIn("attn_kv_mode_with_tq4", dec_cu)
        self.assertIn("qsa_block_topk_impl", sel_cu)
        self.assertIn("qsa_warp_incl_scan_i32", topk)

    def test_lane3_qsa_prompt_wmma_and_lds_barriers(self):
        wmma = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh").read_text(encoding="utf-8")
        pa = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn.cu").read_text(encoding="utf-8")
        self.assertIn("__shared__ __align__(16) SmemWT", wmma)
        self.assertIn("ksc_bits", wmma)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", pa)

    def test_lane4_rdna_mmvq_and_router_top10(self):
        mmvq = (ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu").read_text(encoding="utf-8")
        rtr = (ROOT / "engine/src/kernels/cuda/router_top10.cu").read_text(encoding="utf-8")
        self.assertIn("wave32_reduce_sum_f32_asc", mmvq)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", mmvq)
        self.assertIn("wave32_reduce_max_f32", rtr)
        self.assertIn("wave32_reduce_sum_f64", rtr)

    def test_lane5_verify_and_sampler_vec4_and_nt(self):
        vk = (ROOT / "engine/src/kernels/cuda/verify_kernels.cu").read_text(encoding="utf-8")
        vkh = (ROOT / "engine/src/kernels/cuda/verify_kernels_head.cuh").read_text(encoding="utf-8")
        smp = (ROOT / "engine/src/kernels/cuda/sampler.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_VK_LAUNCH_BOUNDS", vk)
        self.assertIn("vk_nt_load", vk)
        self.assertIn("row_top_prob_accum", vkh)
        self.assertIn("s_warp_hits", smp)

    def test_lane6_prefill_gdn_wmma_quad_chunk(self):
        wmma = (ROOT / "engine/src/prefill/kernels_gdn_hip_wmma.cuh").read_text(encoding="utf-8")
        quad = (ROOT / "engine/src/prefill/kernels_gdn_hip_quad.cuh").read_text(encoding="utf-8")
        chunk = (ROOT / "engine/src/prefill/gdn_chunk.cu").read_text(encoding="utf-8")
        self.assertNotIn("__builtin_amdgcn_update_dpp(0),", wmma)
        self.assertIn("wave32_shfl_xor_f32_sum<8>", quad)
        self.assertIsNone(re.search(r"__builtin_amdgcn_update_dpp\s*\(\s*0\s*,[^;]*,\s*false\s*\)", quad))
        self.assertIn("kkt_dot_qk_kk_swizzled", chunk)

    def test_lane7_prefill_moe_fused_iq_cached_and_valu(self):
        h11p = (ROOT / "engine/src/prefill/moe_fused_iq_hip_h11p.cuh").read_text(encoding="utf-8")
        disp = (ROOT / "engine/src/prefill/moe_fused_iq_dispatch.cuh").read_text(encoding="utf-8")
        fused = (ROOT / "engine/src/prefill/prefill_run_moe_fused.inl").read_text(encoding="utf-8")
        exec_inl = (ROOT / "engine/src/prefill/prefill_run_moe_exec.inl").read_text(encoding="utf-8")
        self.assertIn("nh_cached_ld64(bp", h11p)
        self.assertIn("STRATA_HIP_LDS_BARRIER()", h11p)
        self.assertIn("tq_g11_with", disp)
        self.assertIn("layer_ng", fused)
        self.assertIn("fz_need_fp16_in", exec_inl)

    def test_lane8_core_ple_kv_verify_record(self):
        ple = (ROOT / "engine/src/core/layer_qsa_block_ple.inl").read_text(encoding="utf-8")
        kv = (ROOT / "engine/src/core/layer_qsa_kv.inl").read_text(encoding="utf-8")
        self.assertIn("ple_upload_pinned_async", ple)
        self.assertIn("lookup_direct", ple)
        self.assertIn("qsa_kv_elastic_need(cells) == 0", kv)

    def test_lane9_q4lite_glue_and_gdn_wmma_tc(self):
        glue = (ROOT / "engine/src/q4lite/q4_glue.cu").read_text(encoding="utf-8")
        g11 = (ROOT / "engine/src/q4lite/q4_gdn_wmma_g11.inc").read_text(encoding="utf-8")
        tc = (ROOT / "engine/src/q4lite/q4_gdn_tc.cuh").read_text(encoding="utf-8")
        self.assertIn("wave32_reduce_sum_f32", glue)
        self.assertIn("float sh[16]", glue)
        self.assertIn("wave32_shfl_xor_f32_sum", g11)
        self.assertIn("gtc_lds_barrier", tc)

    def test_lane10_zen5_avx512_cpu_experts(self):
        exp = (ROOT / "engine/src/kernels/cpu/expert.cpp").read_text(encoding="utf-8")
        iq = (ROOT / "engine/src/kernels/cpu/iq_avx512.cpp").read_text(encoding="utf-8")
        kq = (ROOT / "engine/src/kernels/cpu/kq_avx512.cpp").read_text(encoding="utf-8")
        self.assertIn("ExpertDispatchCfg", exp)
        self.assertIn("act_quant_q8_1_fast", exp)
        self.assertIn("iq_prefetch_2lines", iq)
        self.assertIn("_mm512_mask_set1_epi32", kq)


if __name__ == "__main__":
    unittest.main()
