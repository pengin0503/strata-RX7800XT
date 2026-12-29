import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestQwen435BSwiftGgufR34(unittest.TestCase):
    """Round 34 invariants: 10-lane q4lite kernel fusions, async DMA, and Ubuntu ROCm 10.2 / gfx1101 MALL deepening."""

    def test_lane1_hc_read_fwht128_fusion_and_wiring(self):
        hc_hpp = (ROOT / "engine/src/q4lite/q4_hc.hpp").read_text(encoding="utf-8")
        hc_cuh = (ROOT / "engine/src/q4lite/q4_hc_kernels.cuh").read_text(encoding="utf-8")
        spec_inl = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("hc_resolve_env_flags", hc_hpp)
        self.assertIn("float* xr = nullptr", hc_hpp)
        self.assertIn("k_hc_up_mix_fwht_512", hc_cuh)
        self.assertIn("k_hc_up_mix_fwht_256", hc_cuh)
        self.assertIn("gpu::hc_resolve_env_flags()", spec_inl)
        self.assertIn("f_hc_read(Ly.hc_mlp, true,", spec_inl)
        self.assertIn("/*xr_ready=*/true", spec_inl)

    def test_lane2_router_and_gemv_wave32_cached_and_hoisted_env(self):
        router_cu = (ROOT / "engine/src/q4lite/q4_router.cu").read_text(encoding="utf-8")
        gemv_cu = (ROOT / "engine/src/q4lite/q4_gemv.cu").read_text(encoding="utf-8")
        spec_inl = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("wave32_reduce_sum_f32", router_cu)
        self.assertIn("q4_router_ld_f4(wp +", router_cu)
        self.assertNotIn("__builtin_nontemporal_load", router_cu)
        self.assertIn("const float4* xp = reinterpret_cast<const float4*>(p);", gemv_cu)
        self.assertIn("xa = xp[0];", gemv_cu)
        self.assertIn("xb = xp[1];", gemv_cu)
        self.assertNotIn("__builtin_nontemporal_load", gemv_cu)
        self.assertIn("d_router_env, router_n_env", spec_inl)

    def test_lane3_moe_vec4_qval_and_k_route_lds_coherence(self):
        moe_cuh = (ROOT / "engine/src/q4lite/q4_moe_kernels.cuh").read_text(encoding="utf-8")
        moe_cu = (ROOT / "engine/src/q4lite/q4_moe.cu").read_text(encoding="utf-8")
        self.assertIn("q4_ldcg4", moe_cuh)
        self.assertIn("0x4A800000u", moe_cuh)
        self.assertIn("wave32_reduce_sum_f32", moe_cuh)
        self.assertIn("k_swiglu_mul_f4", moe_cu)
        self.assertIn("k_sum_z_f4", moe_cu)

    def test_lane4_gdn_attn_mixers_hoisted_env_and_recursion_fix(self):
        gdn_cu = (ROOT / "engine/src/q4lite/q4_gdn.cu").read_text(encoding="utf-8")
        attn_cu = (ROOT / "engine/src/q4lite/q4_attn.cu").read_text(encoding="utf-8")
        mix_cu = (ROOT / "engine/src/q4lite/q4_mixers_fn.cu").read_text(encoding="utf-8")
        self.assertIn("gates_decode_w32_kernel", gdn_cu)
        self.assertIn("kv_append_win_vec4_kernel", attn_cu)
        self.assertIn("split_idx_vec4_kernel", attn_cu)
        self.assertIn("wave32_on_", mix_cu)

    def test_lane5_mtp_pinned_staging_and_spec_wave32(self):
        mtp_cuh = (ROOT / "engine/src/q4lite/q4_mtp_kernels.cuh").read_text(encoding="utf-8")
        spec_cu = (ROOT / "engine/src/q4lite/q4_spec.cu").read_text(encoding="utf-8")
        self.assertIn("reset_round_env", mtp_cuh)
        self.assertIn("ev_ids_done", mtp_cuh)
        self.assertIn("ple_hist_keep_inplace_w32_kernel", spec_cu)
        self.assertIn("hip_wave32_primitives.cuh", spec_cu)

    def test_lane6_engine_pinned_host_buf_and_sdma_staging(self):
        eng_cu = (ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        spec_inl = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn("PinnedHostBuf", eng_cu)
        self.assertIn("h_ids_stage", eng_cu)
        self.assertIn("h_logits_stage", eng_cu)
        self.assertIn("ensure_logits_stage", spec_inl)

    def test_lane7_ubuntu_platform_thp_aio_ioprio(self):
        mem_cpp = (ROOT / "engine/src/platform/memory.cpp").read_text(encoding="utf-8")
        df_cpp = (ROOT / "engine/src/platform/direct_file.cpp").read_text(encoding="utf-8")
        io_cpp = (ROOT / "engine/src/platform/io_priority.cpp").read_text(encoding="utf-8")
        self.assertIn("MADV_HUGEPAGE", mem_cpp)
        self.assertIn("RLIMIT_MEMLOCK", mem_cpp)
        self.assertIn("has_aio_reaped", df_cpp)
        self.assertIn("SYS_ioprio_set", io_cpp)

    def test_lane8_gfx1101_hip_cached_loads_and_dpp_safety(self):
        for rel in [
            "engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh",
            "engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh",
            "engine/src/kernels/hip/hip_unsloth_dp4a.cu",
        ]:
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("return *p;", txt, msg=rel)
            self.assertNotIn("__builtin_nontemporal_load", txt, msg=rel)
            self.assertIsNone(
                re.search(r"__builtin_amdgcn_update_dpp\s*\(\s*0\s*,[^;]*,\s*false\s*\)", txt),
                msg=f"Unsafe DPP old=0, bound_ctrl=false in {rel}",
            )

    def test_lane9_arch_defaults_rocm102_and_expert_thp(self):
        arch_cpp = (ROOT / "engine/src/core/arch_defaults.cpp").read_text(encoding="utf-8")
        exp_io = (ROOT / "engine/src/core/expert_source_file_io.inl").read_text(encoding="utf-8")
        self.assertIn("HIP_FORCE_DEV_KERNARG", arch_cpp)
        self.assertIn("HSA_ENABLE_SDMA_GPU_POLL", arch_cpp)
        self.assertNotIn("apply_rx7800xt_waste_cut_env(gcn_arch.c_str())", arch_cpp)
        self.assertIn("MADV_HUGEPAGE", exp_io)

    def test_lane10_q4_model_elastic_serve_fastpaths(self):
        model_cu = (ROOT / "engine/src/q4lite/q4_model.cu").read_text(encoding="utf-8")
        elastic_cu = (ROOT / "engine/src/q4lite/q4_elastic.cu").read_text(encoding="utf-8")
        serve_hpp = (ROOT / "engine/src/q4lite/q4_serve.hpp").read_text(encoding="utf-8")
        self.assertIn("POSIX_FADV_WILLNEED", model_cu)
        self.assertIn("xfer_stream", model_cu)
        self.assertIn("partial_sort", elastic_cu)
        self.assertIn("proto_tok", serve_hpp)


if __name__ == "__main__":
    unittest.main()
