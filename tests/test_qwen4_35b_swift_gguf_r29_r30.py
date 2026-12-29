import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestQwen435BSwiftGgufR29R30(unittest.TestCase):
    def test_r29_r27_r28_bug_fixes(self):
        # 1. The shared max must broadcast to all lanes, including the fallback.
        router = (ROOT / "engine/src/kernels/cuda/router_top10.cu").read_text()
        wave = (ROOT / "engine/include/strata/core/hip_wave32_primitives.cuh").read_text()
        self.assertIn("float warp_max_f(float v) { return strata::core::wave32_reduce_max_f32(v); }",
                      " ".join(router.split()))
        reduce_max = wave.split("float wave32_reduce_max_f32(float v) {", 1)[1].split("}", 1)[0]
        self.assertEqual(" ".join(reduce_max.split()), "".join(
            f"v = fmaxf(v, wave32_shfl_xor_f32<{offset}>(v)); " for offset in (16, 8, 4, 2, 1)
        ) + "return v;")
        exchange = wave.split("float wave32_shfl_xor_f32(float v) {", 1)[1].split("}", 1)[0]
        self.assertIn("wave32_shfl_xor_i32<Offset>(__float_as_int(v))", exchange)
        self.assertIn("return __shfl_xor(v, Offset, 32);", exchange)
        self.assertIn("return __shfl_xor_sync(0xffffffffu, v, Offset, 32);", exchange)
        self.assertNotIn("__shfl_down", exchange)
        dpp = wave.split("int wave32_shfl_xor_i32(int v) {", 1)[1].split("\n}", 1)[0]
        self.assertIn("if constexpr (Offset == 16)", dpp)
        self.assertIn("__builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false)", dpp)
        self.assertIn("__builtin_amdgcn_update_dpp(v, v, 0x160 | Offset, 0xF, 0xF, false)", dpp)
        self.assertIn("if (lane == 0) s_dred[warp] = part; STRATA_HIP_LDS_BARRIER(); if (warp != 0) return;",
                      " ".join(router.split()))

        # 2. kernels_gdn_base.cuh: Wave64/gfx906 guard on kWave32Readlane
        gdn_base = (ROOT / "engine/src/prefill/kernels_gdn_base.cuh").read_text()
        self.assertRegex(gdn_base, r"\(__AMDGCN_WAVEFRONT_SIZE == 32\)\)\)&& !defined\(STRATA_HIP_GFX906\)")
        self.assertIn("if constexpr (kWave32Readlane)", gdn_base)

        # 3. fused_gr_base.cuh: bit-exact FMA contraction prevention & dead TQ3 removed
        gr = (ROOT / "engine/src/kernels/cuda/fused_gr_base.cuh").read_text()
        self.assertRegex(" ".join(gr.split()),
                         r'float term = __fmul_rn\(rv .*?, g\[c\]\[t\]\);.*?'
                         r'asm\("" : "\+v"\(term\)\); #endif s = __fadd_rn\(s, term\);')
        self.assertNotIn("struct TQ3", gr)

        # 4. qsa_prompt_attn_wmma.cuh: __builtin_bit_cast strict-aliasing fix
        wmma = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh").read_text()
        self.assertIn("struct PaVec8U32", wmma)
        self.assertIn("__builtin_bit_cast(PaVec8U32", wmma)

    def test_r29_moe_prefill_5format_reg_sign_and_api_shortcircuit(self):
        h11p = (ROOT / "engine/src/prefill/moe_fused_iq_hip_h11p.cuh").read_text()
        self.assertIn("constexpr bool kSign32 = (T == T_IQ3_S || T == T_IQ2_S);", h11p)
        self.assertIn("constexpr int SGN = (!HG &&", h11p)
        self.assertNotIn("constexpr bool kIq3sRegSign", h11p)

        api = (ROOT / "engine/src/prefill/moe_fused_iq_api.cuh").read_text()
        self.assertIn("if (env < 0 && !d.w12) return false;", api)

        run_moe = (ROOT / "engine/src/prefill/prefill_run_moe_fused.inl").read_text()
        self.assertIn("fused::want_dm_f16(run_pf_dm16", run_moe)
        self.assertIn("const bool p1a_now", run_moe)

    def test_r29_qsa_prompt_wmma_quad_dpp_and_decode_merge_v2(self):
        wmma = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh").read_text()
        self.assertIn("d ^ (cg << 2)", wmma)
        self.assertIn("struct alignas(16) SmemWT", wmma)
        self.assertIn("uint32_t valid_mask", wmma)
        self.assertNotIn("struct SmemW {", wmma)

        qsa_dec = (ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text()
        self.assertIn("kMergeU", qsa_dec)
        self.assertIn("float4", qsa_dec)
        self.assertNotIn("merge_max_block", qsa_dec)
        self.assertNotIn("merge_sum_block", qsa_dec)

        qsa_i8 = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn_i8.cuh").read_text()
        self.assertIn("#if !defined(__HIPCC__)", qsa_i8)

        kv_q4 = (ROOT / "engine/src/kernels/cuda/kv_q4.cu").read_text()
        self.assertNotIn("kvq4_warp_sum_f32", kv_q4)
        self.assertIn("wave32_reduce_sum_f32", kv_q4)

    def test_r29_decode_moe_planar_soa_lds_staging(self):
        rowdot = (ROOT / "engine/src/kernels/cuda/iq_kernels_rowdot.cuh").read_text()
        self.assertIn("struct Q8_1Planar", rowdot)
        self.assertIn("iq_load_planar_u", rowdot)
        self.assertIn("row_dot2_64_sub16_planar", rowdot)
        self.assertIn("row_dot_16_sub8_planar", rowdot)

        lds = (ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text()
        self.assertIn("constexpr bool kPlanarLds = kHasApplyU<TD>;", lds)
        self.assertIn("constexpr bool kPlanarLds = kHasApplyU<TG>;", lds)
        self.assertIn("row_dot2_64_sub16_planar", lds)
        self.assertIn("row_dot_16_sub8_planar", lds)

    def test_r29_dense_gemv_64bit_nt_and_hoisted_loads(self):
        single = (ROOT / "engine/src/kernels/cuda/native_mmvq_quant_single.cuh").read_text()
        self.assertIn("load_u64_b2", single)
        self.assertIn("load_u64_b2_nt", single)
        self.assertIn("load_half_nt", single)
        self.assertIn("load_half2_nt", single)

        multi = (ROOT / "engine/src/kernels/cuda/native_mmvq_multi.cuh").read_text()
        self.assertIn("load_u64_b2_nt", multi)
        self.assertIn("load_half_nt", multi)

        packed = (ROOT / "engine/src/kernels/cuda/native_mmvq_packed.cuh").read_text()
        self.assertNotIn("STRATA_WAVE_MMVQ", packed)
        self.assertIn("load_u64_b2", packed)

        mmvq = (ROOT / "engine/src/kernels/cuda/native_mmvq.cu").read_text()
        self.assertNotIn("STRATA_WAVE_MMVQ", mmvq)
        self.assertIn("load_u64_b2", mmvq)

    def test_r30_gdn_coalesced_step_opt_ple_fusions_and_rdna_gr(self):
        gdn = (ROOT / "engine/src/kernels/cuda/native_gdn.cu").read_text()
        self.assertIn("s_tile[S][kGdnTileCols + 1]", gdn)

        gdn_pre = (ROOT / "engine/src/kernels/cuda/native_gdn_preprocess.cu").read_text()
        self.assertIn("kGdnNormThreads", gdn_pre)
        self.assertIn("kGdnGateThreads", gdn_pre)

        ple = (ROOT / "engine/src/kernels/cuda/native_ple_postops.cu").read_text()
        self.assertIn("rms_rep_pair_kernel", ple)
        self.assertIn("broadcast_rms_kernel", ple)
        self.assertIn("(N + 511) / 512", ple)

        rdna_gr = (ROOT / "engine/src/kernels/cuda/rdna_gr.cu").read_text()
        self.assertIn("__shared__ alignas(16) float gw[", rdna_gr)

    def test_r30_zen5_batch_epoch_hybrid_async_and_verify_spin_hoist(self):
        ne_hdr = (ROOT / "engine/include/strata/kernels/cpu/native_expert.hpp").read_text()
        self.assertIn("struct NativeEnvBatchScope", ne_hdr)
        iq_cpp = (ROOT / "engine/src/kernels/cpu/iq_avx512.cpp").read_text()
        self.assertIn("iq512_env_batch_begin", iq_cpp)
        self.assertNotIn("tab4_u32", iq_cpp)
        ne_cpp = (ROOT / "engine/src/kernels/cpu/native_expert.cpp").read_text()
        self.assertIn("native_env_batch_begin", ne_cpp)

        q36_hyb = (ROOT / "engine/src/qwen35/q36_engine_hybrid.cuh").read_text()
        self.assertIn("ev_route_ready", q36_hyb)
        self.assertIn("ev_cpu_up", q36_hyb)

        v_batch = (ROOT / "engine/src/core/verify_batch_run.inl").read_text()
        self.assertIn("b_timeout_s_ = verify_timeout_s();", v_batch)
        self.assertIn("if (strict_fence < 0) strict_fence = verify_strict_fence() ? 1 : 0;", v_batch)

        v_pipe = (ROOT / "engine/src/core/verify_pipelined.inl").read_text()
        self.assertIn("if (strict_fence < 0) strict_fence = verify_strict_fence() ? 1 : 0;", v_pipe)

    def test_r30_shared_align_audit_zero_p0_p1_p2(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools/audit_shared_align.py"),
             "engine/src/kernels", "engine/src/prefill", "engine/src/q4lite"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
