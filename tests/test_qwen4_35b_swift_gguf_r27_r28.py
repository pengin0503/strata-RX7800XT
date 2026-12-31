import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestQwen435BSwiftGgufR27R28(unittest.TestCase):
    def test_r27_cmake_raw_pair_scope_and_gfx11_flags(self):
        cmake = (ROOT / "engine/cmake/strata_gpu_engine.cmake").read_text()
        # STRATA_IQ3S_RAW_PAIR must NOT be nested inside if(STRATA_IQ3_SWAR_NEG)
        swar_idx = cmake.index("if(STRATA_IQ3_SWAR_NEG)")
        endif_idx = cmake.index("endif()", swar_idx)
        raw_pair_idx = cmake.index("option(STRATA_IQ3S_RAW_PAIR")
        self.assertGreater(raw_pair_idx, endif_idx, "STRATA_IQ3S_RAW_PAIR must be outside if(STRATA_IQ3_SWAR_NEG)")
        self.assertIn("-amdgpu-dpp-combine=true", cmake)
        self.assertIn("-amdgpu-early-inline-all=true", cmake)
        self.assertIn("-amdgpu-function-calls=false", cmake)

    def test_r27_session_sync_and_headless_vram_reserve(self):
        session = (ROOT / "engine/src/core/session.cpp").read_text()
        self.assertIn("(!overlap || dump_layers != nullptr) && cudaStreamSynchronize(cs)", session)
        gen = (ROOT / "engine/src/program/generate.cpp").read_text()
        # Only an active CUDA DFlash2 offload may reduce the ordinary HIP reserve;
        # both branches clamp rather than raising a smaller request.
        begin = gen.index("int hip_auto_res = (int) kVramSafeMib;")
        end = gen.index("if (lv_res < o.vram_reserve_mib)", begin)
        reserve = gen[begin:end]
        self.assertIn("if (use_df2 && df2.cuda_offload_active() && hip_auto_res > 384) hip_auto_res = 384;", reserve)
        self.assertIn("if (lv_res > hip_auto_res) lv_res = hip_auto_res;", reserve)
        self.assertIn("cudaMemcpyAsync(final_r_host.data(), ss.R", gen)

    def test_r27_iq3s_native_b64_nt_and_down_dual_row(self):
        split = (ROOT / "engine/src/kernels/cuda/iq_kernels_split.cuh").read_text()
        self.assertIn("Split<21>::template load<STAGE_GRID, SWAR_NEG, NT_LOAD>", split)
        self.assertIn("__builtin_memcpy(&qs64, bq3->qs + 4 * iqs, 8);", split)
        lds = (ROOT / "engine/src/kernels/cuda/iq_kernels_lds_fused.cuh").read_text()
        self.assertIn("auto pass16_q4 = [&](auto ntc)", lds)
        self.assertIn("F::ipb == 8 && F::step == 2 && F::qk == 256", lds)
        self.assertIn("if (n_items == 16)", lds)

    def test_r27_rdna_mmvq_ld64_and_router_readlane(self):
        mmvq = (ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu").read_text()
        self.assertIn("const uint64_t l64 = ld64w<NT>(b + ql_off);", mmvq)
        self.assertIn("const uint64_t xq64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + l0);", mmvq)
        router = (ROOT / "engine/src/kernels/cuda/router_top10.cu").read_text()
        self.assertIn("mx = warp_max_f(mx);", router)
        self.assertIn("__builtin_amdgcn_readlane(__float_as_int(my_w), i)", router)
        wave = router.split("router_top10_w32_256_wave(", 1)[1].split("\n}", 1)[0]
        self.assertIn("s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));", wave)
        self.assertIn("my_weight = (double) my_score;", wave)

    def test_r28_gdn_readlane_and_verify_gdn_optimizations(self):
        gdn_base = (ROOT / "engine/src/prefill/kernels_gdn_base.cuh").read_text()
        self.assertIn("constexpr bool kWave32Readlane = (CB == 32 && RG == 4 && LPT == 1 && RPG == 32);", gdn_base)
        self.assertIn("__builtin_amdgcn_readlane(__float_as_int(ck[0]), r)", gdn_base)
        self.assertIn("wbase[r * rs + wcol] = s[r];", gdn_base)
        vgdn = (ROOT / "engine/src/kernels/cuda/verify_kernels_gdn.cuh").read_text()
        self.assertIn("float red[2][RG][32];", vgdn)
        self.assertIn("gdn_rolling_state(state, hbuf, C, gate, beta, h_k, h_v, n);", vgdn)
        self.assertIn("if (n > 0 && col < (S >> 2))", vgdn)
        self.assertIn("if (n > 0) gdn_lds_barrier();", vgdn)

    def test_r28_fused_gr_and_sampler_and_verify_head(self):
        gr = (ROOT / "engine/src/kernels/cuda/fused_gr_base.cuh").read_text()
        self.assertIn("float g[HC][UP_COLS + 1];", gr)
        self.assertIn("float4 reg[kIters];", gr)
        self.assertIn("gw[c] = gr_shfl_idx(gw_lane, c);", gr)
        sampler = (ROOT / "engine/src/kernels/cuda/sampler.cu").read_text()
        self.assertIn("warp_merge_direct(", sampler)
        self.assertNotIn("warp_copy_and_merge(", sampler)
        vhead = (ROOT / "engine/src/kernels/cuda/verify_kernels_head.cuh").read_text()
        self.assertIn("template<int kMaxOff = 16>", vhead)
        self.assertIn("arg_warp_reduce<kArgThreads <= 256 ? 4 : 16>(bv, bi);", vhead)
        self.assertIn('env_tristate("STRATA_VERIFY_FUSED_GUARD")', vhead)

    def test_r28_qsa_decode_kv_and_prompt_wmma(self):
        kv = (ROOT / "engine/src/kernels/cuda/kv_q8.cu").read_text()
        self.assertIn("__launch_bounds__(KV_Q8_GROUP / 2, 8)", kv)
        # R15 generalized the same barrier-free Wave32 recipe to aligned
        # and scalar-safe input specializations, and chunks the multi-token
        # grid. Require all four explicit dispatches (not stale literal syntax).
        self.assertIn("(aligned ? kv_append_q8_kernel<false, true> : kv_append_q8_kernel<false, false>)<<<grid, KV_Q8_GROUP / 2",kv)
        self.assertIn("(aligned ? kv_append_q8_kernel<true, true> : kv_append_q8_kernel<true, false>)<<<grid, KV_Q8_GROUP / 2",kv)
        self.assertIn("const int chunk = kv_step_chunk(n_tok - offset, 2);",kv)
        self.assertIn("step + step_off, kcur + cur_off, vcur + cur_off",kv)
        self.assertIn("make_float2(__ldg(src + base), __ldg(src + base + 1))",kv)
        qsa_dec = (ROOT / "engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh").read_text()
        self.assertIn("stage_v_scales_lds<KV_MODE, NT_KV>(p, srow, n_here, t, sv_scale);", qsa_dec)
        self.assertIn("load_v4_prescaled<KV_MODE, NT_KV>", qsa_dec)
        qsa_wmma = (ROOT / "engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh").read_text()
        self.assertIn("const float ksc_other = __int_as_float(__builtin_amdgcn_permlanex16(", qsa_wmma)
        # R35 defers half conversion until after softmax. A missing row and a
        # non-finite scale must still contribute zero, in both BF16 and FP16.
        fetch, rest = qsa_wmma.split("auto chunk = [&](const Chunk& cd,", 1)
        chunk = rest.split("\n    };\n", 1)[0]
        self.assertLess(fetch.index("d.vsc_bits = 0u;"), fetch.index("if (row >= 0)"))
        self.assertIn("d.vsc_bits = kv_load_u16<NT_KV>(v_scale_base + row_scale_off);", fetch)
        self.assertIn("const float vs_raw = __half2float(__ushort_as_half(cd.vsc_bits)); "
                      "const float vsc = isfinite(vs_raw) ? vs_raw : 0.0f; "
                      "float vmax = qsa_pa_warp_max_desc(vsc);", " ".join(chunk.split()))
        self.assertIn("const float vup = vmax_ok ? 16384.0f / vmax : 0.0f;", chunk)
        staged = chunk.split("S.vs[warp][lane] = vsc * vup;", 1)[1]
        self.assertEqual(staged.split("hip_lds_barrier();", 1)[1].count("* S.vs[warp][cb + i]"), 2)

    def test_r28_moe_prefill_h11p_and_zen5_avx512(self):
        dec = (ROOT / "engine/src/prefill/moe_fused_iq_decode.cuh").read_text()
        self.assertIn("uint2 ld64(const uint8_t* p)", dec)
        h11p = (ROOT / "engine/src/prefill/moe_fused_iq_hip_h11p.cuh").read_text()
        self.assertIn("constexpr bool kSign32 = (T == T_IQ3_S || T == T_IQ2_S);", h11p)
        self.assertIn("const bool b_on = (wave << 4) < nrows;", h11p)
        self.assertNotIn("int srow[TP];", h11p)
        avx = (ROOT / "engine/src/kernels/cpu/iq_avx512.cpp").read_text()
        self.assertIn("_pdep_u64(h0, 0x0101010101010101ULL)", avx)
        self.assertIn("const uint64_t p0 = (uint64_t) t[i0] | ((uint64_t) t[i1] << 32);", avx)


if __name__ == "__main__":
    unittest.main()
