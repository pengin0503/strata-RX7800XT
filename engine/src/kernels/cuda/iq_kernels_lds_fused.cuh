// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: LDS down/fused-GU kernels & exp_mode).
#if STRATA_EXP_LAYOUTS
// ---- 7 (down): the group's q8_1 h rows in LDS, the tokens inside the k loop, the R2 row pairs of mode 2 -
// the same per-(row, entry) sums in the same order: bitwise the mode-2 output.
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_B) __launch_bounds__(256, (MIN_B))
#define STRATA_LDS_DEFAULT_NT(T) ((STRATA_RDNA3_NT_MOE_LOAD != 0) || ((T) == 18) || ((T) == 21))
#else
#define STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_B) __launch_bounds__(256)
#define STRATA_LDS_DEFAULT_NT(T) (STRATA_RDNA3_NT_MOE_LOAD != 0)
#endif
// Canonical Wave32 sub-warp sum reduction (uses old=0, bound_ctrl=true DPP via wave32_shfl_xor_f32_sum on GFX11/12).
template<int START_OFF>
__device__ __forceinline__ float lds_wave32_sum_f32(float v) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
    const unsigned lane = threadIdx.x & 31u;
    const unsigned mask = START_OFF >= 16 ? 0xffffffffu
                        : START_OFF >= 8  ? (0x0000ffffu << (lane & 16u))
                                          : (0x000000ffu << (lane & 24u));
    if constexpr (START_OFF >= 16) v += __shfl_xor_sync(mask, v, 16, 32);
    if constexpr (START_OFF >= 8)  v += __shfl_xor_sync(mask, v, 8, 32);
    if constexpr (START_OFF >= 4)  v += __shfl_xor_sync(mask, v, 4, 32);
    if constexpr (START_OFF >= 2)  v += __shfl_xor_sync(mask, v, 2, 32);
    if constexpr (START_OFF >= 1)  v += __shfl_xor_sync(mask, v, 1, 32);
    return v;
#else
    if constexpr (START_OFF >= 16) v += ::strata::core::wave32_shfl_xor_f32_sum<16>(v);
    if constexpr (START_OFF >= 8)  v += ::strata::core::wave32_shfl_xor_f32_sum<8>(v);
    if constexpr (START_OFF >= 4)  v += ::strata::core::wave32_shfl_xor_f32_sum<4>(v);
    if constexpr (START_OFF >= 2)  v += ::strata::core::wave32_shfl_xor_f32_sum<2>(v);
    if constexpr (START_OFF >= 1)  v += ::strata::core::wave32_shfl_xor_f32_sum<1>(v);
    return v;
#endif
}
template<int TD, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = STRATA_LDS_DEFAULT_NT(TD), int MIN_BLOCKS = 2>
__global__ void STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_BLOCKS) native_down_lds_n16_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out, int lds_nt = LDS_NT) {
    static_assert(kHasApplyU<TD>, "native_down_lds_n16_kernel requires planar IQ format");
    using F = Fmt<TD>;
    static_assert(F::ipb == 8 && F::step == 2 && F::qk == 256, "native_down_lds_n16_kernel expects 256-elem 8-item IQ layout");
    constexpr bool kStageSplit = (TD == 18 || TD == 21);
    constexpr int kGridN = (TD == 21) ? (SWAR_NEG ? 512 : 1024) : (TD == 18) ? (SWAR_NEG ? 256 : 512) : 1;
    STRATA_SHARED_ALIGN16_U32(sgrid, kGridN);
    extern __shared__ __align__(16) int sh_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x;
    if constexpr (TD == 18) {
        stage_u32_vec128(sgrid, iq3xxs_grid, 256, tid, 256);
        if constexpr (!SWAR_NEG) stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TD == 21) {
        stage_u32_vec128(sgrid, iq3s_grid, 512, tid, 256);
        if constexpr (!SWAR_NEG) stage_iq3s_masks(sgrid, tid, 256);
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nrow = (int) L.n_embd;
    const int sub_row = (tid >> 4);
    const int t16 = tid & 15;
    const int kbx = t16 >> 3, iqs = (t16 & 7) << 1;

    for (int c0 = e0; c0 < e1; c0 += lds_nt) {
        const int cn = min(lds_nt, e1 - c0);
        if (c0 > e0) STRATA_HIP_LDS_BARRIER();
        const int n_blk = cn * 16;
        int4* p_qs0 = reinterpret_cast<int4*>(sh_raw);
        int4* p_qs1 = p_qs0 + n_blk;
        float* p_d8 = reinterpret_cast<float*>(p_qs1 + n_blk);
        const block_q8_1* src = hq + (size_t) c0 * 16;
        for (int b = tid; b < n_blk; b += 256) {
            const int* q = reinterpret_cast<const int*>(src[b].qs);
            p_qs0[b] = make_int4(q[0], q[1], q[2], q[3]);
            p_qs1[b] = make_int4(q[4], q[5], q[6], q[7]);
            p_d8[b]  = __low2float(src[b].ds);
        }
        const Q8_1Planar sh_p{p_qs0, p_qs1, p_d8};
        STRATA_HIP_LDS_BARRIER();

        // Single-row-per-pass (4 passes of 16 rows = 64 rows) keeps VGPRs <= 128 on gfx1101
        // (eliminating the 200-VGPR occupancy cliff in the monolithic native_down_lds_kernel).
        if (cn == 1) {
            int u0[8];
            const float d0 = iq_load_planar_u(sh_p, t16, u0);
            const int dst0 = ent_dst[c0];
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                const auto rw = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w, kbx, iqs, sgrid);
                float v = Split<TD>::apply_u(rw, u0, d0);
                v = lds_wave32_sum_f32<8>(v);
                if (t16 == 0) out[(size_t) dst0 * L.n_embd + r] = v;
            }
        } else if (cn == 2) {
            int u0[8], u1[8];
            const float d0 = iq_load_planar_u(sh_p, t16, u0);
            const float d1 = iq_load_planar_u(sh_p, 16 + t16, u1);
            const int dst0 = ent_dst[c0];
            const int dst1 = ent_dst[c0 + 1];
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                const auto rw = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w, kbx, iqs, sgrid);
                float v0 = lds_wave32_sum_f32<8>(Split<TD>::apply_u(rw, u0, d0));
                float v1 = lds_wave32_sum_f32<8>(Split<TD>::apply_u(rw, u1, d1));
                if (t16 == 0) {
                    out[(size_t) dst0 * L.n_embd + r] = v0;
                    out[(size_t) dst1 * L.n_embd + r] = v1;
                }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                const auto rw = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w, kbx, iqs, sgrid);
#pragma unroll 1
                for (int j = 0; j < cn; ++j) {
                    int u[8];
                    const float d8 = iq_load_planar_u(sh_p, j * 16 + t16, u);
                    float v = Split<TD>::apply_u(rw, u, d8);
                    v = lds_wave32_sum_f32<8>(v);
                    if (t16 == 0) out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                }
            }
        }
    }
}

template<int TD, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = STRATA_LDS_DEFAULT_NT(TD), int MIN_BLOCKS = 2>
__global__ void STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_BLOCKS) native_down_lds_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out, int lds_nt = LDS_NT,
    bool qwen4_subwarp = false) {
    using F = Fmt<TD>;
    constexpr bool kStageSplit = (TD == 18 || TD == 21);
    constexpr int kGridN = (TD == 21) ? (SWAR_NEG ? 512 : 1024) : (TD == 18) ? (SWAR_NEG ? 256 : 512) : 1;
    STRATA_SHARED_ALIGN16_U32(sgrid, kGridN);
    extern __shared__ __align__(16) int sh_raw[];   // LDS_NT entries x hb blocks of q8_1
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 18) {
        stage_u32_vec128(sgrid, iq3xxs_grid, 256, tid, 256);
        if constexpr (!SWAR_NEG) {
            stage_iq3xxs_masks(sgrid, tid, 256);
        }
    } else if constexpr (TD == 21) {
        stage_u32_vec128(sgrid, iq3s_grid, 512, tid, 256);
        if constexpr (!SWAR_NEG) {
            stage_iq3s_masks(sgrid, tid, 256);
        }
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kPlanarLds = kHasApplyU<TD>;
    constexpr bool kCanSub8 = kSplit<TD> && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 20);
    const bool use_sub8 = kCanSub8 && (n_items == 40 || n_items == 20 || n_items == 24 || (qwen4_subwarp && kSplit<TD> && n_items == 16));
    const bool use_sub16 = kCanSub16 && !use_sub8 && (n_items == 80 || n_items == 16 || n_items == 48);
    for (int c0 = e0; c0 < e1; c0 += lds_nt) {
        const int cn = min(lds_nt, e1 - c0);
        if (c0 > e0) STRATA_HIP_LDS_BARRIER();
        const int n_blk = cn * hb;
        Q8_1Planar sh_p{nullptr, nullptr, nullptr};
        if constexpr (kPlanarLds) {
            int4* p_qs0 = reinterpret_cast<int4*>(sh_raw);
            int4* p_qs1 = p_qs0 + n_blk;
            float* p_d8 = reinterpret_cast<float*>(p_qs1 + n_blk);
            const block_q8_1* src = hq + (size_t) c0 * hb;
            for (int b = tid; b < n_blk; b += 256) {
                const int* q = reinterpret_cast<const int*>(src[b].qs);
                p_qs0[b] = make_int4(q[0], q[1], q[2], q[3]);
                p_qs1[b] = make_int4(q[4], q[5], q[6], q[7]);
                p_d8[b]  = __low2float(src[b].ds);
            }
            sh_p = {p_qs0, p_qs1, p_d8};
        } else {
            stage_u32_vec128(reinterpret_cast<uint32_t*>(sh_raw), hq + (size_t) c0 * hb, n_blk * 9, tid, 256);
        }
        STRATA_HIP_LDS_BARRIER();
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    if constexpr (kSplit<TD>) {
                        if (n_items == 16) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            if constexpr (kPlanarLds)
                                row_dot_16_sub8_planar<TD, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(w, sh_p, off, NTC, slane, s, sgrid);
                            else
                                row_dot_16_sub8<TD, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 20)) {
                        if (n_items == 40) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_40_sub8<TD, NTC, true, kStageSplit>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 40 || TD == 42)) {
                        if (n_items == 20) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                if constexpr (kPlanarLds) {
                                    s[j] += iq_apply_planar<TD>(rw, sh_p, j * hb + k);
                                } else {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                    s[j] += Split<TD>::apply(rw, xk, iqs);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = s[j];
                        v = lds_wave32_sum_f32<4>(v);
                        if (slane == 0) {
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                dispatch_ntc4(cn, pass8);
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = 16 rows/pass x 4 passes = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 4);   // 0..15 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            // R27: Qwen4 35B A3B I_moe=512 (n_items==16): fixed single item per lane (kbx=t16>>3, iqs=(t16&7)<<1).
            // Pair 2 rows per pass (2 passes instead of 4) for 2x VMEM MLP and hoist activation sh[t16] into registers.
            if constexpr (kHasApplyU<TD>) {
                static_assert(F::ipb == 8 && F::step == 2 && F::qk == 256, "kHasApplyU expects 256-elem 8-item IQ layout");
                if (n_items == 16) {
                    const int kbx = t16 >> 3, iqs = (t16 & 7) << 1;
                    auto pass16_q4 = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        int u0[8];
                        float d0 = 0.0f;
                        if constexpr (NTC == 1) {
                            d0 = iq_load_planar_u(sh_p, t16, u0);
                        }
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int r0 = blockIdx.x * LDS_RB + p * 32 + sub_row, r1 = r0 + 16;
                            if (r0 >= nrow) break;
                            const bool two = (r1 < nrow);
                            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
                            const auto rw0 = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w0, kbx, iqs, sgrid);
                            const auto rw1 = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w1, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                float v0, v1;
                                if constexpr (NTC == 1) {
                                    v0 = Split<TD>::apply_u(rw0, u0, d0);
                                    v1 = Split<TD>::apply_u(rw1, u0, d0);
                                } else {
                                    int u[8];
                                    const float d8 = iq_load_planar_u(sh_p, j * 16 + t16, u);
                                    v0 = Split<TD>::apply_u(rw0, u, d8);
                                    v1 = Split<TD>::apply_u(rw1, u, d8);
                                }
                                v0 = lds_wave32_sum_f32<8>(v0);
                                v1 = lds_wave32_sum_f32<8>(v1);
                                if (t16 == 0) {
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = v0;
                                    if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = v1;
                                }
                            }
                        }
                    };
                    dispatch_ntc4(cn, pass16_q4);
                    continue;
                }
            }
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        float s[NTC];
                        if constexpr (TD == 8) {
                            if (n_items == 80) {
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = t16; k < n_items; k += 16) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            const auto rw = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                if constexpr (kPlanarLds) {
                                    s[j] += iq_apply_planar<TD>(rw, sh_p, j * hb + k);
                                } else {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                    s[j] += Split<TD>::apply(rw, xk, iqs);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
                            v = lds_wave32_sum_f32<8>(v);
                            if (t16 == 0) {
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
                        }
                    }
                };
                dispatch_ntc4(cn, pass16);
            }
            continue;
        }
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int r0 = blockIdx.x * LDS_RB + p * 16 + warp, r1 = r0 + 8;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w0, kbx, iqs, sgrid);
                        const auto rw1 = iq_split_load<TD, kStageSplit, SWAR_NEG, NT_LOAD>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            if constexpr (kPlanarLds) {
                                int u[8];
                                const float d8 = iq_load_planar_u(sh_p, j * hb + k, u);
                                s0[j] += Split<TD>::apply_u(rw0, u, d8);
                                s1[j] += Split<TD>::apply_u(rw1, u, d8);
                            } else {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s0[j] += Split<TD>::apply(rw0, xk, iqs);
                                s1[j] += Split<TD>::apply(rw1, xk, iqs);
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = ::strata::core::wave32_reduce_sum_f32(s0[j]) * sd, b = ::strata::core::wave32_reduce_sum_f32(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
                }
            };
            dispatch_ntc4(cn, pass);
        }
    }
}

// ---- 8: mode 7's gate/up with SwiGLU and the q8_1 quantization in the epilogue.  A block takes h rows
// [r0, r0 + 32): gate rows r0.. and up rows r0.. (64 weight rows, the same per-(row, entry) sums as mode 7), so
// one 32-lane warp per entry holds exactly one q8_1 block of h and runs quantize_q8_1_kernel's own code on it -
// bitwise the separate kernels' hq, two launches fewer per call.

// Lean 4 Theorem 55: dedicated single-row-per-pass fused Gate+Up+SwiGLU+Q8_1 for Swift n_embd=2048
// (64 IQ items = 8 superblocks x 8 items, TG in {18, 21, 22}).
// Eliminates the 196-208 VGPR occupancy cliff in monolithic native_gu_fused_kernel (where NTC=1..4,
// is80, fallback, and dual-row rw0+rw1 coexist) while preserving the exact (k0+k2)+(k1+k3) FP32 tree.
template<int TG, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = STRATA_LDS_DEFAULT_NT(TG), int MIN_BLOCKS = 4>
__global__ void STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_BLOCKS) native_gu_fused_n64_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq, int lds_nt = LDS_NT) {
    static_assert(TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22, "native_gu_fused_n64_kernel supports IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S");
    static_assert(kHasApplyU<TG>, "native_gu_fused_n64_kernel requires planar Q8_1 LDS");
    using F = Fmt<TG>;
    static_assert(F::ipb == 8 && F::step == 2 && F::qk == 256, "native_gu_fused_n64_kernel expects 256-elem 8-item IQ layout");
    constexpr int kGridN = (TG == 22) ? 1024
        : (TG == 21 ? (SWAR_NEG ? 512 : 1024)
        : (TG == 18 ? (SWAR_NEG ? 256 : 512)
        : (TG == 17 ? 512 : 256)));
    using GT = typename std::conditional<(TG == 16 || TG == 17 || TG == 22), uint64_t, uint32_t>::type;
    STRATA_SHARED_ALIGN16(GT, sgrid, kGridN);
    __shared__ __align__(16) float res[LDS_NT][65];
    extern __shared__ __align__(16) int sx_raw[];
    lds_nt = max(1, min(lds_nt, LDS_NT));

    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    stage_u32_vec128(reinterpret_cast<uint32_t*>(sgrid), GridOf<TG>::src(),
                     (int) (GridOf<TG>::N * (sizeof(GT) / sizeof(uint32_t))), tid, 256);
    if constexpr (!SWAR_NEG) {
        if constexpr (TG == 18) stage_iq3xxs_masks(reinterpret_cast<uint32_t*>(sgrid), tid, 256);
        else if constexpr (TG == 21) stage_iq3s_masks(reinterpret_cast<uint32_t*>(sgrid), tid, 256);
    }

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const int sub = tid >> 4;
    const int t16 = tid & 15;

    for (int c0 = e0; c0 < e1; c0 += lds_nt) {
        const int cn = min(lds_nt, e1 - c0);
        if (c0 > e0) STRATA_HIP_LDS_BARRIER();
        const int n_blk = cn * 64;
        int4* p_qs0 = reinterpret_cast<int4*>(sx_raw);
        int4* p_qs1 = p_qs0 + n_blk;
        float* p_d8 = reinterpret_cast<float*>(p_qs1 + n_blk);
        const int tok0 = ent_tok[c0];
        const int tok1 = ent_tok[c0 + min(1, cn - 1)];
        const int tok2 = ent_tok[c0 + min(2, cn - 1)];
        const int tok3 = ent_tok[c0 + min(3, cn - 1)];
        for (int b = tid; b < n_blk; b += 256) {
            const int c = b >> 6;
            const int rem = b & 63;
            const int tk = (c == 0) ? tok0 : (c == 1 ? tok1 : (c == 2 ? tok2 : tok3));
            const block_q8_1& src = xq[(size_t) tk * 64 + rem];
            const int* q = reinterpret_cast<const int*>(src.qs);
            p_qs0[b] = make_int4(q[0], q[1], q[2], q[3]);
            p_qs1[b] = make_int4(q[4], q[5], q[6], q[7]);
            p_d8[b]  = __low2float(src.ds);
        }
        const Q8_1Planar sx_p{p_qs0, p_qs1, p_d8};
        STRATA_HIP_LDS_BARRIER();

        if (cn == 1) {
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int row_i = p * 16 + sub;
                const uint8_t* w = blob + (row_i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (row_i & 31)) * L.gu_row;
                float s0 = 0.0f, s16 = 0.0f;
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const int k_even = t16 + half * 32;
                    const auto w_e = iq_split_load<TG, true, SWAR_NEG, NT_LOAD>(w, k_even >> 3, (k_even & 7) << 1, (const uint32_t*) sgrid);
                    int u[8];
                    const float d_e = iq_load_planar_u(sx_p, k_even, u);
                    s0 += Split<TG>::apply_u(w_e, u, d_e);
                }
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const int k_odd = t16 + 16 + half * 32;
                    const auto w_o = iq_split_load<TG, true, SWAR_NEG, NT_LOAD>(w, k_odd >> 3, (k_odd & 7) << 1, (const uint32_t*) sgrid);
                    int u[8];
                    const float d_o = iq_load_planar_u(sx_p, k_odd, u);
                    s16 += Split<TG>::apply_u(w_o, u, d_o);
                }
                const float v = iq_dpp_sum_f32<8>(__fadd_rn(s0, s16));
                if (t16 == 0) res[0][row_i] = v;
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int row_i = p * 16 + sub;
                const uint8_t* w = blob + (row_i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (row_i & 31)) * L.gu_row;
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s16[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const int k_even = t16 + half * 32;
                    const auto w_e = iq_split_load<TG, true, SWAR_NEG, NT_LOAD>(w, k_even >> 3, (k_even & 7) << 1, (const uint32_t*) sgrid);
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        int u[8];
                        const float d_e = iq_load_planar_u(sx_p, j * 64 + k_even, u);
                        s0[j] += Split<TG>::apply_u(w_e, u, d_e);
                    }
                }
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const int k_odd = t16 + 16 + half * 32;
                    const auto w_o = iq_split_load<TG, true, SWAR_NEG, NT_LOAD>(w, k_odd >> 3, (k_odd & 7) << 1, (const uint32_t*) sgrid);
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        int u[8];
                        const float d_o = iq_load_planar_u(sx_p, j * 64 + k_odd, u);
                        s16[j] += Split<TG>::apply_u(w_o, u, d_o);
                    }
                }
#pragma unroll 1
                for (int j = 0; j < cn; ++j) {
                    const float v = iq_dpp_sum_f32<8>(__fadd_rn(s0[j], s16[j]));
                    if (t16 == 0) res[j][row_i] = v;
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (warp < cn) {
            const float gg = res[warp][lane], uu = res[warp][32 + lane];
#if defined(__HIPCC__)
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            float amax = fabsf(xi), sum = xi;
            amax = ::strata::core::wave32_reduce_max_f32(amax);
            sum = ::strata::core::wave32_reduce_sum_f32(sum);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// Hoists Split<TG>::load outside the per-entry loop (j = 0..NTC-1) so multi-token verify hits decode weights ONCE
// instead of NTC times, and supports all Unsloth K-quants, Q8_0, IQ*, Q2_0, and NVFP4 with exact tail scales.
template<int TG, bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = STRATA_LDS_DEFAULT_NT(TG), int MIN_BLOCKS = 2>
__global__ void STRATA_LDS_LAUNCH_BOUNDS_OCC(MIN_BLOCKS) native_gu_fused_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq, int lds_nt = LDS_NT,
    bool qwen4_subwarp = false) {
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    // TG == 18 (IQ3_XXS): 256 u32s with SWAR_NEG else 512 u32s; TG == 21 (IQ3_S): 512 u32s with SWAR_NEG else 1024 u32s.
    constexpr int kGridN = kHasGrid
        ? (TG == 22 ? 1024
           : TG == 21 ? (SWAR_NEG ? 512 : 1024)
           : TG == 18 ? (SWAR_NEG ? 256 : 512)
           : TG == 17 ? 512 : 256)
        : 1;
    using GT = typename std::conditional<(TG == 16 || TG == 17 || TG == 22), uint64_t, uint32_t>::type;
    STRATA_SHARED_ALIGN16(GT, sgrid, kGridN);
    __shared__ __align__(16) float res[LDS_NT][65];  // +1 bank-conflict-free LDS padding (32 banks on RDNA3)
    extern __shared__ __align__(16) int sx_raw[];
    lds_nt = max(1, min(lds_nt, LDS_NT));
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (kHasGrid) {
        stage_u32_vec128(reinterpret_cast<uint32_t*>(sgrid), GridOf<TG>::src(),
                         (int) (GridOf<TG>::N * (sizeof(GT) / sizeof(uint32_t))), tid, 256);
        if constexpr (!SWAR_NEG) {
            if constexpr (TG == 18) {
                stage_iq3xxs_masks((uint32_t*) sgrid, tid, 256);
            } else if constexpr (TG == 21) {
                stage_iq3s_masks(reinterpret_cast<uint32_t*>(sgrid), tid, 256);
            }
        }
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    constexpr bool kPlanarLds = kHasApplyU<TG>;
    for (int c0 = e0; c0 < e1; c0 += lds_nt) {
        const int cn = min(lds_nt, e1 - c0);
        const int row_words = xb * 9;
        Q8_1Planar sx_p{nullptr, nullptr, nullptr};
        if constexpr (kPlanarLds) {
            static_assert(LDS_NT == 4, "planar staging expects LDS_NT == 4");
            const int n_blk = cn * xb;
            int4* p_qs0 = reinterpret_cast<int4*>(sx_raw);
            int4* p_qs1 = p_qs0 + n_blk;
            float* p_d8 = reinterpret_cast<float*>(p_qs1 + n_blk);
            const int tok0 = ent_tok[c0];
            const int tok1 = ent_tok[c0 + min(1, cn - 1)];
            const int tok2 = ent_tok[c0 + min(2, cn - 1)];
            const int tok3 = ent_tok[c0 + min(3, cn - 1)];
            for (int b = tid; b < n_blk; b += 256) {
                const int c = (b >= xb) + (b >= 2 * xb) + (b >= 3 * xb);
                const int rem = b - c * xb;
                const int tk = (c == 0) ? tok0 : (c == 1 ? tok1 : (c == 2 ? tok2 : tok3));
                const block_q8_1& src = xq[(size_t) tk * xb + rem];
                const int* q = reinterpret_cast<const int*>(src.qs);
                p_qs0[b] = make_int4(q[0], q[1], q[2], q[3]);
                p_qs1[b] = make_int4(q[4], q[5], q[6], q[7]);
                p_d8[b]  = __low2float(src.ds);
            }
            sx_p = {p_qs0, p_qs1, p_d8};
        } else if (cn > 1 && cn <= 4 && ((row_words & 3) == 0) && (((uintptr_t) xq & 15u) == 0u) && (((uintptr_t) sx_raw & 15u) == 0u)) {
            static_assert(LDS_NT == 4, "flattened staging expects LDS_NT == 4");
            const int tok0 = ent_tok[c0];
            const int tok1 = ent_tok[c0 + min(1, cn - 1)];
            const int tok2 = ent_tok[c0 + min(2, cn - 1)];
            const int tok3 = ent_tok[c0 + min(3, cn - 1)];
            const int n4 = row_words >> 2;
            const int total4 = cn * n4;
            int4* dst4 = (int4*) sx_raw;
            for (int i = tid; i < total4; i += 256) {
                // cn <= 4: branchless index avoids software 32-bit sdiv on gfx1101
                const int c = (i >= n4) + (i >= 2 * n4) + (i >= 3 * n4);
                const int rem = i - c * n4;
                const int tk = (c == 0) ? tok0 : (c == 1 ? tok1 : (c == 2 ? tok2 : tok3));
                const int4* src4 = (const int4*) (xq + (size_t) tk * xb);
                dst4[i] = src4[rem];
            }
        } else {
            for (int j = 0; j < cn; ++j) {
                stage_u32_vec128(reinterpret_cast<uint32_t*>(sx_raw + j * row_words),
                                 xq + (size_t) ent_tok[c0 + j] * xb, row_words, tid, 256);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (kSplit<TG> && (nb * F::ipb == 80 || (qwen4_subwarp && nb * F::ipb == 64))) {
            // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes,
            // halves shared activation reads, bitwise identical addition tree to warp_sum!
            const bool is80 = (nb * F::ipb == 80);
            const int sub = tid >> 4;
            const int t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * 16 + sub;
                const int i1 = 32 + i0;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        if constexpr (kPlanarLds) {
                            if (is80)
                                row_dot2_80_sub16_planar<TG, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(
                                    w0, w1, sx_p, off, NTC, t16, s0, s1, (const uint32_t*) sgrid);
                            else
                                row_dot2_64_sub16_planar<TG, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(
                                    w0, w1, sx_p, off, NTC, t16, s0, s1, (const uint32_t*) sgrid);
                        } else {
                            if (is80)
                                row_dot2_80_sub16<TG, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(
                                    w0, w1, sx, off, NTC, t16, s0, s1, (const uint32_t*) sgrid);
                            else
                                row_dot2_64_sub16<TG, NTC, true, kStageSplit, SWAR_NEG, NT_LOAD>(
                                    w0, w1, sx, off, NTC, t16, s0, s1, (const uint32_t*) sgrid);
                        }
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                dispatch_ntc4(cn, pass16);
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp, i1 = i0 + 8;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TG>) {
                            const auto rw0 = iq_split_load<TG, kStageSplit, SWAR_NEG, NT_LOAD>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = iq_split_load<TG, kStageSplit, SWAR_NEG, NT_LOAD>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                if constexpr (kPlanarLds) {
                                    int u[8];
                                    const float d8 = iq_load_planar_u(sx_p, j * xb + k, u);
                                    s0[j] += Split<TG>::apply_u(rw0, u, d8);
                                    s1[j] += Split<TG>::apply_u(rw1, u, d8);
                                } else {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                    s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                    s1[j] += Split<TG>::apply(rw1, xk, iqs);
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                const float a = DotG<TG, 1>::f(w0, xk, kbx, iqs, sgrid);
                                const float b = DotG<TG, 1>::f(w1, xk, kbx, iqs, sgrid);
                                s0[j] += a;
                                s1[j] += b;
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = ::strata::core::wave32_reduce_sum_f32(s0[j]), b = ::strata::core::wave32_reduce_sum_f32(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                dispatch_ntc4(cn, pass);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
#if defined(__HIPCC__)
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            float amax = fabsf(xi), sum = xi;
            amax = ::strata::core::wave32_reduce_max_f32(amax);
            sum = ::strata::core::wave32_reduce_sum_f32(sum);
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// dflash2-kern: Strix Halo (gfx1151) & discrete RDNA3 (gfx1100..gfx1102) take mode 8 (gate/up + SwiGLU + q8_1 in one launch,
// the group's activations + codebook grid in LDS) for the IQ/NVFP4 packs' gate/up:
//   - gfx1151 IQ3_S: gate/up -25% (IQ2_S), -8% (IQ3_XXS), -6% (IQ3_S), bitwise equal to mode 0.
//   - gfx1100 RX 7900 XT IQ2_XS: gen128 94.4 -> 96.9 tps (+2.6% decode, 128/128 bit-identical).
// STRATA_GFX1151_EXP8=0 (or STRATA_GFX11_EXP8=0 / STRATA_GFX11_DEFAULTS=0 on discrete gfx11) keeps the old layout.
bool gfx1151_exp8(int dev) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_exp8_auto_enabled(dev);
#else
    (void) dev;
    return false;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode (the bench); -1 = STRATA_EXP_MODE, else the card's default
int exp_mode() {
    if (g_exp_mode >= 0) return g_exp_mode;
    const int m = env_int_or("STRATA_EXP_MODE", -1);
    if (m >= 0) return m;
    // RX 7800 XT (gfx1101): Mode 8 keeps the grid and group activations in LDS with SwiGLU + q8_1 fused
    // when hip_exp8_auto_enabled(dev) is active (STRATA_GFX11_EXP8 / STRATA_GFX11_DEFAULTS).
    static std::atomic<int> per_dev[64]{};   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return kExpModeDefault;
    int cached = per_dev[dev].load(std::memory_order_acquire);
    if (!cached) {
        if (gfx1151_exp8(dev)) {
            cached = 1 + 8;
        } else {
#if !defined(__HIPCC__)
            const IqDevProps* dp = iq_dev_props(dev);
            const int major = dp ? dp->major : 0, minor = dp ? dp->minor : 0;
            const bool sm70_on = env_int_or("STRATA_SM70_TABLE", 0) != 0;
            const bool sm60_on = env_int_or("STRATA_SM60_TABLE", 1) != 0;
            const bool sm61_on = env_int_or("STRATA_SM61_TABLE", 1) != 0;
            const bool sm121_on = env_int_or("STRATA_SM121_PERF", 1) != 0;
            const bool p100 = major == 6 && minor == 0 && sm60_on;
            const bool p40 = major == 6 && minor == 1 && sm61_on;
            const bool gb10 = major == 12 && minor == 1 && !strata::qwen_defaults_026() && sm121_on;
            const bool turing = strata::sm75_switch("STRATA_SM75_EXP", major, minor);
            cached = 1 + ((major == 7 && minor == 0 && sm70_on) || p100 || p40 || gb10 ? 8 : turing ? 4 : kExpModeDefault);
#else
            cached = 1 + kExpModeDefault;
#endif
        }
        per_dev[dev].store(cached, std::memory_order_release);
    }
    return cached - 1;
}
#endif
int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only, 3 gate/up only
#if STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
// The down projection's mode on Turing's default: mode 4 is slower than the CUDA layout once groups have 3+ entries
// (12 x 3: 36.5 -> 40.8 us, 16 x 4: 56.9 -> 68.9) - windows of 4+ tokens (cap_groups > 30) keep mode 0 there.
int sm75_down_em(int em0, int64_t cap_groups) {
    const bool exp_mode_env_set = std::getenv("STRATA_EXP_MODE") != nullptr;
    if (em0 != 4 || g_exp_mode >= 0 || exp_mode_env_set || cap_groups <= 30) return em0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return em0;
    const IqDevProps* dp = iq_dev_props(dev);
    return (dp && strata::is_sm75(dp->major, dp->minor)) ? 0 : em0;
}
#else
int sm75_down_em(int em0, int64_t) { return em0; }
#endif

