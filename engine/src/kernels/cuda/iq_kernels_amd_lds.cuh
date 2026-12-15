// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: AMD layouts & native_gu_lds_kernel).
// The AMD layouts below (STRATA_EXP_MODE) also build for CUDA: Volta takes mode 8 by default (exp_mode), every
// other CUDA card keeps mode 0, the CUDA layout above.
#if 1  // dflash2-kern: the layouts build for every HIP arch too (default mode stays 0 off gfx906; STRATA_EXP_MODE picks one)
#define STRATA_EXP_LAYOUTS 1
#else
#define STRATA_EXP_LAYOUTS 0
#endif
// Exclusive RX 7800 XT (gfx1101, Wave32) defaults (gfx906 Wave64 path stripped).
constexpr int kExpModeDefault = 0;
constexpr int kExpFallback = 0;
constexpr bool kExpLds16 = true;
#if STRATA_EXP_LAYOUTS
// ---- AMD layouts for the grouped native experts (STRATA_EXP_MODE; 0 = default, 2 = R2, 4 = R4, 5-8 = LDS).
// 1 (W64 legacy): emulated safely on Wave32 (gfx1101) via 2 Wave32 halves + LDS reduction (zero Wave64 shuffles).
// 2 (R2):  a Wave32 computes TWO rows in one loop - two independent load chains in flight.
template<int TY>
__device__ __forceinline__ float row_dot64(const uint8_t* row, const block_q8_1* x, int nb, int lane,
                                           float (*s_w64)[2], int row_slot, bool valid) {
    using F = Fmt<TY>;
    float s = 0.0f;
    if (valid) {
        for (int k = lane; k < nb * F::ipb; k += 64) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
        }
    }
    s = ::strata::core::wave32_reduce_sum_f32(s);
    if ((lane & 31) == 0) s_w64[row_slot][lane >> 5] = s;
    STRATA_HIP_LDS_BARRIER();
    return s_w64[row_slot][0] + s_w64[row_slot][1];
}
template<int TY>
__device__ __forceinline__ void row_dot2(const uint8_t* r0, const uint8_t* r1, const block_q8_1* x, int nb, int lane,
                                         float& o0, float& o1) {
    using F = Fmt<TY>;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        const float a = F::dot(r0, xk, kbx, iqs);
        const float b = F::dot(r1, xk, kbx, iqs);
        s0 += a;
        s1 += b;
    }
    o0 = ::strata::core::wave32_reduce_sum_f32(s0);
    o1 = ::strata::core::wave32_reduce_sum_f32(s1);
}
template<int TY, int NR>
__device__ __forceinline__ void row_dotn(const uint8_t* const* r, const block_q8_1* x, int nb, int lane, float* o) {
    using F = Fmt<TY>;
    float acc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) acc[i] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        float d[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) d[i] = F::dot(r[i], xk, kbx, iqs);
#pragma unroll
        for (int i = 0; i < NR; ++i) acc[i] += d[i];
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) o[i] = ::strata::core::wave32_reduce_sum_f32(acc[i]);
}
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_AMD_EXP_BOUNDS __launch_bounds__(256, 2)
#else
#define STRATA_AMD_EXP_BOUNDS __launch_bounds__(256)
#endif
template<int TG, int MODE>
__global__ void STRATA_AMD_EXP_BOUNDS native_gu_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = 2 * (int) L.n_ff;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    if constexpr (MODE == 1) {
        __shared__ __align__(16) float s_w64[4][2];
        const int lane = threadIdx.x & 63, rslot = threadIdx.x >> 6, row = blockIdx.x * 4 + rslot;
        const bool valid = row < nrow;
        const uint8_t* wr = valid ? wrow(row) : nullptr;
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane, s_w64, rslot, valid);
            if (valid && lane == 0) put(row, e, v);
            if (e + 1 < e1) STRATA_HIP_LDS_BARRIER();
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 32 + warp;
        if (row0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = wrow(row0 + 8 * i < nrow ? row0 + 8 * i : row0);
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TG, 4>(w, xq + (size_t) ent_tok[e] * xb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (row0 + 8 * i < nrow) put(row0 + 8 * i, e, o[i]);
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 16 + warp, row1 = row0 + 8;
        if (row0 >= nrow) return;
        const bool two = row1 < nrow;
        const uint8_t* w0 = wrow(row0);
        const uint8_t* w1 = wrow(two ? row1 : row0);
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TG>(w0, w1, xq + (size_t) ent_tok[e] * xb, nb, lane, a, b);
            if (lane == 0) { put(row0, e, a); if (two) put(row1, e, b); }
        }
    }
}
template<int TD, int MODE>
__global__ void STRATA_AMD_EXP_BOUNDS native_down_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                              float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = (int) L.n_embd;
    if constexpr (MODE == 1) {
        __shared__ __align__(16) float s_w64[4][2];
        const int lane = threadIdx.x & 63, rslot = threadIdx.x >> 6, r = blockIdx.x * 4 + rslot;
        const bool valid = r < nrow;
        const uint8_t* wr = valid ? (blob + L.down_off + (size_t) r * L.d_row) : nullptr;
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TD>(wr, hq + (size_t) e * hb, nb, lane, s_w64, rslot, valid);
            if (valid && lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = v;
            if (e + 1 < e1) STRATA_HIP_LDS_BARRIER();
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 32 + warp;
        if (r0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = blob + L.down_off + (size_t) (r0 + 8 * i < nrow ? r0 + 8 * i : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TD, 4>(w, hq + (size_t) e * hb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (r0 + 8 * i < nrow) out[(size_t) ent_dst[e] * L.n_embd + r0 + 8 * i] = o[i];
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 16 + warp, r1 = r0 + 8;
        if (r0 >= nrow) return;
        const bool two = r1 < nrow;
        const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
        const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TD>(w0, w1, hq + (size_t) e * hb, nb, lane, a, b);
            if (lane == 0) {
                out[(size_t) ent_dst[e] * L.n_embd + r0] = a;
                if (two) out[(size_t) ent_dst[e] * L.n_embd + r1] = b;
            }
        }
    }
}
// ---- 5 (LDS): gate/up of the grid formats (IQ2_S, IQ3_XXS, IQ3_S) with the codebook grid and the group's q8_1
// activations in LDS.  The bench showed gate/up compute-bound, not bandwidth-bound (T = 2 costs ~1.8x T = 1 on the
// same weights, 110-130 GB/s): each call issues its grid lookups and eight activation loads through the vector
// memory path after the weight load.  Same calls, same lane-strided k, same R2 row pairs, same warp_sum: the
// output is bitwise the mode-2 one.
template<int TY> struct GridOf;
template<> struct GridOf<22> { using T = uint64_t; static constexpr int N = 1024; __device__ static const T* src() { return iq2s_grid; } };
template<> struct GridOf<16> { using T = uint64_t; static constexpr int N = 256; __device__ static const T* src() { return iq2xxs_grid; } };
template<> struct GridOf<17> { using T = uint64_t; static constexpr int N = 512; __device__ static const T* src() { return iq2xs_grid; } };
template<> struct GridOf<18> { using T = uint32_t; static constexpr int N = 256; __device__ static const T* src() { return iq3xxs_grid; } };
template<> struct GridOf<21> { using T = uint32_t; static constexpr int N = 512; __device__ static const T* src() { return iq3s_grid; } };
template<> struct GridOf<23> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // IQ4_XS: no grid
template<> struct GridOf<40> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // NVFP4: no grid

// SG = 1 (mode 6): the signs without byte-SIMD ops, which gfx906 lacks (strata_vcmpne4 / strata_vsub4 unpack to
// ~12 word ops each).  m = the sign nibble as 0x00/0xff bytes; (g ^ m) is g or -g-1 per byte, so
// dp4a(g ^ m, u) - dp4a(m, u) = sum(s g u) exactly - the same integers, the same floats.
// Streaming quantized weight-payload nontemporal loads on AMD HIP (bypasses 64 MiB MALL on RX 7800 XT
// so expert sweeps do not evict hot KV cache / block_q8_1 activations / grids / scales; bit-exact, Delta-KLD = 0.0).
__device__ __forceinline__ uint32_t iq_amd_nt_b2(const void* x, int i32) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    const uint8_t* p = static_cast<const uint8_t*>(x) + static_cast<size_t>(i32) * 4u;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
    }
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    const uint32_t lo = __builtin_nontemporal_load(p16 + 0);
    const uint32_t hi = __builtin_nontemporal_load(p16 + 1);
    return lo | (hi << 16);
#else
    return static_cast<uint32_t>(get_int_b2(x, i32));
#endif
}
__device__ __forceinline__ uint8_t iq_amd_nt_u8(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = __umul24(n & 0xFu, 0x204081u) & 0x01010101u;
    return (int) ((b << 8) - b);
}
template<int TY, int SG> struct DotG;
template<int SG> struct DotG<22, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const uint32_t qs_u32 = iq_amd_nt_b2(bq2->qs, iqs / 2);
    const int qh = static_cast<int>(iq_amd_nt_u8(&bq2->qh[iqs / 2]));
    const uint32_t signs_u32 = iq_amd_nt_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qb = (qs_u32 >> (4 * l0)) & 0xFFu;
        const uint32_t sb = (signs_u32 >> (4 * l0)) & 0xFFu;
        const int* grid_pos = (const int*) (grid + (qb | ((qh << (8 - l0)) & 0x300)));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const int m0 = nib_mask(sb), m1 = nib_mask(sb >> 4);
            acc = ggml_cuda_dp4a(grid_pos[0] ^ m0, u0, acc);
            acc = ggml_cuda_dp4a(grid_pos[1] ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
            acc = ggml_cuda_dp4a(grid_l, u0, acc);
            acc = ggml_cuda_dp4a(grid_h, u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<18, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const uint32_t q3_0 = iq_amd_nt_b2(bq3->qs, iqs);
    const uint32_t q3_1 = iq_amd_nt_b2(bq3->qs, iqs + 1);
    const uint32_t aux32 = iq_amd_nt_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qword = (l0 < 4) ? q3_0 : q3_1;
        const int bshift = (l0 & 2) * 8;
        const int2 grid_pos = make_int2(grid[(qword >> bshift) & 0xFFu], grid[(qword >> (bshift + 8)) & 0xFFu]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#if defined(__HIP_PLATFORM_AMD__)
        // Every iq3xxs_grid byte is >= 4, so SWAR sign injection is bit-exact and avoids emulated __vcmpne4/__vsub4.
        const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
        const uint32_t s = v | ((__popc(v) & 1u) << 7);
        sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.x, s), u0, sumi);
        sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.y, s >> 4), u1, sumi);
#else
        if constexpr (SG == 1) {
            // Every iq3xxs_grid byte is >= 4, so SWAR negation is bit-exact and halves dp4a count.
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.x, s), u0, sumi);
            sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.y, s >> 4), u1, sumi);
        } else {
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
#endif
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<21, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const uint32_t q3_0 = iq_amd_nt_b2(bq3->qs, iqs + 0);
    const uint32_t q3_1 = iq_amd_nt_b2(bq3->qs, iqs + 1);
    const int qh = static_cast<int>(iq_amd_nt_u8(&bq3->qh[iqs / 2]));
    const uint32_t signs_u32 = iq_amd_nt_b2(bq3->signs, iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qword = (l0 < 4) ? q3_0 : q3_1;
        const int bshift = (l0 & 2) * 8;
        const uint32_t idx0 = ((qword >> bshift) & 0xFFu) | ((qh << (8 - l0)) & 0x100);
        const uint32_t idx1 = ((qword >> (bshift + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100);
        const int2 grid_pos = make_int2(grid[idx0], grid[idx1]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        const uint32_t sb = (signs_u32 >> (4 * l0)) & 0xFFu;
#if defined(__HIP_PLATFORM_AMD__)
        // Every iq3s_grid byte is odd (>= 1), so SWAR sign injection is bit-exact and avoids emulated __vcmpne4/__vsub4.
        sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.x, sb), u0, sumi);
        sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.y, sb >> 4), u1, sumi);
#else
        if constexpr (SG == 1) {
            // Every iq3s_grid byte is odd (>= 1), so SWAR negation is bit-exact and halves dp4a count.
            sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.x, sb), u0, sumi);
            sumi = ggml_cuda_dp4a(iq3_swar_neg((uint32_t) grid_pos.y, sb >> 4), u1, sumi);
        } else {
            const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
#endif
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats
template<int SG> struct DotG<16, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const uint32_t q2_u32 = iq_amd_nt_b2(bq2->qs, iqs);
    const uint32_t aux32 = iq_amd_nt_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + ((q2_u32 >> (4 * k0)) & 0xFFu));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        if constexpr (SG == 1) {
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            sumi = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, sumi);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, sumi);
        }
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XS: vec_dot_iq2_xs_q8_1 with the 512-entry iq2xs_grid in LDS (4 KB) - bitwise equal to mode 0
template<int SG> struct DotG<17, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(static_cast<int>(iq_amd_nt_b2(bq2->qs, iqs + 0)), static_cast<int>(iq_amd_nt_b2(bq2->qs, iqs + 1)));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + (q2[l0 / 2] & 0x1FF));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            acc = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, acc);
            acc = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, acc);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

template<int SG> struct DotG<23, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); } };
template<int SG> struct DotG<40, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_nvfp4_q8_1(vbq, bq8_1, kbx, iqs); } };

constexpr int LDS_RB = 64;    // gate/up rows per block (4 R2 passes of 16)
constexpr int LDS_NT = 4;     // entries whose activations sit in LDS at once

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__))
// RX 7800 XT (gfx1101): 2 blocks/CU (16 Wave32s/CU -> <= 96 VGPRs/thread) balances LDS occupancy and spill-free regs.
#define STRATA_LDS_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#else
#define STRATA_LDS_LAUNCH_BOUNDS __launch_bounds__(256)
#endif

template<typename Fn>
__device__ __forceinline__ void dispatch_ntc4(int cn, Fn&& fn) {
    switch (cn) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 3: fn(std::integral_constant<int, 3>{}); break;
        default: fn(std::integral_constant<int, 4>{}); break;
    }
}

template<int TG, int SG, bool TI = false>
__global__ void STRATA_LDS_LAUNCH_BOUNDS native_gu_lds_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    STRATA_SHARED_ALIGN16(GT, sgrid, GridOf<TG>::N);
    extern __shared__ __align__(16) int sx_raw[];   // LDS_NT tokens x xb blocks of q8_1 (36 bytes = 9 ints each)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;       // uniform over the block
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;             // skip empty group before LDS staging
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    stage_u32_vec128(reinterpret_cast<uint32_t*>(sgrid), GridOf<TG>::src(),
                     (int) (GridOf<TG>::N * (sizeof(GT) / sizeof(uint32_t))), tid, 256);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int nrow = 2 * (int) L.n_ff;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    const int row_words = xb * 9;
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        if (c0 > e0) STRATA_HIP_LDS_BARRIER();
        for (int j = 0; j < cn; ++j) {
            stage_u32_vec128(reinterpret_cast<uint32_t*>(sx_raw + j * row_words),
                             xq + (size_t) ent_tok[c0 + j] * xb, row_words, tid, 256);
        }
        STRATA_HIP_LDS_BARRIER();
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int row0 = blockIdx.x * LDS_RB + p * 16 + warp, row1 = row0 + 8;
            if (row0 >= nrow) break;
            const bool two = row1 < nrow;
            const uint8_t* w0 = wrow(row0);
            const uint8_t* w1 = wrow(two ? row1 : row0);
            if constexpr (TI) {   // mode 7: the tokens inside the k loop - one weight load per k for all of them
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                            const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = ::strata::core::wave32_reduce_sum_f32(s0[j]), b = ::strata::core::wave32_reduce_sum_f32(s1[j]);
                        if (lane == 0) { put(row0, c0 + j, a); if (two) put(row1, c0 + j, b); }
                    }
                };
                dispatch_ntc4(cn, pass);
                continue;
            }
            for (int j = 0; j < cn; ++j) {
                const block_q8_1* x = sx + (size_t) j * xb;
                float s0 = 0.0f, s1 = 0.0f;
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const block_q8_1* xk = x + kbx * (F::qk / 32);
                    const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                    const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                    s0 += a;
                    s1 += b;
                }
                s0 = ::strata::core::wave32_reduce_sum_f32(s0);
                s1 = ::strata::core::wave32_reduce_sum_f32(s1);
                if (lane == 0) { put(row0, c0 + j, s0); if (two) put(row1, c0 + j, s1); }
            }
        }
    }
}

// Low-VGPR single-token (T=1 / cn=1) specialization of native_gu_lds_kernel (gfx1101):
// eliminates NTC=1..4 register pressure (128-144 VGPR -> <=64 VGPR) and shrinks dynamic LDS 4x.
// Bit-exact with native_gu_lds_kernel<TG, SG, true> for cn==1.
template<int TG, int SG>
__global__ void __launch_bounds__(256, 4) native_gu_lds_n1_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up) {
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    STRATA_SHARED_ALIGN16(GT, sgrid, GridOf<TG>::N);
    extern __shared__ __align__(16) int sx_raw[];   // 1 token x xb blocks of q8_1
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    stage_u32_vec128(reinterpret_cast<uint32_t*>(sgrid), GridOf<TG>::src(),
                     (int) (GridOf<TG>::N * (sizeof(GT) / sizeof(uint32_t))), tid, 256);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int nrow = 2 * (int) L.n_ff;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    const int row_words = xb * 9;
    for (int e = e0; e < e1; ++e) {
        if (e > e0) STRATA_HIP_LDS_BARRIER();
        stage_u32_vec128(reinterpret_cast<uint32_t*>(sx_raw),
                         xq + (size_t) ent_tok[e] * xb, row_words, tid, 256);
        STRATA_HIP_LDS_BARRIER();
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int row0 = blockIdx.x * LDS_RB + p * 16 + warp, row1 = row0 + 8;
            if (row0 >= nrow) break;
            const bool two = row1 < nrow;
            const bool is_up0 = row0 >= L.n_ff;
            const bool is_up1 = two ? (row1 >= L.n_ff) : is_up0;
            const uint8_t* w0 = blob + (is_up0 ? L.up_off : 0) + (size_t) (is_up0 ? row0 - (int) L.n_ff : row0) * L.gu_row;
            const uint8_t* w1 = two ? (blob + (is_up1 ? L.up_off : 0) + (size_t) (is_up1 ? row1 - (int) L.n_ff : row1) * L.gu_row) : w0;
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = lane; k < nb * F::ipb; k += 32) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                const block_q8_1* xk = sx + kbx * (F::qk / 32);
                s0 += DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                s1 += DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
            }
            s0 = ::strata::core::wave32_reduce_sum_f32(s0);
            s1 = ::strata::core::wave32_reduce_sum_f32(s1);
            if (lane == 0) {
                (is_up0 ? up : gate)[(size_t) e * L.n_ff + (is_up0 ? row0 - (int) L.n_ff : row0)] = s0;
                if (two) (is_up1 ? up : gate)[(size_t) e * L.n_ff + (is_up1 ? row1 - (int) L.n_ff : row1)] = s1;
            }
        }
    }
}

// Low-VGPR 2-token-paired specialization of native_gu_lds_kernel (gfx1101):
// handles arbitrary cn in chunks of 1 or 2 tokens (verified in proofs/lean/StrataOptProofs.lean),
// avoiding the NTC=3,4 VGPR explosion (128-144 -> ~80 VGPR) while keeping weight reuse across pairs.
template<int TG, int SG>
__global__ void __launch_bounds__(256, 3) native_gu_lds_n2_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up) {
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    STRATA_SHARED_ALIGN16(GT, sgrid, GridOf<TG>::N);
    extern __shared__ __align__(16) int sx_raw[];   // 2 tokens x xb blocks of q8_1
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    stage_u32_vec128(reinterpret_cast<uint32_t*>(sgrid), GridOf<TG>::src(),
                     (int) (GridOf<TG>::N * (sizeof(GT) / sizeof(uint32_t))), tid, 256);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int nrow = 2 * (int) L.n_ff;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    const int row_words = xb * 9;
    for (int c0 = e0; c0 < e1; c0 += 2) {
        const bool has2 = (c0 + 1) < e1;
        if (c0 > e0) STRATA_HIP_LDS_BARRIER();
        stage_u32_vec128(reinterpret_cast<uint32_t*>(sx_raw),
                         xq + (size_t) ent_tok[c0] * xb, row_words, tid, 256);
        if (has2) {
            stage_u32_vec128(reinterpret_cast<uint32_t*>(sx_raw + row_words),
                             xq + (size_t) ent_tok[c0 + 1] * xb, row_words, tid, 256);
        }
        STRATA_HIP_LDS_BARRIER();
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int row0 = blockIdx.x * LDS_RB + p * 16 + warp, row1 = row0 + 8;
            if (row0 >= nrow) break;
            const bool two = row1 < nrow;
            const bool is_up0 = row0 >= L.n_ff;
            const bool is_up1 = two ? (row1 >= L.n_ff) : is_up0;
            const uint8_t* w0 = blob + (is_up0 ? L.up_off : 0) + (size_t) (is_up0 ? row0 - (int) L.n_ff : row0) * L.gu_row;
            const uint8_t* w1 = two ? (blob + (is_up1 ? L.up_off : 0) + (size_t) (is_up1 ? row1 - (int) L.n_ff : row1) * L.gu_row) : w0;
            if (has2) {
                float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const block_q8_1* xka = sx + kbx * (F::qk / 32);
                    const block_q8_1* xkb = sx + xb + kbx * (F::qk / 32);
                    s0a += DotG<TG, SG>::f(w0, xka, kbx, iqs, sgrid);
                    s1a += DotG<TG, SG>::f(w1, xka, kbx, iqs, sgrid);
                    s0b += DotG<TG, SG>::f(w0, xkb, kbx, iqs, sgrid);
                    s1b += DotG<TG, SG>::f(w1, xkb, kbx, iqs, sgrid);
                }
                s0a = ::strata::core::wave32_reduce_sum_f32(s0a);
                s1a = ::strata::core::wave32_reduce_sum_f32(s1a);
                s0b = ::strata::core::wave32_reduce_sum_f32(s0b);
                s1b = ::strata::core::wave32_reduce_sum_f32(s1b);
                if (lane == 0) {
                    (is_up0 ? up : gate)[(size_t) c0 * L.n_ff + (is_up0 ? row0 - (int) L.n_ff : row0)] = s0a;
                    (is_up0 ? up : gate)[(size_t) (c0 + 1) * L.n_ff + (is_up0 ? row0 - (int) L.n_ff : row0)] = s0b;
                    if (two) {
                        (is_up1 ? up : gate)[(size_t) c0 * L.n_ff + (is_up1 ? row1 - (int) L.n_ff : row1)] = s1a;
                        (is_up1 ? up : gate)[(size_t) (c0 + 1) * L.n_ff + (is_up1 ? row1 - (int) L.n_ff : row1)] = s1b;
                    }
                }
            } else {
                float s0 = 0.0f, s1 = 0.0f;
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const block_q8_1* xk = sx + kbx * (F::qk / 32);
                    s0 += DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                    s1 += DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                }
                s0 = ::strata::core::wave32_reduce_sum_f32(s0);
                s1 = ::strata::core::wave32_reduce_sum_f32(s1);
                if (lane == 0) {
                    (is_up0 ? up : gate)[(size_t) c0 * L.n_ff + (is_up0 ? row0 - (int) L.n_ff : row0)] = s0;
                    if (two) (is_up1 ? up : gate)[(size_t) c0 * L.n_ff + (is_up1 ? row1 - (int) L.n_ff : row1)] = s1;
                }
            }
        }
    }
}

#endif  // STRATA_EXP_LAYOUTS
