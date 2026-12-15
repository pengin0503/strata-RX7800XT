// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: helpers & vec_dot kernels).
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
#ifndef STRATA_RDNA3_NT_MOE_LOAD
#define STRATA_RDNA3_NT_MOE_LOAD 0
#endif
// Opt-in RDNA3 (gfx1100..gfx1102) nontemporal MoE weight load (slc=1 dlc=1, bypasses 64 MiB MALL) for IQ3_XXS;
// supports both compile-time STRATA_RDNA3_NT_MOE_LOAD and runtime std::getenv A/B dispatch, Delta-KLD = 0.0.
template<bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ int get_int_b2_nt_t(const void* x, const int& i32) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        const uint8_t* p = static_cast<const uint8_t*>(x) + static_cast<size_t>(i32) * 4u;
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return static_cast<int>(__builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p)));
        }
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
        const uint32_t lo = __builtin_nontemporal_load(p16 + 0);
        const uint32_t hi = __builtin_nontemporal_load(p16 + 1);
        return static_cast<int>(lo | (hi << 16));
    }
#endif
    return get_int_b2(x, i32);
}
__device__ __forceinline__ int get_int_b2_nt(const void* x, const int& i32) {
    return get_int_b2_nt_t<(STRATA_RDNA3_NT_MOE_LOAD != 0)>(x, i32);
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
template<bool NT = true>
__device__ __forceinline__ int get_int_b4_nt_t(const void* x, const int& i32) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        return __builtin_nontemporal_load(reinterpret_cast<const int*>(x) + i32);
    }
#endif
    return get_int_b4(x, i32);
}
template<bool NT = true>
__device__ __forceinline__ uint16_t get_u16_nt_t(const uint16_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}
template<bool NT = true>
__device__ __forceinline__ uint8_t get_u8_nt_t(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}
// 64-bit alignment-safe nontemporal load for 8-byte cold quantized weight payloads (e.g. IQ3_XXS / IQ3_S / IQ4_NL qs).
template<bool NT = true>
__device__ __forceinline__ uint64_t get_u64_nt_t(const void* x) {
    const uint8_t* p = static_cast<const uint8_t*>(x);
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if ((addr & 7u) == 0u) {
            return __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
        }
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
            const uint64_t lo = __builtin_nontemporal_load(p32 + 0);
            const uint64_t hi = __builtin_nontemporal_load(p32 + 1);
            return lo | (hi << 32);
        }
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
        const uint64_t w0 = __builtin_nontemporal_load(p16 + 0);
        const uint64_t w1 = __builtin_nontemporal_load(p16 + 1);
        const uint64_t w2 = __builtin_nontemporal_load(p16 + 2);
        const uint64_t w3 = __builtin_nontemporal_load(p16 + 3);
        return w0 | (w1 << 16) | (w2 << 32) | (w3 << 48);
    }
#endif
    uint64_t out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}
// 128-bit nontemporal load for 16-byte aligned cold weight payloads (uses ext_vector_type for Clang NT load compatibility).
template<bool NT = true>
__device__ __forceinline__ uint4 get_uint4_nt_t(const uint4* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (NT) {
        typedef uint32_t iq_u32x4 __attribute__((ext_vector_type(4)));
        const iq_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const iq_u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *p;
}
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
// Direct RDNA3 (gfx1101) v_dot4_i32_i8 helper
__device__ __forceinline__ int iq_dp4a(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return STRATA_DP4A(a, b, c);
#endif
}

// Branchless 3-op bytewise two's complement for strictly positive IQ3_XXS / IQ3_S grid bytes
__device__ __forceinline__ int iq_sign_negate_4(uint32_t grid, uint32_t s4) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
#else
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
#endif
    return static_cast<int>((grid ^ ((t << 8) - t)) + t);
}

// Branchless 4-op pure-VGPR XOR negation for strictly odd bytes (IQ3_S grid: (-g) & 0xFF == g ^ 0xFE, zero carry).
__device__ __forceinline__ int iq_sign_negate_4_odd(uint32_t grid, uint32_t s4) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
#else
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
#endif
    return static_cast<int>(grid ^ ((t << 8) - (t << 1)));
}

// Carry-free SWAR bytewise two's complement safe for ALL uint8 bytes including 0x00 (IQ2_XXS / IQ2_XS / IQ2_S).
// Bit-exact match to __vsub4(grid ^ signs, signs) without emulated __vcmpne4 / __vsub4 on AMD HIP.
__device__ __forceinline__ int iq_sign_negate_4_any(uint32_t grid, uint32_t s4) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
#else
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
#endif
    const uint32_t x = grid ^ ((t << 8) - t);
    return static_cast<int>(((x & 0x7F7F7F7Fu) + t) ^ (x & 0x80808080u));
}

// Spread 4 bits into bit 4 of each byte (0x10101010) in 3 VALU ops for Q5_0 / Q5_1 high-bit unpacking.
__device__ __forceinline__ int iq_q5_vh_spread(uint32_t vh4) {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<int>((__umul24(vh4 & 0xFu, 0x00204081u) & 0x01010101u) << 4);
#else
    return static_cast<int>((((vh4 & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
#endif
}

__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    // RDNA3 v_perm_b32 16-entry LUT lookup: 6 perms per 8 values (even nibbles -> .x, odd -> .y).
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = q_even >> 4;
    const uint32_t sel_e = q_even & 0x07070707u;
    const uint32_t sel_o = q_odd & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], sel_e);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], sel_o);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], sel_e);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], sel_o);
    return make_int2(static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
                     static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
#else
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}
#define ggml_cuda_dp4a(a, b, c) iq_dp4a((a), (b), (c))

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = static_cast<int>(static_cast<int16_t>(get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(qs + j))));
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t ql = static_cast<uint32_t>(q);
        const uint32_t qh = ql >> 8;
        const uint32_t sx = (ql & 0x03u) | ((ql & 0x0Cu) << 6) | ((ql & 0x30u) << 12) | ((ql & 0xC0u) << 18);
        const uint32_t sy = (qh & 0x03u) | ((qh & 0x0Cu) << 6) | ((qh & 0x30u) << 12) | ((qh & 0xC0u) << 18);
        const int qx = static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sx));
        const int qy = static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sy));
#else
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
#endif
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const uint32_t q2_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs));
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs + 1));
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[(q2_u32 >> (4 * k0)) & 0xFFu];
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t v7 = (aux32 >> (7 * (k0 >> 1))) & 0x7Fu;
        const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
        const int grid0 = iq_sign_negate_4_any(grid_pos.x, s8 & 0xFu);
        const int grid1 = iq_sign_negate_4_any(grid_pos.y, s8 >> 4);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
#endif
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const uint64_t q2_64 = get_u64_nt_t<true>(reinterpret_cast<const uint8_t*>(bq2->qs) + 4 * iqs);
    const uint32_t q2_0 = static_cast<uint32_t>(q2_64);
    const uint32_t q2_1 = static_cast<uint32_t>(q2_64 >> 32);
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t q2_w = (((l0 < 4) ? q2_0 : q2_1) >> ((l0 & 2) * 8)) & 0xFFFFu;
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2_w & 0x1FFu];
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t v7 = (q2_w >> 9) & 0x7Fu;
        const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
        const int grid_l = iq_sign_negate_4_any(grid_pos.x, s8 & 0xFu);
        const int grid_h = iq_sign_negate_4_any(grid_pos.y, s8 >> 4);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#else
        const uint32_t signs = unpack_ksigns(q2_w >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#endif
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const uint32_t qs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, iqs / 2));
    const int qh = get_u8_nt_t<true>(bq2->qh + iqs / 2);
    const uint32_t signs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq2->qs, QK_K / 32 + iqs / 2));
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qs_b = (qs_u32 >> (4 * l0)) & 0xFFu;
        const int* grid_pos = (const int*) (iq2s_grid + (qs_b | ((qh << (8 - l0)) & 0x300)));
        const uint32_t s8 = (signs_u32 >> (4 * l0)) & 0xFFu;
#if defined(__HIP_PLATFORM_AMD__)
        const int grid_l = iq_sign_negate_4_any(static_cast<uint32_t>(grid_pos[0]), s8 & 0xFu);
        const int grid_h = iq_sign_negate_4_any(static_cast<uint32_t>(grid_pos[1]), s8 >> 4);
#else
        const int signs0 = __vcmpne4(((s8 & 0x03) << 7) | ((s8 & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((s8 & 0x30) << 3) | ((s8 & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
#endif
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const uint64_t q3_64 = get_u64_nt_t<true>(bq3->qs + 4 * iqs);
    const uint32_t q3_0 = static_cast<uint32_t>(q3_64);
    const uint32_t q3_1 = static_cast<uint32_t>(q3_64 >> 32);
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq3->qs, QK_K / 16 + iqs / 2));
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qword = (l0 < 4) ? q3_0 : q3_1;
        const int bshift = (l0 & 2) * 8;
        const int2 grid_pos = make_int2(iq3xxs_grid[(qword >> bshift) & 0xFFu],
                                        iq3xxs_grid[(qword >> (bshift + 8)) & 0xFFu]);
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t v7 = (aux32 >> (7 * (l0 >> 1))) & 0x7Fu;
        const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
        const int grid_l = iq_sign_negate_4(static_cast<uint32_t>(grid_pos.x), s8 & 0xFu);
        const int grid_h = iq_sign_negate_4(static_cast<uint32_t>(grid_pos.y), s8 >> 4);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#endif
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const uint64_t qs_64 = get_u64_nt_t<true>(bq3->qs + 4 * iqs);
    const uint32_t qs_0 = static_cast<uint32_t>(qs_64);
    const uint32_t qs_1 = static_cast<uint32_t>(qs_64 >> 32);
    const int qh = get_u8_nt_t<true>(bq3->qh + iqs / 2);
    const uint32_t signs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq3->signs, iqs / 2));
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qw = (l0 < 4) ? qs_0 : qs_1;
        const int bshift = (l0 & 2) * 8;
        const int2 grid_pos = make_int2(iq3s_grid[((qw >> bshift) & 0xFFu) | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[((qw >> (bshift + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100)]);
        const uint32_t s8 = (signs_u32 >> (4 * l0)) & 0xFFu;
#if defined(__HIP_PLATFORM_AMD__)
        const int grid_l = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.x), s8 & 0xFu);
        const int grid_h = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.y), s8 >> 4);
#else
        const int signs0 = __vcmpne4(((s8 & 0x03) << 7) | ((s8 & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((s8 & 0x30) << 3) | ((s8 & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const uint32_t qs_u32 = static_cast<uint32_t>(get_int_b4_nt_t<true>(bq1->qs, iqs));
    const uint32_t qh0 = get_u8_nt_t<true>(bq1->qh + 2 * iqs + 0);
    const uint32_t qh1 = get_u8_nt_t<true>(bq1->qh + 2 * iqs + 1);
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = static_cast<int>(((l0 < 4) ? qh0 : qh1) >> (4 * ((l0 / 2) % 2)));
        const int grid = iq1s_grid_gpu[((qs_u32 >> (4 * l0)) & 0xFFu) | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2_nt_t<true>(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  The GSQ-RCO IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4_nt_t<true>(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// ---------------------------------------------------------------- Unsloth's UD-Q4_K_XL experts
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed; the
// Q5_1 min term is the one departure (below).  Via eddoursul/Strata 8029fa9 (iq_dot.cuh) and #255 (Q8_0,
// gopinath87607), which agree with llama.cpp and with each other.
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q5_0 = 2, VDR_Q4_1 = 2, VDR_Q4_0 = 2, VDR_Q8_0 = 2, VDR_Q6_K = 1;

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                             const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                                             const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                             const uint8_t* __restrict__ m, const half2& dm5,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = get_int_b4_nt_t<true>(q4, 0);
    v[1] = get_int_b4_nt_t<true>(q4, 4);
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = get_int_b4_nt_t<true>(ql, 0);
    vl[1] = get_int_b4_nt_t<true>(ql, 4);
    vh[0] = get_int_b4_nt_t<true>(qh, 0) >> bq8_offset;
    vh[1] = get_int_b4_nt_t<true>(qh, 4) >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}
// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which our quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations.  That is ggml-cpu's convention (its q8_1 `s` is d * sum(q)) and the one the K-quant
// mins above use; the scaled and the min term then see the same activation (eddoursul/Strata measured 1.1-1.2%
// against 1.9% relative error per expert).  Result: sumi * (d5 * d8) + sumu * (m5 * d8).
// Q5_0: llama.cpp's integer chain (vecdotq.cuh vec_dot_q5_0_q8_1_impl), but the constant -16 per-weight offset multiplies
// the sum of the QUANTIZED activations (dp4a with 0x01010101, times d8), like the Q5_1 and Q4_0 paths and ggml-cpu's q8_0
// dot, instead of the q8_1 block's `ds.y` (the sum of the ORIGINAL activations, upstream CUDA).  Round 0214 (owner's yes,
// 11-05): the original sum does not see the activations' rounding, which the experts' SwiGLU outputs (not zero-mean)
// make large: the whole-expert error with Q5_0 down was 2.1e-2 .. 3.1e-2 against 1.2e-2 for every other down type, and the
// GPU now agrees with the CPU path (UD-IQ4_XS, UD-Q3_K_XL).  Result: d5 * d8 * (sumi - 16 * sumu).
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0, sumu = 0;
    const int qh_all = get_int_b2_nt_t<true>(bq5_0->qh, 0);
#pragma unroll
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2_nt_t<true>(bq5_0->qs, iqs + i);
        const int vh = qh_all >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
#if defined(__HIP_PLATFORM_AMD__)
        const int vi0 = ((vl >> 0) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh));
        const int vi1 = ((vl >> 4) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh) >> 16);
#else
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
#endif
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float d5 = __half2float(bq5_0->d);
    const float d8 = __low2float(bq8_1->ds);
    return d5 * d8 * (float) (sumi - 16 * sumu);
}
// Q4_0 (plain llama-quantize Q4_0 files, e.g. bartowski's: gate/up and most down projections): the codes are centred
// (q - 8 as signed bytes) before the dot, the exact integer form ggml-cpu's q4_0 x q8_0 dot uses, rather than
// llama.cpp's CUDA chain (uncentred codes minus 8 x the q8_1 block's float sum `ds.y`).  On a real Q4_0 expert
// (2560 x 640) the CUDA chain measured 1.4e-2 relative error against the float product, the centred form 5.3e-3;
// with the CUDA chain native_expert_parity failed its 3e-2 limit on two layers of a Q4_0 Flash-Next file.  The
// centring is the same idea as the Q5_1 min term above: the offset is applied to the activations' own int8 codes.
__device__ __forceinline__ int q4_0_centred(const int v) {
    // Unsigned: (b & 0x08080808) * 0x1E reaches 0xF0F0F0F0, which overflows a signed int - undefined behaviour the
    // sm_60 build (no __dp4a, strata_dp4a fallback) optimised into a wrong value (native_expert_parity gpu rel 1.7e4).
    const uint32_t b = (uint32_t) v ^ 0x08080808u;   // per byte: 0..15 -> (q - 8) as a 4-bit two's complement value
    return (int) (b | ((b & 0x08080808u) * 0x1Eu));  // sign-extend each nibble into its byte (0x08 * 0x1E = 0xF0)
}
__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_0* bq4 = (const block_q4_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0; ++i) {
        const int v = get_int_b2_nt_t<true>(bq4->qs, iqs + i);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 0) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 4) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    return __half2float(bq4->d) * __low2float(bq8_1->ds) * sumi;
}
// Q4_1 (llama-quantize puts it on a few down projections of its Q4_0 files): the Q5_1 chain above without the fifth
// bit, the same min-term choice (the activations' own int8 codes): sumi * (d4 * d8) + sumu * (m4 * d8).
__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_1* bq4_1 = (const block_q4_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1; ++i) {
        const int v = get_int_b4_nt_t<true>(bq4_1->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = ggml_cuda_dp4a((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float2 dm4 = __half22float2(bq4_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return sumi * (dm4.x * d8) + sumu * (dm4.y * d8);
}
__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_1* bq5_1 = (const block_q5_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
    const int qh_all = get_int_b4_nt_t<true>(bq5_1->qh, 0);
#pragma unroll
    for (int i = 0; i < VDR_Q5_1; ++i) {
        const int vl = get_int_b4_nt_t<true>(bq5_1->qs, iqs + i);
        const int vh = qh_all >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
#if defined(__HIP_PLATFORM_AMD__)
        const int vi0 = ((vl >> 0) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh));
        const int vi1 = ((vl >> 4) & 0x0F0F0F0F) | iq_q5_vh_spread(static_cast<uint32_t>(vh) >> 16);
#else
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
#endif
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float2 dm5 = __half22float2(bq5_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return sumi * (dm5.x * d8) + sumu * (dm5.y * d8);
}
// Q6_K: llama.cpp's integer chain verbatim (vecdotq.cuh vec_dot_q6_K_q8_1_impl_mmvq / vec_dot_q6_K_q8_1) -- signed
// per-16-element scales, the -32 offset folded into the per-byte value, the q8_1 block's ds.low for the scales,
// upstream exactly as pulled (no min-term choice exists: Q6_K has no learned min).
__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(const int vl, const int vh, const int* __restrict__ u,
                                                             const int8_t* __restrict__ scales, const float d,
                                                             const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if defined(__HIP_PLATFORM_AMD__)
        const int vi = static_cast<int>((static_cast<uint32_t>(vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
        const int vi = __vsubss4(vil | vih, 0x20202020);   // vi = (vil | vih) - 32
#endif
        sumf = fmaf(d8[i], static_cast<float>(ggml_cuda_dp4a(vi, u[i], 0) * sc), sumf);
    }
    return d * sumf;
}
__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2_nt_t<true>(bq6_K->ql, iqs);
    const int vh = get_int_b2_nt_t<true>(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, __half2float(bq6_K->d), d8);
}
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = ggml_cuda_dp4a(get_int_b2_nt_t<true>(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_0 = __half2float(bq8_0->d), d8_1 = __low2float(bq8_1->ds);
    return d8_0 * d8_1 * ((float) sumi);
}
// Warp-uniform fast 32-bit load when 4B-aligned, 2B-safe fallback on 2-byte-shifted mixed blobs.
__device__ __forceinline__ int ld_i32_b2_or_b4(const void* p, int i) {
    return (((uintptr_t) p & 3u) == 0u) ? get_int_b4(p, i) : get_int_b2(p, i);
}
template<bool NT = true>
__device__ __forceinline__ int ld_i32_b2_or_b4_nt_t(const void* p, int i) {
    return (((uintptr_t) p & 3u) == 0u) ? get_int_b4_nt_t<NT>(p, i) : get_int_b2_nt_t<NT>(p, i);
}
// Q2_K (ggml type 10, 84 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 4-bit scale & min).
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* b = (const block_q2_K*) vbq + kbx;
    const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
    const uint8_t* q = b->qs + 32 * n;
    const int* u = (const int*) bq8_1[iqs].qs;
    int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = (ld_i32_b2_or_b4_nt_t<true>(q, k) >> shift) & 0x03030303;
        const int q1 = (ld_i32_b2_or_b4_nt_t<true>(q, k + 4) >> shift) & 0x03030303;
        sumi0 = ggml_cuda_dp4a(q0, u[k], sumi0);
        sumu0 = ggml_cuda_dp4a(0x01010101, u[k], sumu0);
        sumi1 = ggml_cuda_dp4a(q1, u[k + 4], sumi1);
        sumu1 = ggml_cuda_dp4a(0x01010101, u[k + 4], sumu1);
    }
    const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
    const int sumi = sumi0 * (int) (sc0 & 0x0F) + sumi1 * (int) (sc1 & 0x0F);
    const int sumu = sumu0 * (int) (sc0 >> 4) + sumu1 * (int) (sc1 >> 4);
    const float2 dm = __half22float2(b->dm);
    const float d8 = __low2float(bq8_1[iqs].ds);
    return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
}
// Q3_K (ggml type 11, 110 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 6-bit signed scales).
__device__ __forceinline__ int q3_k_scale_at(const uint8_t* __restrict__ scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* b = (const block_q3_K*) vbq + kbx;
    const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
    const uint8_t* q = b->qs + 32 * n;
    const int* u = (const int*) bq8_1[iqs].qs;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t ql0 = ((uint32_t) get_int_b2_nt_t<true>(q, k) >> shift) & 0x03030303u;
        const uint32_t hm0 = ((uint32_t) get_int_b2_nt_t<true>(b->hmask, k) >> iqs) & 0x01010101u;
#if defined(__HIP_PLATFORM_AMD__)
        const int w0 = static_cast<int>(((ql0 | (hm0 << 2)) + 0x7C7C7C7Cu) ^ 0x80808080u);
#else
        const int w0 = __vsub4((int) (ql0 | (hm0 << 2)), 0x04040404);
#endif
        sumi0 = ggml_cuda_dp4a(w0, u[k], sumi0);
        const uint32_t ql1 = ((uint32_t) get_int_b2_nt_t<true>(q, k + 4) >> shift) & 0x03030303u;
        const uint32_t hm1 = ((uint32_t) get_int_b2_nt_t<true>(b->hmask, k + 4) >> iqs) & 0x01010101u;
#if defined(__HIP_PLATFORM_AMD__)
        const int w1 = static_cast<int>(((ql1 | (hm1 << 2)) + 0x7C7C7C7Cu) ^ 0x80808080u);
#else
        const int w1 = __vsub4((int) (ql1 | (hm1 << 2)), 0x04040404);
#endif
        sumi1 = ggml_cuda_dp4a(w1, u[k + 4], sumi1);
    }
    const int s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
    const int s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
    return __half2float(b->d) * __low2float(bq8_1[iqs].ds) * (float) (sumi0 * s0 + sumi1 * s1);
}
// Unaligned-safe FP32 load for NVFP4 expert tail scales {s_gate, s_up, s_down, 0} on mixed (gu_type, d_type) blobs.
__device__ __forceinline__ float ld_f32_u(const uint8_t* p) {
    if (((uintptr_t) p & 3u) == 0u) return *(const float*) p;
    const uint32_t v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    return __uint_as_float(v);
}
__device__ __forceinline__ float ld_tail_f32(const uint8_t* blob, size_t tail_off, int idx) {
    return ld_f32_u(blob + tail_off + (size_t) idx * 4u);
}
// NVFP4 (ModelOpt): 64 values = 4 sub-blocks of 16, one UE4M3 scale each, E2M1 codes split-half like Q4_0.
// kvalues_fp4 holds the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12), so the scale is halved here - exactly
// ggml's ggml_cuda_ue4m3_to_fp32, decoded in software so the GPU and ggml-cpu agree bit for bit (NaN -> 0).
__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    // The same value as ldexpf(1 + man/8, exp - 7) * 0.5 (ldexpf(man, -9) * 0.5 for exp 0), built from its bits: every
    // such value is exact in FP32, so this is equal for all 256 inputs - without the ldexpf and the branches it cost
    // in the decode experts' inner loop.  Normal: 2^(exp-8) * (1 + man/8) = exponent field exp + 119, mantissa man<<20.
    if (x == 0 || x == 0x7F || x == 0xFF) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float) man * 0.0009765625f : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

// One call = two sub-blocks (32 values); `bq8_1` is the block's first q8_1 block (two per 64 values).
__device__ __forceinline__ float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(ld_i32_b2_or_b4_nt_t<true>(bq4->qs, iqs0), kvalues_fp4);
        const int2 v1 = get_int_from_table_16(ld_i32_b2_or_b4_nt_t<true>(bq4->qs, iqs1), kvalues_fp4);
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);
        sum += ue4m3_to_f32_half(bq4->d[is]) * __low2float(bq8->ds) * (float) sumi;
    }
    return sum;
}

// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7)
// Transcribed from the agention llama.cpp fork's ggml-cuda/tq.cuh (6d3f2b1b8; format in ggml-common-tq.h).  A
// 128-value block is 8 lanes of 4 trellis steps (16 values); the dot of lane l reads q8_1 block l/2, ints 4(l&1)..
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; };
// Gyro-L: pair trellis (64 steps x K bits, 2 weights per step), the TQ2_T codebook's first pair
template<> struct TqInfo<147> { using block_t = block_tqp5; static constexpr int K = 5; };
template<> struct TqInfo<148> { using block_t = block_tqp6; static constexpr int K = 6; };
template<> struct TqInfo<149> { using block_t = block_tqp7; static constexpr int K = 7; };
__device__ __forceinline__ float tq_h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
// the four unscaled weights of the step with state s: (a.x, a.y, b.x, b.y)
__device__ __forceinline__ void tq_step(uint32_t s, float2& a, float2& b) {
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
#if defined(__HIP_PLATFORM_AMD__)
    a = __half22float2(__builtin_bit_cast(__half2, pa));
    b = __half22float2(__builtin_bit_cast(__half2, pb));
#else
    a = make_float2(tq_h2f(pa & 0xFFFFu), tq_h2f(pa >> 16));
    b = make_float2(tq_h2f(pb & 0xFFFFu), tq_h2f(pb >> 16));
#endif
}
// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every trellis block has an even size)
// Compute capability 6.0 (Tesla P100): the block's words are read with ld.global.nc (the weights are read-only; a generic
// pointer made these LD.E), and TQK6's lane window needs only three words (34 bits from a bit offset of 0 or 8), TQK7's
// four.  The same bits either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#define STRATA_TQ_LD16(p) ((uint32_t) __ldg((const unsigned short*) (p)))
#define STRATA_TQ_LD16_NT(p) ((uint32_t) __ldg((const unsigned short*) (p)))
#else
#define STRATA_TQ_LD16(p) ((uint32_t) *(p))
#define STRATA_TQ_LD16_NT(p) ((uint32_t) get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(p)))
#endif
template<int TY>
__device__ __forceinline__ void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = STRATA_TQ_LD16_NT(qs16 + 2 * l + 0), w23 = STRATA_TQ_LD16_NT(qs16 + 2 * l + 1);
        const uint32_t prev = get_u8_nt_t<true>(qs + ((4 * l + 31) & 31));
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t)*K, circular over 2K u16 words; steps 4l..4l+3 all
        // lie in the four words from (28 - 4l)*K >> 4
        constexpr int K = TqInfo<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        uint64_t v = (uint64_t) STRATA_TQ_LD16_NT(qs16 + wb) | ((uint64_t) STRATA_TQ_LD16_NT(qs16 + wi1) << 16) |
                     ((uint64_t) STRATA_TQ_LD16_NT(qs16 + wi2) << 32);
        if constexpr (K != 6) {   // for K == 6, r is 0 or 8: bits r .. r + 33 < 48, 4th word is never read
            v |= (uint64_t) STRATA_TQ_LD16_NT(qs16 + wi3) << 48;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}
// lane iqs/4 of block kbx against the q8_1 blocks aligned with the block's start (4 per trellis block).  Split in
// two, like the IQ types' decode-once kernels below: tq_load decodes the lane's 16 codebook values (weight side only),
// tq_apply does the activation side.  vec_dot_tq_q8_1 is apply(load()), and the decode-once kernels call tq_load once
// per weight part and tq_apply per entry: the same integer and float operations in the same order, so the two kernel
// families are bitwise equal to EACH OTHER (native_expert_parity: "decode-once vs per-entry kernels").  Neither is
// bitwise equal to a float decode of the weights, see Numerics.
// The lane's 16 codebook values as 4 ints of packed int8: a trellis step's 4 weights are two 2-byte entries = one
// int, so the apply side is 4 dp4a instead of 16 int8->float + 16 FMAs, and a decoded lane takes 5 registers
// instead of 17.
//
// Numerics.  Decode (these kernels) reads the int8 codebook tq_lut_i8: one global scale TQ_LUT_I8_SCALE, relative
// RMS error 0.85% of the codebook std, far below the trellis quantization error.  The prompt path decodes the
// trellis otherwise: the FP16 path (dq_tq below) through the fp16 codebook tq_lut_f16, which is what ggml's to_float
// reads, and the MMQ path through the GGML fork's tile loader (the int8 codebook too on the fork's main since
// 2026-10-03; the fp16 codebook requantized to int8 per 16 weights before that and with GGML_CUDA_TQ_F32_DOT).
// Decode and prompt therefore agree within tolerance, not bitwise.  native_expert_parity bounds this path: one
// expert (int8 codebook, q8_1 activations) against ggml's float dequantizer and a float SwiGLU, relative L1 error
// sum|gpu - ref| / sum|ref| < 3e-2 (the bound every expert type's CPU and GPU paths get there); the prompt path's
// fp16 dequantizers against to_float at < 1e-6, their fp16 output equal to the fp16 of the float one.
struct TqLane { int q[4]; float d; };
// STAGED: the int8 codebook is read from shared memory (s_lut: the 2048 u16 of tq_lut_i8, copied by stage_iq_grid)
// instead of the global table.  The same 16-bit entries, so the same weights.
template<int TY, bool STAGED = false>
__device__ __forceinline__ TqLane tq_load(const void* __restrict__ vbq, int kbx, int iqs, const uint16_t* __restrict__ s_lut = nullptr) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
    uint32_t s[4];
    tq_states4<TY>(b->qs, iqs / 4, s);
    TqLane r;
    const uint16_t* lut = STAGED ? s_lut : tq_lut_i8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = (s[i] & TQ_STATE_MASK) * 0x9e3779b1u;
        r.q[i] = (int) ((uint32_t) lut[x >> 21] | ((uint32_t) lut[(x >> 10) & 2047u] << 16));
    }
    r.d = tq_h2f(STRATA_TQ_LD16(&b->d));
    return r;
}
__device__ __forceinline__ float tq_apply(const TqLane& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int l = iqs / 4;
    const block_q8_1* b8 = bq8_1 + l / 2;
    const int* q8 = (const int*) b8->qs + 4 * (l & 1);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], q8[i], sumi);
    return r.d * (__low2float(b8->ds) * TQ_LUT_I8_SCALE) * (float) sumi;
}
template<int TY>
__device__ __forceinline__ float vec_dot_tq_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                 const int& kbx, const int& iqs) {
    return tq_apply(tq_load<TY>(vbq, kbx, iqs), bq8_1, iqs);
}

// ---- TQP (Gyro-L): 64 trellis steps of 2 weights; a lane is 8 steps (16 values).
// State of step t: the 16 stream bits from bit (63 - t)*K, LSB-first, circular over 64*K bits
// (tqp_state in the fork's ggml-common.h). The step's 2 weights are tq2t_lut_f16[2*hyb(2*s)+j],
// i.e. the FIRST pair of TQ2_T state s = tq_lut_i8[x >> 21] (tq_lut_i8 holds the pair as two int8).
// A lane's 8 states are the 16-bit fields at bit i*K of the bit stream starting at its 8th-to-last
// step, so the whole lane needs K + 2 bytes (7, 8 or 9 for K = 5, 6, 7): one byte-built 64-bit
// window plus one byte for K = 7's first state (which ends at bit 65), then eight shifts.  That is
// 7-9 loads per lane instead of 24.  The bytes are loaded (not one u64) because a block's qs array
// is only 2-byte aligned (block strides are 42/50/58 bytes).
template<int TY>
__device__ __forceinline__ void tqp_states8(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    constexpr int K = TqInfo<TY>::K, NB = 8 * K, NW = K + 2 < 8 ? K + 2 : 8;
    const int pidx = (7 - lane) * K;          // the lane's first byte, always < NB
    uint64_t w = 0;                           // bits pidx*8 .. pidx*8+63
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int idx0 = pidx + j;
        w |= (uint64_t) get_u8_nt_t<true>(qs + (idx0 < NB ? idx0 : idx0 - NB)) << (8 * j);
    }
    const int i8 = pidx + 8;
    const uint32_t hi = K == 7 ? (uint32_t) get_u8_nt_t<true>(qs + (i8 < NB ? i8 : i8 - NB)) : 0u;   // the 65th bit
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sh = (7 - i) * K;                               // 0 .. 7K (<= 49)
        const uint32_t lo = (uint32_t) (w >> sh);
        const uint32_t top = sh > 48 ? (uint32_t) (hi << (64 - sh)) : 0u;
        s[i] = (lo | top) & 0xFFFFu;
    }
}
// The per-state form: 3 byte loads and a shift, no window.  Used by dq_tqp (the f16 expert uploads), which
// benches faster with it than with the window (the window's register pressure costs the copy kernels).
template<int TY>
__device__ __forceinline__ void tqp_states8_cheap(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    constexpr int K = TqInfo<TY>::K, NB = 8 * K;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t off = (uint32_t) (63 - (8 * lane + i)) * (uint32_t) K;
        const uint32_t i0 = off >> 3;
        const uint32_t i1 = i0 + 1 < (uint32_t) NB ? i0 + 1 : 0;
        const uint32_t i2 = i1 + 1 < (uint32_t) NB ? i1 + 1 : 0;
        const uint32_t w = (uint32_t) get_u8_nt_t<true>(qs + i0) | ((uint32_t) get_u8_nt_t<true>(qs + i1) << 8) | ((uint32_t) get_u8_nt_t<true>(qs + i2) << 16);
        s[i] = (w >> (off & 7)) & 0xFFFFu;
    }
}
template<int TY>
__device__ __forceinline__ TqLane tq_load_tqp(const void* __restrict__ vbq, int kbx, int iqs) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
    uint32_t s[8];
    tqp_states8<TY>(b->qs, iqs / 4, s);
    TqLane r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // two steps (2+2 weights) per int
        const uint32_t x0 = (s[2 * i] & TQ_STATE_MASK) * 0x9e3779b1u;
        const uint32_t x1 = (s[2 * i + 1] & TQ_STATE_MASK) * 0x9e3779b1u;
        r.q[i] = (int) ((uint32_t) tq_lut_i8[x0 >> 21] | ((uint32_t) tq_lut_i8[x1 >> 21] << 16));
    }
    r.d = tq_h2f(b->d);
    return r;
}
template<int TY>
__device__ __forceinline__ float vec_dot_tqp_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                  const int& kbx, const int& iqs) {
    return tq_apply(tq_load_tqp<TY>(vbq, kbx, iqs), bq8_1, iqs);
}

}  // namespace
