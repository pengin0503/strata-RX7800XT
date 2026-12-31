// src/kernels/cuda/dequant_bf16.cu - see include/strata/kernels/dequant_bf16.hpp.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q5_0/q8_0/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/dense_formats.hpp"
#include "strata/kernels/dense_q4_1_group.hpp"
#include "strata/kernels/dense_q2_k_group.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if !defined(__HIP_PLATFORM_AMD__)
#include "strata/core/tc_sm75.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "dequant_bf16 requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_DEQ_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_DEQ_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#include <cstdint>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (__ldg(p) | (__ldg(p + 1) << 8))));
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN (a NaN scale in the block) stays a quiet NaN, as in ggml_compute_fp32_to_bf16 and `bf16_from_f32`:
    // the rounding add below would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);          // round to nearest even
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ void put(uint16_t* o, int i, float v) { o[i] = f2bf(v); }
struct H16 { uint16_t v; };
__device__ __forceinline__ void put(H16* o, int i, float v) { o[i].v = __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ void put(float* o, int i, float v) { o[i] = v; }

__constant__ int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One 32-element group `g` (row-major over the whole slice); `out` points at that group's 32 outputs.
template <int TYPE, typename T>
__device__ __forceinline__ void group32(const uint8_t* row_blocks, int gi_in_row, T* out) {
    if constexpr (TYPE == 42) {                                   // Q2_0: 64 per block of 18 B
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 2) * 18;
        const float d = h2f(b);
        const int e0 = (gi_in_row % 2) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + e / 4] >> ((e % 4) * 2)) & 3;
            put(out, j, (float) (q - 1) * d);
        }
    } else if constexpr (TYPE == 2) {                              // Q4_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, (float) ((b[2 + j] & 0x0F) - 8) * d);
            put(out, j + 16, (float) ((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 3) {                              // Q4_1: fp16 scale + minimum, split nibbles
        dense_q4_1_group(row_blocks, gi_in_row, [](const uint8_t* p) { return h2f(p); },
                         [out](int idx, float v) { put(out, idx, v); });
    } else if constexpr (TYPE == 6) {                              // Q5_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put(out, j, (float) (((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put(out, j + 16, (float) (((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {                              // Q5_1
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) |
                            ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1) << 4;
            put(out, j, (float) ((b[8 + j] & 15) | xh0) * d + m);
            put(out, j + 16, (float) ((b[8 + j] >> 4) | xh1) * d + m);
        }
    } else if constexpr (TYPE == 8) {                              // Q8_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 34;
        const float d = h2f(b);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) b[2 + j] * d);
    } else if constexpr (TYPE == 20) {                             // IQ4_NL
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, d * (float) kv_iq4nl[b[2 + j] & 0xf]);
            put(out, j + 16, d * (float) kv_iq4nl[b[2 + j] >> 4]);
        }
    } else if constexpr (TYPE == 10) {                            // Q2_K: 16 scale/min pairs, 64 code bytes, two fp16 scales
        dense_q2_k_group(row_blocks, gi_in_row, [](const uint8_t* p) { return h2f(p); },
                         [out](int idx,float v) { put(out,idx,v); });
    } else if constexpr (TYPE == 11) {                             // Q3_K: hmask[32] qs[64] scales[12] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 110;
        const int gi = gi_in_row % 8, n = gi / 4, jj = gi % 4;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32 + n * 32;
        const uint8_t* sc = b + 96;
        const float d_all = h2f(b + 108);
        uint32_t aux[4];
        memcpy(aux, sc, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        const int shift = 2 * jj;
        const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
        for (int t = 0; t < 32; ++t) {
            const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
            const float dl = d_all * (float) (scales[is] - 32);
            put(out, t, dl * (float) ((int) ((q[t] >> shift) & 3) - ((hm[t] & m) ? 0 : 4)));
        }
    } else if constexpr (TYPE == 12) {                             // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = 0; l < 32; ++l) put(out, l, d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put(out, l, d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put(out, j, dl * (float) kv_iq4nl[qs[j] & 0xf]);
            put(out, j + 16, dl * (float) kv_iq4nl[qs[j] >> 4]);
        }
    } else {
        static_assert(TYPE < 0, "registered dense format lacks a dequant specialization");
    }
}

/// `VEC` (fork, Daily be4cf1c, sm_75 only): the group is dequantised into a register buffer and flushed with 16-byte
/// stores.  The plain form writes each element where it is computed, which for a warp means 32 store instructions
/// whose lanes are 64 bytes apart - 32 two-byte transactions per instruction.  **The values are identical** (the
/// same arithmetic, the same order), only the stores are wider; the Turing build measured this kernel at 18% of the
/// row's bandwidth.  (0.1.42's Q8_0 kernel below already writes coalesced and is left as it is.)
template <int TYPE, typename T, bool VEC>
__global__ void STRATA_DEQ_LAUNCH_BOUNDS(256, 2) dequant_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                               int64_t groups_per_row, int64_t ld, T* __restrict__ out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * groups_per_row) return;
    const int64_t r = g / groups_per_row, gi = g % groups_per_row;
    T* dst = out + r * ld + gi * 32;
    if constexpr (!VEC) {
        group32<TYPE>(blocks + (row0 + r) * row_bytes, (int) gi, dst);
    } else {
        __align__(16) T buf[32];        // the uint4 flush below reads it as 16-byte vectors
        group32<TYPE>(blocks + (row0 + r) * row_bytes, (int) gi, buf);
        // 32 elements: 64 B for the 16-bit forms (4 x uint4), 128 B for the float one (8 x uint4)
        constexpr int CHUNKS = (sizeof(T) == 2 ? 4 : 8);
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(buf)[c];
    }
}

// ---- the wide kernels: a thread per 8 values (Pascal, sm_61) --------------------------------------------------------
// dequant_kernel's thread reads its 32-value group a byte at a time and writes 32 two-byte values one by one, 64 bytes
// from its neighbour's.  On a Tesla P40 (sm_61) that is 7.2 ms for a 10240 x 2560 Q6_K weight (10 GB/s), and the IQ3_S
// pack's dense weights cost every prompt chunk ~0.5 s of it, whatever the chunk's length (a fifth of a 560-token prompt).
// Here a thread takes 8 consecutive values: its code bytes as 16-bit loads (the GGUF blocks are 2-byte aligned) and
// one 16-byte store (two for FP32), so a warp writes 512 consecutive bytes.  The arithmetic per value is group32's -
// the same expression on the same operands - so the output is bitwise the same (dequant_wide_parity).  On the P40:
// Q6_K 7.2 -> 0.33 ms (227 GB/s), Q4_K 1.67 -> 0.32 ms, Q5_K 1.24 -> 0.33 ms, IQ4_XS 1.21 -> 0.34 ms for that shape.
// Q4_K, Q5_K, Q6_K and IQ4_XS.  On by default on compute capability 6.1, where it was measured;
// STRATA_DEQUANT_WIDE=0 / =1 turns it off / on for every card.
__device__ __forceinline__ uint64_t ld8(const uint8_t* p) {   // 8 bytes at a 2-byte aligned address
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint64_t) __ldg(q) | ((uint64_t) __ldg(q + 1) << 16) |
           ((uint64_t) __ldg(q + 2) << 32) | ((uint64_t) __ldg(q + 3) << 48);
}
// values [8 piece, 8 piece + 8) of the 32-element group `gi_in_row`, as group32 computes them
template <int TYPE, typename T>
__device__ __forceinline__ void wide8(const uint8_t* row_blocks, int gi_in_row, int piece, T* v) {
    const int l0 = 8 * piece;
    if constexpr (TYPE == 2) {                                     // Q4_0: d qs[16] (18 B)
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        const uint64_t qs = ld8(b + 2 + 8 * (piece & 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (qs >> (8 * k)) & 0xFF;
            put(v, k, (float) ((piece >= 2 ? (lb >> 4) : (lb & 0x0F)) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {                              // Q5_0: d qh[4] qs[16] (22 B)
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint16_t* qhp = reinterpret_cast<const uint16_t*>(b + 2);
        const uint32_t qh = (uint32_t) __ldg(qhp) | ((uint32_t) __ldg(qhp + 1) << 16);
        const uint64_t qs = ld8(b + 6 + 8 * (piece & 1));
        const int j0 = 8 * (piece & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = j0 + k;
            const int lb = (int) (qs >> (8 * k)) & 0xFF;
            const int nib = piece >= 2 ? (lb >> 4) : (lb & 0x0F);
            const int xh = piece >= 2 ? ((int) (qh >> (j + 12)) & 0x10) : (((int) (qh >> j) << 4) & 0x10);
            put(v, k, (float) ((nib | xh) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {                              // Q5_1: d m qh[4] qs[16] (24 B)
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const uint16_t* qhp = reinterpret_cast<const uint16_t*>(b + 4);
        const uint32_t qh = (uint32_t) __ldg(qhp) | ((uint32_t) __ldg(qhp + 1) << 16);
        const uint64_t qs = ld8(b + 8 + 8 * (piece & 1));
        const int j0 = 8 * (piece & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = j0 + k;
            const int lb = (int) (qs >> (8 * k)) & 0xFF;
            const int nib = piece >= 2 ? (lb >> 4) : (lb & 15);
            const int xh = ((int) (qh >> (piece >= 2 ? (j + 16) : j)) & 1) << 4;
            put(v, k, (float) (nib | xh) * d + m);
        }
    } else if constexpr (TYPE == 20) {                             // IQ4_NL: d qs[16] (18 B)
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        const uint64_t qs = ld8(b + 2 + 8 * (piece & 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (qs >> (8 * k)) & 0xFF;
            put(v, k, d * (float) kv_iq4nl[piece >= 2 ? (lb >> 4) : (lb & 0xf)]);
        }
    } else if constexpr (TYPE == 12) {                                    // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint64_t q = ld8(b + 16 + 32 * j64 + l0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (q >> (8 * k)) & 0xFF;
            put(v, k, d1 * (float) (hi ? (lb >> 4) : (lb & 0xF)) - m1);
        }
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint64_t qh = ld8(b + 16 + l0), ql = ld8(b + 48 + 32 * j64 + l0);
        const int ub = 2 * j64 + hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (ql >> (8 * k)) & 0xFF, hb = (int) (qh >> (8 * k)) & 0xFF;
            const int nib = hi ? (lb >> 4) : (lb & 0xF);
            put(v, k, d1 * (float) (nib + (((hb >> ub) & 1) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint64_t ql = ld8(b + 64 * n + ((qu & 1) ? 32 : 0) + l0);
        const uint64_t qh = ld8(b + 128 + 32 * n + l0);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        const float ds = d * (float) sc[l0 / 16 + 2 * qu];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (ql >> (8 * k)) & 0xFF, hb = (int) (qh >> (8 * k)) & 0xFF;
            const int q = ((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> (2 * qu)) & 3) << 4);
            put(v, k, ds * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint64_t qs = ld8(b + 8 + 16 * ib + 8 * (piece & 1));   // pieces 0, 1: the low nibbles; 2, 3: the high ones
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = (int) (qs >> (8 * k)) & 0xFF;
            put(v, k, dl * (float) kv_iq4nl[piece >= 2 ? (lb >> 4) : (lb & 0xf)]);
        }
    } else {
        static_assert(TYPE < 0, "registered dense format lacks a dequant specialization");
    }
}
template <int TYPE, typename T>
__global__ void STRATA_DEQ_LAUNCH_BOUNDS(256, 4) dequant_wide_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, uint32_t rows,
                                    uint32_t groups_per_row, int64_t ld, T* __restrict__ out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;   // launch(): 4 * rows * groups_per_row < 2^31
    const uint32_t g = i >> 2, r = g / groups_per_row, gi = g - r * groups_per_row;
    if (r >= rows) return;
    const int piece = (int) (i & 3);
    __align__(16) T v[8];
    wide8<TYPE>(blocks + (row0 + (int64_t) r) * row_bytes, (int) gi, piece, v);
    uint4* o = (uint4*) (out + (int64_t) r * ld + (int64_t) gi * 32 + 8 * piece);
#pragma unroll
    for (int k = 0; k < (int) (8 * sizeof(T) / 16); ++k) o[k] = ((const uint4*) v)[k];
}
bool wide_type(int type) {
    return dense_formats::get(type).expansion == dense_formats::Expansion::wide;
}
std::atomic<int> g_dequant_wide{-1};   // dequant_set_wide (the parity test); -1 = STRATA_DEQUANT_WIDE, else the card's default
inline bool parse_env_nonzero(const char* v, bool dflt) {
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return end != v ? (parsed != 0) : dflt;
}
#if defined(__HIPCC__)
bool hip_dequant_wide_env() {
    // Wave s11p68: read dynamically (avoids static getenv latch in runtime/parity tests).
    return parse_env_nonzero(std::getenv("STRATA_HIP_DEQUANT_WIDE"), true);  // RDNA3 (gfx1101) Wave32: default ON
}
#endif
bool dequant_wide_on() {
    const int env = []() {
        const char* v_env = std::getenv("STRATA_DEQUANT_WIDE");
        return (v_env != nullptr && v_env[0] != '\0') ? (parse_env_nonzero(v_env, false) ? 1 : 0) : -1;
    }();
    const int mode = g_dequant_wide.load(std::memory_order_acquire);
    if (mode >= 0) return mode != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return hip_dequant_wide_env();
#else
    // 0 unknown, 1 no, 2 yes: sm_61 (measured on a Tesla P40), sm_86 (RTX 3060 / A4000, 0.1.45: short-prompt TTFT -12..-17%,
    // bitwise) and sm_80 (CMP 170HX: a 3,259-token prompt 857 -> 792 ms of GPU time, prompts +4-7%, bitwise)
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int st_d = per_dev[dev].load(std::memory_order_acquire);
    if (st_d == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        // sm_80 is the 0.2.7 addition (#3779): STRATA_DEFAULTS=026 gives it the per-group kernels again, as 0.2.6 had
        st_d = (major == 6 && minor == 1) || (major == 8 && minor == 6) ||
               (major == 8 && minor == 0 && strata::sm80_default_on(nullptr, strata::qwen_defaults_026())) ? 2 : 1;
        per_dev[dev].store(st_d, std::memory_order_release);
    }
    return st_d == 2;
#endif
}
bool dequant_vec_on() {
#if defined(__HIPCC__)
    return hip_dequant_wide_env();
#else
    static std::atomic<int> vec_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int st_v = vec_dev[dev].load(std::memory_order_acquire);
    if (st_v == 0) {
        int cmaj = 0, cmin = 0;
        bool ok = false;
        if (cudaDeviceGetAttribute(&cmaj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cmin, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            ok = strata::core::tc_sm75_enabled(cmaj, cmin);
        } else {
            (void) cudaGetLastError();
        }
        st_v = ok ? 2 : 1;
        vec_dev[dev].store(st_v, std::memory_order_release);
    }
    return st_v == 2;
#endif
}

// Q8_0 with four threads per block, 8 values each: the warp reads 8 consecutive blocks and writes 512 consecutive
// bytes (a thread per block wrote 2-byte values 64 bytes apart: ~110 GB/s, a quarter of a prompt projection's time)
template <typename T>
__global__ void STRATA_DEQ_LAUNCH_BOUNDS(256, 4) dequant_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                                    int64_t groups_per_row, int64_t ld, T* __restrict__ out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t gpr = (uint32_t) groups_per_row;
    const uint32_t g = i >> 2, r = g / gpr, gi = g - r * gpr;
    if (r >= (uint32_t) rows) return;
    const int piece = (int) (i & 3);
    const uint8_t* b = blocks + (row0 + (int64_t) r) * row_bytes + (int64_t) gi * 34;
    const float d = h2f(b);
    const uint16_t* q = (const uint16_t*) (b + 2 + 8 * piece);   // blocks are 2-byte aligned
    __align__(16) T v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t w = __ldg(q + k);
        put(v, 2 * k, (float) (int8_t) (w & 0xFF) * d);
        put(v, 2 * k + 1, (float) (int8_t) (w >> 8) * d);
    }
    uint4* o = (uint4*) (out + (int64_t) r * ld + (int64_t) gi * 32 + 8 * piece);
#pragma unroll
    for (int k = 0; k < (int) (8 * sizeof(T) / 16); ++k) o[k] = ((const uint4*) v)[k];
}

template <typename T, bool VEC_OUT>
__global__ void STRATA_DEQ_LAUNCH_BOUNDS(256, 4) dequant_q8_0_packed_kernel(const int8_t* __restrict__ qs, const __half* __restrict__ dpl,
                                           int64_t row0, int64_t rows, int64_t cols, int64_t groups_per_row,
                                           int64_t ld, T* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups_per_row * 4) return;
    const int64_t g = i >> 2, r = g / groups_per_row, gi = g % groups_per_row;
    const int piece = (int) (i & 3);
    const float d = __half2float(__ldg(dpl + (row0 + r) * groups_per_row + gi));
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(qs + (row0 + r) * cols + gi * 32 + 8 * piece);
    __align__(16) T v[8];
    if (((reinterpret_cast<uintptr_t>(qs) | (size_t) cols) & 7u) == 0) {
        const int2 qw = __ldg(reinterpret_cast<const int2*>(qp));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            put(v, k, (float) (int8_t) ((qw.x >> (8 * k)) & 0xFF) * d);
            put(v, k + 4, (float) (int8_t) ((qw.y >> (8 * k)) & 0xFF) * d);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) put(v, k, (float) (int8_t) qp[k] * d);
    }
    T* dst = out + r * ld + gi * 32 + 8 * piece;
    if constexpr (VEC_OUT) {
        uint4* o = reinterpret_cast<uint4*>(dst);
#pragma unroll
        for (int k = 0; k < (int) (8 * sizeof(T) / 16); ++k) o[k] = reinterpret_cast<const uint4*>(v)[k];
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = v[k];
    }
}

bool geometry(int type, int& block_elems, int& block_bytes) {
    return dense_formats::group(dense_formats::get(type).expansion) && dense_formats::admitted(type) &&
           block_geometry(type, block_elems, block_bytes);
}

template <typename T>
void launch(int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, T* out, void* stream,
            int64_t ld = 0) {
    int be = 0, bb = 0;
    if (ld == 0) ld = cols;
    if (!blocks || !out || !geometry(type, be, bb) || !dense_formats::valid_slice(type, row0, rows, cols, ld, sizeof(T))) {
        std::fprintf(stderr, "dequant: unsupported type %d or shape %lld x %lld\n", type, (long long) rows,
                     (long long) cols);
        std::exit(1);
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
    if (type == 8) {
        const int8_t* pqs = nullptr;
        const void* pd = nullptr;
        int pn_in = 0, pn_out = 0;
        if (native_q8_0_packed_lookup(blocks, &pqs, &pd, &pn_in, &pn_out) &&
            pn_in == cols && row0 >= 0 && row0 + rows <= pn_out) {
            const bool vec_out = (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
                                 (((size_t) ld * sizeof(T)) % 16) == 0;
            const unsigned qgrid = (unsigned) ((4 * total + 255) / 256);
            if (vec_out)
                dequant_q8_0_packed_kernel<T, true><<<qgrid, 256, 0, st>>>(
                    pqs, reinterpret_cast<const __half*>(pd), row0, rows, cols, gpr, ld, out);
            else
                dequant_q8_0_packed_kernel<T, false><<<qgrid, 256, 0, st>>>(
                    pqs, reinterpret_cast<const __half*>(pd), row0, rows, cols, gpr, ld, out);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "dequant packed launch: %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
    if (type == 8 && (reinterpret_cast<uintptr_t>(blocks) & 1) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (((size_t) ld * sizeof(T)) % 16) == 0 &&
        4 * total < (1ll << 31)) {
        dequant_q8_0_kernel<T><<<(unsigned) ((4 * total + 255) / 256), 256, 0, st>>>(p, row_bytes, row0, rows, gpr, ld, out);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    // the wide kernels: even block addresses, 16-byte stores at every row (contiguous or a stride of whole stores)
    if (wide_type(type) && (reinterpret_cast<uintptr_t>(blocks) & 1) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
        ((size_t) ld * sizeof(T)) % 16 == 0 && 4 * total < (1ll << 31) && dequant_wide_on()) {
        const unsigned wgrid = (unsigned) ((4 * total + 255) / 256);
#define STRATA_DQW(TY) dequant_wide_kernel<TY, T><<<wgrid, 256, 0, st>>>(p, row_bytes, row0, (uint32_t) rows, (uint32_t) gpr, ld, out); break
        switch (type) {
#define STRATA_DENSE_group(T)
#define STRATA_DENSE_wide(T) case T: STRATA_DQW(T);
#define STRATA_DENSE_flat(T)
#define STRATA_DENSE_FORMAT(T, DOT, EXP, ADMIT) STRATA_DENSE_##EXP(T)
#include "strata/kernels/dense_formats.def"
#undef STRATA_DENSE_FORMAT
#undef STRATA_DENSE_group
#undef STRATA_DENSE_wide
#undef STRATA_DENSE_flat
        }
#undef STRATA_DQW
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    // sm_75 (and only cc 7.5) takes the vectorised-store form when every group's 32 outputs start on 16 bytes (an
    // aligned `out` and a row stride of whole 16-byte units); every other SM model keeps the plain kernel
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out) & 15) == 0 && ((uint64_t) ld * sizeof(T)) % 16 == 0;
    const bool vec = aligned16 && dequant_vec_on();
#define STRATA_DQ(TY)                                                                                     \
    if (vec) dequant_kernel<TY, T, true><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, ld, out);    \
    else dequant_kernel<TY, T, false><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, ld, out);       \
    break
    switch (type) {
#define STRATA_DENSE_group(T) case T: STRATA_DQ(T);
#define STRATA_DENSE_wide(T) case T: STRATA_DQ(T);
#define STRATA_DENSE_flat(T)
#define STRATA_DENSE_FORMAT(T, DOT, EXP, ADMIT) STRATA_DENSE_##EXP(T)
#include "strata/kernels/dense_formats.def"
#undef STRATA_DENSE_FORMAT
#undef STRATA_DENSE_group
#undef STRATA_DENSE_wide
#undef STRATA_DENSE_flat
    }
#undef STRATA_DQ
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace

void dequant_set_wide(int mode) { g_dequant_wide.store(mode, std::memory_order_release); }

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b) ||
           (dense_formats::get(ggml_type).expansion == dense_formats::Expansion::flat &&
            dense_formats::admitted(ggml_type) && iq_supported(ggml_type));
}

namespace {
// plan v0.3 P6: the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
bool iq_only(int t) { return dense_formats::get(t).expansion == dense_formats::Expansion::flat; }
}  // namespace

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    if (iq_only(ggml_type)) {
        if (!iq_dequant_rows16(ggml_type, blocks, row0, rows, cols, cols, out, true, stream)) {
            std::fprintf(stderr, "dequant_bf16: invalid IQ arguments\n"); std::exit(1);
        }
        return;
    }
    launch<uint16_t>(ggml_type, blocks, row0, rows, cols, out, stream);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        if (!blocks || !out || !dense_formats::valid_slice(ggml_type, row0, rows, cols, cols, sizeof(*out))) {
            std::fprintf(stderr, "dequant_f16: invalid arguments\n");
            std::exit(1);
        }
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

bool dequant_f16_ld(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, int64_t ld,
                    uint16_t* out, void* stream) {
    if (!blocks || !out || !dequant_bf16_supported(ggml_type) ||
        !dense_formats::valid_slice(ggml_type, row0, rows, cols, ld, sizeof(*out)))
        return false;
    if (iq_only(ggml_type))
        return iq_dequant_rows16(ggml_type, blocks, row0, rows, cols, ld, out, false, stream);
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream, ld);
    return true;
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    if (iq_only(ggml_type)) {
        if (!blocks || !out || !dense_formats::valid_slice(ggml_type, row0, rows, cols, cols, sizeof(*out))) {
            std::fprintf(stderr, "dequant_f32: invalid arguments\n");
            std::exit(1);
        }
        iq_dequant_f32(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<float>(ggml_type, blocks, row0, rows, cols, out, stream);
}

}  // namespace strata::kernels
