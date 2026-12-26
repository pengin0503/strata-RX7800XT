// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Ampere sm_86 (NVIDIA GeForce RTX 3060 12GB) Heterogeneous FFN Slice Engine.
//
// Hardware-verified invariants:
//   - Uses ONLY safe cudaHostAlloc(..., cudaHostAllocDefault) + cudaMemcpyAsync.
//   - NEVER calls cudaHostRegister(..., Mapped) for zero-copy writes.
//   - Native sm_86 PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (IQ3_S / IQ3_XXS)
//     and mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (Q4_K / Q5_K) with:
//       * Bank-conflict-free 16B XOR-swizzled shared memory s_X[MT][16][256]
//       * Zero __shfl_sync inside the K-loop (direct L1 tile scale/d loads)
//       * MT = 1 (M<=16) / MT = 2 (M<=32) / MT = 4 (M<=64) single-weight-read reuse
//       * N_TILES = 2 (64 cols/CTA) on ffn_down to halve s_X staging & barriers
//   - Coalesced __dp4a / FP16-FMA GEMV for M == 1 (258-274 GB/s measured on RTX 3060).
//   - Zero-extra-VRAM Warp32 Tile-8-SOA repacking on device at load time.

#include "cuda_ffn_sm86.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#include "strata/quant/strata-quant-common.h"

namespace strata::kfd::cuda_ffn {

namespace {

static std::string cuda_err_str(cudaError_t e, const char* ctx) {
    return std::string(ctx) + ": " + cudaGetErrorString(e);
}

// ============================================================================
// Device constants & SWAR / PTX helpers (sm_86 Ampere)
// ============================================================================

__device__ __forceinline__ int32_t swar_sign_negate_i8x4(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 0xFFu;
    return static_cast<int32_t>((g ^ mask) + ones);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_half2_u32(float lo, float hi) {
    const __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// ============================================================================
// 1. Warp32 Tile-8-SOA Repack Kernels (0 B extra VRAM)
// ============================================================================

__global__ void repack_iq3xxs_tile8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const int grp8 = blockIdx.x;
    const int kb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int k4   = lane & 3;
    const int row  = grp8 * 8 + g;
    if (row >= N || kb >= nb) return;

    const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 98ull;
    uint8_t* tile      = dst + (static_cast<size_t>(grp8) * nb + kb) * 784ull;

    if (k4 == 0) {
        uint16_t d_bits;
        memcpy(&d_bits, blk, 2);
        reinterpret_cast<uint16_t*>(tile)[g] = d_bits;
        uint32_t* aux_dst = reinterpret_cast<uint32_t*>(tile + 16);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t a;
            memcpy(&a, blk + 66 + ib * 4, 4);
            aux_dst[ib * 8 + g] = a;
        }
    }
    uint16_t* q2_dst = reinterpret_cast<uint16_t*>(tile + 272);
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t qlo = blk[2 + ib * 8 + k4];
        const uint8_t qhi = blk[2 + ib * 8 + 4 + k4];
        q2_dst[ib * 32 + lane] = static_cast<uint16_t>(qlo | (static_cast<uint16_t>(qhi) << 8));
    }
}

__global__ void repack_iq3s_tile8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const int grp8 = blockIdx.x;
    const int kb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int k4   = lane & 3;
    const int row  = grp8 * 8 + g;
    if (row >= N || kb >= nb) return;

    const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 110ull;
    uint8_t* tile      = dst + (static_cast<size_t>(grp8) * nb + kb) * 880ull;

    if (k4 == 0) {
        uint16_t d_bits;
        uint32_t sc32;
        uint64_t qh64;
        memcpy(&d_bits, blk, 2);
        memcpy(&sc32, blk + 106, 4);
        memcpy(&qh64, blk + 66, 8);
        reinterpret_cast<uint16_t*>(tile)[g]      = d_bits;
        reinterpret_cast<uint32_t*>(tile + 16)[g] = sc32;
        reinterpret_cast<uint64_t*>(tile + 48)[g] = qh64;
    }
    uint16_t* q2_dst = reinterpret_cast<uint16_t*>(tile + 112);
    uint8_t*  sg_dst = tile + 624;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t qlo = blk[2 + ib * 8 + k4];
        const uint8_t qhi = blk[2 + ib * 8 + 4 + k4];
        q2_dst[ib * 32 + lane] = static_cast<uint16_t>(qlo | (static_cast<uint16_t>(qhi) << 8));
        const uint8_t sb_lo = blk[74 + ib * 4 + (k4 >> 1)];
        const uint8_t sb_hi = blk[74 + ib * 4 + 2 + (k4 >> 1)];
        const uint8_t s0 = (sb_lo >> ((k4 & 1) * 4)) & 0xFu;
        const uint8_t s1 = (sb_hi >> ((k4 & 1) * 4)) & 0xFu;
        sg_dst[ib * 32 + lane] = static_cast<uint8_t>(s0 | (s1 << 4));
    }
}

__global__ void repack_q4k_tile8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const int grp8 = blockIdx.x;
    const int kb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int k4   = lane & 3;
    const int row  = grp8 * 8 + g;
    if (row >= N || kb >= nb) return;

    const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 144ull;
    uint8_t* tile      = dst + (static_cast<size_t>(grp8) * nb + kb) * 1152ull;

    if (k4 == 0) {
        uint32_t dm;
        memcpy(&dm, blk, 4);
        reinterpret_cast<uint32_t*>(tile)[g] = dm;
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(tile + 32);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            uint32_t sv;
            memcpy(&sv, blk + 4 + s * 4, 4);
            sc_dst[s * 8 + g] = sv;
        }
    }
    uint32_t* qs_dst = reinterpret_cast<uint32_t*>(tile + 128);
#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const uint8_t* p = blk + 16 + j64 * 32 + h16 * 16;
            const uint32_t w = static_cast<uint32_t>(p[k4 * 2 + 0]) |
                               (static_cast<uint32_t>(p[k4 * 2 + 1]) << 8) |
                               (static_cast<uint32_t>(p[8 + k4 * 2 + 0]) << 16) |
                               (static_cast<uint32_t>(p[8 + k4 * 2 + 1]) << 24);
            qs_dst[j64 * 64 + h16 * 32 + lane] = w;
        }
    }
}

__global__ void repack_q5k_tile8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const int grp8 = blockIdx.x;
    const int kb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int k4   = lane & 3;
    const int row  = grp8 * 8 + g;
    if (row >= N || kb >= nb) return;

    const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 176ull;
    uint8_t* tile      = dst + (static_cast<size_t>(grp8) * nb + kb) * 1408ull;

    if (k4 == 0) {
        uint32_t dm;
        memcpy(&dm, blk, 4);
        reinterpret_cast<uint32_t*>(tile)[g] = dm;
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(tile + 32);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            uint32_t sv;
            memcpy(&sv, blk + 4 + s * 4, 4);
            sc_dst[s * 8 + g] = sv;
        }
    }
    uint32_t* qs_dst = reinterpret_cast<uint32_t*>(tile + 128);
#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const uint8_t* p = blk + 48 + j64 * 32 + h16 * 16;
            const uint32_t w = static_cast<uint32_t>(p[k4 * 2 + 0]) |
                               (static_cast<uint32_t>(p[k4 * 2 + 1]) << 8) |
                               (static_cast<uint32_t>(p[8 + k4 * 2 + 0]) << 16) |
                               (static_cast<uint32_t>(p[8 + k4 * 2 + 1]) << 24);
            qs_dst[j64 * 64 + h16 * 32 + lane] = w;
        }
    }
    uint32_t* qh_dst = reinterpret_cast<uint32_t*>(tile + 1152);
#pragma unroll
    for (int h16 = 0; h16 < 2; ++h16) {
        const uint8_t* p = blk + 16 + h16 * 16;
        const uint32_t w = static_cast<uint32_t>(p[k4 * 2 + 0]) |
                           (static_cast<uint32_t>(p[k4 * 2 + 1]) << 8) |
                           (static_cast<uint32_t>(p[8 + k4 * 2 + 0]) << 16) |
                           (static_cast<uint32_t>(p[8 + k4 * 2 + 1]) << 24);
        qh_dst[h16 * 32 + lane] = w;
    }
}

// ============================================================================
// 2. Helper Kernels
// ============================================================================

__global__ void quantize_f16_to_i8_sm86_kernel(
    const uint16_t* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int M, int K) {
    const int blk  = blockIdx.x * blockDim.y + threadIdx.y;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int nb32 = K >> 5;
    if (blk >= nb32 || m >= M) return;

    const float v    = __half2float(__ushort_as_half(X[static_cast<size_t>(m) * K + blk * 32 + lane]));
    const float amax = warp_max32(fabsf(v));
    const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    Q[static_cast<size_t>(m) * K + blk * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) S[static_cast<size_t>(blk) * M + m] = d;
}

__global__ void f32_to_f16_vec_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = __half_as_ushort(__float2half(in[idx]));
}

__global__ void dequant_i8_to_f16_kernel(
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs,
    uint16_t* __restrict__ Xf16, int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * K;
    if (idx >= tot) return;
    const int m   = idx / K;
    const int k   = idx - m * K;
    const int blk = k >> 5;
    const float v = static_cast<float>(Xq[idx]) * Xs[static_cast<size_t>(blk) * M + m];
    Xf16[idx] = __half_as_ushort(__float2half(v));
}

// ============================================================================
// 3. IQ3 Tile-8 Decode Helpers (Zero __shfl_sync for MMA!)
// ============================================================================

template <uint32_t QT>
__device__ __forceinline__ void decode_iq3_tile8_weights_only(
    const uint8_t* __restrict__ tile, int ib, int lane, int g, int k4,
    uint64_t qh64, const uint32_t* __restrict__ s_grid,
    int32_t& w0, int32_t& w1) {
    if constexpr (QT == kGgmlIq3Xxs) {
        const uint32_t aux = reinterpret_cast<const uint32_t*>(tile + 16)[ib * 8 + g];
        const uint16_t q2  = reinterpret_cast<const uint16_t*>(tile + 272)[ib * 32 + lane];
        const uint32_t s7_0 = (aux >> (7 * (k4 >> 1))) & 0x7Fu;
        const uint32_t sg0  = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1u) << 7);
        const uint32_t sb0  = (k4 & 1) ? (sg0 >> 4) : (sg0 & 0xFu);
        const uint32_t s7_1 = (aux >> (7 * (2 + (k4 >> 1)))) & 0x7Fu;
        const uint32_t sg1  = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1u) << 7);
        const uint32_t sb1  = (k4 & 1) ? (sg1 >> 4) : (sg1 & 0xFu);
        w0 = swar_sign_negate_i8x4(s_grid[q2 & 0xFFu], sb0);
        w1 = swar_sign_negate_i8x4(s_grid[q2 >> 8], sb1);
    } else {
        const uint16_t q2   = reinterpret_cast<const uint16_t*>(tile + 112)[ib * 32 + lane];
        const uint8_t  sgb  = (tile + 624)[ib * 32 + lane];
        const uint32_t qh_b = static_cast<uint32_t>((qh64 >> (ib * 8)) & 0xFFull);
        const uint32_t idx0 = (q2 & 0xFFu) | (((qh_b >> k4) & 1u) << 8);
        const uint32_t idx1 = (q2 >> 8) | (((qh_b >> (4 + k4)) & 1u) << 8);
        w0 = swar_sign_negate_i8x4(s_grid[idx0], sgb & 0xFu);
        w1 = swar_sign_negate_i8x4(s_grid[idx1], sgb >> 4);
    }
}

template <uint32_t QT>
__device__ __forceinline__ void load_iq3_tile8_scales_n01(
    const uint8_t* __restrict__ tile, int ib, int k4,
    float d_n0, float d_n1, uint32_t sc_n0, uint32_t sc_n1,
    float& db0, float& db1) {
    if constexpr (QT == kGgmlIq3Xxs) {
        const uint32_t* aux_arr = reinterpret_cast<const uint32_t*>(tile + 16);
        const uint32_t a0 = aux_arr[ib * 8 + k4 * 2 + 0];
        const uint32_t a1 = aux_arr[ib * 8 + k4 * 2 + 1];
        db0 = fmaf(d_n0 * 0.5f, static_cast<float>(a0 >> 28), d_n0 * 0.25f);
        db1 = fmaf(d_n1 * 0.5f, static_cast<float>(a1 >> 28), d_n1 * 0.25f);
    } else {
        const int s0 = static_cast<int>((sc_n0 >> (ib * 4)) & 0xFu);
        const int s1 = static_cast<int>((sc_n1 >> (ib * 4)) & 0xFu);
        db0 = d_n0 * static_cast<float>(1 + 2 * s0);
        db1 = d_n1 * static_cast<float>(1 + 2 * s1);
    }
}

template <uint32_t QT>
__device__ __forceinline__ void decode_iq3_tile8_pair_m1(
    const uint8_t* __restrict__ tile, int ib, int lane, int g, int k4,
    float d, uint32_t sc_or_unused, uint64_t qh64,
    const uint32_t* __restrict__ s_grid,
    int32_t& w0, int32_t& w1, float& db) {
    decode_iq3_tile8_weights_only<QT>(tile, ib, lane, g, k4, qh64, s_grid, w0, w1);
    if constexpr (QT == kGgmlIq3Xxs) {
        const uint32_t aux = reinterpret_cast<const uint32_t*>(tile + 16)[ib * 8 + g];
        db = fmaf(d * 0.5f, static_cast<float>(aux >> 28), d * 0.25f);
    } else {
        const int sc_nib = static_cast<int>((sc_or_unused >> (ib * 4)) & 0xFu);
        db = d * static_cast<float>(1 + 2 * sc_nib);
    }
}

// ============================================================================
// 4. M == 1 Ultra-Fast Coalesced __dp4a / FP16-FMA GEMV Kernels (258-274 GB/s!)
// ============================================================================

template <uint32_t QtGate, uint32_t QtUp>
__global__ void __launch_bounds__(128, 4)
ffn_gu_silu_m1_iq3_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int N, int K) {
    __shared__ uint32_t s_grid_xxs[QtGate == kGgmlIq3Xxs || QtUp == kGgmlIq3Xxs ? 256 : 1];
    __shared__ uint32_t s_grid_iq3s[QtGate == kGgmlIq3S || QtUp == kGgmlIq3S ? 512 : 1];
    __shared__ float    s_silu[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    if constexpr (QtGate == kGgmlIq3Xxs || QtUp == kGgmlIq3Xxs) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid_xxs[i] = iq3xxs_grid[i];
    }
    if constexpr (QtGate == kGgmlIq3S || QtUp == kGgmlIq3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid_iq3s[i] = iq3s_grid[i];
    }
    __syncthreads();

    const int grp8 = blockIdx.x * 4 + warp;
    const int nb   = K >> 8;

    constexpr size_t kTileBytesG = (QtGate == kGgmlIq3Xxs) ? 784ull : 880ull;
    constexpr size_t kTileBytesU = (QtUp == kGgmlIq3Xxs)   ? 784ull : 880ull;
    const uint32_t* grid_g = (QtGate == kGgmlIq3Xxs) ? s_grid_xxs : s_grid_iq3s;
    const uint32_t* grid_u = (QtUp == kGgmlIq3Xxs)   ? s_grid_xxs : s_grid_iq3s;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (grp8 * 8 < N) {
        const uint8_t* wg_base = Wg + static_cast<size_t>(grp8) * nb * kTileBytesG;
        const uint8_t* wu_base = Wu + static_cast<size_t>(grp8) * nb * kTileBytesU;
        const int32_t* xq32    = reinterpret_cast<const int32_t*>(Xq);

        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* tg = wg_base + static_cast<size_t>(kb) * kTileBytesG;
            const uint8_t* tu = wu_base + static_cast<size_t>(kb) * kTileBytesU;
            const float dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tg)[g]));
            const float du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tu)[g]));
            const uint32_t scg = (QtGate == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tg + 16)[g] : 0u;
            const uint32_t scu = (QtUp == kGgmlIq3S)   ? reinterpret_cast<const uint32_t*>(tu + 16)[g] : 0u;
            const uint64_t qhg = (QtGate == kGgmlIq3S) ? reinterpret_cast<const uint64_t*>(tg + 48)[g] : 0ull;
            const uint64_t qhu = (QtUp == kGgmlIq3S)   ? reinterpret_cast<const uint64_t*>(tu + 48)[g] : 0ull;

#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int k_base32 = (kb * 256 + ib * 32) >> 2;
                const int32_t x0 = __ldg(&xq32[k_base32 + k4]);
                const int32_t x1 = __ldg(&xq32[k_base32 + 4 + k4]);
                const float   dx = __ldg(&Xs[kb * 8 + ib]);

                int32_t wg0, wg1, wu0, wu1;
                float dbg, dbu;
                decode_iq3_tile8_pair_m1<QtGate>(tg, ib, lane, g, k4, dg, scg, qhg, grid_g, wg0, wg1, dbg);
                decode_iq3_tile8_pair_m1<QtUp>(tu, ib, lane, g, k4, du, scu, qhu, grid_u, wu0, wu1, dbu);

                int32_t ig = __dp4a(wg0, x0, 0);
                ig = __dp4a(wg1, x1, ig);
                int32_t iu = __dp4a(wu0, x0, 0);
                iu = __dp4a(wu1, x1, iu);

                acc_g = fmaf(static_cast<float>(ig), dbg * dx, acc_g);
                acc_u = fmaf(static_cast<float>(iu), dbu * dx, acc_u);
            }
        }
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 1);
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 2);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 1);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 2);
        if (k4 == 0) s_silu[warp * 8 + g] = silu_f32(acc_g) * acc_u;
    }
    __syncthreads();

    if (tid < 32) {
        const int col = blockIdx.x * 32 + tid;
        if (col < N) {
            const float v = s_silu[tid];
            if (out_f16) out_f16[col] = __half_as_ushort(__float2half(v));
            if (out_i8) {
                const float amax = warp_max32(fabsf(v));
                const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                out_i8[col] = static_cast<int8_t>(q);
                if (tid == 0) out_sc[blockIdx.x] = d;
            }
        }
    }
}

template <uint32_t QT>
__global__ void __launch_bounds__(128, 4)
ffn_down_m1_iq3_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y,
    int N, int K, int row_offset) {
    __shared__ uint32_t s_grid[QT == kGgmlIq3Xxs ? 256 : 512];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    constexpr int kGridN = (QT == kGgmlIq3Xxs) ? 256 : 512;
#pragma unroll
    for (int i = tid; i < kGridN; i += 128) {
        if constexpr (QT == kGgmlIq3Xxs) s_grid[i] = iq3xxs_grid[i];
        else s_grid[i] = iq3s_grid[i];
    }
    __syncthreads();

    const int grp8 = (row_offset >> 3) + blockIdx.x * 4 + warp;
    const int row  = grp8 * 8 + g;
    if (row >= N) return;

    const int nb = K >> 8;
    constexpr size_t kTileBytes = (QT == kGgmlIq3Xxs) ? 784ull : 880ull;
    const uint8_t* w_base = W + static_cast<size_t>(grp8) * nb * kTileBytes;
    const int32_t* xq32   = reinterpret_cast<const int32_t*>(Xq);

    float acc = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * kTileBytes;
        const float d       = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
        const uint32_t sc   = (QT == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tile + 16)[g] : 0u;
        const uint64_t qh64 = (QT == kGgmlIq3S) ? reinterpret_cast<const uint64_t*>(tile + 48)[g] : 0ull;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int k_base32 = (kb * 256 + ib * 32) >> 2;
            const int32_t x0 = __ldg(&xq32[k_base32 + k4]);
            const int32_t x1 = __ldg(&xq32[k_base32 + 4 + k4]);
            const float   dx = __ldg(&Xs[kb * 8 + ib]);
            int32_t w0, w1;
            float db;
            decode_iq3_tile8_pair_m1<QT>(tile, ib, lane, g, k4, d, sc, qh64, s_grid, w0, w1, db);
            int32_t iv = __dp4a(w0, x0, 0);
            iv = __dp4a(w1, x1, iv);
            acc = fmaf(static_cast<float>(iv), db * dx, acc);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k4 == 0) Y[row] = acc;
}

template <bool IsQ5K>
__global__ void __launch_bounds__(128, 4)
ffn_down_m1_q45k_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    int N, int K, int row_offset) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int grp8 = (row_offset >> 3) + blockIdx.x * 4 + warp;
    const int row  = grp8 * 8 + g;
    if (row >= N) return;

    const int nb = K >> 8;
    constexpr size_t kTileBytes = IsQ5K ? 1408ull : 1152ull;
    const uint8_t* w_base = W + static_cast<size_t>(grp8) * nb * kTileBytes;

    float acc = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * kTileBytes;
        const uint32_t dm_u = reinterpret_cast<const uint32_t*>(tile)[g];
        const __half2  dm_h = *reinterpret_cast<const __half2*>(&dm_u);
        const float d    = __half2float(__low2half(dm_h));
        const float dmin = __half2float(__high2half(dm_h));

        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        uint32_t sc_u[3] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g]};
        const uint8_t* sc_p = reinterpret_cast<const uint8_t*>(sc_u);

        const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 128);
        const uint32_t* qh_arr = IsQ5K ? reinterpret_cast<const uint32_t*>(tile + 1152) : nullptr;
        uint32_t qh0 = 0u, qh1 = 0u;
        if constexpr (IsQ5K) {
            qh0 = qh_arr[lane];
            qh1 = qh_arr[32 + lane];
        }

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(2 * j64, sc_p, sc0, m0);
            get_scale_min_k4_dev(2 * j64 + 1, sc_p, sc1, m1);
            const float ds0 = d * static_cast<float>(sc0);
            const float dm0 = dmin * static_cast<float>(m0);
            const float ds1 = d * static_cast<float>(sc1);
            const float dm1 = dmin * static_cast<float>(m1);

            const int k_lo = kb * 256 + j64 * 64;
            const int k_hi = k_lo + 32;
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const uint32_t qw = qs_arr[j64 * 64 + h16 * 32 + lane];
                const uint32_t hw = IsQ5K ? (h16 == 0 ? qh0 : qh1) : 0u;
                const int off0 = h16 * 16 + k4 * 2;
                const int off1 = off0 + 8;

                const float xl0 = __half2float(__ushort_as_half(__ldg(&Xf16[k_lo + off0 + 0])));
                const float xl1 = __half2float(__ushort_as_half(__ldg(&Xf16[k_lo + off0 + 1])));
                const float xl2 = __half2float(__ushort_as_half(__ldg(&Xf16[k_lo + off1 + 0])));
                const float xl3 = __half2float(__ushort_as_half(__ldg(&Xf16[k_lo + off1 + 1])));

                const float xh0 = __half2float(__ushort_as_half(__ldg(&Xf16[k_hi + off0 + 0])));
                const float xh1 = __half2float(__ushort_as_half(__ldg(&Xf16[k_hi + off0 + 1])));
                const float xh2 = __half2float(__ushort_as_half(__ldg(&Xf16[k_hi + off1 + 0])));
                const float xh3 = __half2float(__ushort_as_half(__ldg(&Xf16[k_hi + off1 + 1])));

                const int pl0 = 2 * j64;
                const int pl1 = 2 * j64 + 1;
                const float ql0 = static_cast<float>((qw & 0x0Fu) | (IsQ5K ? (((hw >> pl0) & 1u) << 4) : 0u));
                const float ql1 = static_cast<float>(((qw >> 8) & 0x0Fu) | (IsQ5K ? ((((hw >> 8) >> pl0) & 1u) << 4) : 0u));
                const float ql2 = static_cast<float>(((qw >> 16) & 0x0Fu) | (IsQ5K ? ((((hw >> 16) >> pl0) & 1u) << 4) : 0u));
                const float ql3 = static_cast<float>(((qw >> 24) & 0x0Fu) | (IsQ5K ? ((((hw >> 24) >> pl0) & 1u) << 4) : 0u));

                const float qh_0 = static_cast<float>(((qw >> 4) & 0x0Fu) | (IsQ5K ? (((hw >> pl1) & 1u) << 4) : 0u));
                const float qh_1 = static_cast<float>(((qw >> 12) & 0x0Fu) | (IsQ5K ? ((((hw >> 8) >> pl1) & 1u) << 4) : 0u));
                const float qh_2 = static_cast<float>(((qw >> 20) & 0x0Fu) | (IsQ5K ? ((((hw >> 16) >> pl1) & 1u) << 4) : 0u));
                const float qh_3 = static_cast<float>(((qw >> 28) & 0x0Fu) | (IsQ5K ? ((((hw >> 24) >> pl1) & 1u) << 4) : 0u));

                acc = fmaf(fmaf(ds0, ql0, -dm0), xl0, acc);
                acc = fmaf(fmaf(ds0, ql1, -dm0), xl1, acc);
                acc = fmaf(fmaf(ds0, ql2, -dm0), xl2, acc);
                acc = fmaf(fmaf(ds0, ql3, -dm0), xl3, acc);

                acc = fmaf(fmaf(ds1, qh_0, -dm1), xh0, acc);
                acc = fmaf(fmaf(ds1, qh_1, -dm1), xh1, acc);
                acc = fmaf(fmaf(ds1, qh_2, -dm1), xh2, acc);
                acc = fmaf(fmaf(ds1, qh_3, -dm1), xh3, acc);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k4 == 0) Y[row] = acc;
}

__global__ void ffn_gemm_q6k_raw_kernel(
    const uint8_t* __restrict__ W_raw,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    int M, int N, int K, int row_offset) {
    const int row  = row_offset + blockIdx.x * 4 + (threadIdx.x >> 5);
    const int m    = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= N || m >= M) return;

    const int nb = K >> 8;
    const uint8_t* rptr = W_raw + static_cast<size_t>(row) * nb * 210ull;
    const uint16_t* xrow = Xf16 + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* blk = rptr + static_cast<size_t>(kb) * 210ull;
        const uint8_t* ql  = blk;
        const uint8_t* qh  = blk + 128;
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d_bits;
        memcpy(&d_bits, blk + 208, 2);
        const float d = __half2float(__ushort_as_half(d_bits));

        const int l = lane;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + n * 64;
            const uint8_t* qhn = qh + n * 32;
            const int8_t*  scn = sc + n * 8;
            const int is = l >> 4;
            const int q1 = static_cast<int>((qln[l] & 0xFu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((qln[l + 32] & 0xFu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
            const int base = kb * 256 + n * 128;
            acc = fmaf(d * scn[is + 0] * q1, __half2float(__ushort_as_half(xrow[base + l + 0])), acc);
            acc = fmaf(d * scn[is + 2] * q2, __half2float(__ushort_as_half(xrow[base + l + 32])), acc);
            acc = fmaf(d * scn[is + 4] * q3, __half2float(__ushort_as_half(xrow[base + l + 64])), acc);
            acc = fmaf(d * scn[is + 6] * q4, __half2float(__ushort_as_half(xrow[base + l + 96])), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

// ============================================================================
// 5. M >= 2 Bank-Conflict-Free XOR Shared Memory + Zero-Shuffle Ampere MMA!
// ============================================================================

template <int MT>
__device__ __forceinline__ void stage_x_i8_xor_mt(
    int8_t (&s_X)[MT][16][256], float (&s_dx)[MT][8][16],
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs,
    int tid, int M, int m_tile_base, int K, int kb) {
    const int k_base = kb * 256;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m_base = m_tile_base + mt * 16;
        const int m_rem  = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r   = idx >> 4;
            const int c16 = idx & 15;
            uint4 v = {0u, 0u, 0u, 0u};
            if (r < m_rem) {
                v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(m_base + r) * K + k_base + (c16 << 4));
            }
            *reinterpret_cast<uint4*>(&s_X[mt][r][(c16 ^ r) << 4]) = v;
        }
        const int ib = tid >> 4;
        const int mr = tid & 15;
        s_dx[mt][ib][mr] = (mr < m_rem) ? Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + mr)] : 0.0f;
    }
}

template <uint32_t QtGate, uint32_t QtUp, int MT>
__global__ void __launch_bounds__(128, 4)
ffn_gu_silu_mma_iq3_xor_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int M, int N, int K) {
    __shared__ __align__(16) uint32_t s_grid_xxs[QtGate == kGgmlIq3Xxs || QtUp == kGgmlIq3Xxs ? 256 : 1];
    __shared__ __align__(16) uint32_t s_grid_iq3s[QtGate == kGgmlIq3S || QtUp == kGgmlIq3S ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            int8_t X[MT][16][256];
            float  dx[MT][8][16];
        } in;
        float out[16][32];
    } sm;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    if constexpr (QtGate == kGgmlIq3Xxs || QtUp == kGgmlIq3Xxs) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid_xxs[i] = iq3xxs_grid[i];
    }
    if constexpr (QtGate == kGgmlIq3S || QtUp == kGgmlIq3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid_iq3s[i] = iq3s_grid[i];
    }

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytesG = (QtGate == kGgmlIq3Xxs) ? 784ull : 880ull;
    constexpr size_t kTileBytesU = (QtUp == kGgmlIq3Xxs)   ? 784ull : 880ull;
    const uint32_t* grid_g = (QtGate == kGgmlIq3Xxs) ? s_grid_xxs : s_grid_iq3s;
    const uint32_t* grid_u = (QtUp == kGgmlIq3Xxs)   ? s_grid_xxs : s_grid_iq3s;

    const uint8_t* wg_base = valid ? (Wg + static_cast<size_t>(grp8) * nb * kTileBytesG) : nullptr;
    const uint8_t* wu_base = valid ? (Wu + static_cast<size_t>(grp8) * nb * kTileBytesU) : nullptr;

    float ag[MT][4];
    float au[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        ag[mt][0] = ag[mt][1] = ag[mt][2] = ag[mt][3] = 0.0f;
        au[mt][0] = au[mt][1] = au[mt][2] = au[mt][3] = 0.0f;
    }

    for (int kb = 0; kb < nb; ++kb) {
        stage_x_i8_xor_mt<MT>(sm.in.X, sm.in.dx, Xq, Xs, tid, M, m_tile_base, K, kb);
        __syncthreads();

        if (valid) {
            const uint8_t* tg = wg_base + static_cast<size_t>(kb) * kTileBytesG;
            const uint8_t* tu = wu_base + static_cast<size_t>(kb) * kTileBytesU;

            const uint16_t* dg_arr = reinterpret_cast<const uint16_t*>(tg);
            const uint16_t* du_arr = reinterpret_cast<const uint16_t*>(tu);
            const float dg0 = __half2float(__ushort_as_half(dg_arr[k4 * 2 + 0]));
            const float dg1 = __half2float(__ushort_as_half(dg_arr[k4 * 2 + 1]));
            const float du0 = __half2float(__ushort_as_half(du_arr[k4 * 2 + 0]));
            const float du1 = __half2float(__ushort_as_half(du_arr[k4 * 2 + 1]));

            const uint32_t scg0 = (QtGate == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tg + 16)[k4 * 2 + 0] : 0u;
            const uint32_t scg1 = (QtGate == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tg + 16)[k4 * 2 + 1] : 0u;
            const uint32_t scu0 = (QtUp == kGgmlIq3S)   ? reinterpret_cast<const uint32_t*>(tu + 16)[k4 * 2 + 0] : 0u;
            const uint32_t scu1 = (QtUp == kGgmlIq3S)   ? reinterpret_cast<const uint32_t*>(tu + 16)[k4 * 2 + 1] : 0u;
            const uint64_t qhg  = (QtGate == kGgmlIq3S) ? reinterpret_cast<const uint64_t*>(tg + 48)[g] : 0ull;
            const uint64_t qhu  = (QtUp == kGgmlIq3S)   ? reinterpret_cast<const uint64_t*>(tu + 48)[g] : 0ull;

#pragma unroll 2
            for (int ib = 0; ib < 8; ++ib) {
                int32_t bg0, bg1, bu0, bu1;
                float dbg0, dbg1, dbu0, dbu1;
                decode_iq3_tile8_weights_only<QtGate>(tg, ib, lane, g, k4, qhg, grid_g, bg0, bg1);
                load_iq3_tile8_scales_n01<QtGate>(tg, ib, k4, dg0, dg1, scg0, scg1, dbg0, dbg1);
                decode_iq3_tile8_weights_only<QtUp>(tu, ib, lane, g, k4, qhu, grid_u, bu0, bu1);
                load_iq3_tile8_scales_n01<QtUp>(tu, ib, k4, du0, du1, scu0, scu1, dbu0, dbu1);

                const int c_lo = ib * 2;
                const int c_hi = c_lo + 1;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.in.X[mt][g][((c_lo ^ g) << 4) + k4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.in.X[mt][g + 8][((c_lo ^ (g + 8)) << 4) + k4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.in.X[mt][g][((c_hi ^ g) << 4) + k4 * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.in.X[mt][g + 8][((c_hi ^ (g + 8)) << 4) + k4 * 4]);
                    const float dx_lo = sm.in.dx[mt][ib][g];
                    const float dx_hi = sm.in.dx[mt][ib][g + 8];

                    int32_t dg_0, dg_1, dg_2, dg_3;
                    mma_m16n8k32_s8(dg_0, dg_1, dg_2, dg_3, a0, a1, a2, a3,
                                    static_cast<uint32_t>(bg0), static_cast<uint32_t>(bg1), 0, 0, 0, 0);
                    ag[mt][0] = fmaf(static_cast<float>(dg_0), dbg0 * dx_lo, ag[mt][0]);
                    ag[mt][1] = fmaf(static_cast<float>(dg_1), dbg1 * dx_lo, ag[mt][1]);
                    ag[mt][2] = fmaf(static_cast<float>(dg_2), dbg0 * dx_hi, ag[mt][2]);
                    ag[mt][3] = fmaf(static_cast<float>(dg_3), dbg1 * dx_hi, ag[mt][3]);

                    int32_t du_0, du_1, du_2, du_3;
                    mma_m16n8k32_s8(du_0, du_1, du_2, du_3, a0, a1, a2, a3,
                                    static_cast<uint32_t>(bu0), static_cast<uint32_t>(bu1), 0, 0, 0, 0);
                    au[mt][0] = fmaf(static_cast<float>(du_0), dbu0 * dx_lo, au[mt][0]);
                    au[mt][1] = fmaf(static_cast<float>(du_1), dbu1 * dx_lo, au[mt][1]);
                    au[mt][2] = fmaf(static_cast<float>(du_2), dbu0 * dx_hi, au[mt][2]);
                    au[mt][3] = fmaf(static_cast<float>(du_3), dbu1 * dx_hi, au[mt][3]);
                }
            }
        }
        __syncthreads();
    }

    const int blk_idx = blockIdx.x;
    const int col     = blk_idx * 32 + lane;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m_base = m_tile_base + mt * 16;
        const int m_rem  = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
        if (valid) {
            const int c_off = warp * 8 + k4 * 2;
            sm.out[g][c_off + 0]     = silu_f32(ag[mt][0]) * au[mt][0];
            sm.out[g][c_off + 1]     = silu_f32(ag[mt][1]) * au[mt][1];
            sm.out[g + 8][c_off + 0] = silu_f32(ag[mt][2]) * au[mt][2];
            sm.out[g + 8][c_off + 1] = silu_f32(ag[mt][3]) * au[mt][3];
        }
        __syncthreads();
#pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int mr = warp + r_it * 4;
            if (mr < m_rem && col < N) {
                const int gm  = m_base + mr;
                const float v = sm.out[mr][lane];
                float vf = v;
                if (out_f16) {
                    const __half vh = __float2half(v);
                    out_f16[static_cast<size_t>(gm) * N + col] = __half_as_ushort(vh);
                    vf = __half2float(vh);
                }
                if (out_i8) {
                    const float amax = warp_max32(fabsf(vf));
                    const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int q = __float2int_rn(vf * id);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    out_i8[static_cast<size_t>(gm) * N + col] = static_cast<int8_t>(q);
                    if (lane == 0) out_sc[static_cast<size_t>(blk_idx) * M + gm] = d;
                }
            }
        }
        if (mt + 1 < MT) __syncthreads();
    }
}

// FFN Down: 1 N-tile (8 cols) per warp -> 32 cols/CTA (208 CTAs for H=6656, low regs -> high SM occupancy!)
template <uint32_t QT, int MT>
__global__ void __launch_bounds__(128, 6)
ffn_down_mma_iq3_xor_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y,
    int M, int N, int K, int row_offset, int row_end) {
    __shared__ __align__(16) int8_t   s_X[MT][16][256];
    __shared__ __align__(16) float    s_dx[MT][8][16];
    __shared__ __align__(16) uint32_t s_grid[QT == kGgmlIq3Xxs ? 256 : 512];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    constexpr int kGridN = (QT == kGgmlIq3Xxs) ? 256 : 512;
#pragma unroll
    for (int i = tid; i < kGridN; i += 128) {
        if constexpr (QT == kGgmlIq3Xxs) s_grid[i] = iq3xxs_grid[i];
        else s_grid[i] = iq3s_grid[i];
    }

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = (row_offset >> 3) + blockIdx.x * 4 + warp;
    const int row0        = grp8 * 8;
    const bool valid      = (row0 < row_end && row0 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytes = (QT == kGgmlIq3Xxs) ? 784ull : 880ull;
    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * kTileBytes) : nullptr;

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    for (int kb = 0; kb < nb; ++kb) {
        stage_x_i8_xor_mt<MT>(s_X, s_dx, Xq, Xs, tid, M, m_tile_base, K, kb);
        __syncthreads();

        if (valid) {
            const uint8_t* tile = w_base + static_cast<size_t>(kb) * kTileBytes;
            const float d0      = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[k4 * 2 + 0]));
            const float d1      = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[k4 * 2 + 1]));
            const uint32_t sc0  = (QT == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tile + 16)[k4 * 2 + 0] : 0u;
            const uint32_t sc1  = (QT == kGgmlIq3S) ? reinterpret_cast<const uint32_t*>(tile + 16)[k4 * 2 + 1] : 0u;
            const uint64_t qh64 = (QT == kGgmlIq3S) ? reinterpret_cast<const uint64_t*>(tile + 48)[g] : 0ull;

#pragma unroll 2
            for (int ib = 0; ib < 8; ++ib) {
                int32_t b0, b1;
                float db0, db1;
                decode_iq3_tile8_weights_only<QT>(tile, ib, lane, g, k4, qh64, s_grid, b0, b1);
                load_iq3_tile8_scales_n01<QT>(tile, ib, k4, d0, d1, sc0, sc1, db0, db1);
                const int c_lo = ib * 2;
                const int c_hi = c_lo + 1;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c_lo ^ g) << 4) + k4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c_lo ^ (g + 8)) << 4) + k4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c_hi ^ g) << 4) + k4 * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c_hi ^ (g + 8)) << 4) + k4 * 4]);
                    const float dx_lo = s_dx[mt][ib][g];
                    const float dx_hi = s_dx[mt][ib][g + 8];

                    int32_t r0, r1, r2, r3;
                    mma_m16n8k32_s8(r0, r1, r2, r3, a0, a1, a2, a3,
                                    static_cast<uint32_t>(b0), static_cast<uint32_t>(b1), 0, 0, 0, 0);
                    acc[mt][0] = fmaf(static_cast<float>(r0), db0 * dx_lo, acc[mt][0]);
                    acc[mt][1] = fmaf(static_cast<float>(r1), db1 * dx_lo, acc[mt][1]);
                    acc[mt][2] = fmaf(static_cast<float>(r2), db0 * dx_hi, acc[mt][2]);
                    acc[mt][3] = fmaf(static_cast<float>(r3), db1 * dx_hi, acc[mt][3]);
                }
            }
        }
        if (kb + 1 < nb) __syncthreads();
    }

    if (valid) {
        const int col0 = row0 + k4 * 2;
        const int col1 = col0 + 1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m_tile_base + mt * 16 + g;
            const int gm1 = gm0 + 8;
            if (gm0 < M) {
                if (col0 < row_end && col0 < N) Y[static_cast<size_t>(gm0) * N + col0] = acc[mt][0];
                if (col1 < row_end && col1 < N) Y[static_cast<size_t>(gm0) * N + col1] = acc[mt][1];
            }
            if (gm1 < M) {
                if (col0 < row_end && col0 < N) Y[static_cast<size_t>(gm1) * N + col0] = acc[mt][2];
                if (col1 < row_end && col1 < N) Y[static_cast<size_t>(gm1) * N + col1] = acc[mt][3];
            }
        }
    }
}

// Q4_K / Q5_K Bank-Conflict-Free XOR Shared Memory + MT=1/2/4 FP16 MMA!
template <bool IsQ5K, int MT>
__global__ void __launch_bounds__(128, 3)
ffn_down_mma_q45k_xor_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    int M, int N, int K, int row_offset, int row_end) {
    __shared__ __align__(16) uint16_t s_X[MT][16][256];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = (row_offset >> 3) + blockIdx.x * 4 + warp;
    const int row0        = grp8 * 8;
    const bool valid      = (row0 < row_end && row0 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytes = IsQ5K ? 1408ull : 1152ull;
    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * kTileBytes) : nullptr;

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const int k_base = kb * 256;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m_base = m_tile_base + mt * 16;
            const int m_rem  = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 128;
                const int r   = idx >> 5;
                const int c8  = idx & 31;
                uint4 v = {0u, 0u, 0u, 0u};
                if (r < m_rem) {
                    v = *reinterpret_cast<const uint4*>(Xf16 + static_cast<size_t>(m_base + r) * K + k_base + (c8 << 3));
                }
                *reinterpret_cast<uint4*>(&s_X[mt][r][(c8 ^ (r & 7)) << 3]) = v;
            }
        }
        __syncthreads();

        if (valid) {
            const uint8_t* tile = w_base + static_cast<size_t>(kb) * kTileBytes;
            const uint32_t dm_u = reinterpret_cast<const uint32_t*>(tile)[g];
            const __half2  dm_h = *reinterpret_cast<const __half2*>(&dm_u);
            const float d    = __half2float(__low2half(dm_h));
            const float dmin = __half2float(__high2half(dm_h));

            const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
            uint32_t sc_u[3] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g]};
            const uint8_t* sc_p = reinterpret_cast<const uint8_t*>(sc_u);

            const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 128);
            const uint32_t* qh_arr = IsQ5K ? reinterpret_cast<const uint32_t*>(tile + 1152) : nullptr;
            uint32_t qh0 = 0u, qh1 = 0u;
            if constexpr (IsQ5K) {
                qh0 = qh_arr[lane];
                qh1 = qh_arr[32 + lane];
            }

#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_dev(2 * j64, sc_p, sc0, m0);
                get_scale_min_k4_dev(2 * j64 + 1, sc_p, sc1, m1);
                const float ds0 = d * static_cast<float>(sc0);
                const float dm0 = dmin * static_cast<float>(m0);
                const float ds1 = d * static_cast<float>(sc1);
                const float dm1 = dmin * static_cast<float>(m1);
                const int pl0 = 2 * j64;
                const int pl1 = 2 * j64 + 1;

#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qw = qs_arr[j64 * 64 + h16 * 32 + lane];
                    const uint32_t hw = IsQ5K ? (h16 == 0 ? qh0 : qh1) : 0u;

                    {
                        const int c8_0 = (j64 * 64 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const float q0 = static_cast<float>((qw & 0x0Fu) | (IsQ5K ? (((hw >> pl0) & 1u) << 4) : 0u));
                        const float q1 = static_cast<float>(((qw >> 8) & 0x0Fu) | (IsQ5K ? ((((hw >> 8) >> pl0) & 1u) << 4) : 0u));
                        const float q2 = static_cast<float>(((qw >> 16) & 0x0Fu) | (IsQ5K ? ((((hw >> 16) >> pl0) & 1u) << 4) : 0u));
                        const float q3 = static_cast<float>(((qw >> 24) & 0x0Fu) | (IsQ5K ? ((((hw >> 24) >> pl0) & 1u) << 4) : 0u));
                        const uint32_t b0 = pack_half2_u32(fmaf(ds0, q0, -dm0), fmaf(ds0, q1, -dm0));
                        const uint32_t b1 = pack_half2_u32(fmaf(ds0, q2, -dm0), fmaf(ds0, q3, -dm0));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b0, b1,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                    {
                        const int c8_0 = (j64 * 64 + 32 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const float q0 = static_cast<float>(((qw >> 4) & 0x0Fu) | (IsQ5K ? (((hw >> pl1) & 1u) << 4) : 0u));
                        const float q1 = static_cast<float>(((qw >> 12) & 0x0Fu) | (IsQ5K ? ((((hw >> 8) >> pl1) & 1u) << 4) : 0u));
                        const float q2 = static_cast<float>(((qw >> 20) & 0x0Fu) | (IsQ5K ? ((((hw >> 16) >> pl1) & 1u) << 4) : 0u));
                        const float q3 = static_cast<float>(((qw >> 28) & 0x0Fu) | (IsQ5K ? ((((hw >> 24) >> pl1) & 1u) << 4) : 0u));
                        const uint32_t b0 = pack_half2_u32(fmaf(ds1, q0, -dm1), fmaf(ds1, q1, -dm1));
                        const uint32_t b1 = pack_half2_u32(fmaf(ds1, q2, -dm1), fmaf(ds1, q3, -dm1));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b0, b1,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                }
            }
        }
        if (kb + 1 < nb) __syncthreads();
    }

    if (valid) {
        const int col0 = row0 + k4 * 2;
        const int col1 = col0 + 1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m_tile_base + mt * 16 + g;
            const int gm1 = gm0 + 8;
            if (gm0 < M) {
                if (col0 < row_end && col0 < N) Y[static_cast<size_t>(gm0) * N + col0] = acc[mt][0];
                if (col1 < row_end && col1 < N) Y[static_cast<size_t>(gm0) * N + col1] = acc[mt][1];
            }
            if (gm1 < M) {
                if (col0 < row_end && col0 < N) Y[static_cast<size_t>(gm1) * N + col0] = acc[mt][2];
                if (col1 < row_end && col1 < N) Y[static_cast<size_t>(gm1) * N + col1] = acc[mt][3];
            }
        }
    }
}

__global__ void silu_mul_quant_generic_kernel(
    const float* __restrict__ G, const float* __restrict__ U,
    uint16_t* __restrict__ out_f16, int8_t* __restrict__ out_i8, float* __restrict__ out_sc,
    int M, int N) {
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int col  = blk * 32 + lane;
    if (m >= M || col >= N) return;

    const size_t idx = static_cast<size_t>(m) * N + col;
    const float v = silu_f32(G[idx]) * U[idx];
    float vf = v;
    if (out_f16) {
        const __half vh = __float2half(v);
        out_f16[idx] = __half_as_ushort(vh);
        vf = __half2float(vh);
    }
    if (out_i8) {
        const float amax = warp_max32(fabsf(vf));
        const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(vf * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out_i8[idx] = static_cast<int8_t>(q);
        if (lane == 0) out_sc[static_cast<size_t>(blk) * M + m] = d;
    }
}

} // namespace

// ============================================================================
// CudaFfnEngine::Impl
// ============================================================================

struct CudaFfnEngine::Impl {
    struct LayerDev {
        uint32_t qt_gate{0}, qt_up{0}, qt_down{0};
        uint8_t* d_gate{nullptr};
        uint8_t* d_up{nullptr};
        uint8_t* d_down{nullptr};
        uint64_t bytes_gate{0}, bytes_up{0}, bytes_down{0};
        bool     uploaded{false};
    };

    int      device_index{0};
    uint32_t num_layers{0};
    int32_t  H{0};
    int32_t  I_nv{0};
    int32_t  max_batch{64};
    bool     use_fp16_d2h{false};
    bool     initialized{false};

    uint64_t vram_used{0};
    double   repack_ms{0.0};

    cudaStream_t stream_comp{nullptr};
    cudaStream_t stream_copy{nullptr};
    cudaEvent_t  ev_half0{nullptr};
    cudaEvent_t  ev_t0{nullptr}, ev_t1{nullptr}, ev_t15{nullptr}, ev_t2{nullptr}, ev_t3{nullptr};

    int8_t*   h_x_i8{nullptr};
    float*    h_x_sc{nullptr};
    uint16_t* h_x_f16{nullptr};
    float*    h_y_f32{nullptr};
    uint16_t* h_y_f16{nullptr};
    uint8_t*  h_upload_stg{nullptr};
    uint64_t  h_upload_cap{0};

    int8_t*   d_x_i8{nullptr};
    float*    d_x_sc{nullptr};
    uint16_t* d_x_f16{nullptr};
    int8_t*   d_h_i8{nullptr};
    float*    d_h_sc{nullptr};
    uint16_t* d_h_f16{nullptr};
    float*    d_g_f32{nullptr};
    float*    d_u_f32{nullptr};
    float*    d_y_f32{nullptr};
    uint16_t* d_y_f16{nullptr};
    uint8_t*  d_repack_tmp{nullptr};
    uint64_t  d_repack_cap{0};

    std::vector<LayerDev> layers;

    template <int MT>
    void launch_down_mt(const LayerDev& lv, int32_t M, int32_t row_off, int32_t row_end, cudaStream_t st) {
        const int32_t rows = row_end - row_off;
        if (rows <= 0) return;
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        if (lv.qt_down == kGgmlIq3Xxs) {
            const dim3 grid(static_cast<uint32_t>((rows + 31) / 32), gy);
            ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_i8, d_h_sc, d_y_f32, M, H, I_nv, row_off, row_end);
        } else if (lv.qt_down == kGgmlIq3S) {
            const dim3 grid(static_cast<uint32_t>((rows + 31) / 32), gy);
            ffn_down_mma_iq3_xor_kernel<kGgmlIq3S, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_i8, d_h_sc, d_y_f32, M, H, I_nv, row_off, row_end);
        } else if (lv.qt_down == kGgmlQ4K) {
            const dim3 grid(static_cast<uint32_t>((rows + 31) / 32), gy);
            ffn_down_mma_q45k_xor_kernel<false, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, d_y_f32, M, H, I_nv, row_off, row_end);
        } else if (lv.qt_down == kGgmlQ5K) {
            const dim3 grid(static_cast<uint32_t>((rows + 31) / 32), gy);
            ffn_down_mma_q45k_xor_kernel<true, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, d_y_f32, M, H, I_nv, row_off, row_end);
        } else {
            const dim3 g6(static_cast<uint32_t>((rows + 3) / 4), static_cast<uint32_t>(M));
            ffn_gemm_q6k_raw_kernel<<<g6, 128, 0, st>>>(
                lv.d_down, d_h_f16, d_y_f32, M, H, I_nv, row_off);
        }
    }

    void launch_down(const LayerDev& lv, int32_t M, int32_t row_off, int32_t row_end, cudaStream_t st) {
        const int32_t rows = row_end - row_off;
        if (rows <= 0) return;
        const int32_t gx = (rows + 31) / 32;
        if (M == 1) {
            if (lv.qt_down == kGgmlIq3Xxs) {
                ffn_down_m1_iq3_kernel<kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_i8, d_h_sc, d_y_f32, H, I_nv, row_off);
            } else if (lv.qt_down == kGgmlIq3S) {
                ffn_down_m1_iq3_kernel<kGgmlIq3S><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_i8, d_h_sc, d_y_f32, H, I_nv, row_off);
            } else if (lv.qt_down == kGgmlQ4K) {
                ffn_down_m1_q45k_kernel<false><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_f16, d_y_f32, H, I_nv, row_off);
            } else if (lv.qt_down == kGgmlQ5K) {
                ffn_down_m1_q45k_kernel<true><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_f16, d_y_f32, H, I_nv, row_off);
            } else {
                const dim3 g6(static_cast<uint32_t>((rows + 3) / 4), 1u);
                ffn_gemm_q6k_raw_kernel<<<g6, 128, 0, st>>>(
                    lv.d_down, d_h_f16, d_y_f32, 1, H, I_nv, row_off);
            }
        } else if (M <= 16) {
            launch_down_mt<1>(lv, M, row_off, row_end, st);
        } else {
            launch_down_mt<2>(lv, M, row_off, row_end, st);
        }
    }

    template <int MT>
    void launch_gu_iq3_mt(const LayerDev& lv, int32_t M,
                          uint16_t* h_f16_out, int8_t* h_i8_out, float* h_sc_out, cudaStream_t st) {
        const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        const dim3 grid(gx, gy);
        if (lv.qt_gate == kGgmlIq3Xxs && lv.qt_up == kGgmlIq3Xxs) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3Xxs, MT><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else if (lv.qt_gate == kGgmlIq3Xxs && lv.qt_up == kGgmlIq3S) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3S, MT><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else if (lv.qt_gate == kGgmlIq3S && lv.qt_up == kGgmlIq3Xxs) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3Xxs, MT><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3S, MT><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        }
    }

    void launch_gu(const LayerDev& lv, int32_t M, bool x_f16_ready, cudaStream_t st) {
        const bool need_f16 = (lv.qt_down == kGgmlQ4K || lv.qt_down == kGgmlQ5K || lv.qt_down == kGgmlQ6K);
        const bool need_i8  = !need_f16;
        uint16_t* h_f16_out = need_f16 ? d_h_f16 : nullptr;
        int8_t*   h_i8_out  = need_i8  ? d_h_i8  : nullptr;
        float*    h_sc_out  = need_i8  ? d_h_sc  : nullptr;

        const bool g_iq3 = (lv.qt_gate == kGgmlIq3Xxs || lv.qt_gate == kGgmlIq3S);
        const bool u_iq3 = (lv.qt_up == kGgmlIq3Xxs || lv.qt_up == kGgmlIq3S);

        if (g_iq3 && u_iq3) {
            if (M == 1) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                if (lv.qt_gate == kGgmlIq3Xxs && lv.qt_up == kGgmlIq3Xxs) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3Xxs, kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else if (lv.qt_gate == kGgmlIq3Xxs && lv.qt_up == kGgmlIq3S) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3Xxs, kGgmlIq3S><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else if (lv.qt_gate == kGgmlIq3S && lv.qt_up == kGgmlIq3Xxs) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3S, kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3S, kGgmlIq3S><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8, d_x_sc, h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                }
            } else if (M <= 16) {
                launch_gu_iq3_mt<1>(lv, M, h_f16_out, h_i8_out, h_sc_out, st);
            } else {
                launch_gu_iq3_mt<2>(lv, M, h_f16_out, h_i8_out, h_sc_out, st);
            }
            return;
        }

        if (!x_f16_ready) {
            const int tot = M * H;
            dequant_i8_to_f16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(d_x_i8, d_x_sc, d_x_f16, M, H);
        }
        auto launch_proj = [&](uint8_t* w, uint32_t qt, float* y) {
            if (M == 1) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                if (qt == kGgmlIq3Xxs) ffn_down_m1_iq3_kernel<kGgmlIq3Xxs><<<gx, 128, 0, st>>>(w, d_x_i8, d_x_sc, y, I_nv, H, 0);
                else if (qt == kGgmlIq3S) ffn_down_m1_iq3_kernel<kGgmlIq3S><<<gx, 128, 0, st>>>(w, d_x_i8, d_x_sc, y, I_nv, H, 0);
                else if (qt == kGgmlQ4K) ffn_down_m1_q45k_kernel<false><<<gx, 128, 0, st>>>(w, d_x_f16, y, I_nv, H, 0);
                else if (qt == kGgmlQ5K) ffn_down_m1_q45k_kernel<true><<<gx, 128, 0, st>>>(w, d_x_f16, y, I_nv, H, 0);
                else ffn_gemm_q6k_raw_kernel<<<dim3((I_nv + 3) / 4, 1), 128, 0, st>>>(w, d_x_f16, y, 1, I_nv, H, 0);
            } else {
                const uint32_t gy = static_cast<uint32_t>((M + 15) / 16);
                if (qt == kGgmlIq3Xxs) ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs, 1><<<dim3((I_nv + 31) / 32, gy), 128, 0, st>>>(w, d_x_i8, d_x_sc, y, M, I_nv, H, 0, I_nv);
                else if (qt == kGgmlIq3S) ffn_down_mma_iq3_xor_kernel<kGgmlIq3S, 1><<<dim3((I_nv + 31) / 32, gy), 128, 0, st>>>(w, d_x_i8, d_x_sc, y, M, I_nv, H, 0, I_nv);
                else if (qt == kGgmlQ4K) ffn_down_mma_q45k_xor_kernel<false, 1><<<dim3((I_nv + 31) / 32, gy), 128, 0, st>>>(w, d_x_f16, y, M, I_nv, H, 0, I_nv);
                else if (qt == kGgmlQ5K) ffn_down_mma_q45k_xor_kernel<true, 1><<<dim3((I_nv + 31) / 32, gy), 128, 0, st>>>(w, d_x_f16, y, M, I_nv, H, 0, I_nv);
                else ffn_gemm_q6k_raw_kernel<<<dim3((I_nv + 3) / 4, M), 128, 0, st>>>(w, d_x_f16, y, M, I_nv, H, 0);
            }
        };
        launch_proj(lv.d_gate, lv.qt_gate, d_g_f32);
        launch_proj(lv.d_up, lv.qt_up, d_u_f32);
        silu_mul_quant_generic_kernel<<<dim3(static_cast<uint32_t>(I_nv / 32), static_cast<uint32_t>(M)), 32, 0, st>>>(
            d_g_f32, d_u_f32, h_f16_out, h_i8_out, h_sc_out, M, I_nv);
    }

    void destroy() noexcept {
        if (!initialized) return;
        (void)cudaSetDevice(device_index);
        (void)cudaDeviceSynchronize();
        for (auto& lv : layers) {
            if (lv.d_gate) (void)cudaFree(lv.d_gate);
            if (lv.d_up)   (void)cudaFree(lv.d_up);
            if (lv.d_down) (void)cudaFree(lv.d_down);
            lv = {};
        }
        layers.clear();
        auto free_dev = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
        auto free_pin = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
        free_dev(d_x_i8); free_dev(d_x_sc); free_dev(d_x_f16);
        free_dev(d_h_i8); free_dev(d_h_sc); free_dev(d_h_f16);
        free_dev(d_g_f32); free_dev(d_u_f32);
        free_dev(d_y_f32); free_dev(d_y_f16);
        free_dev(d_repack_tmp);
        free_pin(h_x_i8); free_pin(h_x_sc); free_pin(h_x_f16);
        free_pin(h_y_f32); free_pin(h_y_f16);
        free_pin(h_upload_stg);
        if (ev_half0) { (void)cudaEventDestroy(ev_half0); ev_half0 = nullptr; }
        if (ev_t0) { (void)cudaEventDestroy(ev_t0); ev_t0 = nullptr; }
        if (ev_t1) { (void)cudaEventDestroy(ev_t1); ev_t1 = nullptr; }
        if (ev_t15) { (void)cudaEventDestroy(ev_t15); ev_t15 = nullptr; }
        if (ev_t2) { (void)cudaEventDestroy(ev_t2); ev_t2 = nullptr; }
        if (ev_t3) { (void)cudaEventDestroy(ev_t3); ev_t3 = nullptr; }
        if (stream_comp) { (void)cudaStreamDestroy(stream_comp); stream_comp = nullptr; }
        if (stream_copy) { (void)cudaStreamDestroy(stream_copy); stream_copy = nullptr; }
        vram_used = 0;
        initialized = false;
    }
};

// ============================================================================
// Public CudaFfnEngine methods
// ============================================================================

CudaFfnEngine::CudaFfnEngine() noexcept : impl_(new Impl()) {}
CudaFfnEngine::~CudaFfnEngine() {
    destroy();
    delete impl_;
    impl_ = nullptr;
}

DeviceInfo CudaFfnEngine::probe(int device_index) {
    DeviceInfo info{};
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device_index < 0 || device_index >= count) return info;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_index) != cudaSuccess) return info;
    if (cudaSetDevice(device_index) != cudaSuccess) return info;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return info;
    info.available        = true;
    info.device_index     = device_index;
    info.cc_major         = prop.major;
    info.cc_minor         = prop.minor;
    info.sm_count         = prop.multiProcessorCount;
    info.total_vram_bytes = static_cast<uint64_t>(total_b);
    info.free_vram_bytes  = static_cast<uint64_t>(free_b);
    info.name             = prop.name;
    return info;
}

bool CudaFfnEngine::init(int device_index, uint32_t num_layers, int32_t H, int32_t I_nv,
                         int32_t max_batch, bool use_fp16_d2h, std::string* err) {
    destroy();
    if (num_layers == 0 || H <= 0 || I_nv <= 0 || (H & 255) != 0 || (I_nv & 255) != 0 || max_batch < 1) {
        if (err) *err = "Invalid CudaFfnEngine dimensions (H and I_nv must be positive multiples of 256)";
        return false;
    }
    auto& d = *impl_;
    cudaError_t ce = cudaSetDevice(device_index);
    if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaSetDevice"); return false; }
    d.device_index = device_index;
    d.num_layers   = num_layers;
    d.H            = H;
    d.I_nv         = I_nv;
    d.max_batch    = max_batch;
    d.use_fp16_d2h = use_fp16_d2h;
    d.layers.assign(num_layers, Impl::LayerDev{});

    auto check = [&](cudaError_t e, const char* what) -> bool {
        if (e != cudaSuccess) {
            if (err) *err = cuda_err_str(e, what);
            d.initialized = true;
            d.destroy();
            return false;
        }
        return true;
    };

    if (!check(cudaStreamCreateWithFlags(&d.stream_comp, cudaStreamNonBlocking), "stream_comp")) return false;
    if (!check(cudaStreamCreateWithFlags(&d.stream_copy, cudaStreamNonBlocking), "stream_copy")) return false;
    if (!check(cudaEventCreateWithFlags(&d.ev_half0, cudaEventDisableTiming), "ev_half0")) return false;
    if (!check(cudaEventCreate(&d.ev_t0), "ev_t0")) return false;
    if (!check(cudaEventCreate(&d.ev_t1), "ev_t1")) return false;
    if (!check(cudaEventCreate(&d.ev_t15), "ev_t15")) return false;
    if (!check(cudaEventCreate(&d.ev_t2), "ev_t2")) return false;
    if (!check(cudaEventCreate(&d.ev_t3), "ev_t3")) return false;

    const size_t x_i8_b   = static_cast<size_t>(max_batch) * H * sizeof(int8_t);
    const size_t x_sc_b   = static_cast<size_t>(max_batch) * (H >> 5) * sizeof(float);
    const size_t x_f16_b  = static_cast<size_t>(max_batch) * H * sizeof(uint16_t);
    const size_t h_i8_b   = static_cast<size_t>(max_batch) * I_nv * sizeof(int8_t);
    const size_t h_sc_b   = static_cast<size_t>(max_batch) * (I_nv >> 5) * sizeof(float);
    const size_t h_f16_b  = static_cast<size_t>(max_batch) * I_nv * sizeof(uint16_t);
    const size_t gu_f32_b = static_cast<size_t>(max_batch) * I_nv * sizeof(float);
    const size_t y_f32_b  = static_cast<size_t>(max_batch) * H * sizeof(float);
    const size_t y_f16_b  = static_cast<size_t>(max_batch) * H * sizeof(uint16_t);

    if (!check(cudaHostAlloc(&d.h_x_i8,  x_i8_b,  cudaHostAllocDefault), "cudaHostAlloc h_x_i8")) return false;
    if (!check(cudaHostAlloc(&d.h_x_sc,  x_sc_b,  cudaHostAllocDefault), "cudaHostAlloc h_x_sc")) return false;
    if (!check(cudaHostAlloc(&d.h_x_f16, x_f16_b, cudaHostAllocDefault), "cudaHostAlloc h_x_f16")) return false;
    if (!check(cudaHostAlloc(&d.h_y_f32, y_f32_b, cudaHostAllocDefault), "cudaHostAlloc h_y_f32")) return false;
    if (!check(cudaHostAlloc(&d.h_y_f16, y_f16_b, cudaHostAllocDefault), "cudaHostAlloc h_y_f16")) return false;

    auto alloc_d = [&](auto** ptr, size_t bytes, const char* name) -> bool {
        if (!check(cudaMalloc(ptr, bytes), name)) return false;
        d.vram_used += bytes;
        return true;
    };
    if (!alloc_d(&d.d_x_i8,  x_i8_b,   "d_x_i8"))  return false;
    if (!alloc_d(&d.d_x_sc,  x_sc_b,   "d_x_sc"))  return false;
    if (!alloc_d(&d.d_x_f16, x_f16_b,  "d_x_f16")) return false;
    if (!alloc_d(&d.d_h_i8,  h_i8_b,   "d_h_i8"))  return false;
    if (!alloc_d(&d.d_h_sc,  h_sc_b,   "d_h_sc"))  return false;
    if (!alloc_d(&d.d_h_f16, h_f16_b,  "d_h_f16")) return false;
    if (!alloc_d(&d.d_g_f32, gu_f32_b, "d_g_f32")) return false;
    if (!alloc_d(&d.d_u_f32, gu_f32_b, "d_u_f32")) return false;
    if (!alloc_d(&d.d_y_f32, y_f32_b,  "d_y_f32")) return false;
    if (!alloc_d(&d.d_y_f16, y_f16_b,  "d_y_f16")) return false;

    d.initialized = true;
    return true;
}

bool CudaFfnEngine::upload_layer(const LayerUploadDesc& desc, std::string* err) {
    auto& d = *impl_;
    if (!d.initialized || desc.layer_idx >= d.num_layers) {
        if (err) *err = "CudaFfnEngine::upload_layer invalid state or layer_idx";
        return false;
    }
    if (!is_supported_quant(desc.qt_gate) || !is_supported_quant(desc.qt_up) || !is_supported_quant(desc.qt_down)) {
        if (err) *err = "Unsupported GGML quant type for RTX 3060 FFN";
        return false;
    }
    const uint64_t exp_g = static_cast<uint64_t>(d.I_nv) * static_cast<uint64_t>(d.H >> 8) * raw_block_bytes(desc.qt_gate);
    const uint64_t exp_u = static_cast<uint64_t>(d.I_nv) * static_cast<uint64_t>(d.H >> 8) * raw_block_bytes(desc.qt_up);
    const uint64_t exp_d = static_cast<uint64_t>(d.H)    * static_cast<uint64_t>(d.I_nv >> 8) * raw_block_bytes(desc.qt_down);
    if (desc.bytes_gate != exp_g || desc.bytes_up != exp_u || desc.bytes_down != exp_d ||
        !desc.raw_gate || !desc.raw_up || !desc.raw_down) {
        if (err) *err = "Layer slice byte size mismatch";
        return false;
    }

    cudaError_t ce = cudaSetDevice(d.device_index);
    if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaSetDevice"); return false; }

    const uint64_t max_b = std::max({desc.bytes_gate, desc.bytes_up, desc.bytes_down});
    if (max_b > d.h_upload_cap) {
        if (d.h_upload_stg) { (void)cudaFreeHost(d.h_upload_stg); d.h_upload_stg = nullptr; }
        ce = cudaHostAlloc(&d.h_upload_stg, max_b, cudaHostAllocDefault);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaHostAlloc upload_stg"); return false; }
        d.h_upload_cap = max_b;
    }
    if (max_b > d.d_repack_cap) {
        if (d.d_repack_tmp) { (void)cudaFree(d.d_repack_tmp); d.d_repack_tmp = nullptr; }
        ce = cudaMalloc(&d.d_repack_tmp, max_b);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaMalloc repack_tmp"); return false; }
        d.d_repack_cap = max_b;
    }

    auto upload_and_repack = [&](const uint8_t* raw, uint64_t bytes, uint32_t qt,
                                 int32_t N, int32_t K, uint8_t*& dst_dev) -> bool {
        ce = cudaMalloc(&dst_dev, bytes);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaMalloc layer weight"); return false; }
        d.vram_used += bytes;
        std::memcpy(d.h_upload_stg, raw, bytes);
        if (qt == kGgmlQ6K) {
            ce = cudaMemcpyAsync(dst_dev, d.h_upload_stg, bytes, cudaMemcpyHostToDevice, d.stream_comp);
            if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "H2D Q6K"); return false; }
            ce = cudaStreamSynchronize(d.stream_comp);
            if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "sync Q6K"); return false; }
            return true;
        }
        ce = cudaMemcpyAsync(d.d_repack_tmp, d.h_upload_stg, bytes, cudaMemcpyHostToDevice, d.stream_comp);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "H2D repack_tmp"); return false; }

        auto t0 = std::chrono::steady_clock::now();
        const dim3 grid(static_cast<uint32_t>(N / 8), static_cast<uint32_t>(K / 256));
        if (qt == kGgmlIq3Xxs) {
            repack_iq3xxs_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst_dev, N, K / 256);
        } else if (qt == kGgmlIq3S) {
            repack_iq3s_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst_dev, N, K / 256);
        } else if (qt == kGgmlQ4K) {
            repack_q4k_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst_dev, N, K / 256);
        } else if (qt == kGgmlQ5K) {
            repack_q5k_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst_dev, N, K / 256);
        }
        ce = cudaStreamSynchronize(d.stream_comp);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "repack sync"); return false; }
        auto t1 = std::chrono::steady_clock::now();
        d.repack_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    };

    auto& lv = d.layers[desc.layer_idx];
    lv.qt_gate = desc.qt_gate; lv.bytes_gate = desc.bytes_gate;
    lv.qt_up   = desc.qt_up;   lv.bytes_up   = desc.bytes_up;
    lv.qt_down = desc.qt_down; lv.bytes_down = desc.bytes_down;

    if (!upload_and_repack(desc.raw_gate, desc.bytes_gate, desc.qt_gate, d.I_nv, d.H, lv.d_gate)) return false;
    if (!upload_and_repack(desc.raw_up,   desc.bytes_up,   desc.qt_up,   d.I_nv, d.H, lv.d_up))   return false;
    if (!upload_and_repack(desc.raw_down, desc.bytes_down, desc.qt_down, d.H, d.I_nv, lv.d_down)) return false;
    lv.uploaded = true;
    return true;
}

bool CudaFfnEngine::finalize_uploads(std::string* err) {
    auto& d = *impl_;
    if (!d.initialized) return false;
    cudaError_t ce = cudaSetDevice(d.device_index);
    if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaSetDevice"); return false; }
    if (d.d_repack_tmp) { (void)cudaFree(d.d_repack_tmp); d.d_repack_tmp = nullptr; d.d_repack_cap = 0; }
    if (d.h_upload_stg) { (void)cudaFreeHost(d.h_upload_stg); d.h_upload_stg = nullptr; d.h_upload_cap = 0; }
    for (uint32_t l = 0; l < d.num_layers; ++l) {
        if (!d.layers[l].uploaded) {
            if (err) *err = "Layer " + std::to_string(l) + " was not uploaded";
            return false;
        }
    }
    return true;
}

bool CudaFfnEngine::run_layer_i8_pinned(uint32_t layer_idx, int32_t M, bool out_f16) {
    auto& d = *impl_;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 || M > d.max_batch) return false;
    const auto& lv = d.layers[layer_idx];

    const size_t x_i8_b = static_cast<size_t>(M) * d.H * sizeof(int8_t);
    const size_t x_sc_b = static_cast<size_t>(M) * (d.H >> 5) * sizeof(float);

    if (cudaMemcpyAsync(d.d_x_i8, d.h_x_i8, x_i8_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    if (cudaMemcpyAsync(d.d_x_sc, d.h_x_sc, x_sc_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;

    d.launch_gu(lv, M, /*x_f16_ready=*/false, d.stream_comp);
    d.launch_down(lv, M, 0, d.H, d.stream_comp);

    if (out_f16) {
        const int tot = M * d.H;
        f32_to_f16_vec_kernel<<<(tot + 255) / 256, 256, 0, d.stream_comp>>>(d.d_y_f32, d.d_y_f16, tot);
        if (cudaMemcpyAsync(d.h_y_f16, d.d_y_f16, static_cast<size_t>(tot) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    } else {
        if (cudaMemcpyAsync(d.h_y_f32, d.d_y_f32, static_cast<size_t>(M) * d.H * sizeof(float),
                            cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    }
    return cudaStreamSynchronize(d.stream_comp) == cudaSuccess;
}

bool CudaFfnEngine::run_layer_i8(uint32_t layer_idx, int32_t M,
                                 const int8_t* host_x_i8, const float* host_x_sc,
                                 float* host_y_f32, LayerTimingStats* stats) {
    auto& d = *impl_;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 || M > d.max_batch) return false;
    const auto& lv = d.layers[layer_idx];

    const size_t x_i8_b = static_cast<size_t>(M) * d.H * sizeof(int8_t);
    const size_t x_sc_b = static_cast<size_t>(M) * (d.H >> 5) * sizeof(float);
    const size_t y_b    = static_cast<size_t>(M) * d.H * sizeof(float);

    auto tw0 = std::chrono::steady_clock::now();
    std::memcpy(d.h_x_i8, host_x_i8, x_i8_b);
    std::memcpy(d.h_x_sc, host_x_sc, x_sc_b);

    if (stats) (void)cudaEventRecord(d.ev_t0, d.stream_comp);
    if (cudaMemcpyAsync(d.d_x_i8, d.h_x_i8, x_i8_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    if (cudaMemcpyAsync(d.d_x_sc, d.h_x_sc, x_sc_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    if (stats) (void)cudaEventRecord(d.ev_t1, d.stream_comp);

    d.launch_gu(lv, M, /*x_f16_ready=*/false, d.stream_comp);
    if (stats) (void)cudaEventRecord(d.ev_t15, d.stream_comp);
    d.launch_down(lv, M, 0, d.H, d.stream_comp);
    if (stats) (void)cudaEventRecord(d.ev_t2, d.stream_comp);

    if (cudaMemcpyAsync(d.h_y_f32, d.d_y_f32, y_b, cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    if (stats) (void)cudaEventRecord(d.ev_t3, d.stream_comp);

    if (cudaStreamSynchronize(d.stream_comp) != cudaSuccess) return false;
    std::memcpy(host_y_f32, d.h_y_f32, y_b);
    auto tw1 = std::chrono::steady_clock::now();

    if (stats) {
        float h2d = 0.f, gu = 0.f, dn = 0.f, comp = 0.f, d2h = 0.f;
        (void)cudaEventElapsedTime(&h2d,  d.ev_t0, d.ev_t1);
        (void)cudaEventElapsedTime(&gu,   d.ev_t1, d.ev_t15);
        (void)cudaEventElapsedTime(&dn,   d.ev_t15, d.ev_t2);
        (void)cudaEventElapsedTime(&comp, d.ev_t1, d.ev_t2);
        (void)cudaEventElapsedTime(&d2h,  d.ev_t2, d.ev_t3);
        stats->h2d_ms     = h2d;
        stats->gu_ms      = gu;
        stats->down_ms    = dn;
        stats->compute_ms = comp;
        stats->d2h_ms     = d2h;
        stats->total_ms   = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    return true;
}

bool CudaFfnEngine::run_layer_i8_out_f16(uint32_t layer_idx, int32_t M,
                                         const int8_t* host_x_i8, const float* host_x_sc,
                                         uint16_t* host_y_f16, LayerTimingStats* stats) {
    auto& d = *impl_;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 || M > d.max_batch) return false;
    const auto& lv = d.layers[layer_idx];

    const size_t x_i8_b = static_cast<size_t>(M) * d.H * sizeof(int8_t);
    const size_t x_sc_b = static_cast<size_t>(M) * (d.H >> 5) * sizeof(float);
    const size_t y_b    = static_cast<size_t>(M) * d.H * sizeof(uint16_t);

    auto tw0 = std::chrono::steady_clock::now();
    std::memcpy(d.h_x_i8, host_x_i8, x_i8_b);
    std::memcpy(d.h_x_sc, host_x_sc, x_sc_b);

    if (stats) (void)cudaEventRecord(d.ev_t0, d.stream_comp);
    if (cudaMemcpyAsync(d.d_x_i8, d.h_x_i8, x_i8_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    if (cudaMemcpyAsync(d.d_x_sc, d.h_x_sc, x_sc_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    if (stats) (void)cudaEventRecord(d.ev_t1, d.stream_comp);

    d.launch_gu(lv, M, /*x_f16_ready=*/false, d.stream_comp);
    d.launch_down(lv, M, 0, d.H, d.stream_comp);
    const int tot = M * d.H;
    f32_to_f16_vec_kernel<<<(tot + 255) / 256, 256, 0, d.stream_comp>>>(d.d_y_f32, d.d_y_f16, tot);
    if (stats) (void)cudaEventRecord(d.ev_t2, d.stream_comp);

    if (cudaMemcpyAsync(d.h_y_f16, d.d_y_f16, y_b, cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    if (stats) (void)cudaEventRecord(d.ev_t3, d.stream_comp);

    if (cudaStreamSynchronize(d.stream_comp) != cudaSuccess) return false;
    std::memcpy(host_y_f16, d.h_y_f16, y_b);
    auto tw1 = std::chrono::steady_clock::now();

    if (stats) {
        float h2d = 0.f, comp = 0.f, d2h = 0.f;
        (void)cudaEventElapsedTime(&h2d,  d.ev_t0, d.ev_t1);
        (void)cudaEventElapsedTime(&comp, d.ev_t1, d.ev_t2);
        (void)cudaEventElapsedTime(&d2h,  d.ev_t2, d.ev_t3);
        stats->h2d_ms     = h2d;
        stats->compute_ms = comp;
        stats->d2h_ms     = d2h;
        stats->total_ms   = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    return true;
}

bool CudaFfnEngine::run_layer_f16(uint32_t layer_idx, int32_t M,
                                  const uint16_t* host_x_f16, float* host_y_f32,
                                  LayerTimingStats* stats) {
    auto& d = *impl_;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1) return false;
    const auto& lv = d.layers[layer_idx];

    auto tw0 = std::chrono::steady_clock::now();
    double sum_h2d = 0.0, sum_comp = 0.0, sum_d2h = 0.0;

    for (int32_t m0 = 0; m0 < M; m0 += d.max_batch) {
        const int32_t mc = std::min(d.max_batch, M - m0);
        const size_t x_b = static_cast<size_t>(mc) * d.H * sizeof(uint16_t);
        const size_t y_b = static_cast<size_t>(mc) * d.H * sizeof(float);

        std::memcpy(d.h_x_f16, host_x_f16 + static_cast<size_t>(m0) * d.H, x_b);

        if (stats) (void)cudaEventRecord(d.ev_t0, d.stream_comp);
        if (cudaMemcpyAsync(d.d_x_f16, d.h_x_f16, x_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
        if (stats) (void)cudaEventRecord(d.ev_t1, d.stream_comp);

        const int nb32 = d.H >> 5;
        quantize_f16_to_i8_sm86_kernel<<<dim3(static_cast<uint32_t>((nb32 + 3) / 4), static_cast<uint32_t>(mc)),
                                         dim3(32, 4), 0, d.stream_comp>>>(
            d.d_x_f16, d.d_x_i8, d.d_x_sc, mc, d.H);

        d.launch_gu(lv, mc, /*x_f16_ready=*/true, d.stream_comp);
        d.launch_down(lv, mc, 0, d.H, d.stream_comp);
        if (stats) (void)cudaEventRecord(d.ev_t2, d.stream_comp);

        if (cudaMemcpyAsync(d.h_y_f32, d.d_y_f32, y_b, cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
        if (stats) (void)cudaEventRecord(d.ev_t3, d.stream_comp);

        if (cudaStreamSynchronize(d.stream_comp) != cudaSuccess) return false;
        std::memcpy(host_y_f32 + static_cast<size_t>(m0) * d.H, d.h_y_f32, y_b);

        if (stats) {
            float h2d = 0.f, comp = 0.f, d2h = 0.f;
            (void)cudaEventElapsedTime(&h2d,  d.ev_t0, d.ev_t1);
            (void)cudaEventElapsedTime(&comp, d.ev_t1, d.ev_t2);
            (void)cudaEventElapsedTime(&d2h,  d.ev_t2, d.ev_t3);
            sum_h2d  += h2d;
            sum_comp += comp;
            sum_d2h  += d2h;
        }
    }
    auto tw1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->h2d_ms     = sum_h2d;
        stats->compute_ms = sum_comp;
        stats->d2h_ms     = sum_d2h;
        stats->total_ms   = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    return true;
}

int8_t*   CudaFfnEngine::pinned_x_i8() noexcept  { return impl_->h_x_i8; }
float*    CudaFfnEngine::pinned_x_sc() noexcept  { return impl_->h_x_sc; }
uint16_t* CudaFfnEngine::pinned_x_f16() noexcept { return impl_->h_x_f16; }
float*    CudaFfnEngine::pinned_y_f32() noexcept { return impl_->h_y_f32; }
uint16_t* CudaFfnEngine::pinned_y_f16() noexcept { return impl_->h_y_f16; }

uint64_t CudaFfnEngine::vram_used_bytes() const noexcept { return impl_->vram_used; }
double   CudaFfnEngine::repack_ms() const noexcept       { return impl_->repack_ms; }
int32_t  CudaFfnEngine::hidden_size() const noexcept     { return impl_->H; }
int32_t  CudaFfnEngine::inter_nv() const noexcept        { return impl_->I_nv; }
uint32_t CudaFfnEngine::num_layers() const noexcept      { return impl_->num_layers; }
bool     CudaFfnEngine::initialized() const noexcept     { return impl_->initialized; }

void CudaFfnEngine::destroy() noexcept {
    if (impl_) impl_->destroy();
}

} // namespace strata::kfd::cuda_ffn
