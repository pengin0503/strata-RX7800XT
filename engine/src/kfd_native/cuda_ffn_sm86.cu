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
//       * Four m16n8 fragments per CTA (32 columns), two columns per store
//   - Coalesced __dp4a / FP16-FMA GEMV for M == 1 (258-274 GB/s measured on RTX 3060).
//   - Zero-extra-VRAM Warp32 Tile-8-SOA repacking on device at load time.

#include "cuda_ffn_sm86.hpp"
#include "cuda_ffn_relay.hpp"
#include "ffn_execution_plan.hpp"
#include "hetero_execution_cost.hpp"
#include "../glimmer/glimmer_q6k_bytes.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <string>
#include <utility>
#include <type_traits>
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

struct AmpereProcessReceipt {
    std::atomic<uint64_t> mixed_selected{0},mixed_eligible{0},cp_selected{0},cp_eligible{0},q6_selected{0},q6_eligible{0},row_selected{0},row_eligible{0},graph_selected{0},graph_eligible{0},tail_selected{0},tail_eligible{0},
        block32_m1_selected{0},block32_m1_eligible{0},block32_mma_selected{0},block32_mma_eligible{0},
        early_input_selected{0},early_input_eligible{0};
};
AmpereProcessReceipt process_receipt;
void print_ampere_receipts() noexcept {
    // One exact line per process, including zero on a disabled candidate.
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_FUSE_Q45_M1 selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.mixed_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.mixed_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_CP_ASYNC_MT1 selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.cp_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.cp_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_FUSE_Q6_GU selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.q6_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.q6_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_ROW_SCALE_NATIVE selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.row_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.row_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_DUAL_SHAPE_GRAPH selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.graph_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.graph_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_TAIL48 selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.tail_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.tail_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_BLOCK32_M1_SHARE_X selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.block32_m1_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.block32_m1_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_BLOCK32_MMA_SHARE_X selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.block32_mma_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.block32_mma_eligible.load(std::memory_order_relaxed)));
    std::fprintf(stderr,"[STRATA FLAG] STRATA_CUDA_SM86_RELAY_EARLY_INPUT selected=%llu eligible=%llu\n",
        static_cast<unsigned long long>(process_receipt.early_input_selected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(process_receipt.early_input_eligible.load(std::memory_order_relaxed)));
}
bool register_ampere_receipts() noexcept {
    static const bool ok=std::atexit(print_ampere_receipts)==0;
    return ok;
}
void commit_ampere_receipt(const AmpereExecutionReceipt& r) noexcept {
    if(!r.active)return;
    if(r.mixed_eligible) process_receipt.mixed_eligible.fetch_add(r.mixed_eligible,std::memory_order_relaxed);
    if(r.mixed_selected) process_receipt.mixed_selected.fetch_add(r.mixed_selected,std::memory_order_relaxed);
    if(r.cp_eligible) process_receipt.cp_eligible.fetch_add(r.cp_eligible,std::memory_order_relaxed);
    if(r.cp_selected) process_receipt.cp_selected.fetch_add(r.cp_selected,std::memory_order_relaxed);
    if(r.q6_eligible) process_receipt.q6_eligible.fetch_add(r.q6_eligible,std::memory_order_relaxed);
    if(r.q6_selected) process_receipt.q6_selected.fetch_add(r.q6_selected,std::memory_order_relaxed);
    if(r.row_eligible) process_receipt.row_eligible.fetch_add(r.row_eligible,std::memory_order_relaxed);
    if(r.row_selected) process_receipt.row_selected.fetch_add(r.row_selected,std::memory_order_relaxed);
    if(r.graph_eligible) process_receipt.graph_eligible.fetch_add(r.graph_eligible,std::memory_order_relaxed);
    if(r.graph_selected) process_receipt.graph_selected.fetch_add(r.graph_selected,std::memory_order_relaxed);
    if(r.tail_eligible) process_receipt.tail_eligible.fetch_add(r.tail_eligible,std::memory_order_relaxed);
    if(r.tail_selected) process_receipt.tail_selected.fetch_add(r.tail_selected,std::memory_order_relaxed);
    if(r.block32_m1_eligible)process_receipt.block32_m1_eligible.fetch_add(r.block32_m1_eligible,std::memory_order_relaxed);
    if(r.block32_m1_selected)process_receipt.block32_m1_selected.fetch_add(r.block32_m1_selected,std::memory_order_relaxed);
    if(r.block32_mma_eligible)process_receipt.block32_mma_eligible.fetch_add(r.block32_mma_eligible,std::memory_order_relaxed);
    if(r.block32_mma_selected)process_receipt.block32_mma_selected.fetch_add(r.block32_mma_selected,std::memory_order_relaxed);
    if(r.early_input_eligible)process_receipt.early_input_eligible.fetch_add(r.early_input_eligible,std::memory_order_relaxed);
    if(r.early_input_selected)process_receipt.early_input_selected.fetch_add(r.early_input_selected,std::memory_order_relaxed);
}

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

template<bool Q5>
__device__ __forceinline__ float4 decode_q45k(uint32_t lo, uint32_t hi, int plane, float ds, float dm) {
    const Tile8Codes<Q5> q(lo, hi, plane);
    return make_float4(fmaf(ds, static_cast<float>(q[0]), -dm),
                       fmaf(ds, static_cast<float>(q[1]), -dm),
                       fmaf(ds, static_cast<float>(q[2]), -dm),
                       fmaf(ds, static_cast<float>(q[3]), -dm));
}

template<bool Q5>
__device__ __forceinline__ uint2 mma_q45k(uint32_t lo, uint32_t hi, int plane, float ds, float dm) {
    const auto w = decode_q45k<Q5>(lo, hi, plane, ds, dm);
    return make_uint2(pack_half2_u32(w.x, w.y), pack_half2_u32(w.z, w.w));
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

// Q6_K Tile-8-SOA (1,680 B = 8 * 210 B exact, 0 B overhead, 16 B aligned):
//   [0..15]      : uint16_t d[8]          (row g = 0..7)
//   [16..143]    : uint32_t sc[4][8]      (16 int8_t scales per row, 4 words x 8 rows)
//   [144..1167]  : uint32_t ql[8][32]     (n=0..1, half32=0..1, h16=0..1, 32 lanes)
//   [1168..1679] : uint32_t qh[4][32]     (n=0..1, h16=0..1, 32 lanes)
__global__ void repack_q6k_tile8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const int grp8 = blockIdx.x;
    const int kb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int k4   = lane & 3;
    const int row  = grp8 * 8 + g;
    if (row >= N || kb >= nb) return;

    const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 210ull;
    uint8_t* tile      = dst + (static_cast<size_t>(grp8) * nb + kb) * 1680ull;

    if (k4 == 0) {
        uint16_t d_bits;
        memcpy(&d_bits, blk + 208, 2);
        reinterpret_cast<uint16_t*>(tile)[g] = d_bits;
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(tile + 16);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t sv;
            memcpy(&sv, blk + 192 + s * 4, 4);
            sc_dst[s * 8 + g] = sv;
        }
    }
    uint32_t* ql_dst = reinterpret_cast<uint32_t*>(tile + 144);
    uint32_t* qh_dst = reinterpret_cast<uint32_t*>(tile + 1168);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
#pragma unroll
            for (int half32 = 0; half32 < 2; ++half32) {
                const uint8_t* p = blk + n * 64 + half32 * 32 + h16 * 16;
                const uint32_t w = static_cast<uint32_t>(p[k4 * 2 + 0]) |
                                   (static_cast<uint32_t>(p[k4 * 2 + 1]) << 8) |
                                   (static_cast<uint32_t>(p[8 + k4 * 2 + 0]) << 16) |
                                   (static_cast<uint32_t>(p[8 + k4 * 2 + 1]) << 24);
                ql_dst[(n * 4 + half32 * 2 + h16) * 32 + lane] = w;
            }
            const uint8_t* ph = blk + 128 + n * 32 + h16 * 16;
            const uint32_t wh = static_cast<uint32_t>(ph[k4 * 2 + 0]) |
                                (static_cast<uint32_t>(ph[k4 * 2 + 1]) << 8) |
                                (static_cast<uint32_t>(ph[8 + k4 * 2 + 0]) << 16) |
                                (static_cast<uint32_t>(ph[8 + k4 * 2 + 1]) << 24);
            qh_dst[(n * 2 + h16) * 32 + lane] = wh;
        }
    }
}

// Q8_0: eight physical blocks of 32 codes form the K=256 execution
// group. Each lane writes two coalesced 32-bit MMA B fragments per subblock.
__global__ void repack_q8_0_tile8_kernel(const uint8_t* __restrict__ src,
                                         uint8_t* __restrict__ dst,int N,int nb) {
    const int grp=blockIdx.x,kb=blockIdx.y,lane=threadIdx.x,g=lane>>2,k4=lane&3;
    const int row=grp*8+g;
    if(row>=N||kb>=nb)return;
    uint8_t* tile=dst+(static_cast<size_t>(grp)*nb+kb)*Q8Tile8::tile_bytes;
#pragma unroll
    for(int sub=0;sub<8;++sub) {
        const auto* raw=src+Q8Tile8::raw_offset(row,nb,kb,sub);
        if(k4==0) {
            uint16_t d;
            memcpy(&d,raw,2);
            *reinterpret_cast<uint16_t*>(tile+Q8Tile8::scale_offset(sub,g))=d;
        }
#pragma unroll
        for(int h=0;h<2;++h) {
            uint32_t q=0;
#pragma unroll
            for(int i=0;i<4;++i)
                q|=static_cast<uint32_t>(raw[2+Q8Tile8::code_index(h,k4,i)])<<(8*i);
            *reinterpret_cast<uint32_t*>(tile+Q8Tile8::word_offset(sub,h,lane))=q;
        }
    }
}

// Q4_0 physical block32: preserve the paired low/high nibbles in
// each lane word. The two MMA halves share one coalesced 32-bit read.
template<class Layout,bool Affine>
__device__ __forceinline__ void repack_nibble_tile8(const uint8_t* __restrict__ src,
                                         uint8_t* __restrict__ dst,int N,int nb) {
    const int grp=blockIdx.x,kb=blockIdx.y,lane=threadIdx.x,g=lane>>2,k4=lane&3;
    const int row=grp*8+g;
    if(row>=N||kb>=nb)return;
    auto* tile=dst+(static_cast<size_t>(grp)*nb+kb)*Layout::tile_bytes;
#pragma unroll
    for(int sub=0;sub<8;++sub) {
        const auto* raw=src+Layout::raw_offset(row,nb,kb,sub);
        if(k4==0) {
            uint16_t d;memcpy(&d,raw,2);
            *reinterpret_cast<uint16_t*>(tile+Layout::scale_offset(sub,g))=d;
            if constexpr(Affine){uint16_t m;memcpy(&m,raw+2,2);
                *reinterpret_cast<uint16_t*>(tile+Layout::min_offset(sub,g))=m;}
        }
        uint32_t q=0;
#pragma unroll
        for(int i=0;i<4;++i)q|=static_cast<uint32_t>(raw[(Affine?4:2)+Layout::code_index(k4,i)])<<(8*i);
        *reinterpret_cast<uint32_t*>(tile+Layout::word_offset(sub,lane))=q;
    }
}

__global__ void repack_q4_0_tile8_kernel(const uint8_t* __restrict__ src,uint8_t* __restrict__ dst,int N,int nb) {
    repack_nibble_tile8<Q4Tile8,false>(src,dst,N,nb);
}
__global__ void repack_q4_1_tile8_kernel(const uint8_t* src,uint8_t* dst,int N,int nb) {
    repack_nibble_tile8<Q41Tile8,true>(src,dst,N,nb);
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

template <bool RowMajor>
__global__ void dequant_i8_to_f16_kernel(
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs,
    uint16_t* __restrict__ Xf16, int M, int K) {
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot4 = (M * K) >> 2;
    if (vec_idx >= tot4) return;
    const int idx = vec_idx << 2;
    size_t off;
    if constexpr (RowMajor) {
        off = static_cast<size_t>(vec_idx >> 3); // 8 char4s per 32-elem scale block
    } else {
        const int m   = idx / K;
        const int blk = (idx - m * K) >> 5;
        off = static_cast<size_t>(blk) * M + m;
    }
    const char4 q4 = *reinterpret_cast<const char4*>(Xq + idx);
    const float s = __ldg(Xs + off);
    const __half2 h0 = __floats2half2_rn(static_cast<float>(q4.x) * s, static_cast<float>(q4.y) * s);
    const __half2 h1 = __floats2half2_rn(static_cast<float>(q4.z) * s, static_cast<float>(q4.w) * s);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(Xf16 + idx) = out;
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
    int N, int K) {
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

    const int grp8 = blockIdx.x * 4 + warp;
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

// Keep the four-byte decode within 72 registers per thread on SM86.
template<bool IsQ5K>
__device__ __forceinline__ float dot_m1_q45k(const uint8_t* W,const uint16_t* Xf16,int K,int grp8,int lane,int g,int k4) {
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
                const auto low = decode_q45k<IsQ5K>(qw, hw, pl0, ds0, dm0);
                const auto high = decode_q45k<IsQ5K>(qw, hw, pl1, ds1, dm1);
                acc = fmaf(low.x, xl0, acc);
                acc = fmaf(low.y, xl1, acc);
                acc = fmaf(low.z, xl2, acc);
                acc = fmaf(low.w, xl3, acc);
                acc = fmaf(high.x, xh0, acc);
                acc = fmaf(high.y, xh1, acc);
                acc = fmaf(high.z, xh2, acc);
                acc = fmaf(high.w, xh3, acc);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    return acc;
}

__device__ __forceinline__ float dot_m1_q6k(const uint8_t* W,const uint16_t* Xf16,int K,int grp8,int lane,int g,int k4) {
    const int nb = K >> 8;
    const uint8_t* w_base = W + static_cast<size_t>(grp8) * nb * 1680ull;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 1680ull;
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
        uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
        const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
        const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];

                const float ds1 = d * static_cast<float>(sc_p[n * 8 + 0 + h16]);
                const float ds2 = d * static_cast<float>(sc_p[n * 8 + 2 + h16]);
                const float ds3 = d * static_cast<float>(sc_p[n * 8 + 4 + h16]);
                const float ds4 = d * static_cast<float>(sc_p[n * 8 + 6 + h16]);

                const int k0 = kb * 256 + n * 128 + h16 * 16;
                const int o0 = k4 * 2;
                const int o1 = o0 + 8;

                auto accum4 = [&](int base_k, float ds, uint32_t qw, int lo_shift, int hi_shift) {
                    const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_shift, hi_shift);
                    const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                    const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                    const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                    const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                    const float2 x01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o0])));
                    const float2 x23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o1])));
                    const float x0 = x01.x, x1 = x01.y, x2 = x23.x, x3 = x23.y;
                    acc = fmaf(ds * q0, x0, acc);
                    acc = fmaf(ds * q1, x1, acc);
                    acc = fmaf(ds * q2, x2, acc);
                    acc = fmaf(ds * q3, x3, acc);
                };
                accum4(k0 + 0,  ds1, qw0, 0, 0);
                accum4(k0 + 32, ds2, qw1, 0, 2);
                accum4(k0 + 64, ds3, qw0, 4, 4);
                accum4(k0 + 96, ds4, qw1, 4, 6);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    return acc;
}

template <bool IsQ5K>
__global__ void __launch_bounds__(128, 7)
ffn_down_m1_q45k_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int grp8 = blockIdx.x * 4 + warp;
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
                const auto low = decode_q45k<IsQ5K>(qw, hw, pl0, ds0, dm0);
                const auto high = decode_q45k<IsQ5K>(qw, hw, pl1, ds1, dm1);
                acc = fmaf(low.x, xl0, acc);
                acc = fmaf(low.y, xl1, acc);
                acc = fmaf(low.z, xl2, acc);
                acc = fmaf(low.w, xl3, acc);
                acc = fmaf(high.x, xh0, acc);
                acc = fmaf(high.y, xh1, acc);
                acc = fmaf(high.z, xh2, acc);
                acc = fmaf(high.w, xh3, acc);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k4 == 0) Y[row] = acc;
}

// Keep the packed Q6 decode within the original seven-block register budget.
__global__ void __launch_bounds__(128, 7)
ffn_down_m1_q6k_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int grp8 = blockIdx.x * 4 + warp;
    const int row  = grp8 * 8 + g;
    if (row >= N) return;

    const int nb = K >> 8;
    const uint8_t* w_base = W + static_cast<size_t>(grp8) * nb * 1680ull;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 1680ull;
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
        uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
        const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
        const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];

                const float ds1 = d * static_cast<float>(sc_p[n * 8 + 0 + h16]);
                const float ds2 = d * static_cast<float>(sc_p[n * 8 + 2 + h16]);
                const float ds3 = d * static_cast<float>(sc_p[n * 8 + 4 + h16]);
                const float ds4 = d * static_cast<float>(sc_p[n * 8 + 6 + h16]);

                const int k0 = kb * 256 + n * 128 + h16 * 16;
                const int o0 = k4 * 2;
                const int o1 = o0 + 8;

                auto accum4 = [&](int base_k, float ds, uint32_t qw, int lo_shift, int hi_shift) {
                    const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_shift, hi_shift);
                    const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                    const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                    const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                    const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                    const float2 x01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o0])));
                    const float2 x23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o1])));
                    const float x0 = x01.x, x1 = x01.y, x2 = x23.x, x3 = x23.y;
                    acc = fmaf(ds * q0, x0, acc);
                    acc = fmaf(ds * q1, x1, acc);
                    acc = fmaf(ds * q2, x2, acc);
                    acc = fmaf(ds * q3, x3, acc);
                };
                accum4(k0 + 0,  ds1, qw0, 0, 0);
                accum4(k0 + 32, ds2, qw1, 0, 2);
                accum4(k0 + 64, ds3, qw0, 4, 4);
                accum4(k0 + 96, ds4, qw1, 4, 6);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k4 == 0) Y[row] = acc;
}

// M=1 fused Gate + Up + SiLU (Q4_K and Q5_K tile-compatible pairs).
template<bool GateQ5 = false, bool UpQ5 = false>
__global__ void __launch_bounds__(128, 4)
ffn_gu_silu_m1_q4k_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ Xf16,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int grp8 = blockIdx.x * 4 + warp;
    const int row  = grp8 * 8 + g;
    const bool valid = (row < N);
    const int nb = K >> 8;

    constexpr size_t gate_tile = GateQ5 ? 1408ull : 1152ull;
    constexpr size_t up_tile = UpQ5 ? 1408ull : 1152ull;
    const uint8_t* wg_base = valid ? (Wg + static_cast<size_t>(grp8) * nb * gate_tile) : nullptr;
    const uint8_t* wu_base = valid ? (Wu + static_cast<size_t>(grp8) * nb * up_tile) : nullptr;
    float ag = 0.0f, au = 0.0f;

    if (valid) {
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* tg = wg_base + static_cast<size_t>(kb) * gate_tile;
            const uint8_t* tu = wu_base + static_cast<size_t>(kb) * up_tile;
            const uint32_t dmg_u = reinterpret_cast<const uint32_t*>(tg)[g];
            const uint32_t dmu_u = reinterpret_cast<const uint32_t*>(tu)[g];
            const __half2  dmg_h = *reinterpret_cast<const __half2*>(&dmg_u);
            const __half2  dmu_h = *reinterpret_cast<const __half2*>(&dmu_u);
            const float dg = __half2float(__low2half(dmg_h)), dming = __half2float(__high2half(dmg_h));
            const float du = __half2float(__low2half(dmu_h)), dminu = __half2float(__high2half(dmu_h));

            const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tg + 32);
            const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tu + 32);
            uint32_t scg_u[3] = {scg_arr[g], scg_arr[8 + g], scg_arr[16 + g]};
            uint32_t scu_u[3] = {scu_arr[g], scu_arr[8 + g], scu_arr[16 + g]};
            const uint8_t* scg_p = reinterpret_cast<const uint8_t*>(scg_u);
            const uint8_t* scu_p = reinterpret_cast<const uint8_t*>(scu_u);
            const uint32_t* qsg_arr = reinterpret_cast<const uint32_t*>(tg + 128);
            const uint32_t* qsu_arr = reinterpret_cast<const uint32_t*>(tu + 128);
            uint32_t qhg0=0, qhg1=0, qhu0=0, qhu1=0;
            if constexpr (GateQ5) {
                const auto* qh = reinterpret_cast<const uint32_t*>(tg + 1152);
                qhg0=qh[lane]; qhg1=qh[32+lane];
            }
            if constexpr (UpQ5) {
                const auto* qh = reinterpret_cast<const uint32_t*>(tu + 1152);
                qhu0=qh[lane]; qhu1=qh[32+lane];
            }


#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
                get_scale_min_k4_dev(2 * j64, scg_p, scg0, mg0);
                get_scale_min_k4_dev(2 * j64 + 1, scg_p, scg1, mg1);
                get_scale_min_k4_dev(2 * j64, scu_p, scu0, mu0);
                get_scale_min_k4_dev(2 * j64 + 1, scu_p, scu1, mu1);
                const float dsg0 = dg * scg0, dmg0 = dming * mg0, dsg1 = dg * scg1, dmg1 = dming * mg1;
                const float dsu0 = du * scu0, dmu0 = dminu * mu0, dsu1 = du * scu1, dmu1 = dminu * mu1;
                const int k_lo = kb * 256 + j64 * 64;
                const int k_hi = k_lo + 32;
#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qwg = qsg_arr[j64 * 64 + h16 * 32 + lane];
                    const uint32_t qwu = qsu_arr[j64 * 64 + h16 * 32 + lane];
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

                    if constexpr (GateQ5) {
                        const uint32_t hw = h16 == 0 ? qhg0 : qhg1;
                        const auto lo = decode_q45k<true>(qwg, hw, 2*j64, dsg0, dmg0);
                        const auto hi = decode_q45k<true>(qwg, hw, 2*j64+1, dsg1, dmg1);
                        ag = fmaf(lo.x, xl0, ag); ag = fmaf(lo.y, xl1, ag);
                        ag = fmaf(lo.z, xl2, ag); ag = fmaf(lo.w, xl3, ag);
                        ag = fmaf(hi.x, xh0, ag); ag = fmaf(hi.y, xh1, ag);
                        ag = fmaf(hi.z, xh2, ag); ag = fmaf(hi.w, xh3, ag);
                    } else {
                        ag = fmaf(fmaf(dsg0, static_cast<float>(qwg & 0x0Fu), -dmg0), xl0, ag);
                        ag = fmaf(fmaf(dsg0, static_cast<float>((qwg >> 8) & 0x0Fu), -dmg0), xl1, ag);
                        ag = fmaf(fmaf(dsg0, static_cast<float>((qwg >> 16) & 0x0Fu), -dmg0), xl2, ag);
                        ag = fmaf(fmaf(dsg0, static_cast<float>((qwg >> 24) & 0x0Fu), -dmg0), xl3, ag);
                        ag = fmaf(fmaf(dsg1, static_cast<float>((qwg >> 4) & 0x0Fu), -dmg1), xh0, ag);
                        ag = fmaf(fmaf(dsg1, static_cast<float>((qwg >> 12) & 0x0Fu), -dmg1), xh1, ag);
                        ag = fmaf(fmaf(dsg1, static_cast<float>((qwg >> 20) & 0x0Fu), -dmg1), xh2, ag);
                        ag = fmaf(fmaf(dsg1, static_cast<float>((qwg >> 28) & 0x0Fu), -dmg1), xh3, ag);
                    }

                    if constexpr (UpQ5) {
                        const uint32_t hw = h16 == 0 ? qhu0 : qhu1;
                        const auto lo = decode_q45k<true>(qwu, hw, 2*j64, dsu0, dmu0);
                        const auto hi = decode_q45k<true>(qwu, hw, 2*j64+1, dsu1, dmu1);
                        au = fmaf(lo.x, xl0, au); au = fmaf(lo.y, xl1, au);
                        au = fmaf(lo.z, xl2, au); au = fmaf(lo.w, xl3, au);
                        au = fmaf(hi.x, xh0, au); au = fmaf(hi.y, xh1, au);
                        au = fmaf(hi.z, xh2, au); au = fmaf(hi.w, xh3, au);
                    } else {
                        au = fmaf(fmaf(dsu0, static_cast<float>(qwu & 0x0Fu), -dmu0), xl0, au);
                        au = fmaf(fmaf(dsu0, static_cast<float>((qwu >> 8) & 0x0Fu), -dmu0), xl1, au);
                        au = fmaf(fmaf(dsu0, static_cast<float>((qwu >> 16) & 0x0Fu), -dmu0), xl2, au);
                        au = fmaf(fmaf(dsu0, static_cast<float>((qwu >> 24) & 0x0Fu), -dmu0), xl3, au);
                        au = fmaf(fmaf(dsu1, static_cast<float>((qwu >> 4) & 0x0Fu), -dmu1), xh0, au);
                        au = fmaf(fmaf(dsu1, static_cast<float>((qwu >> 12) & 0x0Fu), -dmu1), xh1, au);
                        au = fmaf(fmaf(dsu1, static_cast<float>((qwu >> 20) & 0x0Fu), -dmu1), xh2, au);
                        au = fmaf(fmaf(dsu1, static_cast<float>((qwu >> 28) & 0x0Fu), -dmu1), xh3, au);
                    }
                }
            }
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 2);
    }

    __shared__ float s_out[32];
    if (k4 == 0 && valid) s_out[warp * 8 + g] = silu_f32(ag) * au;
    __syncthreads();
    if (warp == 0) {
        const int col = blockIdx.x * 32 + lane;
        if (col < N) {
            const float v = s_out[lane];
            float vf = v;
            if (out_f16) {
                const __half vh = __float2half(v);
                out_f16[col] = __half_as_ushort(vh);
                vf = __half2float(vh);
            }
            if (out_i8) {
                const float amax = warp_max32(fabsf(vf));
                const float d  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(vf * id);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                out_i8[col] = static_cast<int8_t>(q);
                if (lane == 0) out_sc[blockIdx.x] = d;
            }
        }
    }
}

// Match the existing gfx1101 Tile16 Q8_0 WMMA value contract: ignore
// nonfinite scale bits, expand signed bytes in F32 then round weights to F16.
// Finite scales may still overflow half exactly as on the AMD path.
template<uint32_t QT> using Block32Tile=std::conditional_t<QT==kGgmlQ8_0,Q8Tile8,
                                      std::conditional_t<QT==kGgmlQ4_1,Q41Tile8,Q4Tile8>>;
template<uint32_t QT> using Block32Scale=std::conditional_t<QT==kGgmlQ4_1,float2,float>;
template<uint32_t QT>
__device__ __forceinline__ Block32Scale<QT> block32_scale(const uint8_t* tile,int sub,int g) {
    using Layout=Block32Tile<QT>;
    const auto bits=*reinterpret_cast<const uint16_t*>(tile+Layout::scale_offset(sub,g));
    const float d=Layout::finite_scale(bits)?__half2float(__ushort_as_half(bits)):0.0f;
    if constexpr(QT==kGgmlQ4_1) {
        const auto mb=*reinterpret_cast<const uint16_t*>(tile+Layout::min_offset(sub,g));
        return make_float2(d,Layout::finite_scale(mb)?__half2float(__ushort_as_half(mb)):0.0f);
    } else return d;
}
// Expand four signed IQ4_NL values for one half16. Canonical table
// words are immediate values, so no divergent global/constant LUT loads.
// The PRMT method matches the existing dense_i8_tc nonlinear codebook.
__device__ __forceinline__ uint32_t iq4nl_block32_codes(uint32_t q,int half) {
    constexpr uint32_t w0=kIq4NlPackedW0,w1=kIq4NlPackedW1,w2=kIq4NlPackedW2,w3=kIq4NlPackedW3;
    // Explicitly clear the selector sign-replication bit: the same
    // program is valid for both the intrinsic and PRMT generic semantics.
    const uint32_t low=Iq4NlSelectors::low(q),sel=Iq4NlSelectors::high(q);
    const uint32_t lo0=__byte_perm(w0,w1,low),hi0=__byte_perm(w2,w3,low);
    const uint32_t t0=__byte_perm(lo0,hi0,sel);
    const uint32_t lo1=__byte_perm(w0,w1,low>>16),hi1=__byte_perm(w2,w3,low>>16);
    const uint32_t t1=__byte_perm(lo1,hi1,sel>>16);
    return half?__byte_perm(t0,t1,0x7531):__byte_perm(t0,t1,0x6420);
}
template<uint32_t QT>
__device__ __forceinline__ uint32_t block32_word(const uint8_t* tile,int sub,int half,int lane) {
    if constexpr(QT==kGgmlQ8_0)
        return *reinterpret_cast<const uint32_t*>(tile+Q8Tile8::word_offset(sub,half,lane));
    else {
        const auto q=*reinterpret_cast<const uint32_t*>(tile+Block32Tile<QT>::word_offset(sub,lane));
        if constexpr(QT==kGgmlIq4Nl)return iq4nl_block32_codes(q,half);
        else return q;
    }
}
__device__ __forceinline__ uint32_t q8_half2_pair(float d,uint32_t q,int i) {
    const float a=d*static_cast<float>(static_cast<int8_t>(q>>(8*i)));
    const float b=d*static_cast<float>(static_cast<int8_t>(q>>(8*(i+1))));
    return pack_half2_u32(a,b);
}
template<uint32_t QT>
__device__ __forceinline__ uint32_t block32_half2_pair(Block32Scale<QT> d,uint32_t q,int half,int i) {
    if constexpr(QT==kGgmlQ8_0||QT==kGgmlIq4Nl)return q8_half2_pair(d,q,i);
    else if constexpr(QT==kGgmlQ4_1) {
        // A finite binary16 scale times a 4-bit integer is exactly
        // representable in F32; adding m with fma preserves the affine RN.
        return pack_half2_u32(fmaf(d.x,float(Q4Tile8::raw_nibble(q,half,i)),d.y),
                              fmaf(d.x,float(Q4Tile8::raw_nibble(q,half,i+1)),d.y));
    } else return pack_half2_u32(d*static_cast<float>(Q4Tile8::signed_code(q,half,i)),
                                 d*static_cast<float>(Q4Tile8::signed_code(q,half,i+1)));
}
template<uint32_t QT>
__device__ __forceinline__ float dot_m1_block32(const uint8_t* w,const uint16_t* x,int K,
                                                int grp,int lane,int g,int k4) {
    static_assert(ampere_block32_type(QT));
    using Layout=Block32Tile<QT>;
    const int nb=K/256;
    const auto* base=w+static_cast<size_t>(grp)*nb*Layout::tile_bytes;
    float acc=0;
    for(int kb=0;kb<nb;++kb) {
        const auto* tile=base+static_cast<size_t>(kb)*Layout::tile_bytes;
#pragma unroll
        for(int sub=0;sub<8;++sub) {
            const auto d=block32_scale<QT>(tile,sub,g);
#pragma unroll
            for(int h=0;h<2;++h) {
                const auto q=block32_word<QT>(tile,sub,h,lane);
                const uint32_t w01=block32_half2_pair<QT>(d,q,h,0),w23=block32_half2_pair<QT>(d,q,h,2);
                const float2 w0=__half22float2(*reinterpret_cast<const __half2*>(&w01));
                const float2 w1=__half22float2(*reinterpret_cast<const __half2*>(&w23));
                const auto* a=x+kb*256+Block32Fragment::column(sub,h,k4,0);
                const float2 x0=__half22float2(__ldg(reinterpret_cast<const __half2*>(a)));
                const float2 x1=__half22float2(__ldg(reinterpret_cast<const __half2*>(a+8)));
                acc=fmaf(w0.x,x0.x,acc);
                acc=fmaf(w0.y,x0.y,acc);
                acc=fmaf(w1.x,x1.x,acc);
                acc=fmaf(w1.y,x1.y,acc);
            }
        }
    }
    acc+=__shfl_xor_sync(0xFFFFFFFFu,acc,1);
    acc+=__shfl_xor_sync(0xFFFFFFFFu,acc,2);
    return acc;
}
__global__ void ffn_down_m1_q8_0_kernel(const uint8_t* w,const uint16_t* x,float* y,int N,int K) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int grp=blockIdx.x*4+warp,row=grp*8+g;
    if(row>=N)return; // N is multiple of 256; no partial warp.
    const float val=dot_m1_block32<kGgmlQ8_0>(w,x,K,grp,lane,g,k4);
    if(k4==0)y[row]=val;
}

__global__ void ffn_down_m1_q4_0_kernel(const uint8_t* w,const uint16_t* x,float* y,int N,int K) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int grp=blockIdx.x*4+warp,row=grp*8+g;
    if(row>=N)return;
    const float val=dot_m1_block32<kGgmlQ4_0>(w,x,K,grp,lane,g,k4);
    if(k4==0)y[row]=val;
}

template<uint32_t QT>
__global__ void ffn_down_m1_block32_kernel(const uint8_t* w,const uint16_t* x,float* y,int N,int K) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int grp=blockIdx.x*4+warp,row=grp*8+g;
    if(row>=N)return;
    const float val=dot_m1_block32<QT>(w,x,K,grp,lane,g,k4);
    if(k4==0)y[row]=val;
}

template<uint32_t QT>
__device__ __forceinline__ float fp16_gate_dot_m1(const uint8_t* W,const uint16_t* Xf16,int K,int grp8,int lane,int g,int k4) {
    if constexpr(QT==kGgmlQ6K)return dot_m1_q6k(W,Xf16,K,grp8,lane,g,k4);
    else if constexpr(ampere_block32_type(QT))return dot_m1_block32<QT>(W,Xf16,K,grp8,lane,g,k4);
    else return dot_m1_q45k<QT==kGgmlQ5K>(W,Xf16,K,grp8,lane,g,k4);
}

// Separate Gate/Up reductions previously walked the same X array
// twice. Keep both accumulators live; one X pair feeds both exact dots.
template<uint32_t Gate,uint32_t Up>
__device__ __forceinline__ float2 dot_m1_block32_pair(const uint8_t* wg,const uint8_t* wu,
    const uint16_t* x,int K,int grp,int lane,int g,int k4) {
    const int nb=K/256;
    const auto* gb=wg+static_cast<size_t>(grp)*nb*Block32Tile<Gate>::tile_bytes;
    const auto* ub=wu+static_cast<size_t>(grp)*nb*Block32Tile<Up>::tile_bytes;
    float ag=0,au=0;
    for(int kb=0;kb<nb;++kb) {
        const auto* gt=gb+static_cast<size_t>(kb)*Block32Tile<Gate>::tile_bytes;
        const auto* ut=ub+static_cast<size_t>(kb)*Block32Tile<Up>::tile_bytes;
#pragma unroll
        for(int sub=0;sub<8;++sub) {
            const auto dg=block32_scale<Gate>(gt,sub,g);
            const auto du=block32_scale<Up>(ut,sub,g);
#pragma unroll
            for(int h=0;h<2;++h) {
                const auto qg=block32_word<Gate>(gt,sub,h,lane),qu=block32_word<Up>(ut,sub,h,lane);
                const uint32_t g01=block32_half2_pair<Gate>(dg,qg,h,0),g23=block32_half2_pair<Gate>(dg,qg,h,2);
                const uint32_t u01=block32_half2_pair<Up>(du,qu,h,0),u23=block32_half2_pair<Up>(du,qu,h,2);
                const float2 g0=__half22float2(*reinterpret_cast<const __half2*>(&g01));
                const float2 g1=__half22float2(*reinterpret_cast<const __half2*>(&g23));
                const float2 u0=__half22float2(*reinterpret_cast<const __half2*>(&u01));
                const float2 u1=__half22float2(*reinterpret_cast<const __half2*>(&u23));
                const auto* a=x+kb*256+Block32Fragment::column(sub,h,k4,0);
                const float2 x0=__half22float2(__ldg(reinterpret_cast<const __half2*>(a)));
                const float2 x1=__half22float2(__ldg(reinterpret_cast<const __half2*>(a+8)));
                ag=fmaf(g0.x,x0.x,ag);ag=fmaf(g0.y,x0.y,ag);
                ag=fmaf(g1.x,x1.x,ag);ag=fmaf(g1.y,x1.y,ag);
                au=fmaf(u0.x,x0.x,au);au=fmaf(u0.y,x0.y,au);
                au=fmaf(u1.x,x1.x,au);au=fmaf(u1.y,x1.y,au);
            }
        }
    }
    ag+=__shfl_xor_sync(0xFFFFFFFFu,ag,1);ag+=__shfl_xor_sync(0xFFFFFFFFu,ag,2);
    au+=__shfl_xor_sync(0xFFFFFFFFu,au,1);au+=__shfl_xor_sync(0xFFFFFFFFu,au,2);
    return make_float2(ag,au);
}

template<uint32_t Gate,uint32_t Up,bool ShareX=false>
__global__ void __launch_bounds__(128,4) ffn_gu_silu_m1_q6mixed_kernel(
    const uint8_t* Wg,const uint8_t* Wu,const uint16_t* Xf16,
    uint16_t* out_f16,int8_t* out_i8,float* out_sc,int N,int K) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int grp8=blockIdx.x*4+warp,row=grp8*8+g;
    const bool valid=row<N;
    __shared__ __align__(16) float product[32];
    if(valid) {
        float a,b;
        if constexpr(ShareX) {
            const float2 both=dot_m1_block32_pair<Gate,Up>(Wg,Wu,Xf16,K,grp8,lane,g,k4);
            a=both.x;b=both.y;
        } else {
            a=fp16_gate_dot_m1<Gate>(Wg,Xf16,K,grp8,lane,g,k4);
            b=fp16_gate_dot_m1<Up>(Wu,Xf16,K,grp8,lane,g,k4);
        }
        if(k4==0)product[warp*8+g]=silu_f32(a)*b;
    }
    __syncthreads();
    if(warp==0) {
        const int col=blockIdx.x*32+lane;
        if(col<N) {
            const float v=product[lane];
            if(out_f16)out_f16[col]=__half_as_ushort(__float2half(v));
            else {
                const float maxv=warp_max32(fabsf(v));
                const float d=maxv>0.0f?maxv/127.0f:0.0f;
                const float inv=maxv>0.0f?127.0f/maxv:0.0f;
                int q=__float2int_rn(v*inv);q=q<-127?-127:q>127?127:q;
                out_i8[col]=static_cast<int8_t>(q);
                if(lane==0)out_sc[blockIdx.x]=d;
            }
        }
    }
}

// ============================================================================
// 5. M >= 2 Bank-Conflict-Free XOR Shared Memory + Zero-Shuffle Ampere MMA!
// ============================================================================

// Every projection spans H or I_nv, both checked multiples of 256 at init.
// The last M tile may be partial, but column pairs are always aligned and live.
template <int MT>
__device__ __forceinline__ void store_projection(
    const float (&acc)[MT][4], float* y, uint16_t* y16, int M, int N, int base) {
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 32 + MmaOutput::column(tid);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = base + MmaOutput::row(tid, mt, h);
            if (r >= M) continue;
            const size_t i = static_cast<size_t>(r) * N + col;
            const float a = acc[mt][h * 2], b = acc[mt][h * 2 + 1];
            if (y16) *reinterpret_cast<uint32_t*>(y16 + i) = pack_half2_u32(a, b);
            else     *reinterpret_cast<float2*>(y + i) = make_float2(a, b);
        }
    }
}

template <int MT>
__device__ __forceinline__ void store_silu_product(
    const float (&ag)[MT][4], const float (&au)[MT][4], float (&tile)[MT][16][32],
    uint16_t* out_f16, int8_t* out_i8, float* out_sc, int M, int N, int base) {
    const int tid = threadIdx.x;
    const int col = MmaOutput::column(tid);
    // launch_gu selects exactly one representation. Only IQ3 needs to
    // exchange values across the four warps for a 32-column reduction.
    if (!out_f16) __syncthreads(); // finish reading the aliased input tile
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = MmaOutput::row(tid, mt, h);
            if (base + row >= M) continue;
            const float a = silu_f32(ag[mt][h * 2]) * au[mt][h * 2];
            const float b = silu_f32(ag[mt][h * 2 + 1]) * au[mt][h * 2 + 1];
            if (out_f16) {
                const size_t i = static_cast<size_t>(base + row) * N + blockIdx.x * 32 + col;
                *reinterpret_cast<uint32_t*>(out_f16 + i) = pack_half2_u32(a, b);
            } else {
                float* pair = &tile[mt][row & 15][MmaOutput::shared_column(row, col)];
                *reinterpret_cast<float2*>(pair) = make_float2(a, b);
            }
        }
    }
    if (out_f16) return;

    // All MT fragments fit in the existing input union. One barrier makes
    // them visible together, including the last short prefill chunk.
    __syncthreads();
    const int lane = tid & 31;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = (tid >> 5) + it * 4;
            const int gm = base + mt * 16 + r;
            if (gm >= M) continue;
            const float v = tile[mt][r][MmaOutput::shared_column(r, lane)];
            const float amax = warp_max32(fabsf(v));
            const float d  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            out_i8[static_cast<size_t>(gm) * N + blockIdx.x * 32 + lane] = static_cast<int8_t>(q);
            if (lane == 0) out_sc[static_cast<size_t>(blockIdx.x) * M + gm] = d;
        }
    }
}

template <int MT,bool RowScales=false>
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
        if constexpr(RowScales) {
            const int mr=Iq3ScaleTileLayout::row_thread(tid),ib=Iq3ScaleTileLayout::block_thread(tid);
            const int at=Iq3ScaleTileLayout::shared_slot(ib,mr);
            s_dx[mt][at>>4][at&15]=(mr<m_rem)?Xs[Iq3ScaleTileLayout::global_index(m_base+mr,kb*8+ib,K>>5)]:0.0f;
        } else {
            const int ib = tid >> 4;
            const int mr = tid & 15;
            s_dx[mt][ib][mr] = (mr < m_rem) ? Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + mr)] : 0.0f;
        }
    }
}

template<bool RowScales>
__device__ __forceinline__ float iq3_scale_tile_value(const float (&tile)[8][16],int block,int row) {
    if constexpr(RowScales) {
        const int at=Iq3ScaleTileLayout::shared_slot(block,row);
        return tile[at>>4][at&15];
    } else return tile[block][row];
}

template <uint32_t QtGate, uint32_t QtUp, int MT,bool RowScales=false>
__global__ void __launch_bounds__(128, MT >= 3 ? 3 : 4)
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
        float out[MT][16][32];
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
        stage_x_i8_xor_mt<MT,RowScales>(sm.in.X, sm.in.dx, Xq, Xs, tid, M, m_tile_base, K, kb);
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
                    const float dx_lo=iq3_scale_tile_value<RowScales>(sm.in.dx[mt],ib,g);
                    const float dx_hi=iq3_scale_tile_value<RowScales>(sm.in.dx[mt],ib,g+8);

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
        if (kb + 1 < nb) __syncthreads();
    }

    store_silu_product(ag, au, sm.out, out_f16, out_i8, out_sc, M, N, m_tile_base);
}

// Keep the 16- and 64-row IQ3 paths within 48 and 96 registers per
// thread respectively on sm_86, including the paired output stores.
template <uint32_t QT, int MT,bool RowScales=false>
__global__ void __launch_bounds__(128, MT == 1 ? 10 : (MT >= 3 ? 5 : 6))
ffn_down_mma_iq3_xor_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y,
    uint16_t* __restrict__ Y_f16,
    int M, int N, int K) {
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
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytes = (QT == kGgmlIq3Xxs) ? 784ull : 880ull;
    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * kTileBytes) : nullptr;

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    for (int kb = 0; kb < nb; ++kb) {
        stage_x_i8_xor_mt<MT,RowScales>(s_X, s_dx, Xq, Xs, tid, M, m_tile_base, K, kb);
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
                    const float dx_lo=iq3_scale_tile_value<RowScales>(s_dx[mt],ib,g);
                    const float dx_hi=iq3_scale_tile_value<RowScales>(s_dx[mt],ib,g+8);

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

    store_projection(acc, Y, Y_f16, M, N, m_tile_base);
}

// Async dual-buffer activation staging for MT=1.
template<int MT>
__device__ __forceinline__ void stage_half_x_async(uint16_t (&x)[MT][16][256],
    const uint16_t* src, int tid, int M, int m_base, int K, int kb) {
    static_assert(MT == 1, "Do not double shared memory for MT=2/4");
#pragma unroll
    for (int i=0; i<4; ++i) {
        const AmpereStageAddress a(tid, i);
        const int bytes = a.live_bytes(M-m_base);
        const uint16_t* from = bytes
            ? src + static_cast<size_t>(m_base+a.row)*K + kb*256 + a.column*8
            : src;
        const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(&x[0][a.row][a.shared_column*8]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(dst), "l"(from), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait_half_x_async() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

// Q4_K / Q5_K Bank-Conflict-Free XOR Shared Memory + MT=1/2/4 FP16 MMA!
template<bool IsQ5K,int MT>
__device__ __forceinline__ void accumulate_q45_tile(const uint8_t* tile,const uint16_t (&s_X)[MT][16][256],float (&acc)[MT][4],int lane,int g,int k4) {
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
                        const auto b = mma_q45k<IsQ5K>(qw, hw, pl0, ds0, dm0);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b.x, b.y,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                    {
                        const int c8_0 = (j64 * 64 + 32 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const auto b = mma_q45k<IsQ5K>(qw, hw, pl1, ds1, dm1);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b.x, b.y,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                }
            }
}

template<int MT>
__device__ __forceinline__ void accumulate_q6_tile(const uint8_t* tile,const uint16_t (&s_X)[MT][16][256],float (&acc)[MT][4],int lane,int g,int k4) {
            const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
            const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
            uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
            const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
            const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

            auto mma_slice = [&](int c8_0, float ds, uint32_t qw, uint32_t hw, int lo_sh, int hi_sh) {
                const int c8_1 = c8_0 + 1;
                const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_sh, hi_sh);
                const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                const uint32_t b0 = pack_half2_u32(ds * q0, ds * q1);
                const uint32_t b1 = pack_half2_u32(ds * q2, ds * q3);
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
            };

#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                    const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                    const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];
                    const int base_k = n * 128 + h16 * 16;
                    mma_slice((base_k + 0)  >> 3, d * static_cast<float>(sc_p[n * 8 + 0 + h16]), qw0, hw, 0, 0);
                    mma_slice((base_k + 32) >> 3, d * static_cast<float>(sc_p[n * 8 + 2 + h16]), qw1, hw, 0, 2);
                    mma_slice((base_k + 64) >> 3, d * static_cast<float>(sc_p[n * 8 + 4 + h16]), qw0, hw, 4, 4);
                    mma_slice((base_k + 96) >> 3, d * static_cast<float>(sc_p[n * 8 + 6 + h16]), qw1, hw, 4, 6);
                }
            }
}

template<int MT,uint32_t QT>
__device__ __forceinline__ void accumulate_block32_tile(const uint8_t* tile,const uint16_t (&s_X)[MT][16][256],
                                                  float (&acc)[MT][4],int lane,int g,int k4) {
#pragma unroll
    for(int sub=0;sub<8;++sub) {
        const auto d=block32_scale<QT>(tile,sub,g);
#pragma unroll
        for(int half=0;half<2;++half) {
            const auto q=block32_word<QT>(tile,sub,half,lane);
            const uint32_t b0=block32_half2_pair<QT>(d,q,half,0),b1=block32_half2_pair<QT>(d,q,half,2);
            const int c0=Block32Fragment::c8(sub,half),c1=c0+1;
#pragma unroll
            for(int mt=0;mt<MT;++mt) {
                const uint32_t a0=*reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c0^g)<<3)+k4*2]);
                const uint32_t a1=*reinterpret_cast<const uint32_t*>(&s_X[mt][g+8][((c0^g)<<3)+k4*2]);
                const uint32_t a2=*reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c1^g)<<3)+k4*2]);
                const uint32_t a3=*reinterpret_cast<const uint32_t*>(&s_X[mt][g+8][((c1^g)<<3)+k4*2]);
                mma_m16n8k16_f16(acc[mt][0],acc[mt][1],acc[mt][2],acc[mt][3],
                    a0,a1,a2,a3,b0,b1,acc[mt][0],acc[mt][1],acc[mt][2],acc[mt][3]);
            }
        }
    }
}
template<int MT,bool AsyncStage=false,uint32_t QT=kGgmlQ8_0>
__global__ void __launch_bounds__(128,MT>=3?2:3) ffn_down_mma_block32_xor_kernel(
    const uint8_t* w,const uint16_t* x,float* y,uint16_t* y16,int M,int N,int K) {
    __shared__ __align__(16) uint16_t x_store[AsyncStage?2:1][MT][16][256];
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int base=blockIdx.y*16*MT,grp=blockIdx.x*4+warp,nb=K/256;
    const bool valid=grp*8<N;
    const auto* wb=valid?w+static_cast<size_t>(grp)*nb*Block32Tile<QT>::tile_bytes:nullptr;
    float acc[MT][4]{};
    if constexpr(AsyncStage) {
        if(nb)stage_half_x_async(x_store[0],x,tid,M,base,K,0);
    }
    for(int kb=0;kb<nb;++kb) {
        const AmperePingPong stage(kb,nb);
        auto& xs=x_store[AsyncStage?stage.current:0];
        if constexpr(AsyncStage) {
            wait_half_x_async();
            if(stage.has_next)stage_half_x_async(x_store[stage.next],x,tid,M,base,K,kb+1);
        } else {
#pragma unroll
            for(int mt=0;mt<MT;++mt) {
                const int mb=base+mt*16;
#pragma unroll
                for(int it=0;it<4;++it) {
                    const int idx=tid+it*128,r=idx>>5,c8=idx&31;
                    uint4 v={0u,0u,0u,0u};
                    if(mb+r<M)v=*reinterpret_cast<const uint4*>(x+static_cast<size_t>(mb+r)*K+kb*256+c8*8);
                    *reinterpret_cast<uint4*>(&xs[mt][r][(c8^(r&7))*8])=v;
                }
            }
            __syncthreads();
        }
        if(valid)accumulate_block32_tile<MT,QT>(wb+static_cast<size_t>(kb)*Block32Tile<QT>::tile_bytes,xs,acc,lane,g,k4);
        if constexpr(!AsyncStage) {if(kb+1<nb)__syncthreads();}
    }
    store_projection(acc,y,y16,M,N,base);
}

template <bool IsQ5K, int MT, bool AsyncStage = false>
__global__ void __launch_bounds__(128, MT >= 3 ? 2 : 3)
ffn_down_mma_q45k_xor_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    uint16_t* __restrict__ Y_f16,
    int M, int N, int K) {
    __shared__ __align__(16) uint16_t x_store[AsyncStage ? 2 : 1][MT][16][256];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytes = IsQ5K ? 1408ull : 1152ull;
    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * kTileBytes) : nullptr;

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    if constexpr (AsyncStage) {
        if (nb > 0) stage_half_x_async(x_store[0], Xf16, tid, M, m_tile_base, K, 0);
    }
    for (int kb = 0; kb < nb; ++kb) {
        const AmperePingPong stage(kb, nb);
        auto& s_X = x_store[AsyncStage ? stage.current : 0];
        if constexpr (AsyncStage) {
            // Wait + CTA barrier before recycling the previous K tile.
            wait_half_x_async();
            if (stage.has_next)
                stage_half_x_async(x_store[stage.next], Xf16, tid, M, m_tile_base, K, kb+1);
        } else {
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
        }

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
                        const auto b = mma_q45k<IsQ5K>(qw, hw, pl0, ds0, dm0);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b.x, b.y,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                    {
                        const int c8_0 = (j64 * 64 + 32 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const auto b = mma_q45k<IsQ5K>(qw, hw, pl1, ds1, dm1);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                             a0, a1, a2, a3, b.x, b.y,
                                             acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                        }
                    }
                }
            }
        }
        if constexpr (!AsyncStage) { if (kb + 1 < nb) __syncthreads(); }
    }

    store_projection(acc, Y, Y_f16, M, N, m_tile_base);
}

// Q6_K Bank-Conflict-Free XOR Shared Memory + MT=1/2/4 Ampere FP16 MMA!
// Replaces scalar ffn_gemm_q6k_raw_kernel for 25-50x faster M=16..64 Q6_K ffn_down on RTX 3060!
// MT=1 can fit five blocks per SM on SM86. Bound the extra unpack temporaries.
template <int MT, bool AsyncStage = false>
__global__ void __launch_bounds__(128, MT == 1 ? 5 : (MT >= 4 ? 2 : 3))
ffn_down_mma_q6k_xor_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ Y,
    uint16_t* __restrict__ Y_f16,
    int M, int N, int K) {
    __shared__ __align__(16) uint16_t x_store[AsyncStage ? 2 : 1][MT][16][256];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < N);
    const int nb          = K >> 8;

    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * 1680ull) : nullptr;

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    if constexpr (AsyncStage) {
        if (nb > 0) stage_half_x_async(x_store[0], Xf16, tid, M, m_tile_base, K, 0);
    }
    for (int kb = 0; kb < nb; ++kb) {
        const AmperePingPong stage(kb, nb);
        auto& s_X = x_store[AsyncStage ? stage.current : 0];
        if constexpr (AsyncStage) {
            // Wait + CTA barrier before recycling the previous K tile.
            wait_half_x_async();
            if (stage.has_next)
                stage_half_x_async(x_store[stage.next], Xf16, tid, M, m_tile_base, K, kb+1);
        } else {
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
        }

        if (valid) {
            const uint8_t* tile = w_base + static_cast<size_t>(kb) * 1680ull;
            const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
            const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
            uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
            const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
            const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

            auto mma_slice = [&](int c8_0, float ds, uint32_t qw, uint32_t hw, int lo_sh, int hi_sh) {
                const int c8_1 = c8_0 + 1;
                const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_sh, hi_sh);
                const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                const uint32_t b0 = pack_half2_u32(ds * q0, ds * q1);
                const uint32_t b1 = pack_half2_u32(ds * q2, ds * q3);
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
            };

#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                    const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                    const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];
                    const int base_k = n * 128 + h16 * 16;
                    mma_slice((base_k + 0)  >> 3, d * static_cast<float>(sc_p[n * 8 + 0 + h16]), qw0, hw, 0, 0);
                    mma_slice((base_k + 32) >> 3, d * static_cast<float>(sc_p[n * 8 + 2 + h16]), qw1, hw, 0, 2);
                    mma_slice((base_k + 64) >> 3, d * static_cast<float>(sc_p[n * 8 + 4 + h16]), qw0, hw, 4, 4);
                    mma_slice((base_k + 96) >> 3, d * static_cast<float>(sc_p[n * 8 + 6 + h16]), qw1, hw, 4, 6);
                }
            }
        }
        if constexpr (!AsyncStage) { if (kb + 1 < nb) __syncthreads(); }
    }

    store_projection(acc, Y, Y_f16, M, N, m_tile_base);
}

// ============================================================================
// 70/30 Vocab-Parallel 202K Q6_K LM-Head Argmax Kernels (Pillar 2C, KL = 0)
// ============================================================================

__device__ __forceinline__ bool lm_argmax_is_better(float cv, int32_t ci, float bv, int32_t bi) {
    return (cv > bv) || (cv == bv && ci < bi);
}

// M == 1 Q6_K LM-Head fused block argmax (32 vocab rows/block -> 1 (val, idx) pair/block, 0 B spills).
__global__ void __launch_bounds__(128, 7)
lm_head_m1_q6k_argmax_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int V_nv, int K, float out_mult) {
    __shared__ float   s_v[32];
    __shared__ int32_t s_i[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int grp8 = blockIdx.x * 4 + warp;
    const int row  = grp8 * 8 + g;
    const int nb   = K >> 8;

    float acc = 0.0f;
    if (row < V_nv) {
        const uint8_t* w_base = W + static_cast<size_t>(grp8) * nb * 1680ull;
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* tile = w_base + static_cast<size_t>(kb) * 1680ull;
            const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
            const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
            uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
            const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
            const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                    const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                    const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];

                    const float ds1 = d * static_cast<float>(sc_p[n * 8 + 0 + h16]);
                    const float ds2 = d * static_cast<float>(sc_p[n * 8 + 2 + h16]);
                    const float ds3 = d * static_cast<float>(sc_p[n * 8 + 4 + h16]);
                    const float ds4 = d * static_cast<float>(sc_p[n * 8 + 6 + h16]);

                    const int k0 = kb * 256 + n * 128 + h16 * 16;
                    const int o0 = k4 * 2;
                    const int o1 = o0 + 8;

                    auto accum4 = [&](int base_k, float ds, uint32_t qw, int lo_shift, int hi_shift) {
                        const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_shift, hi_shift);
                        const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                        const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                        const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                        const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                        const float2 x01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o0])));
                        const float2 x23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&Xf16[base_k + o1])));
                        const float x0 = x01.x, x1 = x01.y, x2 = x23.x, x3 = x23.y;
                        acc = fmaf(ds * q0, x0, acc);
                        acc = fmaf(ds * q1, x1, acc);
                        acc = fmaf(ds * q2, x2, acc);
                        acc = fmaf(ds * q3, x3, acc);
                    };
                    accum4(k0 + 0,  ds1, qw0, 0, 0);
                    accum4(k0 + 32, ds2, qw1, 0, 2);
                    accum4(k0 + 64, ds3, qw0, 4, 4);
                    accum4(k0 + 96, ds4, qw1, 4, 6);
                }
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k4 == 0) {
        s_v[warp * 8 + g] = (row < V_nv) ? (acc * out_mult) : -INFINITY;
        s_i[warp * 8 + g] = (row < V_nv) ? row : -1;
    }
    __syncthreads();
    if (warp == 0) {
        float   bv = s_v[lane];
        int32_t bi = s_i[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (lm_argmax_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_idx[blockIdx.x] = bi;
        }
    }
}

// M >= 2 Q6_K LM-Head Ampere FP16 MMA + fused 32-vocab-row block argmax (0 extra SMEM, 0 B spills).
__global__ void __launch_bounds__(128, 5)
lm_head_mma_q6k_argmax_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Xf16,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M, int V_nv, int K, int n_tiles, float out_mult) {
    __shared__ __align__(16) union {
        uint16_t s_X[16][256];
        struct {
            float   v[16][4];
            int32_t i[16][4];
        } red;
    } smem;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int m_tile_base = blockIdx.y * 16;
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < V_nv);
    const int nb          = K >> 8;

    const uint8_t* w_base = valid ? (W + static_cast<size_t>(grp8) * nb * 1680ull) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < nb; ++kb) {
        const int k_base = kb * 256;
        const int m_rem  = (M > m_tile_base) ? ((M - m_tile_base < 16) ? (M - m_tile_base) : 16) : 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int r   = idx >> 5;
            const int c8  = idx & 31;
            uint4 v = {0u, 0u, 0u, 0u};
            if (r < m_rem) {
                v = *reinterpret_cast<const uint4*>(Xf16 + static_cast<size_t>(m_tile_base + r) * K + k_base + (c8 << 3));
            }
            *reinterpret_cast<uint4*>(&smem.s_X[r][(c8 ^ (r & 7)) << 3]) = v;
        }
        __syncthreads();

        if (valid) {
            const uint8_t* tile = w_base + static_cast<size_t>(kb) * 1680ull;
            const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[g]));
            const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 16);
            uint32_t sc_u[4] = {sc_arr[g], sc_arr[8 + g], sc_arr[16 + g], sc_arr[24 + g]};
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(sc_u);
            const uint32_t* ql_arr = reinterpret_cast<const uint32_t*>(tile + 144);
            const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 1168);

            auto mma_slice = [&](int c8_0, float ds, uint32_t qw, uint32_t hw, int lo_sh, int hi_sh) {
                const int c8_1 = c8_0 + 1;
                const auto codes = strata::glimmer::unpack_q6k_bytes(qw, hw, lo_sh, hi_sh);
                const float q0 = static_cast<float>(static_cast<int8_t>(codes >> 0));
                const float q1 = static_cast<float>(static_cast<int8_t>(codes >> 8));
                const float q2 = static_cast<float>(static_cast<int8_t>(codes >> 16));
                const float q3 = static_cast<float>(static_cast<int8_t>(codes >> 24));
                const uint32_t b0 = pack_half2_u32(ds * q0, ds * q1);
                const uint32_t b1 = pack_half2_u32(ds * q2, ds * q3);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.s_X[g][((c8_0 ^ g) << 3) + k4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.s_X[g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.s_X[g][((c8_1 ^ g) << 3) + k4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.s_X[g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                                 a0, a1, a2, a3, b0, b1,
                                 acc[0], acc[1], acc[2], acc[3]);
            };

#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qw0 = ql_arr[(n * 4 + 0 * 2 + h16) * 32 + lane];
                    const uint32_t qw1 = ql_arr[(n * 4 + 1 * 2 + h16) * 32 + lane];
                    const uint32_t hw  = qh_arr[(n * 2 + h16) * 32 + lane];
                    const int base_k = n * 128 + h16 * 16;
                    mma_slice((base_k + 0)  >> 3, d * static_cast<float>(sc_p[n * 8 + 0 + h16]), qw0, hw, 0, 0);
                    mma_slice((base_k + 32) >> 3, d * static_cast<float>(sc_p[n * 8 + 2 + h16]), qw1, hw, 0, 2);
                    mma_slice((base_k + 64) >> 3, d * static_cast<float>(sc_p[n * 8 + 4 + h16]), qw0, hw, 4, 4);
                    mma_slice((base_k + 96) >> 3, d * static_cast<float>(sc_p[n * 8 + 6 + h16]), qw1, hw, 4, 6);
                }
            }
        }
        __syncthreads();
    }

    // Reduce 8 vocab columns per warp for row g (acc[0..1]) and row g+8 (acc[2..3])
    const int col0 = blockIdx.x * 32 + MmaOutput::column(tid);
    const bool c0_ok = (col0 < V_nv);
    const bool c1_ok = (col0 + 1 < V_nv);

    float   v0 = c0_ok ? (acc[0] * out_mult) : -INFINITY;
    int32_t i0 = c0_ok ? col0 : -1;
    const float v0b = c1_ok ? (acc[1] * out_mult) : -INFINITY;
    if (c1_ok && lm_argmax_is_better(v0b, col0 + 1, v0, i0)) { v0 = v0b; i0 = col0 + 1; }

    float   v1 = c0_ok ? (acc[2] * out_mult) : -INFINITY;
    int32_t i1 = c0_ok ? col0 : -1;
    const float v1b = c1_ok ? (acc[3] * out_mult) : -INFINITY;
    if (c1_ok && lm_argmax_is_better(v1b, col0 + 1, v1, i1)) { v1 = v1b; i1 = col0 + 1; }

#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        const float   ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
        if (lm_argmax_is_better(ov0, oi0, v0, i0)) { v0 = ov0; i0 = oi0; }
        const float   ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        if (lm_argmax_is_better(ov1, oi1, v1, i1)) { v1 = ov1; i1 = oi1; }
    }
    if (k4 == 0) {
        smem.red.v[g][warp]     = v0;
        smem.red.i[g][warp]     = i0;
        smem.red.v[g + 8][warp] = v1;
        smem.red.i[g + 8][warp] = i1;
    }
    __syncthreads();
    if (tid < 16) {
        const int r = m_tile_base + tid;
        if (r < M) {
            float   bv = smem.red.v[tid][0];
            int32_t bi = smem.red.i[tid][0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float   cv = smem.red.v[tid][w];
                const int32_t ci = smem.red.i[tid][w];
                if (lm_argmax_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
            }
            const size_t out_off = static_cast<size_t>(r) * n_tiles + blockIdx.x;
            part_val[out_off] = bv;
            part_idx[out_off] = bi;
        }
    }
}

// Final single-block-per-row reduction across all n_tiles (= V_nv / 32) -> LmHeadArgmaxPair[M] (8 B/row D2H).
__global__ void __launch_bounds__(256)
lm_head_reduce_argmax_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int n_tiles,
    int32_t v_offset,
    LmHeadArgmaxPair* __restrict__ out) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float*   rv = part_val + static_cast<size_t>(m) * n_tiles;
    const int32_t* ri = part_idx + static_cast<size_t>(m) * n_tiles;

    float   bv = -INFINITY;
    int32_t bi = -1;
    for (int t = tid; t < n_tiles; t += 256) {
        const float   cv = rv[t];
        const int32_t ci = ri[t];
        if (lm_argmax_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (lm_argmax_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? s_v[lane] : -INFINITY;
        bi = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (lm_argmax_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            out[m].val = bv;
            out[m].idx = (bi >= 0) ? (bi + v_offset) : v_offset;
        }
    }
}

// Fused Q4_K / Q5_K Gate + Up + SiLU with Bank-Conflict-Free XOR SMEM + MT=1/2/4 FP16 MMA!
// Single X staging shared by Gate and Up, zero d_g_f32/d_u_f32 global writes across all Q4_K/Q5_K combos!
// The 32-row Q4/Q5 pair needs a five-block target to stay at 96 registers.
// Applying that bound to Q5/Q5 instead spills both loads and stores on SM86.
template <bool GateQ5, bool UpQ5, int MT, bool AsyncStage = false>
__global__ void __launch_bounds__(128, MT >= 3 ? 2 : (MT == 2 && !GateQ5 && UpQ5 ? 5 : 4))
ffn_gu_silu_mma_q45k_xor_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ Xf16,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int M, int N, int K) {
    __shared__ __align__(16) union {
        uint16_t X[AsyncStage ? 2 : 1][MT][16][256];
        float out[MT][16][32];
    } sm;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int k4   = lane & 3;

    const int m_tile_base = blockIdx.y * (16 * MT);
    const int grp8        = blockIdx.x * 4 + warp;
    const bool valid      = (grp8 * 8 < N);
    const int nb          = K >> 8;

    constexpr size_t kTileBytesG = GateQ5 ? 1408ull : 1152ull;
    constexpr size_t kTileBytesU = UpQ5   ? 1408ull : 1152ull;
    const uint8_t* wg_base = valid ? (Wg + static_cast<size_t>(grp8) * nb * kTileBytesG) : nullptr;
    const uint8_t* wu_base = valid ? (Wu + static_cast<size_t>(grp8) * nb * kTileBytesU) : nullptr;

    float ag[MT][4], au[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        ag[mt][0] = ag[mt][1] = ag[mt][2] = ag[mt][3] = 0.0f;
        au[mt][0] = au[mt][1] = au[mt][2] = au[mt][3] = 0.0f;
    }

    if constexpr (AsyncStage) {
        if (nb > 0) stage_half_x_async(sm.X[0], Xf16, tid, M, m_tile_base, K, 0);
    }
    for (int kb = 0; kb < nb; ++kb) {
        const AmperePingPong stage(kb, nb);
        auto& s_X = sm.X[AsyncStage ? stage.current : 0];
        if constexpr (AsyncStage) {
            // Wait + CTA barrier before recycling the previous K tile.
            wait_half_x_async();
            if (stage.has_next)
                stage_half_x_async(sm.X[stage.next], Xf16, tid, M, m_tile_base, K, kb+1);
        } else {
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
        }

        if (valid) {
            const uint8_t* tg = wg_base + static_cast<size_t>(kb) * kTileBytesG;
            const uint8_t* tu = wu_base + static_cast<size_t>(kb) * kTileBytesU;
            const uint32_t dmg_u = reinterpret_cast<const uint32_t*>(tg)[g];
            const uint32_t dmu_u = reinterpret_cast<const uint32_t*>(tu)[g];
            const __half2  dmg_h = *reinterpret_cast<const __half2*>(&dmg_u);
            const __half2  dmu_h = *reinterpret_cast<const __half2*>(&dmu_u);
            const float dg = __half2float(__low2half(dmg_h)), dming = __half2float(__high2half(dmg_h));
            const float du = __half2float(__low2half(dmu_h)), dminu = __half2float(__high2half(dmu_h));

            const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tg + 32);
            const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tu + 32);
            uint32_t scg_u[3] = {scg_arr[g], scg_arr[8 + g], scg_arr[16 + g]};
            uint32_t scu_u[3] = {scu_arr[g], scu_arr[8 + g], scu_arr[16 + g]};
            const uint8_t* scg_p = reinterpret_cast<const uint8_t*>(scg_u);
            const uint8_t* scu_p = reinterpret_cast<const uint8_t*>(scu_u);
            const uint32_t* qsg_arr = reinterpret_cast<const uint32_t*>(tg + 128);
            const uint32_t* qsu_arr = reinterpret_cast<const uint32_t*>(tu + 128);
            uint32_t qhg0 = 0u, qhg1 = 0u, qhu0 = 0u, qhu1 = 0u;
            if constexpr (GateQ5) {
                const uint32_t* qhg_arr = reinterpret_cast<const uint32_t*>(tg + 1152);
                qhg0 = qhg_arr[lane];
                qhg1 = qhg_arr[32 + lane];
            }
            if constexpr (UpQ5) {
                const uint32_t* qhu_arr = reinterpret_cast<const uint32_t*>(tu + 1152);
                qhu0 = qhu_arr[lane];
                qhu1 = qhu_arr[32 + lane];
            }

#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
                get_scale_min_k4_dev(2 * j64, scg_p, scg0, mg0);
                get_scale_min_k4_dev(2 * j64 + 1, scg_p, scg1, mg1);
                get_scale_min_k4_dev(2 * j64, scu_p, scu0, mu0);
                get_scale_min_k4_dev(2 * j64 + 1, scu_p, scu1, mu1);
                const float dsg0 = dg * scg0, dmg0 = dming * mg0, dsg1 = dg * scg1, dmg1 = dming * mg1;
                const float dsu0 = du * scu0, dmu0 = dminu * mu0, dsu1 = du * scu1, dmu1 = dminu * mu1;
                const int pl0 = 2 * j64;
                const int pl1 = 2 * j64 + 1;

#pragma unroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint32_t qwg = qsg_arr[j64 * 64 + h16 * 32 + lane];
                    const uint32_t qwu = qsu_arr[j64 * 64 + h16 * 32 + lane];
                    const uint32_t hwg = GateQ5 ? (h16 == 0 ? qhg0 : qhg1) : 0u;
                    const uint32_t hwu = UpQ5   ? (h16 == 0 ? qhu0 : qhu1) : 0u;
                    {
                        const int c8_0 = (j64 * 64 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const auto bg = mma_q45k<GateQ5>(qwg, hwg, pl0, dsg0, dmg0);
                        const auto bu = mma_q45k<UpQ5>(qwu, hwu, pl0, dsu0, dmu0);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(ag[mt][0], ag[mt][1], ag[mt][2], ag[mt][3], a0, a1, a2, a3, bg.x, bg.y, ag[mt][0], ag[mt][1], ag[mt][2], ag[mt][3]);
                            mma_m16n8k16_f16(au[mt][0], au[mt][1], au[mt][2], au[mt][3], a0, a1, a2, a3, bu.x, bu.y, au[mt][0], au[mt][1], au[mt][2], au[mt][3]);
                        }
                    }
                    {
                        const int c8_0 = (j64 * 64 + 32 + h16 * 16) >> 3;
                        const int c8_1 = c8_0 + 1;
                        const auto bg = mma_q45k<GateQ5>(qwg, hwg, pl1, dsg1, dmg1);
                        const auto bu = mma_q45k<UpQ5>(qwu, hwu, pl1, dsu1, dmu1);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_0 ^ g) << 3) + k4 * 2]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g][((c8_1 ^ g) << 3) + k4 * 2]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[mt][g + 8][((c8_1 ^ g) << 3) + k4 * 2]);
                            mma_m16n8k16_f16(ag[mt][0], ag[mt][1], ag[mt][2], ag[mt][3], a0, a1, a2, a3, bg.x, bg.y, ag[mt][0], ag[mt][1], ag[mt][2], ag[mt][3]);
                            mma_m16n8k16_f16(au[mt][0], au[mt][1], au[mt][2], au[mt][3], a0, a1, a2, a3, bu.x, bu.y, au[mt][0], au[mt][1], au[mt][2], au[mt][3]);
                        }
                    }
                }
            }
        }
        if constexpr (!AsyncStage) { if (kb + 1 < nb) __syncthreads(); }
    }

    store_silu_product(ag, au, sm.out, out_f16, out_i8, out_sc, M, N, m_tile_base);
}

template<uint32_t QT,int MT>
__device__ __forceinline__ void accumulate_fp16_gate_tile(const uint8_t* tile,const uint16_t (&x)[MT][16][256],float (&acc)[MT][4],int lane,int g,int k4) {
    if constexpr(QT==kGgmlQ6K)accumulate_q6_tile<MT>(tile,x,acc,lane,g,k4);
    else if constexpr(ampere_block32_type(QT))accumulate_block32_tile<MT,QT>(tile,x,acc,lane,g,k4);
    else accumulate_q45_tile<QT==kGgmlQ5K,MT>(tile,x,acc,lane,g,k4);
}

// Host constexpr wire geometry is folded before the device instantiation;
// CUDA need not call host-only block_geometry (no relaxed-constexpr flag).
constexpr size_t kFp16TileQ4=8*raw_block_bytes(kGgmlQ4K);
constexpr size_t kFp16TileQ5=8*raw_block_bytes(kGgmlQ5K);
constexpr size_t kFp16TileQ6=8*raw_block_bytes(kGgmlQ6K);
template<uint32_t QT> constexpr size_t kFp16Tile=ampere_block32_type(QT)?Block32Tile<QT>::tile_bytes:
    QT==kGgmlQ6K?kFp16TileQ6:QT==kGgmlQ5K?kFp16TileQ5:kFp16TileQ4;
static_assert(kFp16TileQ4==1152 && kFp16TileQ5==1408 && kFp16TileQ6==1680);
// Q6-involving Gate/Up uses one activation staging tile but retains each
// format's original MMA accumulation order and unchanged SiLU epilogue.
// MMA Gate/Up both use the same four shared activation fragment words.
// Fetch each once and issue the independent MMA accumulators without
// changing the order of K slices or the output epilogue for either dot.
template<uint32_t Gate,uint32_t Up,int MT>
__device__ __forceinline__ void accumulate_block32_pair(const uint8_t* gt,const uint8_t* ut,
    const uint16_t (&xs)[MT][16][256],float (&ag)[MT][4],float (&au)[MT][4],int lane,int g,int k4) {
#pragma unroll
    for(int sub=0;sub<8;++sub) {
        const auto dg=block32_scale<Gate>(gt,sub,g);
            const auto du=block32_scale<Up>(ut,sub,g);
#pragma unroll
        for(int h=0;h<2;++h) {
            const auto qg=block32_word<Gate>(gt,sub,h,lane),qu=block32_word<Up>(ut,sub,h,lane);
            const uint32_t g0=block32_half2_pair<Gate>(dg,qg,h,0),g1=block32_half2_pair<Gate>(dg,qg,h,2);
            const uint32_t u0=block32_half2_pair<Up>(du,qu,h,0),u1=block32_half2_pair<Up>(du,qu,h,2);
            const int c0=Block32Fragment::c8(sub,h),c1=c0+1;
#pragma unroll
            for(int mt=0;mt<MT;++mt) {
                const uint32_t a0=*reinterpret_cast<const uint32_t*>(&xs[mt][g][((c0^g)<<3)+k4*2]);
                const uint32_t a1=*reinterpret_cast<const uint32_t*>(&xs[mt][g+8][((c0^g)<<3)+k4*2]);
                const uint32_t a2=*reinterpret_cast<const uint32_t*>(&xs[mt][g][((c1^g)<<3)+k4*2]);
                const uint32_t a3=*reinterpret_cast<const uint32_t*>(&xs[mt][g+8][((c1^g)<<3)+k4*2]);
                mma_m16n8k16_f16(ag[mt][0],ag[mt][1],ag[mt][2],ag[mt][3],
                    a0,a1,a2,a3,g0,g1,ag[mt][0],ag[mt][1],ag[mt][2],ag[mt][3]);
                mma_m16n8k16_f16(au[mt][0],au[mt][1],au[mt][2],au[mt][3],
                    a0,a1,a2,a3,u0,u1,au[mt][0],au[mt][1],au[mt][2],au[mt][3]);
            }
        }
    }
}

template<uint32_t Gate,uint32_t Up,int MT,bool AsyncStage=false,bool ShareX=false>
__global__ void __launch_bounds__(128,MT>=4?2:3) ffn_gu_silu_mma_q6mixed_xor_kernel(
    const uint8_t* Wg,const uint8_t* Wu,const uint16_t* Xf16,
    uint16_t* out_f16,int8_t* out_i8,float* out_sc,int M,int N,int K) {
    __shared__ __align__(16) union {
        uint16_t X[AsyncStage?2:1][MT][16][256];
        float out[MT][16][32];
    } sm;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int m_tile_base=blockIdx.y*16*MT,grp8=blockIdx.x*4+warp;
    const bool valid=grp8*8<N;
    const int nb=K>>8;
    constexpr size_t tile_g=kFp16Tile<Gate>;
    constexpr size_t tile_u=kFp16Tile<Up>;
    const uint8_t* wg=valid?Wg+static_cast<size_t>(grp8)*nb*tile_g:nullptr;
    const uint8_t* wu=valid?Wu+static_cast<size_t>(grp8)*nb*tile_u:nullptr;
    float ag[MT][4]{},au[MT][4]{};
    if constexpr (AsyncStage) {
        if (nb > 0) stage_half_x_async(sm.X[0], Xf16, tid, M, m_tile_base, K, 0);
    }
    for (int kb = 0; kb < nb; ++kb) {
        const AmperePingPong stage(kb, nb);
        auto& s_X = sm.X[AsyncStage ? stage.current : 0];
        if constexpr (AsyncStage) {
            // Wait + CTA barrier before recycling the previous K tile.
            wait_half_x_async();
            if (stage.has_next)
                stage_half_x_async(sm.X[stage.next], Xf16, tid, M, m_tile_base, K, kb+1);
        } else {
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
        }

        if(valid) {
            if constexpr(ShareX)
                accumulate_block32_pair<Gate,Up,MT>(wg+static_cast<size_t>(kb)*tile_g,
                    wu+static_cast<size_t>(kb)*tile_u,s_X,ag,au,lane,g,k4);
            else {
                accumulate_fp16_gate_tile<Gate,MT>(wg+static_cast<size_t>(kb)*tile_g,s_X,ag,lane,g,k4);
                accumulate_fp16_gate_tile<Up,MT>(wu+static_cast<size_t>(kb)*tile_u,s_X,au,lane,g,k4);
            }
        }
        if constexpr(!AsyncStage){if(kb+1<nb)__syncthreads();}
    }
    store_silu_product(ag,au,sm.out,out_f16,out_i8,out_sc,M,N,m_tile_base);
}

// MT=4 uses eight warps, four per projection. This preserves a single
// 64-row X stage and avoids 255-register spill pressure when both long
// accumulator sets live in one thread. The epilogue reuses the X union.
template<uint32_t Gate,uint32_t Up,int MT=4>
__global__ void __launch_bounds__(256,2) ffn_gu_silu_mma_q6mixed_pair_warp_kernel(
    const uint8_t* Wg,const uint8_t* Wu,const uint16_t* Xf16,
    uint16_t* out_f16,int8_t* out_i8,float* out_sc,int M,int N,int K) {
    __shared__ __align__(16) union {
        uint16_t X[MT][16][256];
        float product[2][MT][16][32];
    } sm;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,k4=lane&3;
    const int proj=warp>>2,local_tid=tid&127;
    const int m_tile_base=blockIdx.y*16*MT,grp8=blockIdx.x*4+(warp&3);
    const bool valid=grp8*8<N;
    const int nb=K>>8;
    constexpr size_t tile_g=kFp16Tile<Gate>;
    constexpr size_t tile_u=kFp16Tile<Up>;
    const uint8_t* w=valid?(proj?Wu+static_cast<size_t>(grp8)*nb*tile_u:Wg+static_cast<size_t>(grp8)*nb*tile_g):nullptr;
    float acc[MT][4]{};
    for(int kb=0;kb<nb;++kb) {
#pragma unroll
        for(int mt=0;mt<MT;++mt) {
            const int mbase=m_tile_base+mt*16;
#pragma unroll
            for(int it=0;it<2;++it) {
                const int idx=tid+it*256,r=idx>>5,c8=idx&31;
                uint4 v={0u,0u,0u,0u};
                if(mbase+r<M)v=*reinterpret_cast<const uint4*>(Xf16+static_cast<size_t>(mbase+r)*K+kb*256+c8*8);
                *reinterpret_cast<uint4*>(&sm.X[mt][r][(c8^(r&7))<<3])=v;
            }
        }
        __syncthreads();
        if(valid) {
            if(proj)accumulate_fp16_gate_tile<Up,MT>(w+static_cast<size_t>(kb)*tile_u,sm.X,acc,lane,g,k4);
            else accumulate_fp16_gate_tile<Gate,MT>(w+static_cast<size_t>(kb)*tile_g,sm.X,acc,lane,g,k4);
        }
        if(kb+1<nb)__syncthreads();
    }
    __syncthreads(); // all activation reads precede union reuse
    const int col=MmaOutput::column(local_tid);
#pragma unroll
    for(int mt=0;mt<MT;++mt) {
#pragma unroll
        for(int half=0;half<2;++half) {
            const int row=MmaOutput::row(local_tid,mt,half)&15;
            if(m_tile_base+mt*16+row<M) {
                // Straight column order; 2 consecutive FP32 outputs per lane.
                *reinterpret_cast<float2*>(&sm.product[proj][mt][row][col])=make_float2(acc[mt][half*2],acc[mt][half*2+1]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for(int mt=0;mt<MT;++mt) {
#pragma unroll
        for(int it=0;it<2;++it) {
            const int r=warp+it*8,gm=m_tile_base+mt*16+r;
            if(gm>=M)continue;
            const float v=silu_f32(sm.product[0][mt][r][lane])*sm.product[1][mt][r][lane];
            const size_t at=static_cast<size_t>(gm)*N+blockIdx.x*32+lane;
            if(out_f16)out_f16[at]=__half_as_ushort(__float2half(v));
            else {
                const float maxv=warp_max32(fabsf(v));
                const float d=maxv>0.0f?maxv/127.0f:0.0f;
                const float inv=maxv>0.0f?127.0f/maxv:0.0f;
                int q=__float2int_rn(v*inv);q=q<-127?-127:q>127?127:q;
                out_i8[at]=static_cast<int8_t>(q);
                if(lane==0)out_sc[static_cast<size_t>(blockIdx.x)*M+gm]=d;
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
    struct ReplayGraph {
        cudaGraphExec_t exec{nullptr};
        I8ReplayShape shape{};
        AmpereExecutionReceipt receipt{};
        void clear() noexcept {
            if(exec)(void)cudaGraphExecDestroy(exec);
            *this=ReplayGraph{};
        }
    };
    struct LayerDev {
        ffn_plan::LocalFfn plan{};
        uint8_t* d_gate{nullptr};
        uint8_t* d_up{nullptr};
        uint8_t* d_down{nullptr};
        RelayOwnerSlot gate_owner{},up_owner{},down_owner{};
        bool     uploaded{false};
        ReplayGraph graph[2]; // primary requested rows, optional M=1

    };

    int      device_index{0};
    uint32_t num_layers{0};
    int32_t  H{0};
    int32_t  I_nv{0};
    int32_t  max_batch{64};
    bool     preserve_legacy_tail{false};
    bool     use_fp16_d2h{false};
    bool     initialized{false};
    ExecutionFaultLatch execution_fault;
    bool     fuse_mixed_m1{false};
    bool     fuse_q6_gu{false};
    bool     cp_async_mt1{false};
    bool     compact_scratch{false};
    bool     collect_receipts{false};
    bool     lm_upload_pipe{false};
    bool     layer_upload_pipe{false};
    bool     early_input_relay{false};
    bool     native_row_scales{false};
    bool     dual_shape_graph{false};
    bool     tail48{false};
    bool     q8_ffn{false};
    bool     q4_0_ffn{false};
    bool     iq4_nl_ffn{false},q4_1_ffn{false};
    bool     block32_m1_share{false},block32_mma_share{false};

    double   repack_ms{0.0};

    cudaStream_t stream_h2d{nullptr};
    cudaStream_t stream_comp{nullptr};
    cudaStream_t stream_d2h{nullptr};
    cudaEvent_t  ev_h2d_done[2]{nullptr, nullptr};
    cudaEvent_t  ev_comp_done[2]{nullptr, nullptr};
    cudaEvent_t  ev_gu_done[2]{nullptr,nullptr};
    cudaEvent_t  ev_d2h_done[2]{nullptr, nullptr};
    cudaEvent_t  ev_t0{nullptr}, ev_t1{nullptr}, ev_t15{nullptr}, ev_t2{nullptr}, ev_t3{nullptr};

    int8_t*   h_x_i8[2]{nullptr, nullptr};
    uint16_t* h_x_f16[2]{nullptr, nullptr};
    float*    h_y_f32[2]{nullptr, nullptr};
    uint16_t* h_y_f16[2]{nullptr, nullptr};
    uint8_t*  h_upload_stg{nullptr};
    static constexpr size_t kUploadSlotBytes = hetero::kCudaUploadSlotBytes;

    int8_t*   d_x_i8[2]{nullptr, nullptr};
    uint16_t* d_x_f16[2]{nullptr, nullptr};
    uint8_t*  d_h_storage{nullptr}; // owner of mutually exclusive activation views
    int8_t*   d_h_i8{nullptr};
    float*    d_h_sc{nullptr};
    uint16_t* d_h_f16{nullptr};
    float*    d_g_f32{nullptr};
    float*    d_u_f32{nullptr};
    float*    d_y_f32[2]{nullptr, nullptr};
    uint16_t* d_y_f16[2]{nullptr, nullptr};
    uint8_t*  d_repack_tmp{nullptr};
    uint64_t  d_repack_cap{0};

    // Optional 70/30 Vocab-Parallel Q6_K LM-Head slice on RTX 3060 (Pillar 2C)
    static constexpr int32_t kLmMaxRows = hetero::kCudaLmMaxRows;
    // Upload staging retains ownership if a failed DMA cannot be fenced.
    uint8_t*          d_lm_upload_tmp{nullptr};
    uint8_t*          h_lm_upload_tmp{nullptr};
    uint8_t*          d_lm_w{nullptr};
    uint64_t          lm_resident_bytes{0};
    CudaLmSlice       lm_slice{};
    bool observed_lm_graph{false}, borrow_lm_stage{false};
    int32_t observed_prev{}, observed_shape{}; // one extra graph per weight binding
    cudaGraphExec_t lm_graph_observed{nullptr};
    float             lm_out_mult{1.0f};
    uint16_t*         h_lm_x_f16{nullptr};
    uint16_t*         d_lm_x_f16{nullptr};
    float*            d_lm_part_val{nullptr};
    int32_t*          d_lm_part_idx{nullptr};
    LmHeadArgmaxPair* d_lm_out{nullptr};
    LmHeadArgmaxPair* h_lm_out{nullptr};
    cudaGraphExec_t   lm_graph_m1{nullptr};
    cudaGraphExec_t   lm_graph_m16{nullptr};
    cudaGraphExec_t   lm_graph_m32{nullptr};

    std::vector<LayerDev> layers;

    // Owner slots identify actual allocations, never the alias pointer value.
    // Fixed-size metadata: recording cannot allocate or change admission.
    struct Charges {
        RelayOwnerSlot h_x_i8[2],h_x_f16[2],h_y_f32[2],h_y_f16[2];
        RelayOwnerSlot d_x_i8[2],d_x_f16[2],d_y_f32[2],d_y_f16[2];
        RelayOwnerSlot d_h_storage,d_h_i8,d_h_sc,d_h_f16,d_g_f32,d_u_f32;
        RelayOwnerSlot d_repack_tmp,h_upload_stg,d_lm_upload_tmp,h_lm_upload_tmp;
        RelayOwnerSlot d_lm_w,d_lm_x_f16,d_lm_part_val,d_lm_part_idx,d_lm_out;
        RelayOwnerSlot h_lm_x_f16,h_lm_out,layers;
    } charges{};
    RelayOwnerCounter device,pinned,host;
    template<class T> cudaError_t alloc_dev(T*& p,size_t bytes,RelayOwnerSlot& slot) noexcept {
        if(p||slot.bytes)return cudaErrorInvalidValue;
        T* next=nullptr;
        auto status=cudaMalloc(&next,bytes);
        if(status==cudaSuccess){device.acquired(slot,bytes);p=next;}
        return status;
    }
    template<class T> cudaError_t alloc_pin(T*& p,size_t bytes,RelayOwnerSlot& slot) noexcept {
        if(p||slot.bytes)return cudaErrorInvalidValue;
        T* next=nullptr;
        auto status=cudaHostAlloc(&next,bytes,cudaHostAllocDefault);
        if(status==cudaSuccess){pinned.acquired(slot,bytes);p=next;}
        return status;
    }
    template<class T> cudaError_t free_dev(T*& p,RelayOwnerSlot& slot) noexcept {
        return retire_relay_owner(p,slot,device,[](T* raw){return cudaFree(raw);});
    }
    template<class T> cudaError_t free_pin(T*& p,RelayOwnerSlot& slot) noexcept {
        return retire_relay_owner(p,slot,pinned,[](T* raw){return cudaFreeHost(raw);});
    }

    float* device_scales(int slot, int32_t rows) const noexcept {
        return I8RelayChunk{rows, H}.scales(d_x_i8[slot]);
    }

    void launch_block32_m1(uint32_t qt,const uint8_t* w,const uint16_t* x,float* y,
                           int N,int K,cudaStream_t st) {
        const uint32_t gx=static_cast<uint32_t>(N/32);
        (void)visit_block32(qt,[&](auto q) {
            constexpr uint32_t QT=decltype(q)::value;
            if constexpr(QT==kGgmlQ8_0)ffn_down_m1_q8_0_kernel<<<gx,128,0,st>>>(w,x,y,N,K);
            else if constexpr(QT==kGgmlQ4_0)ffn_down_m1_q4_0_kernel<<<gx,128,0,st>>>(w,x,y,N,K);
            else ffn_down_m1_block32_kernel<QT><<<gx,128,0,st>>>(w,x,y,N,K);
        });
    }
    template<int MT,bool AsyncStage=false>
    void launch_block32_mma(uint32_t qt,const uint8_t* w,const uint16_t* x,float* y,uint16_t* y16,
                            int M,int N,int K,dim3 grid,cudaStream_t st) {
        (void)visit_block32(qt,[&](auto q) {
            constexpr uint32_t QT=decltype(q)::value;
            ffn_down_mma_block32_xor_kernel<MT,AsyncStage,QT><<<grid,128,0,st>>>(w,x,y,y16,M,N,K);
        });
    }

    template <int MT>
    void launch_down_mt(const LayerDev& lv, int32_t M,
                        int slot, cudaStream_t st, AmpereExecutionReceipt& receipt, bool out_f16 = false) {
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        float* dy = d_y_f32[slot];
        uint16_t* dy16 = out_f16 ? d_y_f16[slot] : nullptr;
        if (lv.plan.down.wire == kGgmlIq3Xxs) {
            const dim3 grid(static_cast<uint32_t>(H / 32), gy);
            ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_i8, d_h_sc, dy, dy16, M, H, I_nv);
        } else if (lv.plan.down.wire == kGgmlIq3S) {
            const dim3 grid(static_cast<uint32_t>(H / 32), gy);
            ffn_down_mma_iq3_xor_kernel<kGgmlIq3S, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_i8, d_h_sc, dy, dy16, M, H, I_nv);
        } else if (lv.plan.down.wire == kGgmlQ4K) {
            const dim3 grid(static_cast<uint32_t>(H / 32), gy);
            if constexpr (MT == 1) {
                receipt.note_cp(true,cp_async_mt1);
                if (cp_async_mt1) {
                ffn_down_mma_q45k_xor_kernel<false, MT, true><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
                    return;
                }
            }
            ffn_down_mma_q45k_xor_kernel<false, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
        } else if (lv.plan.down.wire == kGgmlQ5K) {
            const dim3 grid(static_cast<uint32_t>(H / 32), gy);
            if constexpr (MT == 1) {
                receipt.note_cp(true,cp_async_mt1);
                if (cp_async_mt1) {
                ffn_down_mma_q45k_xor_kernel<true, MT, true><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
                    return;
                }
            }
            ffn_down_mma_q45k_xor_kernel<true, MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
        } else if(ampere_block32_type(lv.plan.down.wire)) {
            const dim3 grid(static_cast<uint32_t>(H/32),gy);
            if constexpr(MT==1) {
                receipt.note_cp(true,cp_async_mt1);
                if(cp_async_mt1) {
                    launch_block32_mma<MT,true>(lv.plan.down.wire,lv.d_down,d_h_f16,dy,dy16,M,H,I_nv,grid,st);
                    return;
                }
            }
            launch_block32_mma<MT>(lv.plan.down.wire,lv.d_down,d_h_f16,dy,dy16,M,H,I_nv,grid,st);
        } else {
            const dim3 grid(static_cast<uint32_t>(H / 32), gy);
            if constexpr (MT == 1) {
                receipt.note_cp(true,cp_async_mt1);
                if (cp_async_mt1) {
                ffn_down_mma_q6k_xor_kernel<MT, true><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
                    return;
                }
            }
            ffn_down_mma_q6k_xor_kernel<MT><<<grid, 128, 0, st>>>(
                lv.d_down, d_h_f16, dy, dy16, M, H, I_nv);
        }
    }

    void launch_down(const LayerDev& lv, int32_t M,
                     int slot, cudaStream_t st, AmpereExecutionReceipt& receipt, bool out_f16 = false) {
        const int32_t gx = H / 32;
        float* dy = d_y_f32[slot];
        if (M == 1) {
            if (lv.plan.down.wire == kGgmlIq3Xxs) {
                ffn_down_m1_iq3_kernel<kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_i8, d_h_sc, dy, H, I_nv);
            } else if (lv.plan.down.wire == kGgmlIq3S) {
                ffn_down_m1_iq3_kernel<kGgmlIq3S><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_i8, d_h_sc, dy, H, I_nv);
            } else if (lv.plan.down.wire == kGgmlQ4K) {
                ffn_down_m1_q45k_kernel<false><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_f16, dy, H, I_nv);
            } else if (lv.plan.down.wire == kGgmlQ5K) {
                ffn_down_m1_q45k_kernel<true><<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_f16, dy, H, I_nv);
            } else if(ampere_block32_type(lv.plan.down.wire)) {
                launch_block32_m1(lv.plan.down.wire,lv.d_down,d_h_f16,dy,H,I_nv,st);
            } else {
                ffn_down_m1_q6k_kernel<<<gx, 128, 0, st>>>(
                    lv.d_down, d_h_f16, dy, H, I_nv);
            }
            if (out_f16) {
                const int tot = M * H;
                f32_to_f16_vec_kernel<<<(tot + 255) / 256, 256, 0, st>>>(d_y_f32[slot], d_y_f16[slot], tot);
            }
        } else if (M <= 16) {
            launch_down_mt<1>(lv, M, slot, st, receipt, out_f16);
        } else if (M <= 32) {
            launch_down_mt<2>(lv, M, slot, st, receipt, out_f16);
        } else if(ampere_m_tiles(M,tail48)==3) {
            launch_down_mt<3>(lv,M,slot,st,receipt,out_f16);
        } else {
            launch_down_mt<4>(lv, M, slot, st, receipt, out_f16);
        }
    }

    template <int MT,bool RowScales=false>
    void launch_gu_iq3_mt(const LayerDev& lv, int32_t M, int slot,
                          uint16_t* h_f16_out, int8_t* h_i8_out, float* h_sc_out, cudaStream_t st) {
        const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        const dim3 grid(gx, gy);
        const int8_t* xi8 = d_x_i8[slot];
        const float*  xsc = device_scales(slot, M);
        if (lv.plan.gate.wire == kGgmlIq3Xxs && lv.plan.up.wire == kGgmlIq3Xxs) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3Xxs, MT,RowScales><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, xi8, xsc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else if (lv.plan.gate.wire == kGgmlIq3Xxs && lv.plan.up.wire == kGgmlIq3S) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3S, MT,RowScales><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, xi8, xsc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else if (lv.plan.gate.wire == kGgmlIq3S && lv.plan.up.wire == kGgmlIq3Xxs) {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3Xxs, MT,RowScales><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, xi8, xsc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        } else {
            ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3S, MT,RowScales><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, xi8, xsc, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        }
    }

    template <int MT>
    void launch_gu_q45k_mt(const LayerDev& lv, int32_t M, int slot,
                           uint16_t* h_f16_out, int8_t* h_i8_out, float* h_sc_out, cudaStream_t st, AmpereExecutionReceipt& receipt) {
        const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        const dim3 grid(gx, gy);
        const uint16_t* xf16 = d_x_f16[slot];
        auto launch = [&](auto gate, auto up) {
            constexpr bool G = decltype(gate)::value, U = decltype(up)::value;
            if constexpr (MT == 1) {
                receipt.note_cp(true,cp_async_mt1);
                if (cp_async_mt1) {
                    ffn_gu_silu_mma_q45k_xor_kernel<G, U, MT, true><<<grid, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, xf16, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
                    return;
                }
            }
            ffn_gu_silu_mma_q45k_xor_kernel<G, U, MT><<<grid, 128, 0, st>>>(
                lv.d_gate, lv.d_up, xf16, h_f16_out, h_i8_out, h_sc_out, M, I_nv, H);
        };
        if (lv.plan.gate.wire == kGgmlQ4K && lv.plan.up.wire == kGgmlQ4K) launch(std::false_type{}, std::false_type{});
        else if (lv.plan.gate.wire == kGgmlQ5K && lv.plan.up.wire == kGgmlQ5K) launch(std::true_type{}, std::true_type{});
        else if (lv.plan.gate.wire == kGgmlQ4K && lv.plan.up.wire == kGgmlQ5K) launch(std::false_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    }

    template <int MT>
    void launch_proj_mt(uint8_t* w, uint32_t qt, float* y, int32_t M, int slot, cudaStream_t st, AmpereExecutionReceipt& receipt,bool row_major) {
        const uint32_t gy = static_cast<uint32_t>((M + 16 * MT - 1) / (16 * MT));
        const dim3 grid(static_cast<uint32_t>((I_nv + 31) / 32), gy);
        if constexpr (MT == 1) {
            receipt.note_cp(ffn_quant::format(qt).uses_fp16(),cp_async_mt1);
            if (cp_async_mt1) {
                if (qt == kGgmlQ4K) {
                    ffn_down_mma_q45k_xor_kernel<false, MT, true><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
                    return;
                }
                if (qt == kGgmlQ5K) {
                    ffn_down_mma_q45k_xor_kernel<true, MT, true><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
                    return;
                }
                if(ampere_block32_type(qt)) {
                    launch_block32_mma<MT,true>(qt,w,d_x_f16[slot],y,nullptr,M,I_nv,H,grid,st);
                    return;
                }
                if (qt == kGgmlQ6K) {
                    ffn_down_mma_q6k_xor_kernel<MT, true><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
                    return;
                }
            }
        }
        if(qt==kGgmlIq3Xxs) {
            if(row_major)ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs,MT,true><<<grid,128,0,st>>>(w,d_x_i8[slot],device_scales(slot,M),y,nullptr,M,I_nv,H);
            else ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs,MT><<<grid,128,0,st>>>(w,d_x_i8[slot],device_scales(slot,M),y,nullptr,M,I_nv,H);
        } else if(qt==kGgmlIq3S) {
            if(row_major)ffn_down_mma_iq3_xor_kernel<kGgmlIq3S,MT,true><<<grid,128,0,st>>>(w,d_x_i8[slot],device_scales(slot,M),y,nullptr,M,I_nv,H);
            else ffn_down_mma_iq3_xor_kernel<kGgmlIq3S,MT><<<grid,128,0,st>>>(w,d_x_i8[slot],device_scales(slot,M),y,nullptr,M,I_nv,H);
        }
        else if (qt == kGgmlQ4K) ffn_down_mma_q45k_xor_kernel<false, MT><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
        else if (qt == kGgmlQ5K) ffn_down_mma_q45k_xor_kernel<true, MT><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
        else if(ampere_block32_type(qt))launch_block32_mma<MT>(qt,w,d_x_f16[slot],y,nullptr,M,I_nv,H,grid,st);
        else ffn_down_mma_q6k_xor_kernel<MT><<<grid, 128, 0, st>>>(w, d_x_f16[slot], y, nullptr, M, I_nv, H);
    }

    void launch_gu(const LayerDev& lv, int32_t M, bool x_f16_ready, int slot, cudaStream_t st,
                   AmpereExecutionReceipt& receipt, bool row_major = false) {
        const bool use_tail48=ampere_m_tiles(M,tail48)==3;
        receipt.note_tail(M>=33 && M<=48,use_tail48);
        receipt.note_mixed(ampere_fuse_mixed_m1(true,M,lv.plan.gate.wire,lv.plan.up.wire),fuse_mixed_m1);
        receipt.note_q6(ampere_fuse_q6_gu(true,lv.plan.gate.wire,lv.plan.up.wire),fuse_q6_gu);
        const bool need_f16 = lv.plan.down_input.f16;
        const bool need_i8  = lv.plan.down_input.packed;
        uint16_t* h_f16_out = need_f16 ? d_h_f16 : nullptr;
        int8_t*   h_i8_out  = need_i8  ? d_h_i8  : nullptr;
        float*    h_sc_out  = need_i8  ? d_h_sc  : nullptr;

        if (lv.plan.gu.packed && !lv.plan.gu.f16) {
            if (M == 1) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                if (lv.plan.gate.wire == kGgmlIq3Xxs && lv.plan.up.wire == kGgmlIq3Xxs) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3Xxs, kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8[slot], device_scales(slot, M), h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else if (lv.plan.gate.wire == kGgmlIq3Xxs && lv.plan.up.wire == kGgmlIq3S) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3Xxs, kGgmlIq3S><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8[slot], device_scales(slot, M), h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else if (lv.plan.gate.wire == kGgmlIq3S && lv.plan.up.wire == kGgmlIq3Xxs) {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3S, kGgmlIq3Xxs><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8[slot], device_scales(slot, M), h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                } else {
                    ffn_gu_silu_m1_iq3_kernel<kGgmlIq3S, kGgmlIq3S><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_i8[slot], device_scales(slot, M), h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                }
            } else if (M <= 16) {
                if(row_major)launch_gu_iq3_mt<1,true>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
                else launch_gu_iq3_mt<1>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
            } else if (M <= 32) {
                if(row_major)launch_gu_iq3_mt<2,true>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
                else launch_gu_iq3_mt<2>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
            } else if(use_tail48) {
                if(row_major)launch_gu_iq3_mt<3,true>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
                else launch_gu_iq3_mt<3>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
            } else {
                if(row_major)launch_gu_iq3_mt<4,true>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
                else launch_gu_iq3_mt<4>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st);
            }
            return;
        }

        if (!x_f16_ready) {
            const int tot4 = (M * H) >> 2;
            const auto* scales = device_scales(slot, M);
            if (row_major) {
                dequant_i8_to_f16_kernel<true><<<(tot4 + 255) / 256, 256, 0, st>>>(
                    d_x_i8[slot], scales, d_x_f16[slot], M, H);
            } else {
                dequant_i8_to_f16_kernel<false><<<(tot4 + 255) / 256, 256, 0, st>>>(
                    d_x_i8[slot], scales, d_x_f16[slot], M, H);
            }
        }
        const bool block32_pair=ampere_block32_pair(lv.plan.gate.wire,lv.plan.up.wire);
        receipt.note_block32_m1(ampere_block32_m1_share_eligible(M,lv.plan.gate.wire,lv.plan.up.wire),block32_m1_share);
        receipt.note_block32_mma(ampere_block32_mma_share_eligible(M,lv.plan.gate.wire,lv.plan.up.wire),block32_mma_share);
        if(block32_pair || ampere_fuse_q6_gu(fuse_q6_gu,lv.plan.gate.wire,lv.plan.up.wire)) {
            const uint32_t gx=static_cast<uint32_t>((I_nv+31)/32);
            auto run=[&](auto gate_q,auto up_q) {
                constexpr uint32_t G=decltype(gate_q)::value,U=decltype(up_q)::value;
                if(M==1) {
                    if constexpr(ampere_block32_pair(G,U)) {
                        if(block32_m1_share) {
                            ffn_gu_silu_m1_q6mixed_kernel<G,U,true><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,I_nv,H);
                            return;
                        }
                    }
                    ffn_gu_silu_m1_q6mixed_kernel<G,U><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,I_nv,H);
                } else if(M<=16) {
                    receipt.note_cp(true,cp_async_mt1);
                    if(cp_async_mt1)
                        ffn_gu_silu_mma_q6mixed_xor_kernel<G,U,1,true><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
                    else
                        ffn_gu_silu_mma_q6mixed_xor_kernel<G,U,1><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
                } else if(M<=32) {
                    if constexpr(ampere_block32_pair(G,U)) {
                        if(block32_mma_share) {
                            ffn_gu_silu_mma_q6mixed_xor_kernel<G,U,2,false,true><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
                            return;
                        }
                    }
                    ffn_gu_silu_mma_q6mixed_xor_kernel<G,U,2><<<gx,128,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
                } else if(use_tail48)
                    ffn_gu_silu_mma_q6mixed_pair_warp_kernel<G,U,3><<<gx,256,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
                else
                    ffn_gu_silu_mma_q6mixed_pair_warp_kernel<G,U><<<dim3(gx,static_cast<uint32_t>((M+63)/64)),256,0,st>>>(lv.d_gate,lv.d_up,d_x_f16[slot],h_f16_out,h_i8_out,h_sc_out,M,I_nv,H);
            };
            using Q4=std::integral_constant<uint32_t,kGgmlQ4K>;
            using Q5=std::integral_constant<uint32_t,kGgmlQ5K>;
            using Q6=std::integral_constant<uint32_t,kGgmlQ6K>;
            if(block32_pair) {
                (void)visit_block32(lv.plan.gate.wire,[&](auto g) {
                    (void)visit_block32(lv.plan.up.wire,[&](auto u){run(g,u);});
                });
            } else if(lv.plan.gate.wire==kGgmlQ6K) {
                if(lv.plan.up.wire==kGgmlQ6K)run(Q6{},Q6{});
                else if(lv.plan.up.wire==kGgmlQ4K)run(Q6{},Q4{});
                else run(Q6{},Q5{});
            } else if(lv.plan.gate.wire==kGgmlQ4K)run(Q4{},Q6{});
            else run(Q5{},Q6{});
            return;
        }
        if (!ampere_needs_generic_gu(fuse_mixed_m1,M,lv.plan.gate.wire,lv.plan.up.wire)) {
            if (M == 1 && lv.plan.gate.wire == kGgmlQ4K && lv.plan.up.wire == kGgmlQ4K) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                ffn_gu_silu_m1_q4k_kernel<false, false><<<gx, 128, 0, st>>>(
                    lv.d_gate, lv.d_up, d_x_f16[slot], h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                return;
            }
            if (ampere_fuse_mixed_m1(fuse_mixed_m1, M, lv.plan.gate.wire, lv.plan.up.wire)) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                if (lv.plan.gate.wire == kGgmlQ5K && lv.plan.up.wire == kGgmlQ5K)
                    ffn_gu_silu_m1_q4k_kernel<true, true><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_f16[slot], h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                else if (lv.plan.gate.wire == kGgmlQ5K)
                    ffn_gu_silu_m1_q4k_kernel<true, false><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_f16[slot], h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                else
                    ffn_gu_silu_m1_q4k_kernel<false, true><<<gx, 128, 0, st>>>(
                        lv.d_gate, lv.d_up, d_x_f16[slot], h_f16_out, h_i8_out, h_sc_out, I_nv, H);
                return;
            }
            if (M > 1) {
                if (M <= 16)      launch_gu_q45k_mt<1>(lv, M, slot, h_f16_out, h_i8_out, h_sc_out, st, receipt);
                else if (M <= 32) launch_gu_q45k_mt<2>(lv, M, slot, h_f16_out, h_i8_out, h_sc_out, st, receipt);
                else if(use_tail48)launch_gu_q45k_mt<3>(lv,M,slot,h_f16_out,h_i8_out,h_sc_out,st,receipt);
                else              launch_gu_q45k_mt<4>(lv, M, slot, h_f16_out, h_i8_out, h_sc_out, st, receipt);
                return;
            }
        }
        auto launch_proj = [&](uint8_t* w, uint32_t qt, float* y) {
            if (M == 1) {
                const uint32_t gx = static_cast<uint32_t>((I_nv + 31) / 32);
                if (qt == kGgmlIq3Xxs) ffn_down_m1_iq3_kernel<kGgmlIq3Xxs><<<gx, 128, 0, st>>>(w, d_x_i8[slot], device_scales(slot, M), y, I_nv, H);
                else if (qt == kGgmlIq3S) ffn_down_m1_iq3_kernel<kGgmlIq3S><<<gx, 128, 0, st>>>(w, d_x_i8[slot], device_scales(slot, M), y, I_nv, H);
                else if (qt == kGgmlQ4K) ffn_down_m1_q45k_kernel<false><<<gx, 128, 0, st>>>(w, d_x_f16[slot], y, I_nv, H);
                else if (qt == kGgmlQ5K) ffn_down_m1_q45k_kernel<true><<<gx, 128, 0, st>>>(w, d_x_f16[slot], y, I_nv, H);
                else if(ampere_block32_type(qt))launch_block32_m1(qt,w,d_x_f16[slot],y,I_nv,H,st);
                else ffn_down_m1_q6k_kernel<<<gx, 128, 0, st>>>(w, d_x_f16[slot], y, I_nv, H);
            } else if (M <= 16) {
                launch_proj_mt<1>(w, qt, y, M, slot, st, receipt,row_major);
            } else if (M <= 32) {
                launch_proj_mt<2>(w, qt, y, M, slot, st, receipt,row_major);
            } else if(use_tail48) {
                launch_proj_mt<3>(w,qt,y,M,slot,st,receipt,row_major);
            } else {
                launch_proj_mt<4>(w, qt, y, M, slot, st, receipt,row_major);
            }
        };
        launch_proj(lv.d_gate, lv.plan.gate.wire, d_g_f32);
        launch_proj(lv.d_up, lv.plan.up.wire, d_u_f32);
        silu_mul_quant_generic_kernel<<<dim3(static_cast<uint32_t>(I_nv / 32), static_cast<uint32_t>(M)), 32, 0, st>>>(
            d_g_f32, d_u_f32, h_f16_out, h_i8_out, h_sc_out, M, I_nv);
    }

    void* output_pin(bool fp16) const noexcept {
        return fp16 ? static_cast<void*>(h_y_f16[0]) : h_y_f32[0];
    }

    // Capture only the fixed CUDA-owned buffers. GTT staging and publication
    // stay on the host, outside both capture and replay.
    cudaError_t enqueue_i8(const LayerDev& lv, I8RelayChunk chunk, bool keep_rows,
                           bool out_f16, bool profile, AmpereExecutionReceipt& receipt) {
        cudaError_t ce=cudaSuccess;
        if(profile && (ce=cudaEventRecord(ev_t0,stream_comp))!=cudaSuccess)return ce;
        ce=cudaMemcpyAsync(d_x_i8[0],h_x_i8[0],chunk.bytes(),cudaMemcpyHostToDevice,stream_comp);
        if(ce!=cudaSuccess)return ce;
        if(profile && (ce=cudaEventRecord(ev_t1,stream_comp))!=cudaSuccess)return ce;
        launch_gu(lv,chunk.rows,false,0,stream_comp,receipt,keep_rows);
        if((ce=cudaGetLastError())!=cudaSuccess)return ce;
        if(profile && (ce=cudaEventRecord(ev_t15,stream_comp))!=cudaSuccess)return ce;
        launch_down(lv,chunk.rows,0,stream_comp,receipt,out_f16);
        if((ce=cudaGetLastError())!=cudaSuccess)return ce;
        if(profile && (ce=cudaEventRecord(ev_t2,stream_comp))!=cudaSuccess)return ce;
        const void* dev = out_f16 ? static_cast<const void*>(d_y_f16[0]) : d_y_f32[0];
        const size_t bytes = chunk.elements() * (out_f16 ? sizeof(uint16_t) : sizeof(float));
        ce = cudaMemcpyAsync(output_pin(out_f16), dev, bytes, cudaMemcpyDeviceToHost, stream_comp);
        if(ce==cudaSuccess&&profile)ce=cudaEventRecord(ev_t3,stream_comp);
        return ce;
    }

    I8ReplayShape replay_shape(const LayerDev& lv,int32_t rows) const noexcept {
        return {rows,rows>1 && use_fp16_d2h,
                RelayScalePolicy{lv.plan.gu,native_row_scales}.keep_rows(rows)};
    }
    cudaError_t capture_i8(const LayerDev& lv, ReplayGraph& target, int32_t rows) {
        const auto shape=replay_shape(lv,rows);
        const bool fp16=shape.out_f16,keep_rows=shape.row_scales;
        auto ce = cudaStreamBeginCapture(stream_comp, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) return ce;
        AmpereExecutionReceipt receipt(collect_receipts);
        ce = enqueue_i8(lv, {rows, H}, keep_rows, fp16, false, receipt);
        if (ce == cudaSuccess) ce = cudaPeekAtLastError();
        // Always end capture, including invalidation after a failed enqueue.
        cudaGraph_t graph = nullptr;
        const auto end = cudaStreamEndCapture(stream_comp, &graph);
        if (ce == cudaSuccess) ce = end;
        if(ce==cudaSuccess)ce=graph?cudaGraphInstantiateWithFlags(&target.exec,graph,0):cudaErrorUnknown;
        if (graph) (void)cudaGraphDestroy(graph);
        if (ce != cudaSuccess) return ce;
        target.shape=shape;
        ce=cudaGraphUpload(target.exec,stream_comp);
        if(ce==cudaSuccess)target.receipt=receipt;
        return ce;
    }

    // The graph captures exactly the direct execution recipe. Any enqueue
    // error invalidates capture and is never hidden by successful instantiate.
    cudaError_t enqueue_lm(const CudaLmRun& op) {
        if(!op.valid())return cudaErrorInvalidValue;
        const auto rows=op.rows;
        const auto x_b=op.h2d;
        auto ce=cudaMemcpyAsync(d_lm_x_f16,h_lm_x_f16,x_b,cudaMemcpyHostToDevice,stream_comp);
        if(ce!=cudaSuccess)return ce;
        if(op.scalar) {
            lm_head_m1_q6k_argmax_kernel<<<static_cast<uint32_t>(lm_slice.tiles),128,0,stream_comp>>>(
                d_lm_w,d_lm_x_f16,d_lm_part_val,d_lm_part_idx,lm_slice.vocab,lm_slice.hidden,lm_out_mult);
        } else {
            const dim3 grid(static_cast<uint32_t>(lm_slice.tiles),op.grid_y);
            lm_head_mma_q6k_argmax_kernel<<<grid,128,0,stream_comp>>>(
                d_lm_w,d_lm_x_f16,d_lm_part_val,d_lm_part_idx,rows,lm_slice.vocab,lm_slice.hidden,lm_slice.tiles,lm_out_mult);
        }
        if((ce=cudaGetLastError())!=cudaSuccess)return ce;
        lm_head_reduce_argmax_kernel<<<static_cast<uint32_t>(rows),256,0,stream_comp>>>(
            d_lm_part_val,d_lm_part_idx,lm_slice.tiles,lm_slice.first,d_lm_out);
        if((ce=cudaGetLastError())!=cudaSuccess)return ce;
        return cudaMemcpyAsync(h_lm_out,d_lm_out,op.d2h,cudaMemcpyDeviceToHost,stream_comp);
    }

    bool capture_lm(int32_t rows,cudaGraphExec_t& exec) {
        cudaGraph_t graph=nullptr;
        auto status=cudaStreamBeginCapture(stream_comp,cudaStreamCaptureModeThreadLocal);
        if(status!=cudaSuccess){(void)cudaGetLastError();return false;}
        status=enqueue_lm(lm_slice.run(rows));
        const auto end=cudaStreamEndCapture(stream_comp,&graph);
        if(status==cudaSuccess)status=end;
        if(status==cudaSuccess && graph)
            status=cudaGraphInstantiateWithFlags(&exec,graph,0);
        else if(status==cudaSuccess)status=cudaErrorUnknown;
        if(graph)(void)cudaGraphDestroy(graph);
        if(status!=cudaSuccess) {
            if(exec)(void)cudaGraphExecDestroy(exec);
            exec=nullptr;
            (void)cudaGetLastError();
        }
        return status==cudaSuccess;
    }

    void clear_lm_graphs() noexcept {
        for(auto* p:{&lm_graph_m1,&lm_graph_m16,&lm_graph_m32,&lm_graph_observed}) {
            if(*p)(void)cudaGraphExecDestroy(*p);
            *p=nullptr;
        }
        observed_prev=0;observed_shape=0;
    }

    void clear_graphs() noexcept {
        for (auto& lv : layers) {
            for(auto& graph:lv.graph) graph.clear();
        }
    }

    void destroy() noexcept {
        if (!initialized) return;
        // An error does not prove that outstanding DMA retired. Preserve
        // resources and poison the handle rather than freeing pinned sources.
        // A caller may retry destroy if the device becomes synchronizable.
        if(cudaSetDevice(device_index)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess) {
            execution_fault.poison();
            std::fprintf(stderr,"CUDA FFN teardown: unable to retire CUDA DMA; resources retained\n");
            return;
        }
        clear_graphs();
        bool freed=true;
        const auto dev=[&](auto*& p,RelayOwnerSlot& c){if(free_dev(p,c)!=cudaSuccess)freed=false;};
        const auto pin=[&](auto*& p,RelayOwnerSlot& c){if(free_pin(p,c)!=cudaSuccess)freed=false;};
        for (auto& lv : layers) {
            dev(lv.d_gate,lv.gate_owner);dev(lv.d_up,lv.up_owner);dev(lv.d_down,lv.down_owner);
            lv.uploaded=false;
        }
        for (int s = 0; s < 2; ++s) {
            dev(d_x_i8[s],charges.d_x_i8[s]); dev(d_x_f16[s],charges.d_x_f16[s]);
            dev(d_y_f32[s],charges.d_y_f32[s]); dev(d_y_f16[s],charges.d_y_f16[s]);
            pin(h_x_i8[s],charges.h_x_i8[s]); pin(h_x_f16[s],charges.h_x_f16[s]);
            pin(h_y_f32[s],charges.h_y_f32[s]); pin(h_y_f16[s],charges.h_y_f16[s]);
            if (ev_h2d_done[s])  { (void)cudaEventDestroy(ev_h2d_done[s]);  ev_h2d_done[s]  = nullptr; }
            if (ev_comp_done[s]) { (void)cudaEventDestroy(ev_comp_done[s]); ev_comp_done[s] = nullptr; }
            if (ev_gu_done[s]) { (void)cudaEventDestroy(ev_gu_done[s]); ev_gu_done[s]=nullptr; }
            if (ev_d2h_done[s])  { (void)cudaEventDestroy(ev_d2h_done[s]);  ev_d2h_done[s]  = nullptr; }
        }
        if (d_h_storage) {
            dev(d_h_storage,charges.d_h_storage);
            d_h_i8 = nullptr; d_h_sc = nullptr; d_h_f16 = nullptr;
        } else {
            dev(d_h_i8,charges.d_h_i8); dev(d_h_sc,charges.d_h_sc); dev(d_h_f16,charges.d_h_f16);
        }
        dev(d_g_f32,charges.d_g_f32); dev(d_u_f32,charges.d_u_f32);
        dev(d_repack_tmp,charges.d_repack_tmp);
        pin(h_upload_stg,charges.h_upload_stg);
        clear_lm_graphs();
        dev(d_lm_upload_tmp,charges.d_lm_upload_tmp);
        pin(h_lm_upload_tmp,charges.h_lm_upload_tmp);
        dev(d_lm_w,charges.d_lm_w);
        dev(d_lm_x_f16,charges.d_lm_x_f16);
        dev(d_lm_part_val,charges.d_lm_part_val);
        dev(d_lm_part_idx,charges.d_lm_part_idx);
        dev(d_lm_out,charges.d_lm_out);
        pin(h_lm_x_f16,charges.h_lm_x_f16);
        pin(h_lm_out,charges.h_lm_out);
        if(!freed){
            execution_fault.poison();
            std::fprintf(stderr,"CUDA FFN teardown: unconfirmed allocation release; retained for retry\n");
            return;
        }
        if(charges.layers.bytes){
            std::vector<LayerDev>().swap(layers); // clear() alone keeps backing storage
            host.retired(charges.layers);
        }
        lm_resident_bytes = 0; lm_slice={};
        d_repack_cap = 0;
        repack_ms = 0.0;
        if (ev_t0) { (void)cudaEventDestroy(ev_t0); ev_t0 = nullptr; }
        if (ev_t1) { (void)cudaEventDestroy(ev_t1); ev_t1 = nullptr; }
        if (ev_t15) { (void)cudaEventDestroy(ev_t15); ev_t15 = nullptr; }
        if (ev_t2) { (void)cudaEventDestroy(ev_t2); ev_t2 = nullptr; }
        if (ev_t3) { (void)cudaEventDestroy(ev_t3); ev_t3 = nullptr; }
        if (stream_h2d)  { (void)cudaStreamDestroy(stream_h2d);  stream_h2d  = nullptr; }
        if (stream_comp) { (void)cudaStreamDestroy(stream_comp); stream_comp = nullptr; }
        if (stream_d2h)  { (void)cudaStreamDestroy(stream_d2h);  stream_d2h  = nullptr; }
        initialized = false;
        execution_fault.reset();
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
    static_assert(sizeof(prop.uuid.bytes)==16);
    info.uuid=cuda_gpu_uuid(reinterpret_cast<const uint8_t*>(prop.uuid.bytes));
    return info;
}

DeviceInfo CudaFfnEngine::probe_best() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return {};
    DeviceInfo best{};
    for (int i = 0; i < count; ++i) {
        // Never allocate a context on an unsupported device.
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess ||
            prop.major != 8 || prop.minor != 6) continue;
        auto candidate = probe(i);
        if (candidate.better_than(best)) best = std::move(candidate);
    }
    if (best.supports_native_ffn() && cudaSetDevice(best.device_index) != cudaSuccess) return {};
    return best;
}

bool CudaFfnEngine::init(int device_index,uint32_t num_layers,int32_t H,int32_t I_nv,
                         int32_t max_batch,bool use_fp16_d2h,std::string* err) {
    return init(device_index,num_layers,H,I_nv,max_batch,use_fp16_d2h,err,false);
}
bool CudaFfnEngine::init(int device_index,uint32_t num_layers,int32_t H,int32_t I_nv,
                         int32_t max_batch,bool use_fp16_d2h,std::string* err,bool preserve_legacy_tail) {
    return init_impl(device_index,num_layers,H,I_nv,max_batch,use_fp16_d2h,err,preserve_legacy_tail,false);
}
bool CudaFfnEngine::init_lm_only(int device_index,int32_t hidden,std::string* err) {
    return init_impl(device_index,0,hidden,0,0,false,err,false,true);
}
bool CudaFfnEngine::init_impl(int device_index,uint32_t num_layers,int32_t H,int32_t I_nv,
                              int32_t max_batch,bool use_fp16_d2h,std::string* err,bool preserve_legacy_tail,bool lm_only) {
    destroy();
    if(impl_->initialized) {
        if(err)*err="Previous CUDA FFN resources remain in use; cannot reinitialize before teardown fence";
        return false;
    }
    if((lm_only?!CudaLmSlice::make(H,32,0).valid():!valid_cuda_ffn_geometry(num_layers,H,I_nv,max_batch))||
       (preserve_legacy_tail&&max_batch!=128&&max_batch!=256)) {
        if(err)*err="Invalid CUDA FFN geometry: require aligned H/I, bounded grid and signed kernel indices";
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_index) != cudaSuccess ||
        prop.major != 8 || prop.minor != 6) {
        if (err) *err = "Native FFN requires a CUDA device with sm_86";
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
    d.preserve_legacy_tail=preserve_legacy_tail;
    d.use_fp16_d2h = use_fp16_d2h;
    d.fuse_mixed_m1 = ampere_opt_in(std::getenv("STRATA_CUDA_SM86_FUSE_Q45_M1"));
    d.fuse_q6_gu=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_FUSE_Q6_GU"));
    d.cp_async_mt1 = ampere_opt_in(std::getenv("STRATA_CUDA_SM86_CP_ASYNC_MT1"));
    d.compact_scratch=hetero::select_cuda_compact_scratch(max_batch,
        ampere_opt_in(std::getenv("STRATA_CUDA_SM86_COMPACT_SCRATCH")),
        ampere_opt_in(std::getenv("STRATA_CUDA_SM86_COMPACT_WIDE_SCRATCH")),
        preserve_legacy_tail);
    d.collect_receipts=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_RECEIPTS")) && register_ampere_receipts();
    d.borrow_lm_stage=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LM_BORROW_STAGE"));
    d.observed_lm_graph=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LM_OBSERVED_GRAPH"));
    d.lm_upload_pipe=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LM_STAGE_PIPE"));
    d.layer_upload_pipe=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LAYER_UPLOAD_PIPE"));
    d.early_input_relay=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_RELAY_EARLY_INPUT"));
    d.native_row_scales=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_ROW_SCALE_NATIVE"));
    d.dual_shape_graph=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_DUAL_SHAPE_GRAPH"));
    d.tail48=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_TAIL48"));
    d.q8_ffn=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_Q8_FFN"));
    d.q4_0_ffn=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_Q4_0_FFN"));
    d.iq4_nl_ffn=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_IQ4_NL_FFN"));
    d.q4_1_ffn=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_Q4_1_FFN"));
    d.block32_m1_share=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_BLOCK32_M1_SHARE_X"));
    d.block32_mma_share=ampere_opt_in(std::getenv("STRATA_CUDA_SM86_BLOCK32_MMA_SHARE_X"));
    try {
        d.layers.assign(num_layers,Impl::LayerDev{});
        if(d.layers.capacity())d.host.acquired(d.charges.layers,d.layers.capacity()*sizeof(Impl::LayerDev));
    }
    catch(const std::exception& e){if(err)*err=std::string("CUDA FFN layer table: ")+e.what();return false;}

    auto check = [&](cudaError_t e, const char* what) -> bool {
        if (e != cudaSuccess) {
            if (err) *err = cuda_err_str(e, what);
            d.initialized = true;
            d.destroy();
            return false;
        }
        return true;
    };

    if(lm_only) {
        if(!check(cudaStreamCreateWithFlags(&d.stream_comp,cudaStreamNonBlocking),"LM compute stream"))return false;
        if(d.lm_upload_pipe)for(auto& event:d.ev_h2d_done)
            if(!check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"LM upload fence"))return false;
        d.initialized=true;
        return true;
    }
    if (!check(cudaStreamCreateWithFlags(&d.stream_h2d,  cudaStreamNonBlocking), "stream_h2d"))  return false;
    if (!check(cudaStreamCreateWithFlags(&d.stream_comp, cudaStreamNonBlocking), "stream_comp")) return false;
    if (!check(cudaStreamCreateWithFlags(&d.stream_d2h,  cudaStreamNonBlocking), "stream_d2h"))  return false;
    for (int s = 0; s < 2; ++s) {
        if (!check(cudaEventCreateWithFlags(&d.ev_h2d_done[s],  cudaEventDisableTiming), "ev_h2d_done"))  return false;
        if (!check(cudaEventCreateWithFlags(&d.ev_comp_done[s], cudaEventDisableTiming), "ev_comp_done")) return false;
        if(d.early_input_relay && !check(cudaEventCreateWithFlags(&d.ev_gu_done[s],cudaEventDisableTiming),"ev_gu_done"))return false;
        if (!check(cudaEventCreateWithFlags(&d.ev_d2h_done[s],  cudaEventDisableTiming), "ev_d2h_done"))  return false;
    }
    if (!check(cudaEventCreate(&d.ev_t0), "ev_t0")) return false;
    if (!check(cudaEventCreate(&d.ev_t1), "ev_t1")) return false;
    if (!check(cudaEventCreate(&d.ev_t15), "ev_t15")) return false;
    if (!check(cudaEventCreate(&d.ev_t2), "ev_t2")) return false;
    if (!check(cudaEventCreate(&d.ev_t3), "ev_t3")) return false;

    const size_t input_b  = I8RelayChunk{max_batch, H}.bytes();
    const size_t x_f16_b  = static_cast<size_t>(max_batch) * H * sizeof(uint16_t);
    const size_t h_i8_b   = static_cast<size_t>(max_batch) * I_nv * sizeof(int8_t);
    const size_t h_sc_b   = static_cast<size_t>(max_batch) * (I_nv >> 5) * sizeof(float);
    const size_t h_f16_b  = static_cast<size_t>(max_batch) * I_nv * sizeof(uint16_t);
    const size_t gu_f32_b = static_cast<size_t>(max_batch) * I_nv * sizeof(float);
    const size_t y_f32_b  = static_cast<size_t>(max_batch) * H * sizeof(float);
    const size_t y_f16_b  = static_cast<size_t>(max_batch) * H * sizeof(uint16_t);

    auto alloc_d = [&](auto*& ptr, size_t bytes, RelayOwnerSlot& slot,const char* name) -> bool {
        if (!check(d.alloc_dev(ptr, bytes,slot), name)) return false;
        return true;
    };
    for (int s = 0; s < 2; ++s) {
        if (!check(d.alloc_pin(d.h_x_i8[s], input_b,d.charges.h_x_i8[s]), "cudaHostAlloc h_x_i8")) return false;
        if (!check(d.alloc_pin(d.h_x_f16[s], x_f16_b,d.charges.h_x_f16[s]), "cudaHostAlloc h_x_f16")) return false;
        if (!check(d.alloc_pin(d.h_y_f32[s], y_f32_b,d.charges.h_y_f32[s]), "cudaHostAlloc h_y_f32")) return false;
        if (!check(d.alloc_pin(d.h_y_f16[s], y_f16_b,d.charges.h_y_f16[s]), "cudaHostAlloc h_y_f16")) return false;
        if (!alloc_d(d.d_x_i8[s], input_b, d.charges.d_x_i8[s], "d_x_i8")) return false;
        if (!alloc_d(d.d_x_f16[s], x_f16_b, d.charges.d_x_f16[s], "d_x_f16")) return false;
        if (!alloc_d(d.d_y_f32[s], y_f32_b, d.charges.d_y_f32[s], "d_y_f32")) return false;
        if (!alloc_d(d.d_y_f16[s], y_f16_b, d.charges.d_y_f16[s], "d_y_f16")) return false;
    }
    if (d.compact_scratch) {
        const hetero::CudaFfnIntermediateLayout layout{static_cast<uint32_t>(max_batch),
                                                        static_cast<uint32_t>(I_nv)};
        if (!alloc_d(d.d_h_storage, layout.compact_bytes(), d.charges.d_h_storage, "d_h_storage")) return false;
        d.d_h_i8 = reinterpret_cast<int8_t*>(d.d_h_storage);
        d.d_h_sc = reinterpret_cast<float*>(d.d_h_storage + layout.i8_bytes());
        d.d_h_f16 = reinterpret_cast<uint16_t*>(d.d_h_storage);
        // FP32 Gate/Up planes are allocated only when a layer cannot fuse.
    } else {
        if (!alloc_d(d.d_h_i8, h_i8_b, d.charges.d_h_i8, "d_h_i8"))  return false;
        if (!alloc_d(d.d_h_sc, h_sc_b, d.charges.d_h_sc, "d_h_sc"))  return false;
        if (!alloc_d(d.d_h_f16, h_f16_b, d.charges.d_h_f16, "d_h_f16")) return false;
        if (!alloc_d(d.d_g_f32, gu_f32_b, d.charges.d_g_f32, "d_g_f32")) return false;
        if (!alloc_d(d.d_u_f32, gu_f32_b, d.charges.d_u_f32, "d_u_f32")) return false;
    }

    // Request 100 KiB SMEM carveout on Ampere sm_86 for MT=4 (32 KiB SMEM -> 3 CTA/SM vs 1-2)
    // and IQ3 MT=4 (20 KiB SMEM -> 4-5 CTA/SM) XOR MMA kernels.
    auto set_max_smem = [](const void* fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
    };
    set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_q45k_xor_kernel<false, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_q45k_xor_kernel<true, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_q6k_xor_kernel<4>));
    // Same visitor drives device function attributes as actual execution.
    // Only configure candidate formats that were explicitly enabled.
    constexpr uint32_t block32_types[]{kGgmlQ4_0,kGgmlQ8_0,kGgmlIq4Nl,kGgmlQ4_1};
    auto admitted=[&](uint32_t q){return is_supported_quant(q,d.q8_ffn,d.q4_0_ffn,d.iq4_nl_ffn,d.q4_1_ffn);};
    for(uint32_t g:block32_types)if(admitted(g)) {
        (void)visit_block32(g,[&](auto gt) {
            constexpr uint32_t G=decltype(gt)::value;
            set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_block32_xor_kernel<4,false,G>));
            for(uint32_t u:block32_types)if(admitted(u))(void)visit_block32(u,[&](auto ut) {
                constexpr uint32_t U=decltype(ut)::value;
                set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<G,U>));
            });
        });
    }
    if(d.fuse_q6_gu) {
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<kGgmlQ6K,kGgmlQ6K>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<kGgmlQ6K,kGgmlQ4K>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<kGgmlQ4K,kGgmlQ6K>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<kGgmlQ6K,kGgmlQ5K>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q6mixed_pair_warp_kernel<kGgmlQ5K,kGgmlQ6K>));
    }
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q45k_xor_kernel<false, false, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q45k_xor_kernel<true, true, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q45k_xor_kernel<false, true, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_q45k_xor_kernel<true, false, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_iq3_xor_kernel<kGgmlIq3S, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3Xxs, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs, kGgmlIq3S, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3Xxs, 4>));
    set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S, kGgmlIq3S, 4>));
    if(d.native_row_scales) {
        set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_iq3_xor_kernel<kGgmlIq3Xxs,4,true>));
        set_max_smem(reinterpret_cast<const void*>(ffn_down_mma_iq3_xor_kernel<kGgmlIq3S,4,true>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs,kGgmlIq3Xxs,4,true>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3Xxs,kGgmlIq3S,4,true>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S,kGgmlIq3Xxs,4,true>));
        set_max_smem(reinterpret_cast<const void*>(ffn_gu_silu_mma_iq3_xor_kernel<kGgmlIq3S,kGgmlIq3S,4,true>));
    }

    d.initialized = true;
    return true;
}

bool CudaFfnEngine::upload_layer(const LayerUploadDesc& desc, std::string* err) {
    auto& d = *impl_;
    if (!d.initialized || !d.execution_fault.ready() || desc.layer_idx >= d.num_layers || d.layers[desc.layer_idx].uploaded) {
        if (err) *err = "CudaFfnEngine::upload_layer invalid state or layer_idx";
        return false;
    }
    auto& lv=d.layers[desc.layer_idx];
    // Never overwrite partially owned pointers after a failed CUDA fence.
    if(lv.d_gate||lv.d_up||lv.d_down) {
        if(err)*err="Previous incomplete CUDA FFN upload: destroy engine before retry";
        return false;
    }
    if (!is_supported_quant(desc.qt_gate,d.q8_ffn,d.q4_0_ffn,d.iq4_nl_ffn,d.q4_1_ffn) || !is_supported_quant(desc.qt_up,d.q8_ffn,d.q4_0_ffn,d.iq4_nl_ffn,d.q4_1_ffn) ||
        !is_supported_quant(desc.qt_down,d.q8_ffn,d.q4_0_ffn,d.iq4_nl_ffn,d.q4_1_ffn)) {
        if (err) *err = "Unsupported GGML quant type for RTX 3060 FFN";
        return false;
    }
    const auto plan=ffn_plan::local_ffn(desc.qt_gate,desc.qt_up,desc.qt_down,d.H,d.I_nv,ffn_plan::Owner::Cuda);
    if (!plan || desc.bytes_gate != plan->gate.bytes || desc.bytes_up != plan->up.bytes || desc.bytes_down != plan->down.bytes ||
        !desc.raw_gate || !desc.raw_up || !desc.raw_down ||
        !weight_upload_span_valid(plan->gate.n,plan->gate.row_bytes,0) ||
        !weight_upload_span_valid(plan->up.n,plan->up.row_bytes,0) ||
        !weight_upload_span_valid(plan->down.n,plan->down.row_bytes,desc.down_stride)) {
        if (err) *err = "Layer slice byte size mismatch";
        return false;
    }

    if (std::max({plan->gate.row_bytes,plan->up.row_bytes,plan->down.row_bytes}) > Impl::kUploadSlotBytes / 8) {
        if (err) *err = "FFN row group exceeds tiled upload capacity";
        return false;
    }
    const bool allocate_gu=d.compact_scratch && !d.d_g_f32 &&
        ampere_needs_generic_gu(d.fuse_mixed_m1,1,desc.qt_gate,desc.qt_up,d.fuse_q6_gu);
    const hetero::CudaFfnIntermediateLayout layout{static_cast<uint32_t>(d.max_batch),
                                                  static_cast<uint32_t>(d.I_nv)};
    if(!ffn_upload_resident_fits(d.device.live_bytes(),plan->bytes,0,0,allocate_gu?2*layout.gu_bytes():0)) {
        if(err)*err="CUDA FFN cumulative resident bytes overflow";
        return false;
    }
    cudaError_t ce = cudaSetDevice(d.device_index);
    if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaSetDevice"); return false; }

    if(allocate_gu) {
        ce = d.alloc_dev(d.d_g_f32,layout.gu_bytes(),d.charges.d_g_f32);
        if (ce == cudaSuccess) ce = d.alloc_dev(d.d_u_f32,layout.gu_bytes(),d.charges.d_u_f32);
        if (ce != cudaSuccess) {
            if(d.free_dev(d.d_g_f32,d.charges.d_g_f32)!=cudaSuccess)d.execution_fault.poison();
            if (err) *err = cuda_err_str(ce,"cudaMalloc generic Gate/Up");
            return false;
        }
    }

    // Every Tile8 group is independent; a full-matrix raw duplicate is unnecessary.
    const uint64_t max_b = std::min<uint64_t>(Impl::kUploadSlotBytes,
                                              std::max({desc.bytes_gate, desc.bytes_up, desc.bytes_down}));
    // A fenced single-matrix upload that fits in one slot never accesses
    // slot 1. Cross-matrix pipelining needs both slots even for tiny roles.
    // Preserve the explicit LM borrowing reserve used by the placement plan.
    const uint64_t max_role=std::max({desc.bytes_gate,desc.bytes_up,desc.bytes_down});
    const uint64_t pin_required=d.borrow_lm_stage ? 2*Impl::kUploadSlotBytes :
        max_b*((d.layer_upload_pipe || max_role>max_b)?2u:1u);
    if (d.charges.h_upload_stg.bytes < pin_required) {
        ce=d.free_pin(d.h_upload_stg,d.charges.h_upload_stg);
        if(ce!=cudaSuccess){
            d.execution_fault.poison();if(err)*err=cuda_err_str(ce,"resize pinned FFN upload staging");return false;
        }
        ce=d.alloc_pin(d.h_upload_stg,pin_required,d.charges.h_upload_stg);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaHostAlloc upload_stg"); return false; }
    }
    if (max_b > d.d_repack_cap) {
        if(d.d_repack_tmp) {
            ce=d.free_dev(d.d_repack_tmp,d.charges.d_repack_tmp);
            if(ce!=cudaSuccess) {
                d.execution_fault.poison();
                if(err)*err=cuda_err_str(ce,"free old upload scratch");
                return false;
            }
            d.d_repack_tmp=nullptr;
        }
        d.d_repack_cap = 0;
        ce = d.alloc_dev(d.d_repack_tmp, max_b,d.charges.d_repack_tmp);
        if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaMalloc repack_tmp"); return false; }
        d.d_repack_cap = max_b;
    }

    auto allocate_weight=[&](uint8_t*& dst,uint64_t bytes,RelayOwnerSlot& slot) {
        ce=d.alloc_dev(dst,bytes,slot);
        if(ce!=cudaSuccess){if(err)*err=cuda_err_str(ce,"cudaMalloc layer weight");return false;}
        return true;
    };
    // Publish only after all three tensors complete. On error, keep ownership
    // until a successful fence/free; an incomplete failed pointer cannot be
    // overwritten on retry and remains visible to destroy().
    auto rollback=[&]() {
        if(cudaStreamSynchronize(d.stream_comp)!=cudaSuccess){
            d.execution_fault.poison();return false;
        }
        auto release=[&](uint8_t*& ptr,RelayOwnerSlot& slot) {
            if(!ptr)return;
            if(d.free_dev(ptr,slot)!=cudaSuccess)d.execution_fault.poison();
        };
        release(lv.d_gate,lv.gate_owner);release(lv.d_up,lv.up_owner);release(lv.d_down,lv.down_owner);
        return false;
    };
    WeightUploadSlots slots;
    if(d.layer_upload_pipe) {
        // Allocate all resident slices before enqueuing any repack, avoiding
        // cudaMalloc's possible implicit synchronization between matrices.
        if(!allocate_weight(lv.d_gate,desc.bytes_gate,lv.gate_owner)||!allocate_weight(lv.d_up,desc.bytes_up,lv.up_owner)||
           !allocate_weight(lv.d_down,desc.bytes_down,lv.down_owner))return rollback();
    }
    const auto layer_t0=std::chrono::steady_clock::now();
    auto upload_and_repack = [&](const uint8_t* raw, uint64_t bytes, uint32_t qt,
                                 int32_t N, int32_t K, uint8_t*& dst_dev, RelayOwnerSlot& owner,uint64_t stride) -> bool {
        if(!d.layer_upload_pipe&&!allocate_weight(dst_dev,bytes,owner))return false;
        const auto t0 = std::chrono::steady_clock::now();
        // Inference starts only after finalize_uploads, so the two relay
        // events are available to fence the pinned upload slots here.
        auto wait = [&](int s) {
            ce = cudaEventSynchronize(d.ev_h2d_done[s]);
            return ce == cudaSuccess;
        };
        const auto row_b = bytes / N;
        auto submit = [&](int slot, const uint8_t* data, size_t offset, size_t size) {
            // CUDA consumes chunks in-order on one stream. The event is for
            // reusing the host slot only; the next DMA cannot overwrite this
            // device scratch until its repack has consumed it.
            ce = cudaMemcpyAsync(d.d_repack_tmp, data, size, cudaMemcpyHostToDevice, d.stream_comp);
            if (ce != cudaSuccess) return false;
            ce = cudaEventRecord(d.ev_h2d_done[slot], d.stream_comp);
            if (ce != cudaSuccess) return false;
            const auto rows = static_cast<int32_t>(size / row_b);
            const dim3 grid(static_cast<uint32_t>(rows / 8), static_cast<uint32_t>(K / 256));
            auto* dst = dst_dev + offset;
            if (qt == kGgmlIq3Xxs)
                repack_iq3xxs_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst, rows, K / 256);
            else if (qt == kGgmlIq3S)
                repack_iq3s_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst, rows, K / 256);
            else if (qt == kGgmlQ4K)
                repack_q4k_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst, rows, K / 256);
            else if (qt == kGgmlQ5K)
                repack_q5k_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst, rows, K / 256);
            else if (qt == kGgmlQ6K)
                repack_q6k_tile8_kernel<<<grid, 32, 0, d.stream_comp>>>(d.d_repack_tmp, dst, rows, K / 256);
            else if(qt==kGgmlQ8_0 && d.q8_ffn)
                repack_q8_0_tile8_kernel<<<grid,32,0,d.stream_comp>>>(d.d_repack_tmp,dst,rows,K/256);
            else if((qt==kGgmlQ4_0&&d.q4_0_ffn)||(qt==kGgmlIq4Nl&&d.iq4_nl_ffn))
                repack_q4_0_tile8_kernel<<<grid,32,0,d.stream_comp>>>(d.d_repack_tmp,dst,rows,K/256);
            else if(qt==kGgmlQ4_1&&d.q4_1_ffn)
                repack_q4_1_tile8_kernel<<<grid,32,0,d.stream_comp>>>(d.d_repack_tmp,dst,rows,K/256);
            else return false;
            ce = cudaGetLastError();
            return ce == cudaSuccess;
        };
        if (!stage_weight_upload(d.h_upload_stg, max_b, raw, N, row_b, stride,
                                 wait,submit,8,d.layer_upload_pipe?&slots:nullptr)) {
            if (err) *err = ce == cudaSuccess ? "Invalid CUDA upload row group" : cuda_err_str(ce, "H2D repack_tmp");
            return false; // caller fences the error path before releasing
        }
        if(!d.layer_upload_pipe) {
            ce=cudaStreamSynchronize(d.stream_comp);
            if(ce!=cudaSuccess){if(err)*err=cuda_err_str(ce,"repack sync");return false;}
            d.repack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        }
        return true;
    };

    const auto upload_projection=[&](const ffn_plan::Projection& p,const uint8_t* raw,uint8_t*& dst,RelayOwnerSlot& owner,uint64_t stride=0) {
        return upload_and_repack(raw,p.bytes,p.wire,static_cast<int32_t>(p.n),static_cast<int32_t>(p.k),dst,owner,stride);
    };
    if(!upload_projection(plan->gate,desc.raw_gate,lv.d_gate,lv.gate_owner)||
       !upload_projection(plan->up,desc.raw_up,lv.d_up,lv.up_owner)||
       !upload_projection(plan->down,desc.raw_down,lv.d_down,lv.down_owner,desc.down_stride))
        return rollback();
    if(d.layer_upload_pipe) {
        ce=cudaStreamSynchronize(d.stream_comp);
        if(ce!=cudaSuccess){if(err)*err=cuda_err_str(ce,"FFN layer repack sync");return rollback();}
        d.repack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-layer_t0).count();
    }
    lv.plan = *plan;
    lv.uploaded = true;
    return true;
}

bool CudaFfnEngine::upload_lm_head_q6k(const uint8_t* raw_q6k, int32_t V_nv, int32_t V_offset,
                                       float out_mult, std::string* err) {
    auto& d = *impl_;
    if (!d.initialized || !d.execution_fault.ready()) { if (err) *err = "CudaFfnEngine not initialized or faulted"; return false; }
    const auto slice=CudaLmSlice::make(d.H,V_nv,V_offset);
    if (!raw_q6k || !slice.valid() || !std::isfinite(out_mult)) {
        if (err) *err = "Invalid Q6_K LM-Head slice geometry (V_nv must be multiple of 32)";
        return false;
    }
    cudaError_t ce = cudaSetDevice(d.device_index);
    if (ce != cudaSuccess) { if (err) *err = cuda_err_str(ce, "cudaSetDevice"); return false; }

    ce=cudaStreamSynchronize(d.stream_comp);
    if (ce!=cudaSuccess || d.lm_resident_bytes>d.device.live_bytes() || d.d_lm_upload_tmp || d.h_lm_upload_tmp) {
        d.execution_fault.poison();
        if(err)*err="LM-Head prior fence/accounting failed"; return false;
    }
    const int32_t nb=d.H/256;
    const uint64_t row_bytes=slice.row_bytes;
    const auto layout=hetero::CudaLmUploadLayout::make(static_cast<uint32_t>(V_nv),row_bytes,d.lm_upload_pipe);
    const auto total_bytes=slice.weight_bytes,resident=slice.device_bytes;
    if(!layout.valid() || !weight_upload_span_valid(V_nv,row_bytes,0) ||
       resident==UINT64_MAX || resident>UINT64_MAX-(d.device.live_bytes()-d.lm_resident_bytes)) {
        if(err)*err="LM-Head upload/resident geometry exceeds capacity contract"; return false;
    }
    const int32_t n_tiles=slice.tiles;

    auto free_lm = [&]() {
        d.clear_lm_graphs();
        bool ok=true;
        const auto dev=[&](auto*& p,RelayOwnerSlot& c){if(d.free_dev(p,c)!=cudaSuccess)ok=false;};
        const auto pin=[&](auto*& p,RelayOwnerSlot& c){if(d.free_pin(p,c)!=cudaSuccess)ok=false;};
        dev(d.d_lm_w,d.charges.d_lm_w);dev(d.d_lm_x_f16,d.charges.d_lm_x_f16);
        dev(d.d_lm_part_val,d.charges.d_lm_part_val);dev(d.d_lm_part_idx,d.charges.d_lm_part_idx);
        dev(d.d_lm_out,d.charges.d_lm_out);pin(d.h_lm_x_f16,d.charges.h_lm_x_f16);
        pin(d.h_lm_out,d.charges.h_lm_out);
        if(!ok){d.execution_fault.poison();return false;}
        d.lm_resident_bytes = 0; d.lm_slice={};
        return true;
    };
    if(!free_lm()){if(err)*err="LM-Head prior allocation release unconfirmed";return false;}

    if ((ce = d.alloc_dev(d.d_lm_w, total_bytes,d.charges.d_lm_w)) != cudaSuccess ||
        (ce = d.alloc_dev(d.d_lm_x_f16, static_cast<size_t>(Impl::kLmMaxRows) * d.H * sizeof(uint16_t),d.charges.d_lm_x_f16)) != cudaSuccess ||
        (ce = d.alloc_dev(d.d_lm_part_val, static_cast<size_t>(Impl::kLmMaxRows) * n_tiles * sizeof(float),d.charges.d_lm_part_val)) != cudaSuccess ||
        (ce = d.alloc_dev(d.d_lm_part_idx, static_cast<size_t>(Impl::kLmMaxRows) * n_tiles * sizeof(int32_t),d.charges.d_lm_part_idx)) != cudaSuccess ||
        (ce = d.alloc_dev(d.d_lm_out, static_cast<size_t>(Impl::kLmMaxRows) * sizeof(LmHeadArgmaxPair),d.charges.d_lm_out)) != cudaSuccess ||
        (ce = d.alloc_pin(d.h_lm_x_f16, static_cast<size_t>(Impl::kLmMaxRows) * d.H * sizeof(uint16_t),d.charges.h_lm_x_f16)) != cudaSuccess ||
        (ce = d.alloc_pin(d.h_lm_out, static_cast<size_t>(Impl::kLmMaxRows) * sizeof(LmHeadArgmaxPair),d.charges.h_lm_out)) != cudaSuccess) {
        free_lm();
        if (err) *err = cuda_err_str(ce, "LM-Head alloc");
        return false;
    }

    const size_t chunk_bytes=layout.device_bytes();
    const auto lease=CudaLmStageLease::make(layout,d.borrow_lm_stage,
        d.charges.h_upload_stg.bytes,d.charges.d_repack_tmp.bytes);
    // d.*_lm_upload_tmp track only allocations owned by this upload.
    // On an uncertain fence the shared FFN owners remain pinned until teardown.
    auto release_tmp=[&]() {
        bool ok=true;
        if(d.free_dev(d.d_lm_upload_tmp,d.charges.d_lm_upload_tmp)!=cudaSuccess)ok=false;
        if(d.free_pin(d.h_lm_upload_tmp,d.charges.h_lm_upload_tmp)!=cudaSuccess)ok=false;
        if(!ok)d.execution_fault.poison();
        return ok;
    };
    if((lease.extra_device && (ce=d.alloc_dev(d.d_lm_upload_tmp, lease.extra_device,d.charges.d_lm_upload_tmp))!=cudaSuccess) ||
       (lease.extra_pin && (ce=d.alloc_pin(d.h_lm_upload_tmp, lease.extra_pin,d.charges.h_lm_upload_tmp))!=cudaSuccess)) {
        (void)release_tmp();
        free_lm(); if(err)*err=cuda_err_str(ce,"LM-Head repack scratch alloc");return false;
    }
    auto* d_tmp=lease.device_borrowed?d.d_repack_tmp:d.d_lm_upload_tmp;
    auto* h_tmp=lease.pin_borrowed?d.h_upload_stg:d.h_lm_upload_tmp;
    const auto t0=std::chrono::steady_clock::now();
    auto submit=[&](int slot,const uint8_t* src,size_t offset,size_t bytes) {
        ce=cudaMemcpyAsync(d_tmp,src,bytes,cudaMemcpyHostToDevice,d.stream_comp);
        if(ce!=cudaSuccess)return false;
        if(layout.slots==2) {
            ce=cudaEventRecord(d.ev_h2d_done[slot],d.stream_comp);
            if(ce!=cudaSuccess)return false;
        }
        const int32_t rows=static_cast<int32_t>(bytes/row_bytes);
        const dim3 grid(static_cast<uint32_t>(rows/8),static_cast<uint32_t>(nb));
        // Tile8 repack preserves the exact matrix extent of each row group.
        repack_q6k_tile8_kernel<<<grid,32,0,d.stream_comp>>>(d_tmp,d.d_lm_w+offset,rows,nb);
        ce=cudaGetLastError();
        return ce==cudaSuccess;
    };
    bool uploaded=true;
    if(layout.slots==2) {
        auto wait=[&](int slot){ce=cudaEventSynchronize(d.ev_h2d_done[slot]);return ce==cudaSuccess;};
        uploaded=stage_weight_upload(h_tmp,chunk_bytes,raw_q6k,V_nv,row_bytes,row_bytes,wait,submit,8);
    } else {
        // Legacy single slot (or one short pipelined upload).
        for(size_t first=0;first<static_cast<size_t>(V_nv);) {
            const size_t cnt=std::min<size_t>(chunk_bytes/row_bytes,static_cast<size_t>(V_nv)-first);
            const size_t bytes=cnt*row_bytes;
            std::memcpy(h_tmp,raw_q6k+first*row_bytes,bytes);
            if(!submit(0,h_tmp,first*row_bytes,bytes) || (ce=cudaStreamSynchronize(d.stream_comp))!=cudaSuccess){uploaded=false;break;}
            first+=cnt;
        }
    }
    const auto drained=cudaStreamSynchronize(d.stream_comp);
    if(drained!=cudaSuccess) {
        // Unknown DMA completion: retain both temporary buffers and resident
        // partial weights as engine-owned, unusable until destroy/init.
        d.execution_fault.poison();
        if(err)*err=cuda_err_str(drained,"LM-Head upload fence");
        return false;
    }
    if(!release_tmp()) {
        if(err)*err="LM-Head staging release failed";
        return false;
    }
    if(!uploaded || ce!=cudaSuccess) {
        free_lm(); if(err)*err=ce==cudaSuccess?"LM-Head invalid upload chunk":cuda_err_str(ce,"LM-Head repack");
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    d.repack_ms  += std::chrono::duration<double, std::milli>(t1 - t0).count();
    d.lm_resident_bytes=resident;
    d.lm_slice=slice;
    if(d.borrow_lm_stage)std::fprintf(stderr,"[CUDA LM STAGE] borrowed_pin=%d borrowed_device=%d extra_pin=%llu extra_device=%llu\n",
        int(lease.pin_borrowed),int(lease.device_borrowed),static_cast<unsigned long long>(lease.extra_pin),
        static_cast<unsigned long long>(lease.extra_device));
    d.lm_out_mult = out_mult;

    // Pre-capture CUDA graphs for M=1, M=16, M=32 so LM-Head launches in 1 driver call!
    (void)d.capture_lm(1,  d.lm_graph_m1);
    (void)d.capture_lm(16, d.lm_graph_m16);
    (void)d.capture_lm(32, d.lm_graph_m32);
    return true;
}

bool CudaFfnEngine::bind_current_thread() noexcept {
    auto& d=*impl_;
    if(!d.initialized||!d.execution_fault.ready())return false;
    int current=-1;
    if(cudaGetDevice(&current)!=cudaSuccess||
       (current!=d.device_index&&cudaSetDevice(d.device_index)!=cudaSuccess)) {
        d.execution_fault.poison();
        return false;
    }
    return true;
}

bool CudaFfnEngine::run_lm_head_argmax(int32_t M, const uint16_t* host_x_f16,
                                       LmHeadArgmaxPair* host_out, double* elapsed_ms) {
    return run_lm_head_argmax(M,host_x_f16,host_out,elapsed_ms,nullptr);
}

bool CudaFfnEngine::run_lm_head_argmax(int32_t M,const uint16_t* host_x_f16,
                                       LmHeadArgmaxPair* host_out,double* elapsed_ms,CudaLmReceipt* receipt) {
    if(receipt)*receipt={};
    auto& d = *impl_;
    if(elapsed_ms)*elapsed_ms=0;
    const auto op=d.lm_slice.run(M);
    if (!d.initialized || !op.valid() || !d.d_lm_w || !d.lm_resident_bytes || !host_x_f16 || !host_out) return false;
    if(!bind_current_thread())return false;
    ExecutionAttempt attempt(d.execution_fault);
    const auto t0 = elapsed_ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool fixed=M==1||M==16||M==32;
    cudaGraphExec_t graph=M==1?d.lm_graph_m1:M==16?d.lm_graph_m16:M==32?d.lm_graph_m32:nullptr;
    auto route=graph?CudaLmRoute::fixed_graph:fixed?CudaLmRoute::direct_capture_unavailable:
                                                  CudaLmRoute::direct_unrecorded;
    // Never evict fixed graphs. Do not fill VRAM with one-off shapes;
    // bind one extra replay only after consecutive demand (bounded lifetime).
    if(!fixed&&d.observed_lm_graph) {
        if(!d.observed_shape&&d.observed_prev==M){
            d.observed_shape=M;
            (void)d.capture_lm(M,d.lm_graph_observed);
        }
        if(d.observed_shape==M) {
            graph=d.lm_graph_observed;
            route=graph?CudaLmRoute::observed_graph:CudaLmRoute::direct_capture_unavailable;
        }
    }
    d.observed_prev=M;
    std::memcpy(d.h_lm_x_f16,host_x_f16,op.h2d);
    auto ce=graph?cudaGraphLaunch(graph,d.stream_comp):d.enqueue_lm(op);
    const auto drained=cudaStreamSynchronize(d.stream_comp);
    if(ce==cudaSuccess)ce=drained;
    if(ce!=cudaSuccess)return false;
    for(int32_t m=0;m<M;++m)if(!hetero::valid_hetero_lm_pair(
        d.h_lm_out[m].val,d.h_lm_out[m].idx,d.lm_slice.first,d.lm_slice.vocab))return false;
    std::memcpy(host_out,d.h_lm_out,op.d2h);
    if(receipt)*receipt={d.lm_slice,op,d.device_index,route,d.lm_out_mult};
    if (elapsed_ms) {
        *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    attempt.complete();
    return true;
}

bool    CudaFfnEngine::lm_head_ready() const noexcept    { return impl_ && impl_->execution_fault.ready() && impl_->d_lm_w != nullptr && impl_->lm_slice.valid() && impl_->lm_resident_bytes; }
int32_t CudaFfnEngine::lm_head_v_nv() const noexcept     { return impl_ ? impl_->lm_slice.vocab : 0; }
int32_t CudaFfnEngine::lm_head_v_offset() const noexcept { return impl_ ? impl_->lm_slice.first : 0; }

bool CudaFfnEngine::finalize_uploads(std::string* err, int32_t replay_rows) {
    auto& d = *impl_;
    if (!d.initialized || !d.execution_fault.ready()) return false;
    for(uint32_t l=0;l<d.num_layers;++l) {
        if(!d.layers[l].uploaded) {
            if(err)*err="Layer "+std::to_string(l)+" was not uploaded";
            return false;
        }
    }
    if(replay_rows<0||replay_rows>d.max_batch) {
        if(err)*err="Invalid CUDA graph row count";
        return false;
    }
    if(!bind_current_thread()) {
        if(err)*err="CUDA graph preparation set device failed";return false;
    }
    cudaError_t ce=cudaStreamSynchronize(d.stream_comp);
    if(ce!=cudaSuccess) {
        d.execution_fault.poison();
        if(err)*err=cuda_err_str(ce,"FFN upload final fence");return false;
    }
    if(d.d_repack_tmp) {
        ce=d.free_dev(d.d_repack_tmp,d.charges.d_repack_tmp);
        if(ce!=cudaSuccess) {
            d.execution_fault.poison();
            if(err)*err=cuda_err_str(ce,"FFN staging release");return false;
        }
        d.d_repack_tmp=nullptr;d.d_repack_cap=0;
    }
    if(d.h_upload_stg) {
        ce=d.free_pin(d.h_upload_stg,d.charges.h_upload_stg);
        if(ce!=cudaSuccess) {
            d.execution_fault.poison();
            if(err)*err=cuda_err_str(ce,"FFN pinned staging release");return false;
        }
        d.h_upload_stg=nullptr;
    }
    d.clear_graphs();
    if (!replay_rows) return true;
    for (auto& lv : d.layers) {
        ce=d.capture_i8(lv,lv.graph[0],replay_rows);
        if(ce!=cudaSuccess)break;
        const auto secondary=I8ReplayShape::secondary_rows(replay_rows,d.dual_shape_graph);
        if(secondary) {
            ce=d.capture_i8(lv,lv.graph[1],secondary);
            if(ce!=cudaSuccess)break;
        }
    }
    const auto drained = cudaStreamSynchronize(d.stream_comp);
    if(drained!=cudaSuccess)d.execution_fault.poison();
    if (ce == cudaSuccess) ce = drained;
    if (ce != cudaSuccess) {
        if(drained==cudaSuccess)d.clear_graphs();
        if (err) *err = cuda_err_str(ce, "FFN graph preparation (try --gpu2-no-graph)");
        return false;
    }
    return true;
}

bool CudaFfnEngine::run_layer_i8_pinned(uint32_t layer_idx, int32_t M, bool out_f16) {
    auto& d = *impl_;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 || M > d.max_batch || !d.layers[layer_idx].uploaded) return false;
    if(!bind_current_thread())return false;
    ExecutionAttempt attempt(d.execution_fault);
    const auto& lv = d.layers[layer_idx];
    AmpereExecutionReceipt receipt(d.collect_receipts);

    const I8RelayChunk chunk{M, d.H};
    const size_t x_i8_b = chunk.elements();
    const size_t x_sc_b = (x_i8_b >> 5) * sizeof(float);
    if (M == d.max_batch) {
        if (cudaMemcpyAsync(d.d_x_i8[0], d.h_x_i8[0], chunk.bytes(), cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    } else {
        if (cudaMemcpyAsync(d.d_x_i8[0], d.h_x_i8[0], x_i8_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d.device_scales(0, M), pinned_x_sc(), x_sc_b, cudaMemcpyHostToDevice, d.stream_comp) != cudaSuccess) return false;
    }

    d.launch_gu(lv,M,false,0,d.stream_comp,receipt);
    if(cudaGetLastError()!=cudaSuccess)return false;
    d.launch_down(lv,M,0,d.stream_comp,receipt,out_f16);
    if(cudaGetLastError()!=cudaSuccess)return false;

    if (out_f16) {
        const int tot = M * d.H;
        if (cudaMemcpyAsync(d.h_y_f16[0], d.d_y_f16[0], static_cast<size_t>(tot) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    } else {
        if (cudaMemcpyAsync(d.h_y_f32[0], d.d_y_f32[0], static_cast<size_t>(M) * d.H * sizeof(float),
                            cudaMemcpyDeviceToHost, d.stream_comp) != cudaSuccess) return false;
    }
    if(cudaStreamSynchronize(d.stream_comp)!=cudaSuccess)return false;
    commit_ampere_receipt(receipt);
    attempt.complete();
    return true;
}

bool CudaFfnEngine::run_layer_i8(uint32_t layer_idx, int32_t M,
                                 const int8_t* host_x_i8, const float* host_x_sc,
                                 float* host_y_f32, LayerTimingStats* stats,
                                 bool sc_row_major) {
    return run_layer_i8_batched(layer_idx, M, host_x_i8, host_x_sc,
                                sc_row_major, /*out_f16=*/false, host_y_f32, stats);
}

bool CudaFfnEngine::run_layer_i8_out_f16(uint32_t layer_idx, int32_t M,
                                         const int8_t* host_x_i8, const float* host_x_sc,
                                         uint16_t* host_y_f16, LayerTimingStats* stats,
                                         bool sc_row_major) {
    return run_layer_i8_batched(layer_idx, M, host_x_i8, host_x_sc,
                                sc_row_major, /*out_f16=*/true, host_y_f16, stats);
}

bool CudaFfnEngine::run_layer_i8_batched(uint32_t layer_idx, int32_t M,
                                         const int8_t* host_x_i8, const float* host_x_sc,
                                         bool sc_row_major, bool out_f16,
                                         void* host_y, LayerTimingStats* stats, Launch launch) {
    auto& d = *impl_;
    if(stats)*stats={};
    if(launch!=Launch::Automatic&&launch!=Launch::Direct&&launch!=Launch::RequireReplay)return false;
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 ||
        !host_x_i8 || !host_x_sc || !host_y || !d.layers[layer_idx].uploaded) return false;
    const auto& lv = d.layers[layer_idx];
    AmpereExecutionReceipt receipt(d.collect_receipts);
    const size_t y_elem_bytes=out_f16?sizeof(uint16_t):sizeof(float);
    if(!valid_cuda_ffn_host_rows(M,d.H,y_elem_bytes)||!bind_current_thread())return false;
    const auto tw0 = std::chrono::steady_clock::now();
    if (stats) *stats = {};

    const RelayScalePolicy scale_policy{lv.plan.gu,d.native_row_scales};
    const hetero::CudaRelayChunkPlan chunks(M,d.max_batch,d.preserve_legacy_tail);
    if(!chunks.valid())return false;
    // A single chunk needs no cross-stream events or double buffering.
    if (chunks.count()==1) {
        const I8RelayChunk chunk{M, d.H};
        const bool keep_rows = chunk.stage_bound(d.h_x_i8[0], host_x_i8, host_x_sc, M, 0, sc_row_major,
                                           scale_policy.keep_rows(chunk.rows));
        receipt.note_row(scale_policy.eligible(chunk.rows,sc_row_major),keep_rows);
        const auto secondary_shape=d.replay_shape(lv,1);
        const bool direct=launch==Launch::Direct,profile=stats!=nullptr;
        const auto chosen=I8ReplayShape::select(lv.graph[0].shape,lv.graph[0].exec!=nullptr,
            lv.graph[1].shape,lv.graph[1].exec!=nullptr,M,out_f16,keep_rows,profile,direct);
        const bool eligible=I8ReplayShape::secondary_eligible(lv.graph[0].shape,secondary_shape,
            M,out_f16,keep_rows,profile,direct);
        receipt.note_graph(eligible,chosen==1);
        const bool replay=chosen>=0;
        if (launch == Launch::RequireReplay && !replay) return false;
        ExecutionAttempt attempt(d.execution_fault);
        const auto ce=replay?cudaGraphLaunch(lv.graph[chosen].exec,d.stream_comp)
                            :d.enqueue_i8(lv,chunk,keep_rows,out_f16,profile,receipt);
        if (ce != cudaSuccess) return false;
        const void* pin = d.output_pin(out_f16);
        const size_t y_b = chunk.elements() * y_elem_bytes;
        if (cudaStreamSynchronize(d.stream_comp) != cudaSuccess) return false;
        if(stats) {
            LayerTimingStats measured{};
            auto elapsed=[](cudaEvent_t begin,cudaEvent_t end,double& dest) {
                float ms=0;
                if(cudaEventElapsedTime(&ms,begin,end)!=cudaSuccess)return false;
                dest=ms;return true;
            };
            if(!elapsed(d.ev_t0,d.ev_t1,measured.h2d_ms)||
               !elapsed(d.ev_t1,d.ev_t15,measured.gu_ms)||
               !elapsed(d.ev_t15,d.ev_t2,measured.down_ms)||
               !elapsed(d.ev_t1,d.ev_t2,measured.compute_ms)||
               !elapsed(d.ev_t2,d.ev_t3,measured.d2h_ms))return false;
            measured.total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tw0).count();
            *stats=measured;
        }
        std::memcpy(host_y,pin,y_b);
        if(replay)receipt.add_if_complete(lv.graph[chosen].receipt,true);
        commit_ampere_receipt(receipt);
        attempt.complete();
        return true;
    }

    if (launch == Launch::RequireReplay) return false;
    ExecutionAttempt attempt(d.execution_fault);
    auto copy_out = [&](int s, int32_t m0, int32_t mc) {
        const size_t y_b = static_cast<size_t>(mc) * d.H * y_elem_bytes;
        uint8_t* dst = static_cast<uint8_t*>(host_y) + static_cast<size_t>(m0) * d.H * y_elem_bytes;
        const void* src = out_f16 ? static_cast<const void*>(d.h_y_f16[s]) : static_cast<const void*>(d.h_y_f32[s]);
        std::memcpy(dst, src, y_b);
    };

    const int32_t nchunks=chunks.count();

    for (int32_t ci=0;ci<nchunks;++ci) {
        const int s=ci&1;
        const auto c=chunks.chunk(ci);
        const int32_t m0=c.offset,mc=c.rows;

        // The previous compute consumed both input arrays. Its return copy
        // uses separate buffers, so H2D(ci) can overlap D2H(ci - 2).
        const AmpereRelayReuse reuse(ci,nchunks,d.early_input_relay);
        if(!reuse.await_input(
            [&]{return cudaEventSynchronize(d.ev_h2d_done[s])==cudaSuccess;},
            [&]{return cudaStreamWaitEvent(d.stream_h2d,d.ev_gu_done[s],0)==cudaSuccess;},
            [&]{return cudaEventSynchronize(d.ev_comp_done[s])==cudaSuccess;}))return false;
        receipt.note_early_input(reuse.reuse,reuse.early);

        const I8RelayChunk chunk{mc, d.H};
        const bool keep_rows = chunk.stage_bound(d.h_x_i8[s], host_x_i8, host_x_sc, M, m0, sc_row_major,
                                           scale_policy.keep_rows(chunk.rows));
        receipt.note_row(scale_policy.eligible(chunk.rows,sc_row_major),keep_rows);
        const size_t y_b = chunk.elements() * y_elem_bytes;

        // Only live rows are transferred, including the short final chunk.
        if (cudaMemcpyAsync(d.d_x_i8[s], d.h_x_i8[s], chunk.bytes(),
                            cudaMemcpyHostToDevice, d.stream_h2d) != cudaSuccess) return false;
        if (cudaEventRecord(d.ev_h2d_done[s], d.stream_h2d) != cudaSuccess) return false;

        // Stage 2: Compute on stream_comp (strictly serialized across chunks on shared d_h)
        if (cudaStreamWaitEvent(d.stream_comp, d.ev_h2d_done[s], 0) != cudaSuccess) return false;
        d.launch_gu(lv,mc,false,s,d.stream_comp,receipt,keep_rows);
        if(cudaGetLastError()!=cudaSuccess)return false;
        if(reuse.early&&cudaEventRecord(d.ev_gu_done[s],d.stream_comp)!=cudaSuccess)return false;
        // Gate/up only touches shared intermediates. Down is the first
        // writer to this output slot; order it on the GPU stream without stalling the host.
        if (ci >= 2 && cudaStreamWaitEvent(d.stream_comp, d.ev_d2h_done[s], 0) != cudaSuccess) return false;
        d.launch_down(lv, mc, s, d.stream_comp, receipt, out_f16);
        if(cudaGetLastError()!=cudaSuccess)return false;
        if (cudaEventRecord(d.ev_comp_done[s], d.stream_comp) != cudaSuccess) return false;
        // Wait for the previous D2H before reading/overwriting pinned h_y[s] (overlaps with launch_down).
        if (ci >= 2) {
            if (cudaEventSynchronize(d.ev_d2h_done[s]) != cudaSuccess) return false;
            const auto prior=chunks.chunk(ci-2);
            copy_out(s,prior.offset,prior.rows);
        }

        // Stage 3: D2H on stream_d2h (overlapped with next chunk's Compute + H2D!)
        if (cudaStreamWaitEvent(d.stream_d2h, d.ev_comp_done[s], 0) != cudaSuccess) return false;
        if (out_f16) {
            if (cudaMemcpyAsync(d.h_y_f16[s], d.d_y_f16[s], y_b, cudaMemcpyDeviceToHost, d.stream_d2h) != cudaSuccess) return false;
        } else {
            if (cudaMemcpyAsync(d.h_y_f32[s], d.d_y_f32[s], y_b, cudaMemcpyDeviceToHost, d.stream_d2h) != cudaSuccess) return false;
        }
        if (cudaEventRecord(d.ev_d2h_done[s], d.stream_d2h) != cudaSuccess) return false;
    }

    // The single-chunk case returned above. Drain the two live chunks.
    for (int ci = nchunks - 2; ci < nchunks; ++ci) {
        const int s = ci & 1;
        const auto tail=chunks.chunk(ci);
        if (cudaEventSynchronize(d.ev_d2h_done[s]) != cudaSuccess) return false;
        copy_out(s,tail.offset,tail.rows);
    }

    auto tw1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->h2d_ms = 0.0;
        stats->compute_ms = 0.0;
        stats->d2h_ms = 0.0;
        stats->total_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    commit_ampere_receipt(receipt);
    attempt.complete();
    return true;
}

bool CudaFfnEngine::run_layer_f16(uint32_t layer_idx, int32_t M,
                                  const uint16_t* host_x_f16, float* host_y_f32,
                                  LayerTimingStats* stats) {
    auto& d = *impl_;
    if(stats)*stats={};
    if (!d.initialized || layer_idx >= d.num_layers || M < 1 || !d.layers[layer_idx].uploaded || !host_x_f16 || !host_y_f32) return false;
    if(!valid_cuda_ffn_host_rows(M,d.H,sizeof(float))||!bind_current_thread())return false;
    const auto& lv = d.layers[layer_idx];
    AmpereExecutionReceipt receipt(d.collect_receipts);
    const int nb32 = d.H >> 5;

    auto tw0 = std::chrono::steady_clock::now();
    const hetero::CudaRelayChunkPlan chunks(M,d.max_batch,d.preserve_legacy_tail);
    if(!chunks.valid())return false;
    const int32_t nchunks=chunks.count();
    ExecutionAttempt attempt(d.execution_fault);
    auto gu=[&](int slot,int32_t mc) {
        const bool need_x_i8=lv.plan.gu.packed;
        if(need_x_i8) {
            quantize_f16_to_i8_sm86_kernel<<<dim3(static_cast<uint32_t>((nb32+3)/4),static_cast<uint32_t>(mc)),
                dim3(32,4),0,d.stream_comp>>>(d.d_x_f16[slot],d.d_x_i8[slot],d.device_scales(slot,mc),mc,d.H);
            if(cudaGetLastError()!=cudaSuccess)return false;
        }
        d.launch_gu(lv,mc,true,slot,d.stream_comp,receipt);
        return cudaGetLastError()==cudaSuccess;
    };
    // The same single-chunk recipe as the I8 relay needs no other stream,
    // owner event, or cross-engine synchronization. Opt-in together with
    // the early-input candidate before real hardware A/B.
    if(nchunks==1&&d.early_input_relay) {
        const size_t elements=static_cast<size_t>(M)*d.H;
        const size_t xb=elements*sizeof(uint16_t),yb=elements*sizeof(float);
        std::memcpy(d.h_x_f16[0],host_x_f16,xb);
        if(cudaMemcpyAsync(d.d_x_f16[0],d.h_x_f16[0],xb,cudaMemcpyHostToDevice,d.stream_comp)!=cudaSuccess ||
           !gu(0,M))return false;
        d.launch_down(lv,M,0,d.stream_comp,receipt);
        if(cudaGetLastError()!=cudaSuccess ||
           cudaMemcpyAsync(d.h_y_f32[0],d.d_y_f32[0],yb,cudaMemcpyDeviceToHost,d.stream_comp)!=cudaSuccess ||
           cudaStreamSynchronize(d.stream_comp)!=cudaSuccess)return false;
        std::memcpy(host_y_f32,d.h_y_f32[0],yb);
        if(stats)stats->total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tw0).count();
        receipt.note_early_input(true,true);
        commit_ampere_receipt(receipt);attempt.complete();return true;
    }
    if(nchunks==1)receipt.note_early_input(true,false);
    struct PendingChunk { int32_t m0{0}; int32_t mc{0}; bool active{false}; };
    PendingChunk slot_state[2]{};

    for (int32_t ci = 0; ci < nchunks; ++ci) {
        const int s = ci & 1;
        const auto c=chunks.chunk(ci);
        const int32_t m0=c.offset,mc=c.rows;

        const AmpereRelayReuse reuse(ci,nchunks,d.early_input_relay);
        auto retire=[&]() {
            if(!slot_state[s].active)return true;
            if(cudaEventSynchronize(d.ev_d2h_done[s])!=cudaSuccess)return false;
            const size_t py_b=static_cast<size_t>(slot_state[s].mc)*d.H*sizeof(float);
            std::memcpy(host_y_f32+static_cast<size_t>(slot_state[s].m0)*d.H,d.h_y_f32[s],py_b);
            slot_state[s].active=false;return true;
        };
        if(!reuse.await_input(
            [&]{return cudaEventSynchronize(d.ev_h2d_done[s])==cudaSuccess;},
            [&]{return cudaStreamWaitEvent(d.stream_h2d,d.ev_gu_done[s],0)==cudaSuccess;},
            retire))return false;
        receipt.note_early_input(reuse.reuse,reuse.early);

        const size_t x_b = static_cast<size_t>(mc) * d.H * sizeof(uint16_t);
        const size_t y_b = static_cast<size_t>(mc) * d.H * sizeof(float);
        std::memcpy(d.h_x_f16[s], host_x_f16 + static_cast<size_t>(m0) * d.H, x_b);

        if (cudaMemcpyAsync(d.d_x_f16[s], d.h_x_f16[s], x_b, cudaMemcpyHostToDevice, d.stream_h2d) != cudaSuccess) return false;
        if (cudaEventRecord(d.ev_h2d_done[s], d.stream_h2d) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(d.stream_comp, d.ev_h2d_done[s], 0) != cudaSuccess) return false;
        if(!gu(s,mc))return false;
        if(reuse.early&&cudaEventRecord(d.ev_gu_done[s],d.stream_comp)!=cudaSuccess)return false;
        if(reuse.early&&reuse.reuse&&cudaStreamWaitEvent(d.stream_comp,d.ev_d2h_done[s],0)!=cudaSuccess)return false;
        d.launch_down(lv, mc, s, d.stream_comp, receipt);
        if(cudaGetLastError()!=cudaSuccess)return false;
        if (cudaEventRecord(d.ev_comp_done[s], d.stream_comp) != cudaSuccess) return false;
        if(reuse.early&&!retire())return false;

        if (cudaStreamWaitEvent(d.stream_d2h, d.ev_comp_done[s], 0) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d.h_y_f32[s], d.d_y_f32[s], y_b, cudaMemcpyDeviceToHost, d.stream_d2h) != cudaSuccess) return false;
        if (cudaEventRecord(d.ev_d2h_done[s], d.stream_d2h) != cudaSuccess) return false;

        slot_state[s] = {m0, mc, true};
    }

    const int first_drain = (nchunks >= 2) ? ((nchunks - 2) & 1) : ((nchunks - 1) & 1);
    for (int k = 0; k < 2; ++k) {
        const int s = (first_drain + k) & 1;
        if (slot_state[s].active) {
            if (cudaEventSynchronize(d.ev_d2h_done[s]) != cudaSuccess) return false;
            const size_t py_b = static_cast<size_t>(slot_state[s].mc) * d.H * sizeof(float);
            std::memcpy(host_y_f32 + static_cast<size_t>(slot_state[s].m0) * d.H, d.h_y_f32[s], py_b);
            slot_state[s].active = false;
        }
    }

    auto tw1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->h2d_ms = 0.0;
        stats->compute_ms = 0.0;
        stats->d2h_ms = 0.0;
        stats->total_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    commit_ampere_receipt(receipt);
    attempt.complete();
    return true;
}

int8_t*   CudaFfnEngine::pinned_x_i8() noexcept  { return impl_->execution_fault.ready()?impl_->h_x_i8[0]:nullptr; }
float* CudaFfnEngine::pinned_x_sc() noexcept {
    // The pinned API exposes stable pointers before the caller supplies M.
    if(!impl_->execution_fault.ready()||!impl_->h_x_i8[0])return nullptr;
    return I8RelayChunk{impl_->max_batch, impl_->H}.scales(impl_->h_x_i8[0]);
}
uint16_t* CudaFfnEngine::pinned_x_f16() noexcept { return impl_->execution_fault.ready()?impl_->h_x_f16[0]:nullptr; }
float*    CudaFfnEngine::pinned_y_f32() noexcept { return impl_->execution_fault.ready()?impl_->h_y_f32[0]:nullptr; }
uint16_t* CudaFfnEngine::pinned_y_f16() noexcept { return impl_->execution_fault.ready()?impl_->h_y_f16[0]:nullptr; }

RelayOwnerPhase CudaFfnEngine::finish_owner_phase() noexcept {
    return {impl_->device.finish(),impl_->pinned.finish(),impl_->host.finish()};
}
uint64_t CudaFfnEngine::vram_used_bytes() const noexcept { return impl_->device.live_bytes(); }
double   CudaFfnEngine::repack_ms() const noexcept       { return impl_->repack_ms; }
int32_t  CudaFfnEngine::hidden_size() const noexcept     { return impl_->H; }
int32_t  CudaFfnEngine::inter_nv() const noexcept        { return impl_->I_nv; }
uint32_t CudaFfnEngine::num_layers() const noexcept      { return impl_->num_layers; }
bool     CudaFfnEngine::initialized() const noexcept     { return impl_->initialized&&impl_->execution_fault.ready(); }

bool CudaFfnEngine::cleanup_complete() const noexcept {
    return !impl_||!impl_->initialized;
}
void CudaFfnEngine::destroy() noexcept {
    if (impl_) impl_->destroy();
}

} // namespace strata::kfd::cuda_ffn
