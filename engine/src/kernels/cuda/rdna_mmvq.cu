// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_q6k_head_w32_kernel<NC>: opt-in (STRATA_RDNA3_Q6K_HEAD_W32=1) RDNA3 Wave32 Q6_K output-head GEMV (128-bit loads, Wave32 shuffle reduction)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel<NT>: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/q6_head_dpp.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "../hip/rdna_kq_wave2_gfx1101.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"
#include "../hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
#endif
#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr uint32_t kEnvInitBit     = 1u << 0;
constexpr uint32_t kEnvQ6kSet      = 1u << 1;
constexpr uint32_t kEnvQ6kVal      = 1u << 2;
constexpr uint32_t kEnvFastDecSet  = 1u << 3;
constexpr uint32_t kEnvFastDecVal  = 1u << 4;
constexpr uint32_t kEnvHeadW32     = 1u << 5;
constexpr uint32_t kEnvNtMoeSet    = 1u << 6;
constexpr uint32_t kEnvNtMoeVal    = 1u << 7;
constexpr uint32_t kEnvNtMmvqSet   = 1u << 8;
constexpr uint32_t kEnvNtMmvqVal   = 1u << 9;
constexpr uint32_t kEnvKqAll       = 1u << 10;
constexpr uint32_t kEnvQ6kV2       = 1u << 11;
constexpr uint32_t kEnvQ80Wmma     = 1u << 12;
constexpr uint32_t kEnvHeadDpp     = 1u << 13;
constexpr uint32_t kEnvKqUseDsY    = 1u << 14;

inline int env_tristate_cold(const char* name) noexcept {
    const int tri = strata::common::detail::env_flag_tristate(name);
    if (tri >= 0) return tri;
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? 0 : -1;
}

uint32_t load_rdna_mmvq_env_bits() noexcept {
    static std::atomic<uint32_t> s_bits{0u};
    uint32_t b = s_bits.load(std::memory_order_acquire);
    if ((b & kEnvInitBit) != 0u) return b;

    uint32_t v = kEnvInitBit;
    if (const int t = env_tristate_cold("STRATA_RDNA_Q6K"); t >= 0) {
        v |= kEnvQ6kSet | (t ? kEnvQ6kVal : 0u);
    }
    if (const int t = env_tristate_cold("STRATA_HIP_FAST_DEC"); t >= 0) {
        v |= kEnvFastDecSet | (t ? kEnvFastDecVal : 0u);
    }
    if (env_tristate_cold("STRATA_RDNA3_Q6K_HEAD_W32") == 1) {
        v |= kEnvHeadW32;
    }
    if (const int t = env_tristate_cold("STRATA_RDNA3_NT_MOE_LOAD"); t >= 0) {
        v |= kEnvNtMoeSet | (t ? kEnvNtMoeVal : 0u);
    }
    if (const int t = env_tristate_cold("STRATA_MMVQ_NT_WEIGHTS"); t >= 0) {
        v |= kEnvNtMmvqSet | (t ? kEnvNtMmvqVal : 0u);
    }
    if (env_tristate_cold("STRATA_RDNA_KQ_ALL") == 1) {
        v |= kEnvKqAll;
    }
    if (env_tristate_cold("STRATA_RDNA_Q6K_V2") == 1) {
        v |= kEnvQ6kV2;
    }
    if (env_tristate_cold("STRATA_RDNA_Q80_WMMA") != 0) {
        v |= kEnvQ80Wmma;
    }

    if (env_tristate_cold("STRATA_RDNA3_Q6K_HEAD_DPP") == 1) {
        v |= kEnvHeadDpp;
    }
    if (env_tristate_cold("STRATA_KQ_USE_DS_Y") == 1) {
        v |= kEnvKqUseDsY;
    }

    s_bits.store(v, std::memory_order_release);
    return v;
}

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "rdna_mmvq requires Wave32 on RDNA3/RDNA4");
#endif

#if defined(__gfx1101__)
#define STRATA_MMVQ_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_MMVQ_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

__device__ __forceinline__ float wsum32(float v) {
    return strata::core::wave32_reduce_sum_f32_asc(v);
}

#ifndef STRATA_RDNA3_NT_MOE_LOAD
#define STRATA_RDNA3_NT_MOE_LOAD 0
#endif

__device__ __forceinline__ uint16_t ld16u(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint64_t ld64u(const uint8_t* p) {
    uint64_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 ld128u(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

typedef uint32_t mmvq_u32x4 __attribute__((ext_vector_type(4)));

// RDNA3/RDNA4 (gfx11xx/gfx12xx) weight loaders. When NT=true (opt-in STRATA_MMVQ_NT_WEIGHTS=1),
// uses nontemporal streaming loads for large (>64 MiB MALL) dense matrices when aligned (Delta-KLD = 0.0).
template <bool NT = false>
__device__ __forceinline__ uint8_t ld8w(const uint8_t* p) {
    return *p;
}

template <bool NT = false>
__device__ __forceinline__ uint16_t ld16w(const uint8_t* p) {
    return ld16u(p);
}

template <bool NT = false>
__device__ __forceinline__ uint32_t ld32w(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (NT) {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)
            return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
    }
#endif
    return ld32u(p);
}

template <bool NT = false>
__device__ __forceinline__ uint64_t ld64w(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (NT) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        if ((a & 7u) == 0u) return __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
        if ((a & 3u) == 0u) {
            const auto* q = reinterpret_cast<const uint32_t*>(p);
            return uint64_t(__builtin_nontemporal_load(q)) | (uint64_t(__builtin_nontemporal_load(q + 1)) << 32);
        }
    }
#endif
    return ld64u(p);
}

template <bool NT = false>
__device__ __forceinline__ uint4 ld128w(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (NT) {
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const mmvq_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const mmvq_u32x4*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
#endif
    return ld128u(p);
}

__device__ __forceinline__ int q6k_unpack4(uint32_t ql_w, uint32_t qh_w, int ql_shift, int qh_shift) {
    const uint32_t lo = (ql_w >> ql_shift) & 0x0f0f0f0fu;
    const uint32_t hi = ((qh_w >> qh_shift) & 0x03030303u) << 4;
    return (int) (((lo | hi) + 0x60606060u) ^ 0x80808080u);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

// Full-logit alternative to raw v1. The 210-byte stride only promises
// halfword alignment; never round a pointer down or read outside the block.
// 24 lanes load QL/QH and two load the scales, without duplicate owners.
// Each row keeps v1's lane partition, FMA sequence and ascending reduction.
template<int NC, int Rows>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, 2) rdna_q6k_wide_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_out) {
    namespace qr = q6_head_reduce;
    const int lane = threadIdx.x & 31;
    const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * Rows;
    if (first >= n_out) return;
    constexpr int blocks = qr::width / QK;
    constexpr int xs = qr::width / 32;
    const int qd = (lane >> 2) & 3, hs = 2 * qd, ns = qd >= 2 ? 4 : 0;
    const int x_byte = (lane & 3) * 8;
    const int lane_off = lane * 8;
    const int lane_lo = qr::low_lane(lane);
    const int lane_hi = qr::high_lane(lane);
    const int lane_sc = qr::scale_lane(lane);
    const Q81* x_sb = x + (lane >> 2);
    const uint8_t* w_base = w + (size_t) first * blocks * BB_Q6K;
    float acc[Rows][NC] = {};
#pragma unroll 2
    for (int sb = 0; sb < blocks; ++sb, x_sb += 8) {
        uint64_t act[NC];
        float scale[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = x_sb + (size_t) c * xs;
            act[c] = ld64u(reinterpret_cast<const uint8_t*>(xb->qs) + x_byte);
            scale[c] = __low2float(xb->ds);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto* b = w_base + ((size_t) r * blocks + sb) * BB_Q6K;
            using U64A2 = uint64_t __attribute__((aligned(2), may_alias));
            const unsigned long long data = lane < 26 ?
                *reinterpret_cast<const U64A2*>(b + lane_off) : 0;
            const auto lo = __shfl(data, lane_lo, 32);
            const auto hi = __shfl(data, lane_hi, 32);
            const int sc = qr::scale_byte(__shfl(data, lane_sc, 32), lane);
            const int w0 = q6k_unpack4(uint32_t(lo), uint32_t(hi), ns, hs);
            const int w1 = q6k_unpack4(uint32_t(lo >> 32), uint32_t(hi >> 32), ns, hs);
            const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
            const float ds = d * float(sc);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int dot = dot4_s8(w0, int(uint32_t(act[c])), 0);
                dot = dot4_s8(w1, int(uint32_t(act[c] >> 32)), dot);
                acc[r][c] = fmaf(ds * scale[c], float(dot), acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (lane == 0) y[(size_t) c * (size_t) n_out + (size_t) (first + r)] = v;
        }
    }
}

template <int NC, bool NT = false, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, 2) rdna_q6k_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = lane >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* b = w + (size_t) row * nsb * BB_Q6K;
    const Q81* x_sb = x + xb;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb, b += BB_Q6K, x_sb += 8) {
        const uint64_t l64 = ld64w<NT>(b + ql_off);
        const uint64_t h64 = ld64w<NT>(b + qh_off);
        const uint32_t l0 = (uint32_t) l64, l1 = (uint32_t) (l64 >> 32);
        const uint32_t h0 = (uint32_t) h64, h1 = (uint32_t) (h64 >> 32);
        const int sc = (int) (int8_t) ld8w<false>(b + sc_off);
        const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
        const int w0 = q6k_unpack4(l0, h0, ns, hs);
        const int w1 = q6k_unpack4(l1, h1, ns, hs);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x_sb + (size_t) c * xs;
            const uint64_t q64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + l);
            int s = dot4_s8(w0, (int) (uint32_t) q64, 0);
            s = dot4_s8(w1, (int) (uint32_t) (q64 >> 32), s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int NC, bool NT = false, int UNR = (NC <= 2 ? 2 : 1)>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_v2_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int half_sb = lane >> 4;
    const int t16 = lane & 15;
    const int n = t16 >> 3, qd0 = (t16 >> 2) & 1, l = (t16 & 3) * 8;
    const int ql_off = n * 64 + qd0 * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off0 = 192 + n * 8 + (l >> 4) + 2 * qd0;
    const int xb0 = n * 4 + qd0, xi_b = l;
    const int hs0 = 2 * qd0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* b = w + ((size_t) row * nsb + half_sb) * BB_Q6K;
    const Q81* x_sb = x + (size_t) half_sb * 8 + xb0;
#pragma unroll UNR
    for (int sb = half_sb; sb < nsb; sb += 2, b += 2 * BB_Q6K, x_sb += 16) {
        const uint64_t l64 = ld64w<NT>(b + ql_off);
        const uint64_t h64 = ld64w<NT>(b + qh_off);
        const uint32_t l0 = (uint32_t) l64, l1 = (uint32_t) (l64 >> 32);
        const uint32_t h0 = (uint32_t) h64, h1 = (uint32_t) (h64 >> 32);
        const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
        const float ds0 = d * (float) (int8_t) ld8w<false>(b + sc_off0);
        const float ds2 = d * (float) (int8_t) ld8w<false>(b + sc_off0 + 4);
        const int w00 = q6k_unpack4(l0, h0, 0, hs0);
        const int w01 = q6k_unpack4(l1, h1, 0, hs0);
        const int w20 = q6k_unpack4(l0, h0, 4, hs0 + 4);
        const int w21 = q6k_unpack4(l1, h1, 4, hs0 + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8_0 = x_sb + (size_t) c * xs;
            const uint64_t q0 = ld64u(reinterpret_cast<const uint8_t*>(xb8_0->qs) + xi_b);
            int s0 = dot4_s8(w00, (int) (uint32_t) q0, 0);
            s0 = dot4_s8(w01, (int) (uint32_t) (q0 >> 32), s0);
            acc[c] = fmaf(ds0 * __low2float(xb8_0->ds), (float) s0, acc[c]);

            const Q81* xb8_2 = xb8_0 + 2;
            const uint64_t q2 = ld64u(reinterpret_cast<const uint8_t*>(xb8_2->qs) + xi_b);
            int s2 = dot4_s8(w20, (int) (uint32_t) q2, 0);
            s2 = dot4_s8(w21, (int) (uint32_t) (q2 >> 32), s2);
            acc[c] = fmaf(ds2 * __low2float(xb8_2->ds), (float) s2, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// Reuse raw QH dwords across paired lanes and the QL alignment carry across
// neighboring lanes. All loads in this body are at least DWORD-aligned.
// The only QH overfetch is the carry dword of each 8-B half, at most
// reaching the first scale dword. There is no access outside the GGUF row.
#if defined(__gfx1101__)
__device__ __forceinline__ void q6_head_dpp_load(const uint8_t* row, int sb, int lane, uint4& ql, uint4& qh) {
    namespace q = q6_head_dpp;
    using Aligned128 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    using Aligned64 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    const uint8_t* base = row + q::aligned_block(sb);
    const auto ql_raw = *reinterpret_cast<const Aligned128*>(base + q::ql_offset(lane));
    const uint8_t* hp = base + q::qh_pair_offset(lane);
    const auto qh_raw = *reinterpret_cast<const Aligned64*>(hp);
    const uint32_t qh_carry = *reinterpret_cast<const uint32_t*>(hp + 8);

    // The wave stays full during both fixed passes, irrespective of the
    // partially occupied last workgroup. Keep exchanges convergent.
    const uint32_t peer0 = __builtin_amdgcn_mov_dpp8(qh_raw[0], q::kPair);
    const uint32_t peer1 = __builtin_amdgcn_mov_dpp8(qh_raw[1], q::kPair);
    const uint32_t peer_carry = __builtin_amdgcn_mov_dpp8(qh_carry, q::kPair);
    const uint32_t ql_ahead = __builtin_amdgcn_mov_dpp8(ql_raw[0], q::kAhead);
    const uint32_t qh_first = __builtin_amdgcn_mov_dpp8(qh_raw[0], q::kFirst);
    const uint32_t end = (lane & 7) != 7 ? ql_ahead : qh_first;
    const bool hi = q::pair_hi(lane);
    const uint32_t h0 = hi ? peer0 : qh_raw[0];
    const uint32_t h1 = hi ? peer1 : qh_raw[1];
    const uint32_t h2 = hi ? qh_raw[0] : peer0;
    const uint32_t h3 = hi ? qh_raw[1] : peer1;
    const uint32_t h4 = hi ? qh_carry : peer_carry;
    const bool shift = q::half_aligned(sb);
    ql = make_uint4(q::align_word(ql_raw[0], ql_raw[1], shift), q::align_word(ql_raw[1], ql_raw[2], shift),
                    q::align_word(ql_raw[2], ql_raw[3], shift), q::align_word(ql_raw[3], end, shift));
    qh = make_uint4(q::align_word(h0, h1, shift), q::align_word(h1, h2, shift),
                    q::align_word(h2, h3, shift), q::align_word(h3, h4, shift));
}
#endif

// Opt-in (STRATA_RDNA3_Q6K_HEAD_W32=1, default OFF) RDNA3 gfx1101 Wave32 Q6_K output-head GEMV:
//   - 1 Wave32 (32 lanes) per output row; 8 lanes cooperatively cover 1 Q6_K superblock (4 superblocks/iter)
//   - 128-bit coalesced loads (uint4) for ql[128], qh[64], and Q8_1 qs[32] (exact 16-elem Q6_K scale alignment)
//   - Explicit Wave32 DPP reduction (zero Wave64 assumptions), FP32-equivalent math
template <int NC, bool NT = false, int UNR = (NC <= 2 ? 2 : 1), bool DppFetch = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_head_w32_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = DppFetch ? 8 : n_in / QK, xs = DppFetch ? 64 : n_in / 32;
    const int sb0 = lane >> 3;
    const int t8 = lane & 7;
    const int n = t8 >> 2;
    const int qd0 = (t8 >> 1) & 1;
    const int half16 = t8 & 1;
    const int l = half16 << 4;
    const int ql_off = t8 << 4;
    const int qh_off = 128 + (n << 5) + l;
    const int sc_off0 = 192 + (n << 3) + (qd0 << 1) + half16;
    const int xb0 = (n << 2) + qd0;
    const int hs0 = qd0 << 1;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
    const uint8_t* b = wr + (size_t) sb0 * BB_Q6K;
    const Q81* x_sb = x + (size_t) sb0 * 8 + xb0;
#pragma unroll UNR
    for (int sb = sb0; sb < nsb; sb += 4, b += 4 * BB_Q6K, x_sb += 32) {
        uint4 l128, h128;
#if defined(__gfx1101__)
        if constexpr (DppFetch) {
            q6_head_dpp_load(wr, sb, lane, l128, h128);
        } else
#endif
        {
            l128 = ld128w<NT>(b + ql_off);
            h128 = ld128w<NT>(b + qh_off);
        }
        // Keep shared superblock scales cached across the 8-lane group.
        const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
        const float ds0 = d * (float) (int8_t) ld8w<false>(b + sc_off0);
        const float ds2 = d * (float) (int8_t) ld8w<false>(b + sc_off0 + 4);
        const int w00 = q6k_unpack4(l128.x, h128.x, 0, hs0);
        const int w01 = q6k_unpack4(l128.y, h128.y, 0, hs0);
        const int w02 = q6k_unpack4(l128.z, h128.z, 0, hs0);
        const int w03 = q6k_unpack4(l128.w, h128.w, 0, hs0);
        const int w20 = q6k_unpack4(l128.x, h128.x, 4, hs0 + 4);
        const int w21 = q6k_unpack4(l128.y, h128.y, 4, hs0 + 4);
        const int w22 = q6k_unpack4(l128.z, h128.z, 4, hs0 + 4);
        const int w23 = q6k_unpack4(l128.w, h128.w, 4, hs0 + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8_0 = x_sb + (size_t) c * xs;
            const uint4 q0 = ld128u(reinterpret_cast<const uint8_t*>(xb8_0->qs) + l);
            int s0 = dot4_s8(w00, (int) q0.x, 0);
            s0 = dot4_s8(w01, (int) q0.y, s0);
            s0 = dot4_s8(w02, (int) q0.z, s0);
            s0 = dot4_s8(w03, (int) q0.w, s0);
            acc[c] = fmaf(ds0 * __low2float(xb8_0->ds), (float) s0, acc[c]);

            const Q81* xb8_2 = xb8_0 + 2;
            const uint4 q2 = ld128u(reinterpret_cast<const uint8_t*>(xb8_2->qs) + l);
            int s2 = dot4_s8(w20, (int) q2.x, 0);
            s2 = dot4_s8(w21, (int) q2.y, s2);
            s2 = dot4_s8(w22, (int) q2.z, s2);
            s2 = dot4_s8(w23, (int) q2.w, s2);
            acc[c] = fmaf(ds2 * __low2float(xb8_2->ds), (float) s2, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // Branchless 3-op bytewise two's complement (each byte in g is strictly positive 1..15)
    const uint32_t t = ((mask4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (t * 0xFFu)) + t);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, bool NT = false, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)), bool UseDsY = false>
__device__ __forceinline__ void rdna_kq_row_body(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int row, int lane, const uint32_t* __restrict__ s_grid) {
    constexpr int BB_ = KFmt<FMT>::B;
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l = lane & 3, l0 = l * 8;
    // Loop-invariant lane offsets and shift counts (bit-exact hoisting).
    [[maybe_unused]] const int iq3s_qs_off = 2 + 8 * j + 2 * l;
    [[maybe_unused]] const int iq3s_qh_off = 66 + j;
    [[maybe_unused]] const int iq3s_sg_off = 74 + 4 * j + l;
    [[maybe_unused]] const int iq3s_qh_sh1 = 8 - 2 * l;
    [[maybe_unused]] const int iq3s_qh_sh2 = 7 - 2 * l;
    [[maybe_unused]] const int iq3s_sc_off = 106 + (j >> 1);
    const int nibble_sh                    = 4 * (j & 1);
    [[maybe_unused]] const int iq4xs_hl    = (l0 >= 16) ? 4 : 0;
    [[maybe_unused]] const int iq4xs_q_off = 8 + 16 * j + (l0 & 15);
    [[maybe_unused]] const int iq4xs_ls_off = 4 + (j >> 1);
    [[maybe_unused]] const int iq4xs_sh_sh = 2 * j;
    [[maybe_unused]] const int kq_q_lane   = (FMT == 12 ? 2 : 6) + (j >> 1) * 4 + l;
    [[maybe_unused]] const int kq_h_lane   = 2 + l;
    [[maybe_unused]] const int kq_sc_shift = (j & 3) << 3;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* b = w + (size_t) row * nsb * BB_;
    const Q81* x_sb = x + j;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb, b += BB_, x_sb += 8) {
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const uint16_t qs16 = ld16w<NT>(b + iq3s_qs_off);
            const int qh = ld8w<NT>(b + iq3s_qh_off);
            const uint32_t sg = ld8w<NT>(b + iq3s_sg_off);
            const uint32_t g1 = s_grid[(qs16 & 0xFFu) | ((qh << iq3s_qh_sh1) & 0x100)];
            const uint32_t g2 = s_grid[(qs16 >> 8) | ((qh << iq3s_qh_sh2) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (ld8w<false>(b + iq3s_sc_off) >> nibble_sh) & 0x0f;
            f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const uint64_t q64 = ld64w<NT>(b + iq4xs_q_off);
            const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32);
            w0 = (int) iq4_lut4((q0 >> iq4xs_hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> iq4xs_hl) & 0x0f0f0f0fu);
            const uint16_t sh = ld16w<false>(b + 2);
            const int ls = ((ld8w<false>(b + iq4xs_ls_off) >> nibble_sh) & 0xf) | (((sh >> iq4xs_sh_sh) & 3) << 4);
            f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (ls - 32);
        } else {
            // Coalesced zero-duplication warp load: Q4_K 144 B = 18 x 8 B, Q5_K 176 B = 22 x 8 B.
            // Eliminates 2x qs, 8x qh, and 32x header duplicate loads per superblock (4-byte aligned guaranteed).
            constexpr int kWords = (FMT == 12) ? 18 : 22;
            using U64A4 = uint64_t __attribute__((aligned(4), may_alias));
            const unsigned long long data = (lane < kWords) ? *reinterpret_cast<const U64A4*>(b + lane * 8) : 0ull;
            const uint64_t hdr0 = __shfl(data, 0, 32);
            const uint64_t hdr1 = __shfl(data, 1, 32);
            const uint64_t q64  = __shfl(data, kq_q_lane, 32);
            uint32_t v0 = ((uint32_t) q64 >> nibble_sh) & 0x0f0f0f0fu;
            uint32_t v1 = ((uint32_t) (q64 >> 32) >> nibble_sh) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                const uint64_t h64 = __shfl(data, kq_h_lane, 32);
                v0 |= (((uint32_t) h64 >> j) & 0x01010101u) << 4;
                v1 |= (((uint32_t) (h64 >> 32) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t dm_raw = (uint32_t) hdr0;
            const uint32_t s0 = (uint32_t) (hdr0 >> 32);
            const uint32_t s1 = (uint32_t) hdr1;
            const uint32_t b0 = (s0 >> kq_sc_shift) & 0xffu;
            const uint32_t b1 = (s1 >> kq_sc_shift) & 0xffu;
            int sc, m;
            if (j < 4) {
                sc = (int) (b0 & 63u);
                m = (int) (b1 & 63u);
            } else {
                const uint32_t b2 = ((uint32_t) (hdr1 >> 32) >> kq_sc_shift) & 0xffu;
                sc = (int) ((b2 & 0x0Fu) | ((b0 >> 6) << 4));
                m = (int) ((b2 >> 4) | ((b1 >> 6) << 4));
            }
            const float2 dm = make_float2(__half2float(__ushort_as_half((uint16_t) dm_raw)),
                                          __half2float(__ushort_as_half((uint16_t) (dm_raw >> 16))));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x_sb + (size_t) c * xs;
            const uint64_t xq64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + l0);
            const int xq0 = (int) (uint32_t) xq64, xq1 = (int) (uint32_t) (xq64 >> 32);
            int s1 = dot4_s8(w0, xq0, 0);
            s1 = dot4_s8(w1, xq1, s1);
            if constexpr (FMT == 23 || FMT == 21) {
                const float d8 = __low2float(xb8->ds);
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else if constexpr (UseDsY) {
                // Lean 4 Theorem 50: reuse precomputed Q8_1::ds.y = d8 * sum(qs[0..31]) once on lane l==0,
                // branchless (zero s_and_saveexec inside inner loop) eliminating all 2*NC dot4_s8(0x01010101).
                const float2 ds = __half22float2(xb8->ds);
                acc[c] = fmaf(ds.x * f1, (float) s1, acc[c]);
                acc[c] = fmaf(l == 0 ? -f2 : 0.0f, ds.y, acc[c]);
            } else {
                const float d8 = __low2float(xb8->ds);
                int s2 = dot4_s8(0x01010101, xq0, 0);
                s2 = dot4_s8(0x01010101, xq1, s2);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT, int NC, bool NT = false, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)), bool UseDsY = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, 2) rdna_kq_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    alignas(16) __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    static_assert(sizeof(s_grid) <= kGfx1101MaxLdsBytes, "rdna_kq_kernel LDS exceeds gfx1101 64 KB/CU");
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        STRATA_HIP_LDS_BARRIER();
    }
    rdna_kq_row_body<FMT, NC, NT, UNR, UseDsY>(w, x, y, n_in, n_out, row, lane, s_grid);
}

// Lean 4 Theorem 56: multi-projection fused Q4_K/Q5_K decode GEMV (e.g. QKV+Z or Q+K+V at T=2..8).
// Each workgroup belongs strictly to one projection and executes the bitwise-identical rdna_kq_row_body.
struct KqFusedArgs {
    const uint8_t* w0; float* y0; int r0; int b1;
    const uint8_t* w1; float* y1; int r1; int b2;
    const uint8_t* w2; float* y2; int r2;
};

template <int FMT, int NC, bool UseDsY = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_kq_fused_kernel(
    KqFusedArgs args, const Q81* __restrict__ x, int n_in) {
    const int bid = (int) blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint8_t* w;
    float* y;
    int n_out, local_bid;
    if (bid >= args.b2) {
        w = args.w2; y = args.y2; n_out = args.r2; local_bid = bid - args.b2;
    } else if (bid >= args.b1) {
        w = args.w1; y = args.y1; n_out = args.r1; local_bid = bid - args.b1;
    } else {
        w = args.w0; y = args.y0; n_out = args.r0; local_bid = bid;
    }
    constexpr int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2);
    rdna_kq_row_body<FMT, NC, false, UNR, UseDsY>(w, x, y, n_in, n_out, local_bid * 8 + warp, lane, nullptr);
}

template <int FMT, bool NT, bool UseDsY = false>
void kq_launch_slice_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (n_out <= 0 || ncols <= 0) return;
    const unsigned blocks = (unsigned) (((uint64_t) n_out + 7u) / 8u);
    constexpr int U1 = (FMT == 21 ? 2 : 5);
    constexpr int U3 = (FMT == 21 ? 2 : 3);
    constexpr int U5 = 2;
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1, NT, U1, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_kq_kernel<FMT, 2, NT, U1, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_kq_kernel<FMT, 3, NT, U3, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_kq_kernel<FMT, 4, NT, U3, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_kq_kernel<FMT, 5, NT, U5, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_kq_kernel<FMT, 6, NT, U5, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 7: rdna_kq_kernel<FMT, 7, NT, U5, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_kq_kernel<FMT, 8, NT, U5, UseDsY><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, bool use_ds_y = false) {
    if constexpr (FMT == 12 || FMT == 13) {
        if (use_ds_y) { kq_launch_slice_nt<FMT, false, true>(wb, x, y, n_in, n_out, ncols, s); return; }
    }
    kq_launch_slice_nt<FMT, false, false>(wb, x, y, n_in, n_out, ncols, s);
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
template <bool NT = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(128, 4) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    // Double-buffered LDS with +1 int32 stride padding (9 dwords, gcd(9, 32) == 1):
    // eliminates 4-way bank conflicts AND halves STRATA_HIP_LDS_BARRIER() count from 2 to 1 per K-block (1280 B total LDS).
    constexpr int kSxStride = 9;
    alignas(16) __shared__ int s_x[2][16][kSxStride];  // [buf][col 0..15][8 int32 + 1 pad]
    alignas(16) __shared__ float s_xd[2][16];          // [buf][col 0..15] q8_1 scale
    static_assert(sizeof(s_x) + sizeof(s_xd) <= kGfx1101MaxLdsBytes,
                  "rdna_q80_wmma_t8_kernel LDS exceeds gfx1101 64 KB/CU");

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int sc = tid >> 3;
    const int si = tid & 7;
    const int row = row0 + r16;
    const Q81* x_col = x + (size_t) sc * nb;
    const Q80* w_row = w + (size_t) row * nb;

    for (int blk = 0; blk < nb; ++blk) {
        const int buf = blk & 1;
        // Cooperatively stage ncols x 32 int8 activations + scales into alternating LDS buffer (cached).
        if (sc < ncols) {
            const Q81* xb = x_col + blk;
            s_x[buf][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[buf][sc] = __low2float(xb->ds);
        } else {
            s_x[buf][sc][si] = 0;
            if (si == 0) s_xd[buf][sc] = 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();

        // Load 16 rows x 32 int8 weights for this wave via MALL-preserving cached 128-bit loads.
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w_row + blk;
            wd = __half2float(wb->d);
            const auto* q8 = reinterpret_cast<const uint8_t*>(wb->qs);
            const uint4 lo = ld128w<NT>(q8);
            const uint4 hi = ld128w<NT>(q8 + 16);
            a0[0] = (int) lo.x; a0[1] = (int) lo.y; a0[2] = (int) lo.z; a0[3] = (int) lo.w;
            a1[0] = (int) hi.x; a1[1] = (int) hi.y; a1[2] = (int) hi.z; a1[3] = (int) hi.w;
        }
        v4i b0 = {s_x[buf][r16][0], s_x[buf][r16][1], s_x[buf][r16][2], s_x[buf][r16][3]};
        v4i b1 = {s_x[buf][r16][4], s_x[buf][r16][5], s_x[buf][r16][6], s_x[buf][r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[buf][r16];
        const int wd_bits = __float_as_int(wd);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wd0 = __int_as_float(__builtin_amdgcn_readlane(wd_bits, 2 * k));
            const float wd1 = __int_as_float(__builtin_amdgcn_readlane(wd_bits, 2 * k + 1));
            const float wdk = half ? wd1 : wd0;
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

uint8_t query_arch_flags() {
    static std::atomic<uint8_t> cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0u;
    }
    uint8_t flags = cache[dev].load(std::memory_order_acquire);
    if ((flags & 1u) == 0u) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0u;
        }
        flags = 1u;
        if (gfx_arch_is_gfx11_wmma(p.gcnArchName)) flags |= 2u;
        if (gfx_arch_is_gfx12(p.gcnArchName)) flags |= 4u;
        if (gfx_arch_is(p.gcnArchName, "gfx1101") && p.warpSize == 32) flags |= 8u;
        cache[dev].store(flags, std::memory_order_release);
    }
    return flags;
}

inline bool rdna_q6k_enabled_bits(uint32_t env_bits, uint8_t arch_flags) noexcept {
    if ((env_bits & kEnvQ6kSet) != 0u) return (env_bits & kEnvQ6kVal) != 0u;
    if ((env_bits & kEnvFastDecSet) != 0u) return ((env_bits & kEnvFastDecVal) != 0u) && ((arch_flags & 6u) != 0u);
    return false;
}

constexpr size_t kRdnaNtLargeWeightBytes = 32ull << 20;  // 32 MiB threshold (e.g. lm_head 415 MB) to keep 64 MiB MALL clean

inline bool rdna3_q6k_head_w32_enabled(uint32_t env_bits, uint8_t arch_flags) noexcept {
    return ((env_bits & kEnvHeadW32) != 0u) && ((arch_flags & 6u) != 0u);
}

inline bool rdna3_use_nt_weights(size_t weight_bytes, uint32_t env_bits, uint8_t arch_flags) noexcept {
    if ((arch_flags & 6u) == 0u) return false;
    if ((env_bits & kEnvNtMoeSet) != 0u) return (env_bits & kEnvNtMoeVal) != 0u;
    if ((env_bits & kEnvNtMmvqSet) != 0u) return (env_bits & kEnvNtMmvqVal) != 0u;
#if defined(STRATA_RDNA3_NT_MOE_LOAD) && STRATA_RDNA3_NT_MOE_LOAD
    return true;
#else
    return weight_bytes >= kRdnaNtLargeWeightBytes;
#endif
}

template <int NC, bool NT>
void q6k_launch_nc(bool use_head_w32, bool use_v2, unsigned blocks, cudaStream_t s,
                   const uint8_t* wb, const Q81* xc, float* yc, int n_in, int n_out) {
    if (use_head_w32) {
        rdna_q6k_head_w32_kernel<NC, NT><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out);
    } else if (use_v2) {
        rdna_q6k_v2_kernel<NC, NT><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out);
    } else {
        rdna_q6k_kernel<NC, NT><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out);
    }
}

template <bool NT>
void q6k_launch_slice_nt(bool use_head_w32, bool use_v2, unsigned blocks, int nc, cudaStream_t s,
                         const uint8_t* wb, const Q81* xc, float* yc, int n_in, int n_out) {
    if (blocks == 0u || nc <= 0) return;
    switch (nc) {
        case 1: q6k_launch_nc<1, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 2: q6k_launch_nc<2, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 3: q6k_launch_nc<3, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 4: q6k_launch_nc<4, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 5: q6k_launch_nc<5, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 6: q6k_launch_nc<6, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        case 7: q6k_launch_nc<7, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
        default: q6k_launch_nc<8, NT>(use_head_w32, use_v2, blocks, s, wb, xc, yc, n_in, n_out); break;
    }
}

}  // namespace

bool rdna_q6k_enabled() {
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if ((env_bits & kEnvQ6kSet) != 0u) return (env_bits & kEnvQ6kVal) != 0u;
    if ((env_bits & kEnvFastDecSet) != 0u) return ((env_bits & kEnvFastDecVal) != 0u) && ((query_arch_flags() & 6u) != 0u);
    return false;
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!w || !xq || !y || n_in <= 0 || n_out <= 0 || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if (!rdna_q6k_enabled_bits(env_bits, query_arch_flags())) return false;
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    const uintptr_t w_align_mask = (type == 12 || type == 13) ? 3u : 1u;
    if ((reinterpret_cast<uintptr_t>(w) & w_align_mask) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const bool kq_all = (env_bits & kEnvKqAll) != 0u;
    const bool use_ds_y = (env_bits & kEnvKqUseDsY) != 0u;
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const uint32_t w8_11_kq_mask = strata::swift_bridge::w8_to_w11_active_mask();
    const bool w8_mul24_on = (w8_11_kq_mask & (1u << strata::swift_bridge::kW8Mul24KquantWmma)) != 0u;
    const bool w9_split_gu_on = (w8_11_kq_mask & (1u << strata::swift_bridge::kW9SplitGateUpMmvq)) != 0u;
    (void) w8_mul24_on;
    (void) w9_split_gu_on;
    if (strata::kernels::swift_w7_kq_gr_bridge::w7_kq_bridge_eligible(type, n_in, n_out, ncols) &&
        type == 12 && ncols == 1 &&
        strata::kernels::swift_w7_kq_gr_bridge::try_launch_swift_w7_kq_q4k_4row(
            wb, x, y, n_in, n_out, ncols, s)) {
        return true;
    }
#endif
    if ((type == 12 || type == 13) && !kq_all && (ncols < 2 || (n_out < 4096 && ncols < 3))) return false;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        switch (type) {
            case 12: kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, use_ds_y); break;
            case 13: kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, use_ds_y); break;
            case 23: kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s); break;
            case 21: kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s); break;
            case 8:
            case 18:
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!w || !xq || !y || n_in <= 0 || n_out <= 0 || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    const uint8_t arch_flags = query_arch_flags();
    const bool use_head_w32 = rdna3_q6k_head_w32_enabled(env_bits, arch_flags);
    if (!use_head_w32 && !rdna_q6k_enabled_bits(env_bits, arch_flags)) return false;
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u || (reinterpret_cast<uintptr_t>(w) & 1u) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) (((uint64_t) n_out + 7u) / 8u);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const bool use_v2 = (env_bits & kEnvQ6kV2) != 0u;
    const bool use_nt = rdna3_use_nt_weights((size_t) n_out * (size_t) (n_in / QK) * BB_Q6K, env_bits, arch_flags);
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const bool w7_q6k_eligible =
        strata::kernels::swift_w7_kq_gr_bridge::w7_kq_bridge_eligible(14, n_in, n_out, ncols);
    (void) w7_q6k_eligible;
#endif
    if (use_nt && !use_head_w32 && !use_v2 && n_out >= 65536 && (arch_flags & 8u)) {
        namespace qr = q6_head_reduce;
        const char* const mode = []() -> const char* {
            const char* m = std::getenv("STRATA_RDNA3_Q6K_HEAD_WIDE");
            if (!m || m[1] != '\0') return nullptr;
            if (m[0] == '0') return "0";
            if (m[0] == '1') return "1";
            if (m[0] == '2') return "2";
            return nullptr;
        }();
        const int rows = qr::wide_rows(mode, n_in, n_out, ncols);
        if (rows) {
            strata::dispatch::kernel(strata::dispatch::kHead, 55 + rows, 14, n_in, n_out, ncols);
            const unsigned groups = (unsigned(n_out / rows) + 7u) / 8u;
            auto launch = [&]<int R>() {
                if (ncols == 1) rdna_q6k_wide_kernel<1, R><<<groups, 256, 0, s>>>(wb, x, y, n_out);
                else if (ncols == 2) rdna_q6k_wide_kernel<2, R><<<groups, 256, 0, s>>>(wb, x, y, n_out);
                else rdna_q6k_wide_kernel<3, R><<<groups, 256, 0, s>>>(wb, x, y, n_out);
            };
            if (rows == 1) launch.template operator()<1>();
            else launch.template operator()<2>();
            qr::note_wide_route(rows == 1 ? qr::WideRoute::wide1 : qr::WideRoute::wide2);
            return cudaGetLastError() == cudaSuccess;
        }
        // The reference must pass the same gfx/shape checks. A different
        // route reached on B is never reported as proof of A.
        if (mode && mode[0] == '0' && !mode[1] && qr::wide_rows("1", n_in, n_out, ncols))
            qr::note_wide_route(qr::WideRoute::raw_v1);
    }
    if (use_head_w32 && use_nt && (env_bits & kEnvHeadDpp) != 0 &&
        rdna_q6_head_dpp_mmvq(w, xq, y, n_in, n_out, ncols, stream)) {
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        q6k_launch_slice_nt<false>(use_head_w32, use_v2, blocks, nc, s, wb, xc, yc, n_in, n_out);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool rdna_q6_head_dpp_mmvq(const void* w, const void* xq, float* y,
                          int n_in, int n_out, int ncols, void* stream) {
    if (!q6_head_dpp::shape_ok(n_in, n_out, ncols) || !w || !xq || !y ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xq) |
          reinterpret_cast<uintptr_t>(y)) & 3u) != 0 || (query_arch_flags() & 8u) == 0) {
        return false;
    }
    const auto blocks = (static_cast<unsigned>(n_out) + 7) / 8;
    strata::dispatch::kernel(strata::dispatch::kHead, 43, 14, n_in, n_out, 1);
    rdna_q6k_head_w32_kernel<1, false, 1, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w), static_cast<const Q81*>(xq), y, n_in, n_out);
    return cudaGetLastError() == cudaSuccess;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!w || !xq || !y || n_in <= 0 || ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64 ||
        (reinterpret_cast<uintptr_t>(w) & 1u) != 0u || (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if ((env_bits & kEnvQ80Wmma) == 0u) return false;
    const uint8_t arch_flags = query_arch_flags();
    if (!rdna_q6k_enabled_bits(env_bits, arch_flags)) return false;
    if ((arch_flags & 2u) == 0u) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) (((uint64_t) n_out + 63u) / 64u);
    rdna_q80_wmma_t8_kernel<false><<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
namespace qr = q6_head_reduce;
static constexpr int q6_waves = 8;
static_assert((qr::parts * guarded_head::stripes) % q6_waves == 0);

// Row and fragment starts are multiples of eight. 210 B per block
// advances the alignment by two; never issue a misaligned typed load.
__device__ __forceinline__ uint64_t q6_payload(const uint8_t* p, int sb) {
    if ((sb & 3) == 0)
        return *reinterpret_cast<const uint64_t*>(p);
    if ((sb & 1) == 0) {
        const uint64_t lo = *reinterpret_cast<const uint32_t*>(p);
        const uint64_t hi = *reinterpret_cast<const uint32_t*>(p + 4);
        return lo | (hi << 32);
    }
    const uint64_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint64_t mid = *reinterpret_cast<const uint32_t*>(p + 2);
    const uint64_t hi = *reinterpret_cast<const uint16_t*>(p + 6);
    return lo | (mid << 16) | (hi << 48);
}

// V_PERMLANE16 selects one of sixteen DWORDs by destination nibble.
// Repeat the same selector in the low and high 8 lanes of each row.
template<uint32_t Pattern>
__device__ __forceinline__ uint64_t q6_row_broadcast(uint64_t payload) {
#if defined(__gfx1101__)
    const auto perm = [](uint32_t v) {
        return uint32_t(__builtin_amdgcn_permlane16(0, v, Pattern, Pattern, true, true));
    };
    return uint64_t(perm(uint32_t(payload))) | (uint64_t(perm(uint32_t(payload >> 32))) << 32);
#else
    const int lane = (Pattern >> (4 * (threadIdx.x & 7))) & 15;
    return __shfl(static_cast<unsigned long long>(payload), lane, 16);
#endif
}

// Exact greedy target. Every Wave32 owns Rows consecutive *complete* rows
// inside a single nonfinite stripe. Read its activation fragments just once;
// only lane zero's reduced logits contribute, as in rdna_q6k_kernel.
template<int Mode>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, 2) q6_head_partial_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ scratch) {
    const int lane = threadIdx.x & 31;
    constexpr int Rows = qr::for_mode(Mode).rows_per_wave;
    constexpr bool Wide = Mode >= 1, Bias = Mode >= 3, Local = Mode == 4;
    const int job = blockIdx.x * q6_waves + (threadIdx.x >> 5);
    static_assert(qr::vocab % (guarded_head::stripes * Rows) == 0);
    const int start = job * Rows;
    constexpr int blocks = qr::width / QK;
    static_assert(blocks == 8 && blocks * BB_Q6K % 8 == 0);
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int sc = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int hs = 2 * qd, ns = qd >= 2 ? 4 : 0;
    uint64_t tile[blocks];
    float scale[blocks];
    int bias[blocks];
    const auto dp = [](int w, int x, int sum) { return dot4_s8(w, x, sum); };
#pragma unroll
    for (int sb = 0; sb < blocks; ++sb) {
        const Q81* xb = x + sb * 8 + (lane >> 2);
        tile[sb] = ld64u(reinterpret_cast<const uint8_t*>(xb->qs) + l);
        scale[sb] = __low2float(xb->ds);
        if constexpr (Bias) bias[sb] = qr::activation_bias(tile[sb], dp);
    }
    [[maybe_unused]] const int owner_off_local = qr::row_owner_offset(lane);
    [[maybe_unused]] const int owner_off_wide  = qr::owner_offset(lane);
    [[maybe_unused]] const int lane_lo         = qr::low_lane(lane);
    [[maybe_unused]] const int lane_hi         = qr::high_lane(lane);
    [[maybe_unused]] const int lane_sc         = qr::scale_lane(lane);
    [[maybe_unused]] const int lane_off        = lane * 8;
    const uint8_t* row_ptr = w + (size_t) start * blocks * BB_Q6K;
    qr::Pick best{__int_as_float(0xff800000), qr::vocab};
#pragma unroll 1
    for (int row = start; row < start + Rows; ++row, row_ptr += (size_t) blocks * BB_Q6K) {
        float acc = 0.f;
#pragma unroll
        for (int sb = 0; sb < blocks; ++sb) {
            const uint8_t* b = row_ptr + (size_t) sb * BB_Q6K;
            // 24 payload owners in either path. Wide uses the same vector
            // request for all signed scales and d (6 bytes of overlap, no
            // overread). All lanes participate in every shuffle.
            unsigned long long payload = 0;
            float ds;
            uint64_t lo, hi;
            if constexpr (Local) {
                using U64A2 = uint64_t __attribute__((aligned(2), may_alias));
                if (owner_off_local >= 0)
                    payload = *reinterpret_cast<const U64A2*>(b + owner_off_local);
                lo = q6_row_broadcast<qr::row_ql>(payload);
                hi = q6_row_broadcast<qr::row_qh>(payload);
                const int scale_code = qr::scale_byte(q6_row_broadcast<qr::row_scale>(payload), lane);
                const unsigned tail = unsigned(payload >> 48);
#if defined(__gfx1101__)
                const unsigned d16 = warpSize == 32 ? __builtin_amdgcn_readlane(tail, qr::row_d_owner)
                                                     : __shfl(tail, qr::row_d_owner, 32);
#else
                const unsigned d16 = __shfl(tail, qr::row_d_owner, 32);
#endif
                ds = __half2float(__ushort_as_half(uint16_t(d16))) * float(scale_code);
            } else if constexpr (Wide) {
                using U64A2 = uint64_t __attribute__((aligned(2), may_alias));
                if (lane < 27)
                    payload = *reinterpret_cast<const U64A2*>(b + owner_off_wide);
                const int scale_code = qr::scale_byte(__shfl(payload, lane_sc, 32), lane);
                const unsigned d16 = __shfl(unsigned(payload >> 48), 26, 32);
                ds = __half2float(__ushort_as_half(uint16_t(d16))) * float(scale_code);
            } else {
                if (lane < 24) payload = q6_payload(b + lane_off, sb);
                const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
                ds = d * float(int8_t(ld8w<false>(b + sc)));
            }
            if constexpr (!Local) {
                lo = __shfl(static_cast<unsigned long long>(payload), lane_lo, 32);
                hi = __shfl(static_cast<unsigned long long>(payload), lane_hi, 32);
            }
            int dot;
            if constexpr (Bias) {
                dot = qr::biased_dot(lo, hi, ns, hs, tile[sb], bias[sb], dp);
            } else {
                const int w0 = q6k_unpack4(uint32_t(lo), uint32_t(hi), ns, hs);
                const int w1 = q6k_unpack4(uint32_t(lo >> 32), uint32_t(hi >> 32), ns, hs);
                dot = dot4_s8(w0, int(uint32_t(tile[sb])), 0);
                dot = dot4_s8(w1, int(uint32_t(tile[sb] >> 32)), dot);
            }
            acc = fmaf(ds * scale[sb], float(dot), acc);
        }
        const float v = wsum32(acc);
        best.append(v, __float_as_uint(v), row);
    }
    // Reuse float storage without aliasing it as a live Pick array.
    if (lane == 0) __builtin_memcpy(scratch + (size_t) 2 * (size_t) job, &best, sizeof(best));
}

// One wave per guard stripe. Overwrite all flags (including zeros) every
// replay. The stream edge between the two kernels replaces global atomics.
template<int Parts>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(512, 1) q6_head_finish_kernel(
    const float* __restrict__ scratch, int32_t* __restrict__ out, uint32_t* __restrict__ flags) {
    alignas(16) __shared__ qr::Pick winners[guarded_head::stripes];
    const int stripe = threadIdx.x >> 5, lane = threadIdx.x & 31;
    qr::Pick best{__int_as_float(0xff800000), qr::vocab};
    for (int j = lane; j < Parts; j += 32) {
        qr::Pick local;
        __builtin_memcpy(&local, scratch + (size_t) 2 * ((size_t) stripe * (size_t) Parts + (size_t) j), sizeof(local));
        best.merge(local);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const qr::Pick other{__shfl_down(best.score, d, 32), __shfl_down(best.encoded, d, 32)};
        best.merge(other);
    }
    if (lane == 0) {
        winners[stripe] = best;
        flags[stripe] = guarded_head::is_bad(best.encoded);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int b = 1; b < guarded_head::stripes; ++b) best.merge(winners[b]);
        *out = best.result();
    }
}
}  // namespace

bool rdna_q6_head_reduce(const void* w, const void* xq, float* scratch, int32_t* out, uint32_t* flags, void* stream, int layout) {
    if (!w || !xq || !scratch || !out || !flags || !stream ||
        (reinterpret_cast<uintptr_t>(w) & 7u) != 0 ||
        ((reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(scratch) |
          reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(flags)) & 3u) != 0) return false;
    const uint32_t bits = load_rdna_mmvq_env_bits();
    const uint8_t arch_flags = query_arch_flags();
    if ((arch_flags & 8u) == 0u || !rdna_q6k_enabled_bits(bits, arch_flags) ||
        (bits & (kEnvHeadW32 | kEnvHeadDpp | kEnvQ6kV2)) != 0u ||
        !rdna3_use_nt_weights(size_t(qr::vocab) * (qr::width / QK) * BB_Q6K, bits, arch_flags)) return false;

    const auto s = (cudaStream_t) stream;
    auto launch = [&]<int Mode>() {
        constexpr int parts = qr::for_mode(Mode).parts_per_stripe;
        static_assert((parts * guarded_head::stripes) % q6_waves == 0);
        constexpr unsigned groups = parts * guarded_head::stripes / q6_waves;
        constexpr int marker = Mode ? 57 + Mode : 55;
        strata::dispatch::kernel(strata::dispatch::kHead, marker, 14, qr::width, qr::vocab, 1);
        q6_head_partial_kernel<Mode><<<groups, 256, 0, s>>>(static_cast<const uint8_t*>(w), static_cast<const Q81*>(xq), scratch);
        q6_head_finish_kernel<parts><<<1, guarded_head::stripes * 32, 0, s>>>(scratch, out, flags);
    };
    switch (layout) {
        case 4: launch.template operator()<4>(); break;
        case 3: launch.template operator()<3>(); break;
        case 2: launch.template operator()<2>(); break;
        case 1: launch.template operator()<1>(); break;
        default: launch.template operator()<0>(); break;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool rdna_kq_fused_mmvq(int type,
                        const void* w0, float* y0, int r0,
                        const void* w1, float* y1, int r1,
                        const void* w2, float* y2, int r2,
                        const void* x_q8_1, int n_in, int ncols, void* stream) {
    if ((type != 12 && type != 13) || !w0 || !y0 || r0 <= 0 || !w1 || !y1 || r1 <= 0 ||
        (r2 > 0 && (!w2 || !y2)) || r2 < 0 ||
        !x_q8_1 || !stream || n_in <= 0 || (n_in % QK) != 0 ||
#if defined(__HIP_PLATFORM_AMD__)
        ncols < (strata::kernels::kq_w2::kq_w2_enabled() ? 1 : 2) ||
#else
        ncols < 2 ||
#endif
        ncols > 8) return false;
    if (!rdna_q6k_enabled()) return false;
    const uint64_t b0_u = ((uint64_t) r0 + 7u) / 8u;
    const uint64_t b1_u = b0_u + ((uint64_t) r1 + 7u) / 8u;
    const uint64_t total_u = b1_u + (r2 > 0 ? ((uint64_t) r2 + 7u) / 8u : 0u);
    if (total_u == 0u || total_u > 0x7fffffffu) return false;
    const int b0 = (int) b0_u;
    const int b1 = (int) b1_u;
    const int total = (int) total_u;
    KqFusedArgs args{
        static_cast<const uint8_t*>(w0), y0, r0, b0,
        static_cast<const uint8_t*>(w1), y1, r1, b1,
        static_cast<const uint8_t*>(w2), y2, r2
    };
    const auto* x = static_cast<const Q81*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const bool use_ds_y = (load_rdna_mmvq_env_bits() & kEnvKqUseDsY) != 0u;
    auto launch = [&]<int FMT, bool DsY>() {
        switch (ncols) {
#if defined(__HIP_PLATFORM_AMD__)
            case 1: rdna_kq_fused_kernel<FMT, 1, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
#endif
            case 2: rdna_kq_fused_kernel<FMT, 2, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            case 3: rdna_kq_fused_kernel<FMT, 3, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            case 4: rdna_kq_fused_kernel<FMT, 4, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            case 5: rdna_kq_fused_kernel<FMT, 5, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            case 6: rdna_kq_fused_kernel<FMT, 6, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            case 7: rdna_kq_fused_kernel<FMT, 7, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
            default: rdna_kq_fused_kernel<FMT, 8, DsY><<<(unsigned) total, 256, 0, s>>>(args, x, n_in); break;
        }
    };
    if (type == 12) {
        if (use_ds_y) launch.template operator()<12, true>();
        else          launch.template operator()<12, false>();
    } else {
        if (use_ds_y) launch.template operator()<13, true>();
        else          launch.template operator()<13, false>();
    }
    return cudaGetLastError() == cudaSuccess;
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6_head_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_fused_mmvq(int, const void*, float*, int, const void*, float*, int, const void*, float*, int, const void*, int, int, void*) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels
