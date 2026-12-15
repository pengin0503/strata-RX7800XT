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
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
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
bool rdna_mmvq_superfuse_enabled();
unsigned rdna_superfuse_mmvq(const NativeMmvqProjection* p, int count, const void* xq,
                             int n_in, int ncols, void* stream);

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
constexpr uint32_t kEnvQ80Wmma      = 1u << 12;
constexpr uint32_t kEnvSuperfuseSet = 1u << 13;
constexpr uint32_t kEnvSuperfuseVal = 1u << 14;

inline int env_tristate_strtol_cold(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return -1;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end != v) return parsed != 0 ? 1 : 0;
    const int tri = strata::common::detail::env_flag_tristate(name);
    return tri >= 0 ? tri : 0;
}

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
    if (const int t = env_tristate_strtol_cold("STRATA_GFX11_MMVQ_SUPERFUSE"); t >= 0) {
        v |= kEnvSuperfuseSet | (t ? kEnvSuperfuseVal : 0u);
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

#if defined(__AMDGCN_WAVEFRONT_SIZE)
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

using u32x4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;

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

// RDNA3/RDNA4 (gfx11xx/gfx12xx) nontemporal weight loads (bypasses 64 MiB MALL) including 2-byte aligned
// 210B Q6_K and 34B Q8_0 offsets, so large matrices like lm_head (415 MB) stream cleanly without evicting
// activations, scales, or KV cache (Delta-KLD = 0.0).
template <bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ uint8_t ld8w(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ uint16_t ld16w(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            return __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
        }
    }
#endif
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ uint32_t ld32w(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if ((addr & 3u) == 0u) {
            return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
        }
        if ((addr & 1u) == 0u) {
            const uint32_t lo = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
            const uint32_t hi = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p + 2));
            return lo | (hi << 16);
        }
    }
#endif
    return ld32u(p);
}

template <bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ uint64_t ld64w(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if ((addr & 7u) == 0u) {
            return __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
        }
        if ((addr & 3u) == 0u) {
            const uint64_t lo = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
            const uint64_t hi = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + 4));
            return lo | (hi << 32);
        }
        if ((addr & 1u) == 0u) {
            const uint64_t b0 = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
            const uint64_t b1 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + 2));
            const uint64_t b2 = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p + 6));
            return b0 | (b1 << 16) | (b2 << 48);
        }
    }
#endif
    return ld64u(p);
}

template <bool NT = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ uint4 ld128w(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    if constexpr (NT) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if ((addr & 15u) == 0u) {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        }
        if ((addr & 3u) == 0u) {
            const auto* p32 = reinterpret_cast<const uint32_t*>(p);
            return make_uint4(__builtin_nontemporal_load(p32),
                              __builtin_nontemporal_load(p32 + 1),
                              __builtin_nontemporal_load(p32 + 2),
                              __builtin_nontemporal_load(p32 + 3));
        }
        if ((addr & 1u) == 0u) {
            const uint32_t w0 = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
            const uint32_t m0 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + 2));
            const uint32_t m1 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + 6));
            const uint32_t m2 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + 10));
            const uint32_t w1 = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p + 14));
            return make_uint4(w0 | (m0 << 16), (m0 >> 16) | (m1 << 16), (m1 >> 16) | (m2 << 16), (m2 >> 16) | (w1 << 16));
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

template <int NC, bool NT = false, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint64_t l64 = ld64w<NT>(b + ql_off);
        const uint64_t h64 = ld64w<NT>(b + qh_off);
        const uint32_t l0 = (uint32_t) l64, l1 = (uint32_t) (l64 >> 32);
        const uint32_t h0 = (uint32_t) h64, h1 = (uint32_t) (h64 >> 32);
        // Keep shared superblock scales cached across the wave; stream ql/qh payload nontemporally.
        const int sc = (int) (int8_t) ld8w<false>(b + sc_off);
        const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
        const int w0 = q6k_unpack4(l0, h0, ns, hs);
        const int w1 = q6k_unpack4(l1, h1, ns, hs);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const uint64_t q64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + (xi << 2));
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
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = half_sb; sb < nsb; sb += 2) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint64_t l64 = ld64w<NT>(b + ql_off);
        const uint64_t h64 = ld64w<NT>(b + qh_off);
        const uint32_t l0 = (uint32_t) l64, l1 = (uint32_t) (l64 >> 32);
        const uint32_t h0 = (uint32_t) h64, h1 = (uint32_t) (h64 >> 32);
        // Keep shared superblock scales cached across the 16-lane half-wave.
        const float d = __half2float(__ushort_as_half(ld16w<false>(b + 208)));
        const float ds0 = d * (float) (int8_t) ld8w<false>(b + sc_off0);
        const float ds2 = d * (float) (int8_t) ld8w<false>(b + sc_off0 + 4);
        const int w00 = q6k_unpack4(l0, h0, 0, hs0);
        const int w01 = q6k_unpack4(l1, h1, 0, hs0);
        const int w20 = q6k_unpack4(l0, h0, 4, hs0 + 4);
        const int w21 = q6k_unpack4(l1, h1, 4, hs0 + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8_0 = x + (size_t) c * xs + sb * 8 + xb0;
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

// Opt-in (STRATA_RDNA3_Q6K_HEAD_W32=1, default OFF) RDNA3 gfx1101 Wave32 Q6_K output-head GEMV:
//   - 1 Wave32 (32 lanes) per output row; 8 lanes cooperatively cover 1 Q6_K superblock (4 superblocks/iter)
//   - 128-bit coalesced loads (uint4) for ql[128], qh[64], and Q8_1 qs[32] (exact 16-elem Q6_K scale alignment)
//   - Explicit Wave32 DPP reduction (zero Wave64 assumptions), FP32-equivalent math
template <int NC, bool NT = false, int UNR = (NC <= 2 ? 2 : 1)>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_head_w32_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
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
#pragma unroll UNR
    for (int sb = sb0; sb < nsb; sb += 4) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint4 l128 = ld128w<NT>(b + ql_off);
        const uint4 h128 = ld128w<NT>(b + qh_off);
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
            const Q81* xb8_0 = x + (size_t) c * xs + sb * 8 + xb0;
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

template <int FMT, int NC, bool NT = false, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_kq_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ __align__(16) uint32_t s_grid[FMT == 21 ? 512 : 1];
    static_assert(sizeof(s_grid) <= kGfx1101MaxLdsBytes, "rdna_kq_kernel LDS exceeds gfx1101 64 KB/CU");
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        STRATA_HIP_LDS_BARRIER();
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint16_t qs16 = ld16w<NT>(b + 2 + 8 * j + 2 * l);
            const int qh = ld8w<NT>(b + 66 + j);
            const uint32_t sg = ld8w<NT>(b + 74 + 4 * j + l);
            const uint32_t g1 = s_grid[(qs16 & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[(qs16 >> 8) | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            // Keep shared superblock scales cached across the wave.
            const int sc = (ld8w<false>(b + 106 + j / 2) >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint64_t q64 = ld64w<NT>(b + 8 + 16 * j + (l0 & 15));
            const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            // Keep shared superblock scales cached across the wave.
            const uint16_t sh = ld16w<false>(b + 2);
            const int ls = ((ld8w<false>(b + 4 + j / 2) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            const uint64_t q64 = ld64w<NT>(b + qo);
            uint32_t v0 = ((uint32_t) q64 >> ns) & 0x0f0f0f0fu, v1 = ((uint32_t) (q64 >> 32) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                const uint64_t h64 = ld64w<NT>(b + 16 + l0);
                v0 |= (((uint32_t) h64 >> j) & 0x01010101u) << 4;
                v1 |= (((uint32_t) (h64 >> 32) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            // Keep shared superblock scales & d/dmin cached across all 32 lanes.
            const uint32_t s0 = ld32w<false>(b + 4), s1 = ld32w<false>(b + 8), s2 = ld32w<false>(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const uint32_t dm_raw = ld32w<false>(b);
            const float2 dm = make_float2(__half2float(__ushort_as_half((uint16_t) dm_raw)),
                                          __half2float(__ushort_as_half((uint16_t) (dm_raw >> 16))));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const uint64_t xq64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + l0);
            const int xq0 = (int) (uint32_t) xq64, xq1 = (int) (uint32_t) (xq64 >> 32);
            const float d8 = __low2float(xb8->ds);
            int s1 = dot4_s8(w0, xq0, 0);
            s1 = dot4_s8(w1, xq1, s1);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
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

template <int FMT, bool NT>
void kq_launch_slice_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_kq_kernel<FMT, 2, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_kq_kernel<FMT, 3, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_kq_kernel<FMT, 4, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_kq_kernel<FMT, 5, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_kq_kernel<FMT, 6, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 7: rdna_kq_kernel<FMT, 7, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_kq_kernel<FMT, 8, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, bool use_nt) {
    if (use_nt) kq_launch_slice_nt<FMT, true>(wb, x, y, n_in, n_out, ncols, s);
    else kq_launch_slice_nt<FMT, false>(wb, x, y, n_in, n_out, ncols, s);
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
    __shared__ __align__(16) int s_x[2][16][kSxStride];  // [buf][col 0..15][8 int32 + 1 pad]
    __shared__ __align__(16) float s_xd[2][16];          // [buf][col 0..15] q8_1 scale
    static_assert(sizeof(s_x) + sizeof(s_xd) <= kGfx1101MaxLdsBytes,
                  "rdna_q80_wmma_t8_kernel LDS exceeds gfx1101 64 KB/CU");

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int sc = tid >> 3;
    const int si = tid & 7;
    const int row = row0 + r16;

    for (int blk = 0; blk < nb; ++blk) {
        const int buf = blk & 1;
        // Cooperatively stage ncols x 32 int8 activations + scales into alternating LDS buffer (cached).
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[buf][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[buf][sc] = __low2float(xb->ds);
        } else {
            s_x[buf][sc][si] = 0;
            if (si == 0) s_xd[buf][sc] = 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();

        // Load 16 rows x 32 int8 weights for this wave: stream 32B int8 payload nontemporally when NT=true, keep scale cached.
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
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
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0u;
    uint8_t flags = cache[dev].load(std::memory_order_acquire);
    if ((flags & 1u) == 0u) {
        cudaDeviceProp p{};
        flags = 1u;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            if (gfx_arch_is_gfx11_wmma(p.gcnArchName)) flags |= 2u;
            if (gfx_arch_is_gfx12(p.gcnArchName)) flags |= 4u;
        }
        cache[dev].store(flags, std::memory_order_release);
    }
    return flags;
}

bool arch_is_rdna3_or_4() {
    return (query_arch_flags() & 6u) != 0u;
}

bool arch_is_gfx11_wmma() {
    return (query_arch_flags() & 2u) != 0u;
}

constexpr size_t kRdnaNtLargeWeightBytes = 32ull << 20;  // 32 MiB threshold (e.g. lm_head 415 MB) to keep 64 MiB MALL clean

bool rdna3_q6k_head_w32_enabled(uint32_t env_bits) {
    return ((env_bits & kEnvHeadW32) != 0u) && arch_is_rdna3_or_4();
}

bool rdna3_use_nt_weights(size_t weight_bytes, uint32_t env_bits) {
    if (!arch_is_rdna3_or_4()) return false;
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


// ---- gfx1101 Wave32 Super-Fused Multi-Projection K-Quant & Q6_K (up to 4 siblings, LDS shared Q8_1) ----
struct RdnaSuperfusePlan {
    const uint8_t* w[kMmvqSuperfuseMaxProjections] = {};
    float* y[kMmvqSuperfuseMaxProjections] = {};
    int rows[kMmvqSuperfuseMaxProjections] = {};
    int block_offsets[kMmvqSuperfuseMaxProjections + 1] = {};
    int active_count = 0;
    int total_blocks = 0;
    int type = 0;
    unsigned mask = 0u;

    __host__ __device__ int select_proj(int& local_block) const {
        for (int idx = active_count - 1; idx > 0; --idx) {
            if (local_block >= block_offsets[idx]) {
                local_block -= block_offsets[idx];
                return idx;
            }
        }
        return 0;
    }
};

template <int NC>
__device__ __forceinline__ void rdna_stage_q81_sb_lds(Q81 (&s_x)[NC][8], const Q81* __restrict__ x,
                                                      int xs, int sb) {
    constexpr int kDwordsPerBlk = int(sizeof(Q81) / sizeof(uint32_t));
    constexpr int kTotalDwords = 8 * kDwordsPerBlk;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const auto* src = reinterpret_cast<const uint32_t*>(x + (size_t) c * xs + sb * 8);
        auto* dst = reinterpret_cast<uint32_t*>(&s_x[c][0]);
        for (int idx = threadIdx.x; idx < kTotalDwords; idx += blockDim.x) {
            dst[idx] = src[idx];
        }
    }
    STRATA_HIP_LDS_BARRIER();
}

template <int NC, bool NT = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_q6k_superfuse_kernel(
    RdnaSuperfusePlan plan, const Q81* __restrict__ x, int n_in) {
    __shared__ __align__(16) Q81 s_x[NC][8];
    static_assert(sizeof(s_x) <= kGfx1101MaxLdsBytes, "rdna_q6k_superfuse_kernel LDS exceeds gfx1101 64 KB/CU");

    int local_block = int(blockIdx.x);
    const int pid = plan.select_proj(local_block);
    const uint8_t* __restrict__ w = plan.w[pid];
    float* __restrict__ y = plan.y[pid];
    const int n_out = plan.rows[pid];

    const int lane = threadIdx.x & 31;
    const int row = local_block * 8 + (threadIdx.x >> 5);
    const bool valid_row = row < n_out;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = valid_row ? (w + (size_t) row * nsb * BB_Q6K) : nullptr;
    for (int sb = 0; sb < nsb; ++sb) {
        rdna_stage_q81_sb_lds<NC>(s_x, x, xs, sb);
        if (valid_row) {
            const uint8_t* b = wr + (size_t) sb * BB_Q6K;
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
                const Q81* xb8 = &s_x[c][xb];
                const uint64_t q64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + (xi << 2));
                int s = dot4_s8(w0, (int) (uint32_t) q64, 0);
                s = dot4_s8(w1, (int) (uint32_t) (q64 >> 32), s);
                acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }
    if (valid_row) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) y[(size_t) c * n_out + row] = v;
        }
    }
}

template <int FMT, int NC, bool NT = false>
__global__ void STRATA_MMVQ_LAUNCH_BOUNDS(256, (NC <= 4 ? 2 : 1)) rdna_kq_superfuse_kernel(
    RdnaSuperfusePlan plan, const Q81* __restrict__ x, int n_in) {
    constexpr int BB_ = KFmt<FMT>::B;
    __shared__ __align__(16) Q81 s_x[NC][8];
    __shared__ __align__(16) uint32_t s_grid[FMT == 21 ? 512 : 1];
    static_assert(sizeof(s_x) + sizeof(s_grid) <= kGfx1101MaxLdsBytes,
                  "rdna_kq_superfuse_kernel LDS exceeds gfx1101 64 KB/CU");
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        STRATA_HIP_LDS_BARRIER();
    }

    int local_block = int(blockIdx.x);
    const int pid = plan.select_proj(local_block);
    const uint8_t* __restrict__ w = plan.w[pid];
    float* __restrict__ y = plan.y[pid];
    const int n_out = plan.rows[pid];

    const int lane = threadIdx.x & 31;
    const int row = local_block * 8 + (threadIdx.x >> 5);
    const bool valid_row = row < n_out;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = valid_row ? (w + (size_t) row * nsb * BB_) : nullptr;
    for (int sb = 0; sb < nsb; ++sb) {
        rdna_stage_q81_sb_lds<NC>(s_x, x, xs, sb);
        if (valid_row) {
            const uint8_t* b = wr + (size_t) sb * BB_;
            int w0, w1;
            float f1, f2 = 0.0f;
            if constexpr (FMT == 21) {
                const int l = lane & 3;
                const uint16_t qs16 = ld16w<NT>(b + 2 + 8 * j + 2 * l);
                const int qh = ld8w<NT>(b + 66 + j);
                const uint32_t sg = ld8w<NT>(b + 74 + 4 * j + l);
                const uint32_t g1 = s_grid[(qs16 & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g2 = s_grid[(qs16 >> 8) | ((qh << (7 - 2 * l)) & 0x100)];
                w0 = neg_by_signbits4(g1, sg & 0x0Fu);
                w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
                const int sc = (ld8w<false>(b + 106 + j / 2) >> (4 * (j & 1))) & 0x0f;
                f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (1 + 2 * sc);
            } else if constexpr (FMT == 23) {
                const int hl = l0 >= 16 ? 4 : 0;
                const uint64_t q64 = ld64w<NT>(b + 8 + 16 * j + (l0 & 15));
                const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32);
                w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = ld16w<false>(b + 2);
                const int ls = ((ld8w<false>(b + 4 + j / 2) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1 = __half2float(__ushort_as_half(ld16w<false>(b))) * (float) (ls - 32);
            } else {
                const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
                const uint64_t q64 = ld64w<NT>(b + qo);
                uint32_t v0 = ((uint32_t) q64 >> ns) & 0x0f0f0f0fu, v1 = ((uint32_t) (q64 >> 32) >> ns) & 0x0f0f0f0fu;
                if constexpr (FMT == 13) {
                    const uint64_t h64 = ld64w<NT>(b + 16 + l0);
                    v0 |= (((uint32_t) h64 >> j) & 0x01010101u) << 4;
                    v1 |= (((uint32_t) (h64 >> 32) >> j) & 0x01010101u) << 4;
                }
                w0 = (int) v0;
                w1 = (int) v1;
                const uint32_t s0 = ld32w<false>(b + 4), s1 = ld32w<false>(b + 8), s2 = ld32w<false>(b + 12);
                auto sb8 = [&](int k) -> int {
                    const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                    return (int) ((wd >> (8 * (k & 3))) & 0xffu);
                };
                int sc, m;
                if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
                else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
                const uint32_t dm_raw = ld32w<false>(b);
                const float2 dm = make_float2(__half2float(__ushort_as_half((uint16_t) dm_raw)),
                                              __half2float(__ushort_as_half((uint16_t) (dm_raw >> 16))));
                f1 = dm.x * (float) sc;
                f2 = dm.y * (float) m;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb8 = &s_x[c][j];
                const uint64_t xq64 = ld64u(reinterpret_cast<const uint8_t*>(xb8->qs) + l0);
                const int xq0 = (int) (uint32_t) xq64, xq1 = (int) (uint32_t) (xq64 >> 32);
                const float d8 = __low2float(xb8->ds);
                int s1 = dot4_s8(w0, xq0, 0);
                s1 = dot4_s8(w1, xq1, s1);
                if constexpr (FMT == 23 || FMT == 21) {
                    acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
                } else {
                    int s2 = dot4_s8(0x01010101, xq0, 0);
                    s2 = dot4_s8(0x01010101, xq1, s2);
                    acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }
    if (valid_row) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) y[(size_t) c * n_out + row] = v;
        }
    }
}

template <bool NT>
void rdna_q6k_superfuse_launch_nt(const RdnaSuperfusePlan& plan, const Q81* x, int n_in, int ncols, cudaStream_t s) {
    const unsigned blocks = (unsigned) plan.total_blocks;
    switch (ncols) {
        case 1: rdna_q6k_superfuse_kernel<1, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 2: rdna_q6k_superfuse_kernel<2, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 3: rdna_q6k_superfuse_kernel<3, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 4: rdna_q6k_superfuse_kernel<4, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 5: rdna_q6k_superfuse_kernel<5, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 6: rdna_q6k_superfuse_kernel<6, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 7: rdna_q6k_superfuse_kernel<7, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        default: rdna_q6k_superfuse_kernel<8, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
    }
}

template <int FMT, bool NT>
void rdna_kq_superfuse_launch_nt(const RdnaSuperfusePlan& plan, const Q81* x, int n_in, int ncols, cudaStream_t s) {
    const unsigned blocks = (unsigned) plan.total_blocks;
    switch (ncols) {
        case 1: rdna_kq_superfuse_kernel<FMT, 1, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 2: rdna_kq_superfuse_kernel<FMT, 2, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 3: rdna_kq_superfuse_kernel<FMT, 3, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 4: rdna_kq_superfuse_kernel<FMT, 4, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 5: rdna_kq_superfuse_kernel<FMT, 5, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 6: rdna_kq_superfuse_kernel<FMT, 6, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        case 7: rdna_kq_superfuse_kernel<FMT, 7, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
        default: rdna_kq_superfuse_kernel<FMT, 8, NT><<<blocks, 256, 0, s>>>(plan, x, n_in); break;
    }
}

}  // namespace

bool rdna_q6k_enabled() {
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if ((env_bits & kEnvQ6kSet) != 0u) return (env_bits & kEnvQ6kVal) != 0u;
    if ((env_bits & kEnvFastDecSet) != 0u) return ((env_bits & kEnvFastDecVal) != 0u) && arch_is_rdna3_or_4();
    return false;
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || !w || !xq || !y || n_in <= 0 || n_out <= 0 || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    const uintptr_t w_align_mask = (type == 12 || type == 13) ? 3u : 1u;
    if ((reinterpret_cast<uintptr_t>(w) & w_align_mask) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    const bool kq_all = (env_bits & kEnvKqAll) != 0u;
    if ((type == 12 || type == 13) && ncols < 4 && !kq_all) return false;
    const size_t blk_bytes = (type == 12) ? 144u : (type == 13) ? 176u : (type == 23) ? 136u : (type == 21) ? 110u : 0u;
    const bool use_nt = rdna3_use_nt_weights((size_t) n_out * (size_t) (n_in / QK) * blk_bytes, env_bits);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        switch (type) {
            case 12: kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, use_nt); break;
            case 13: kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, use_nt); break;
            case 23: kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, use_nt); break;
            case 21: kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, use_nt); break;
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
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    const bool use_head_w32 = rdna3_q6k_head_w32_enabled(env_bits);
    if ((!use_head_w32 && !rdna_q6k_enabled()) || !w || !xq || !y || n_in <= 0 || n_out <= 0 || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u || (reinterpret_cast<uintptr_t>(w) & 1u) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const bool use_v2 = (env_bits & kEnvQ6kV2) != 0u;
    const bool use_nt = rdna3_use_nt_weights((size_t) n_out * (size_t) (n_in / QK) * BB_Q6K, env_bits);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        if (use_nt) q6k_launch_slice_nt<true>(use_head_w32, use_v2, blocks, nc, s, wb, xc, yc, n_in, n_out);
        else q6k_launch_slice_nt<false>(use_head_w32, use_v2, blocks, nc, s, wb, xc, yc, n_in, n_out);
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if ((env_bits & kEnvQ80Wmma) == 0u) return false;
    if (!w || !xq || !y || n_in <= 0 || ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64 ||
        (reinterpret_cast<uintptr_t>(w) & 1u) != 0u || (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    const bool use_nt = rdna3_use_nt_weights((size_t) n_out * (size_t) (n_in / 32) * sizeof(Q80), env_bits);
    if (use_nt) {
        rdna_q80_wmma_t8_kernel<true><<<blocks, 128, 0, (cudaStream_t) stream>>>(
            static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    } else {
        rdna_q80_wmma_t8_kernel<false><<<blocks, 128, 0, (cudaStream_t) stream>>>(
            static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    }
    return true;
}

bool rdna_mmvq_superfuse_enabled() {
    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    if ((env_bits & kEnvSuperfuseSet) != 0u) return (env_bits & kEnvSuperfuseVal) != 0u;
    return arch_is_gfx11_wmma();  // Default ON on RX 7800 XT (gfx1101)
}

unsigned rdna_superfuse_mmvq(const NativeMmvqProjection* p, int count, const void* xq,
                             int n_in, int ncols, void* stream) {
    if (!rdna_mmvq_superfuse_enabled() || !rdna_q6k_enabled() || !p || count < 2 ||
        count > kMmvqSuperfuseMaxProjections || !xq || !stream ||
        n_in <= 0 || (n_in % QK) != 0 || ncols < 1 || ncols > 8 ||
        (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) {
        return 0u;
    }
    int best_type = 0, best_cnt = 0;
    unsigned best_mask = 0u;
    for (int i = 0; i < count; ++i) {
        const int t = p[i].type;
        if (t != 12 && t != 13 && t != 14 && t != 21 && t != 23) continue;
        unsigned m = 0u;
        int c = 0;
        for (int j = i; j < count; ++j) {
            if (p[j].type == t) {
                m |= (1u << j);
                ++c;
            }
        }
        if (c > best_cnt) {
            best_cnt = c;
            best_type = t;
            best_mask = m;
        }
    }
    if (best_cnt < 2) return 0u;

    RdnaSuperfusePlan plan{};
    const uintptr_t w_align_mask = (best_type == 12 || best_type == 13) ? 3u : 1u;
    int offset = 0, total_rows = 0, out_idx = 0;
    for (int k = 0; k < count; ++k) {
        if ((best_mask & (1u << k)) == 0u) continue;
        if (p[k].rows <= 0 || !p[k].weights || !p[k].y ||
            (reinterpret_cast<uintptr_t>(p[k].weights) & w_align_mask) != 0u ||
            (reinterpret_cast<uintptr_t>(p[k].y) & 3u) != 0u) {
            return 0u;
        }
        plan.w[out_idx] = static_cast<const uint8_t*>(p[k].weights);
        plan.y[out_idx] = p[k].y;
        plan.rows[out_idx] = p[k].rows;
        plan.block_offsets[out_idx] = offset;
        offset += (p[k].rows + 7) / 8;
        total_rows += p[k].rows;
        ++out_idx;
    }
    plan.block_offsets[out_idx] = offset;
    plan.active_count = out_idx;
    plan.total_blocks = offset;
    plan.type = best_type;
    plan.mask = best_mask;

    const uint32_t env_bits = load_rdna_mmvq_env_bits();
    const size_t blk_bytes = (best_type == 12) ? 144u : (best_type == 13) ? 176u :
                             (best_type == 14) ? 210u : (best_type == 23) ? 136u : 110u;
    const bool use_nt = rdna3_use_nt_weights((size_t) total_rows * (size_t) (n_in / QK) * blk_bytes, env_bits);
    const auto* x = static_cast<const Q81*>(xq);
    auto s = static_cast<cudaStream_t>(stream);

    if (best_type == 14) {
        if (use_nt) rdna_q6k_superfuse_launch_nt<true>(plan, x, n_in, ncols, s);
        else        rdna_q6k_superfuse_launch_nt<false>(plan, x, n_in, ncols, s);
    } else if (best_type == 12) {
        if (use_nt) rdna_kq_superfuse_launch_nt<12, true>(plan, x, n_in, ncols, s);
        else        rdna_kq_superfuse_launch_nt<12, false>(plan, x, n_in, ncols, s);
    } else if (best_type == 13) {
        if (use_nt) rdna_kq_superfuse_launch_nt<13, true>(plan, x, n_in, ncols, s);
        else        rdna_kq_superfuse_launch_nt<13, false>(plan, x, n_in, ncols, s);
    } else if (best_type == 23) {
        if (use_nt) rdna_kq_superfuse_launch_nt<23, true>(plan, x, n_in, ncols, s);
        else        rdna_kq_superfuse_launch_nt<23, false>(plan, x, n_in, ncols, s);
    } else if (best_type == 21) {
        if (use_nt) rdna_kq_superfuse_launch_nt<21, true>(plan, x, n_in, ncols, s);
        else        rdna_kq_superfuse_launch_nt<21, false>(plan, x, n_in, ncols, s);
    } else {
        return 0u;
    }
    return best_mask;
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_mmvq_superfuse_enabled() { return false; }
unsigned rdna_superfuse_mmvq(const NativeMmvqProjection*, int, const void*, int, int, void*) { return 0u; }

#endif

}  // namespace strata::kernels
