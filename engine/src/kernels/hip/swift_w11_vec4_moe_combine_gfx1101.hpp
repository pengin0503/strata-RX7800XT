// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp
//
// Wave 11 Track 1 — Port of yassinsolim/caldera commits
//   - 69890c0afa9014395307f56965e943bbfff7cf6a
//   - ed636df3e2a3e7a2fd2962abbbd3a27d03099582
//
// Vectorized float4 (128-bit) / uint2 (64-bit packed FP16/BF16)
// moe_combine and moe_combine16 kernels for Qwen4-35B-A3B on gfx11 (RDNA3).
//
// Key properties:
//   - When N % 4 == 0 and STRATA_SWIFT_W11_VEC4_MOE_COMBINE is enabled:
//       * 4x fewer threads (N / 4 vs N)
//       * 4x fewer router weight & slot loads ((N / 4) * K vs N * K)
//       * 4x fewer sigmoid evaluations ((N / 4) * K vs N * K)
//       * 128-bit float4 loads/stores for FP32; 64-bit uint2 loads/stores for
//         packed 4xFP16 and 4xBF16 expert outputs
//       * Exact per-element FP32 FMA accumulation order (e = 0 .. K-1)
//         preserving bitwise parity with the scalar reference
//   - On gfx1101 device: pairs independent lane FMAs with VOPD dual-issue
//     `v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...`.
//   - On host (or non-gfx1101): exact C++20 std::fmaf fallback.
//   - When N % 4 != 0 or env switch is "0": falls back to scalar path with
//     identical per-element FP32 FMA order.
//   - Scratch memory: SCR = 0 B. LDS: 0 B.
//
// Env switch:
//   - `STRATA_SWIFT_W11_VEC4_MOE_COMBINE`: default ON (true); "0" disables.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_HD __host__ __device__ __forceinline__
#define STRATA_W11_D  __device__ __forceinline__
#else
#define STRATA_W11_HD inline
#define STRATA_W11_D  inline
#endif

namespace strata::kernels::swift_w11_vec4_moe_combine {

// ============================================================================
// Architecture & Vectorization Constants (gfx1101 / RDNA3 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize      = 32;
inline constexpr int         kGfx1101Cus    = 60;
inline constexpr std::size_t kVecWidth      = 4u;
inline constexpr std::size_t kDefaultK8     = 8u;
inline constexpr std::size_t kDefaultK16    = 16u;
inline constexpr std::size_t kLdsBytes      = 0u;
inline constexpr std::size_t kScratchBytes  = 0u;
inline constexpr float       kLog2e         = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_W11_VEC4_MOE_COMBINE
//   - Unset / empty / anything other than "0" -> enabled (default true).
//   - "0" -> disabled (falls back to scalar path).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Vector Types: 128-bit Float4 and 64-bit Uint2 (portable host + device)
// ============================================================================
struct alignas(16) Float4 {
    float x;
    float y;
    float z;
    float w;
};
static_assert(sizeof(Float4) == 16u, "Float4 must be exactly 16 bytes (128-bit)");
static_assert(alignof(Float4) == 16u, "Float4 must be 16-byte aligned");

struct alignas(8) Uint2 {
    std::uint32_t x;
    std::uint32_t y;
};
static_assert(sizeof(Uint2) == 8u, "Uint2 must be exactly 8 bytes (64-bit)");
static_assert(alignof(Uint2) == 8u, "Uint2 must be 8-byte aligned");

// ============================================================================
// Dispatch & Reduction Accounting
// ============================================================================
struct MoeCombineStats {
    std::size_t N                    = 0u;
    std::size_t K                    = 0u;
    std::size_t threads_launched     = 0u;
    std::size_t router_loads         = 0u;
    std::size_t sigmoid_evals        = 0u;
    std::size_t scalar_threads       = 0u;
    std::size_t scalar_router_loads  = 0u;
    std::size_t scalar_sigmoid_evals = 0u;
    std::size_t lds_bytes            = kLdsBytes;
    std::size_t scratch_bytes        = kScratchBytes;
    bool        used_vec4_path       = false;

    STRATA_W11_HD constexpr bool valid() const noexcept {
        return (lds_bytes == 0u) && (scratch_bytes == 0u);
    }

    STRATA_W11_HD float thread_reduction_ratio() const noexcept {
        if (threads_launched == 0u) return 1.0f;
        return static_cast<float>(scalar_threads) /
               static_cast<float>(threads_launched);
    }

    STRATA_W11_HD float router_load_reduction_ratio() const noexcept {
        if (router_loads == 0u) return 1.0f;
        return static_cast<float>(scalar_router_loads) /
               static_cast<float>(router_loads);
    }

    STRATA_W11_HD float sigmoid_reduction_ratio() const noexcept {
        if (sigmoid_evals == 0u) return 1.0f;
        return static_cast<float>(scalar_sigmoid_evals) /
               static_cast<float>(sigmoid_evals);
    }
};

STRATA_W11_HD constexpr MoeCombineStats
make_stats(std::size_t N, std::size_t K, bool used_vec4, bool apply_sigmoid) noexcept {
    MoeCombineStats s{};
    s.N                    = N;
    s.K                    = K;
    s.scalar_threads       = N;
    s.scalar_router_loads  = N * K;
    s.scalar_sigmoid_evals = apply_sigmoid ? (N * K) : 0u;
    s.used_vec4_path       = used_vec4;
    if (used_vec4) {
        const std::size_t groups = N / kVecWidth;
        s.threads_launched       = groups;
        s.router_loads           = groups * K;
        s.sigmoid_evals          = apply_sigmoid ? (groups * K) : 0u;
    } else {
        s.threads_launched       = N;
        s.router_loads           = N * K;
        s.sigmoid_evals          = apply_sigmoid ? (N * K) : 0u;
    }
    return s;
}

// ============================================================================
// FP16 / BF16 Conversion Helpers (IEEE-754 RNE, host & device safe)
// ============================================================================
STRATA_W11_HD float fp16_to_fp32_safe(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp  = static_cast<std::uint32_t>((h >> 10u) & 0x1Fu);
    const std::uint32_t mant = static_cast<std::uint32_t>(h & 0x03FFu);
    if (exp == 0x1Fu) return 0.0f;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        constexpr float kSubnormalScale = 5.9604644775390625e-08f;  // 2^-24
        const float val = static_cast<float>(mant) * kSubnormalScale;
        return (sign != 0u) ? -val : val;
    }
    const std::uint32_t f32_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

STRATA_W11_HD std::uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) return 0u;
    if (f == 0.0f) return static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);

    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    const std::int32_t  exp  = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127;
    std::uint32_t       mant = bits & 0x007FFFFFu;

    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    if (exp < -25) return static_cast<std::uint16_t>(sign);
    if (exp < -14) {
        mant |= 0x00800000u;
        const std::uint32_t shift    = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t rem_mask = (1u << shift) - 1u;
        const std::uint32_t half     = 1u << (shift - 1u);
        const std::uint32_t rem      = mant & rem_mask;
        std::uint32_t       sub      = mant >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t rem   = mant & 0x00001FFFu;
    std::uint32_t       h_man = mant >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u) != 0u)) {
        ++h_man;
        if (h_man == 0x0400u) {
            h_man = 0u;
            if (h_exp + 1u >= 31u) {
                return static_cast<std::uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10u));
        }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10u) | h_man);
}

STRATA_W11_HD float bf16_to_fp32_safe(std::uint16_t b) noexcept {
    const std::uint32_t f32_bits = static_cast<std::uint32_t>(b) << 16u;
    if ((f32_bits & 0x7F800000u) == 0x7F800000u) return 0.0f;
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

STRATA_W11_HD std::uint16_t fp32_to_bf16_rne_safe(float f) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) return 0u;
    const std::uint32_t round_bias = 0x7FFFu + ((bits >> 16u) & 1u);
    return static_cast<std::uint16_t>((bits + round_bias) >> 16u);
}

// ============================================================================
// 128-bit float4 / 64-bit uint2 Load & Store Helpers
// ============================================================================
STRATA_W11_HD Float4 load_f4(const float* ptr) noexcept {
    Float4 v{};
    std::memcpy(&v, ptr, sizeof(Float4));
    return v;
}

STRATA_W11_HD void store_f4(float* ptr, const Float4& v) noexcept {
    std::memcpy(ptr, &v, sizeof(Float4));
}

STRATA_W11_HD Uint2 load_u2(const std::uint16_t* ptr) noexcept {
    Uint2 v{};
    std::memcpy(&v, ptr, sizeof(Uint2));
    return v;
}

STRATA_W11_HD void store_u2(std::uint16_t* ptr, const Uint2& v) noexcept {
    std::memcpy(ptr, &v, sizeof(Uint2));
}

STRATA_W11_HD Float4 unpack_u2_fp16(const Uint2& p) noexcept {
    return Float4{
        fp16_to_fp32_safe(static_cast<std::uint16_t>(p.x & 0xFFFFu)),
        fp16_to_fp32_safe(static_cast<std::uint16_t>(p.x >> 16u)),
        fp16_to_fp32_safe(static_cast<std::uint16_t>(p.y & 0xFFFFu)),
        fp16_to_fp32_safe(static_cast<std::uint16_t>(p.y >> 16u)),
    };
}

STRATA_W11_HD Uint2 pack_u2_fp16(const Float4& v) noexcept {
    const std::uint32_t h0 = static_cast<std::uint32_t>(fp32_to_fp16_rne_safe(v.x));
    const std::uint32_t h1 = static_cast<std::uint32_t>(fp32_to_fp16_rne_safe(v.y));
    const std::uint32_t h2 = static_cast<std::uint32_t>(fp32_to_fp16_rne_safe(v.z));
    const std::uint32_t h3 = static_cast<std::uint32_t>(fp32_to_fp16_rne_safe(v.w));
    return Uint2{h0 | (h1 << 16u), h2 | (h3 << 16u)};
}

STRATA_W11_HD Float4 unpack_u2_bf16(const Uint2& p) noexcept {
    return Float4{
        bf16_to_fp32_safe(static_cast<std::uint16_t>(p.x & 0xFFFFu)),
        bf16_to_fp32_safe(static_cast<std::uint16_t>(p.x >> 16u)),
        bf16_to_fp32_safe(static_cast<std::uint16_t>(p.y & 0xFFFFu)),
        bf16_to_fp32_safe(static_cast<std::uint16_t>(p.y >> 16u)),
    };
}

STRATA_W11_HD Uint2 pack_u2_bf16(const Float4& v) noexcept {
    const std::uint32_t b0 = static_cast<std::uint32_t>(fp32_to_bf16_rne_safe(v.x));
    const std::uint32_t b1 = static_cast<std::uint32_t>(fp32_to_bf16_rne_safe(v.y));
    const std::uint32_t b2 = static_cast<std::uint32_t>(fp32_to_bf16_rne_safe(v.z));
    const std::uint32_t b3 = static_cast<std::uint32_t>(fp32_to_bf16_rne_safe(v.w));
    return Uint2{b0 | (b1 << 16u), b2 | (b3 << 16u)};
}

// ============================================================================
// RDNA3 Inline ASM Primitives (gfx1101-guarded + exact C++20 host fallback)
// ============================================================================

/// Fast sigmoid: 1 / (1 + exp(-x)).
STRATA_W11_HD float rdna3_sigmoid_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float scaled = -x * kLog2e;
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return r;
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

/// Paired FP32 FMA accumulation via RDNA3 VOPD `v_dual_fmac_f32`.
/// Computes:
///   acc0 = fmaf(a0, b0, acc0)
///   acc1 = fmaf(a1, b1, acc1)
STRATA_W11_HD void rdna3_dual_fmac_f32(
    float& acc0, float& acc1,
    float a0, float b0,
    float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile(
        "v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
        : "+v"(acc0), "+v"(acc1)
        : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ============================================================================
// Device Kernels (HIP / gfx1101, SCR = 0 B, LDS = 0 B)
// ============================================================================
#if defined(__HIPCC__)

template <int K>
__global__ void moe_combine_vec4_f32_kernel(
    float* __restrict__ out,
    const float* const* __restrict__ expert_outs,
    const int* __restrict__ expert_slots,
    const float* __restrict__ router_weights,
    std::size_t N,
    bool apply_sigmoid) {
    const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t groups = N / kVecWidth;
    if (g >= groups) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const std::size_t base = g * kVecWidth;

    #pragma unroll
    for (int e = 0; e < K; ++e) {
        const int slot = expert_slots[e];
        const float raw_w = router_weights[e];
        const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
        const Float4 v = load_f4(expert_outs[slot] + base);
        rdna3_dual_fmac_f32(a0, a1, v.x, w, v.y, w);
        rdna3_dual_fmac_f32(a2, a3, v.z, w, v.w, w);
    }

    store_f4(out + base, Float4{a0, a1, a2, a3});
}

template <int K, bool IsBf16>
__global__ void moe_combine_vec4_u2_kernel(
    std::uint16_t* __restrict__ out,
    const std::uint16_t* const* __restrict__ expert_outs,
    const int* __restrict__ expert_slots,
    const float* __restrict__ router_weights,
    std::size_t N,
    bool apply_sigmoid) {
    const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t groups = N / kVecWidth;
    if (g >= groups) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const std::size_t base = g * kVecWidth;

    #pragma unroll
    for (int e = 0; e < K; ++e) {
        const int slot = expert_slots[e];
        const float raw_w = router_weights[e];
        const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
        const Uint2 p = load_u2(expert_outs[slot] + base);
        const Float4 v = IsBf16 ? unpack_u2_bf16(p) : unpack_u2_fp16(p);
        rdna3_dual_fmac_f32(a0, a1, v.x, w, v.y, w);
        rdna3_dual_fmac_f32(a2, a3, v.z, w, v.w, w);
    }

    const Float4 res{a0, a1, a2, a3};
    store_u2(out + base, IsBf16 ? pack_u2_bf16(res) : pack_u2_fp16(res));
}

#endif  // defined(__HIPCC__)

// ============================================================================
// Scalar Fallback Implementations (exact per-element FP32 FMA order)
// ============================================================================
inline void moe_combine_scalar_f32(
    float* out,
    const float* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) noexcept {
    for (std::size_t i = 0u; i < N; ++i) {
        float acc = 0.0f;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
            acc = std::fmaf(expert_outs[slot][i], w, acc);
        }
        out[i] = acc;
    }
}

template <bool IsBf16>
inline void moe_combine_scalar_u2(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) noexcept {
    for (std::size_t i = 0u; i < N; ++i) {
        float acc = 0.0f;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
            const float v = IsBf16 ? bf16_to_fp32_safe(expert_outs[slot][i])
                                   : fp16_to_fp32_safe(expert_outs[slot][i]);
            acc = std::fmaf(v, w, acc);
        }
        out[i] = IsBf16 ? fp32_to_bf16_rne_safe(acc)
                        : fp32_to_fp16_rne_safe(acc);
    }
}

// ============================================================================
// Vectorized Host-Callable Implementations (float4 / uint2, exact FMA order)
// ============================================================================
inline void moe_combine_vec4_f32_impl(
    float* out,
    const float* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) noexcept {
    const std::size_t groups = N / kVecWidth;
    for (std::size_t g = 0u; g < groups; ++g) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const std::size_t base = g * kVecWidth;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
            const Float4 v = load_f4(expert_outs[slot] + base);
            rdna3_dual_fmac_f32(a0, a1, v.x, w, v.y, w);
            rdna3_dual_fmac_f32(a2, a3, v.z, w, v.w, w);
        }
        store_f4(out + base, Float4{a0, a1, a2, a3});
    }
}

template <bool IsBf16>
inline void moe_combine_vec4_u2_impl(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) noexcept {
    const std::size_t groups = N / kVecWidth;
    for (std::size_t g = 0u; g < groups; ++g) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const std::size_t base = g * kVecWidth;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? rdna3_sigmoid_f32(raw_w) : raw_w;
            const Uint2 p = load_u2(expert_outs[slot] + base);
            const Float4 v = IsBf16 ? unpack_u2_bf16(p) : unpack_u2_fp16(p);
            rdna3_dual_fmac_f32(a0, a1, v.x, w, v.y, w);
            rdna3_dual_fmac_f32(a2, a3, v.z, w, v.w, w);
        }
        const Float4 res{a0, a1, a2, a3};
        store_u2(out + base, IsBf16 ? pack_u2_bf16(res) : pack_u2_fp16(res));
    }
}

// ============================================================================
// Public Dispatch Entry Points (env-gated + N % 4 == 0 guard)
// ============================================================================
inline MoeCombineStats moe_combine_f32(
    float* out,
    const float* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    const bool use_vec4 = env_enabled() && (N % kVecWidth == 0u);
    if (use_vec4) {
        moe_combine_vec4_f32_impl(out, expert_outs, expert_slots, router_weights,
                                  K, N, apply_sigmoid);
    } else {
        moe_combine_scalar_f32(out, expert_outs, expert_slots, router_weights,
                               K, N, apply_sigmoid);
    }
    return make_stats(N, K, use_vec4, apply_sigmoid);
}

inline MoeCombineStats moe_combine16_f32(
    float* out,
    const float* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    return moe_combine_f32(out, expert_outs, expert_slots, router_weights,
                           kDefaultK16, N, apply_sigmoid);
}

inline MoeCombineStats moe_combine_f16(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    const bool use_vec4 = env_enabled() && (N % kVecWidth == 0u);
    if (use_vec4) {
        moe_combine_vec4_u2_impl<false>(out, expert_outs, expert_slots, router_weights,
                                        K, N, apply_sigmoid);
    } else {
        moe_combine_scalar_u2<false>(out, expert_outs, expert_slots, router_weights,
                                     K, N, apply_sigmoid);
    }
    return make_stats(N, K, use_vec4, apply_sigmoid);
}

inline MoeCombineStats moe_combine16_f16(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    return moe_combine_f16(out, expert_outs, expert_slots, router_weights,
                           kDefaultK16, N, apply_sigmoid);
}

inline MoeCombineStats moe_combine_bf16(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    const bool use_vec4 = env_enabled() && (N % kVecWidth == 0u);
    if (use_vec4) {
        moe_combine_vec4_u2_impl<true>(out, expert_outs, expert_slots, router_weights,
                                       K, N, apply_sigmoid);
    } else {
        moe_combine_scalar_u2<true>(out, expert_outs, expert_slots, router_weights,
                                    K, N, apply_sigmoid);
    }
    return make_stats(N, K, use_vec4, apply_sigmoid);
}

inline MoeCombineStats moe_combine16_bf16(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t N,
    bool apply_sigmoid = true) noexcept {
    return moe_combine_bf16(out, expert_outs, expert_slots, router_weights,
                            kDefaultK16, N, apply_sigmoid);
}

}  // namespace strata::kernels::swift_w11_vec4_moe_combine
