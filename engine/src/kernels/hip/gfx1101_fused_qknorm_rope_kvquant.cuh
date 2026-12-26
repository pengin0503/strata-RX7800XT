// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// @strata-tier: S
// @strata-lane: L3 (Track 7)
// Destination: engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh
//
// Single-pass RDNA3 Wave32 (gfx1101, ROCm 10.2) fused epilogue kernel:
//   (a) Per-head RMSNorm (QK-Norm, head_dim = 128, Wave32 DPP sum-of-squares)
//   (b) RoPE (Neox half-split and interleaved modes)
//   (c) Orthonormal Walsh-Hadamard-128 transform in registers (LDS = 0 B <= 4 KiB)
//   (d) Sink-16 BF16 bypass (pos < 16) vs k5v4 / k8v4 quantized KV write
//       (SCR = 0 B, zero intermediate global memory round-trips)
//
// Quantization formats (HD = 128):
//   - k5v4 (symmetric): K 5-bit q in [-15, 15] (stored u = q + 15 in [0, 30]),
//                       V 4-bit q in [-7, 7]   (stored u = q + 7  in [0, 14]),
//                       group_size = 32, 4 x FP16 scales in 8-byte aligned header.
//                       K row = 64 + 16 + 8 = 88 B, V row = 64 + 8 = 72 B.
//   - k8v4 (gfx1101):   K INT8 q in [-127, 127], group_size = 64 (2 x FP16 scales),
//                       V INT4 u in [0, 15], q = u - 8, group_size = 32 (4 x FP16 scales).
//                       Matches engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh.
//
// Portable across host C++20 unit tests and AMD HIP Wave32 (#ifdef __HIPCC__).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "gfx1101_kv_k5v4_hadamard.cuh"
#if defined(__has_include)
#if __has_include("strata/core/hip_wave32_primitives.cuh")
#include "strata/core/hip_wave32_primitives.cuh"
#define STRATA_T7_HAS_WAVE32_PRIM 1
#endif
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#define STRATA_T7_HAS_EXT_WAVE3 1
#endif
#if __has_include("strata/gfx1101/rdna3_external_wave4_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"
#define STRATA_T7_HAS_EXT_WAVE4 1
#endif
#endif

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0, "Track 7 requires STRATA_KV_FP8 == 0");

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_T7_HD  __host__ __device__ __forceinline__
#define STRATA_T7_DEV __device__ __forceinline__
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_T7_GFX11_DPP 1
#else
#define STRATA_T7_GFX11_DPP 0
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_fused_qknorm_rope_kvquant.cuh requires Wave32");
#endif
#else
#define STRATA_T7_HD inline
#endif

namespace strata::kernels::hip_fused_t7 {

// Wave s11p74: non-power-of-2 partial RoPE partner lane helper (delegates to ext_wave3).
STRATA_T7_HD constexpr uint32_t rope_partner_index(uint32_t idx, uint32_t rotary_half_dim) noexcept {
#if defined(STRATA_T7_HAS_EXT_WAVE3)
    return ::strata::gfx1101::ext_wave3::partial_rope_partner_lane(idx, rotary_half_dim);
#else
    return (idx < rotary_half_dim) ? (idx + rotary_half_dim) : (idx - rotary_half_dim);
#endif
}

// -----------------------------------------------------------------------------
// Architectural & Format Constants
// -----------------------------------------------------------------------------
inline constexpr int   kHeadDim             = 128;
inline constexpr int   kHalfDim             = kHeadDim / 2;   // 64
inline constexpr int   kWaveSize            = 32;
inline constexpr int   kElemsPerLane        = kHeadDim / kWaveSize; // 4
inline constexpr int   kMaxLdsBytes         = 4096;
inline constexpr int   kKernelLdsBytes      = 0;              // purely in-register Wave32
inline constexpr int   kScratchBytes        = 0;              // SCR = 0 B
inline constexpr int   kSinkTokens          = 16;
inline constexpr int   kK5v4GroupSize       = 32;
inline constexpr int   kK5v4NumGroups       = kHeadDim / kK5v4GroupSize; // 4
inline constexpr int   kK5v4KMin            = -15;
inline constexpr int   kK5v4KMax            = 15;
inline constexpr int   kK5v4KBias           = 15;
inline constexpr int   kK5v4VMin            = -7;
inline constexpr int   kK5v4VMax            = 7;
inline constexpr int   kK5v4VBias           = 7;
inline constexpr int   kK5v4KRowBytes       = kHeadDim / 2 + kHeadDim / 8 + 8; // 88 B
inline constexpr int   kK5v4VRowBytes       = kHeadDim / 2 + 8;                // 72 B
inline constexpr int   kK5v4KHdrOffset      = kHeadDim / 2 + kHeadDim / 8;     // 80 B
inline constexpr int   kK5v4VHdrOffset      = kHeadDim / 2;                    // 64 B

inline constexpr int   kK8v4KGroupSize      = 64;
inline constexpr int   kK8v4VGroupSize      = 32;
inline constexpr int   kK8v4KGroups         = kHeadDim / kK8v4KGroupSize; // 2
inline constexpr int   kK8v4VGroups         = kHeadDim / kK8v4VGroupSize; // 4
inline constexpr float kFp16MinSubnormal    = 5.960464477539063e-8f;
inline constexpr float kFp16MaxFinite       = 65504.0f;
inline constexpr float kQ8ScaleMaxFinite    = 515.5f;  // 127 * 515.5 <= 65504
inline constexpr float kQ4ScaleMaxFinite    = 8188.0f; // 8 * 8188 == 65504
inline constexpr float kInvSqrt128          = 0.08838834764831845f; // 1 / sqrt(128)

static_assert(kKernelLdsBytes <= kMaxLdsBytes, "LDS usage must be <= 4 KiB");
#if defined(STRATA_T7_HAS_EXT_WAVE4)
static_assert(
    ::strata::gfx1101::ext_wave4::check_gfx1101_occupancy(
        ::strata::gfx1101::ext_wave4::kMaxVgprsPerThread,
        static_cast<uint32_t>(kKernelLdsBytes),
        8u).pass(),
    "gfx1101 fused QK-Norm kernel must meet occupancy guardrail (<=64 VGPRs, 8 WGs/CU by LDS)");
#endif
static_assert(kK5v4KRowBytes == 88 && (kK5v4KRowBytes % 8 == 0), "k5v4 K row must be 88 B (8-byte aligned)");
static_assert(kK5v4VRowBytes == 72 && (kK5v4VRowBytes % 8 == 0), "k5v4 V row must be 72 B (8-byte aligned)");

// -----------------------------------------------------------------------------
// Enums & Layout Descriptor
// -----------------------------------------------------------------------------
enum class RopeMode : uint32_t {
    NeoxHalfSplit = 0, // pair (i, i + head_dim/2)
    Interleaved   = 1, // pair (2*i, 2*i + 1)
};

enum class KvQuantMode : uint32_t {
    K5V4 = 0, // Symmetric K 5-bit [-15, 15], V 4-bit [-7, 7], group=32
    K8V4 = 1, // K INT8 [-127, 127] group=64, V INT4 [0..15]-8 group=32
};

struct KvLayout {
    int64_t n_layers   = 1;
    int64_t n_kv_heads = 1;
    int64_t max_pos    = 1; // capacity of quantized pool (positions >= kSinkTokens or full range)
    int64_t head_dim   = kHeadDim;
    int32_t n_sink     = kSinkTokens;
};

struct KvBufferSet {
    // Sink-16 BF16 planes: [n_layers, n_sink, n_kv_heads, head_dim]
    uint16_t* k_sink_bf16 = nullptr;
    uint16_t* v_sink_bf16 = nullptr;

    // k5v4 quantized pools: row-indexed by quant_row_index(layer, head, pos)
    uint8_t*  k_k5 = nullptr; // [rows, 88 B]
    uint8_t*  v_k4 = nullptr; // [rows, 72 B]

    // k8v4 quantized pools: row-indexed by quant_row_index(layer, head, pos)
    int8_t*   k_q8    = nullptr; // [rows, 128 B]
    uint16_t* k_s8    = nullptr; // [rows, 2 x uint16_t FP16]
    uint8_t*  v_q4    = nullptr; // [rows, 64 B]
    uint16_t* v_s4    = nullptr; // [rows, 4 x uint16_t FP16]
};

// -----------------------------------------------------------------------------
// Routing & Non-Overlapping Byte Offset Functions
// -----------------------------------------------------------------------------
// Wave s11p34: Pure-FP32 Cody-Waite 2*pi range reduction for 1M-token RoPE (0 FP64 on GPU).
// Reduces phase error at pos=1,000,000 from ~5.16e-2 rad (naive FP32) to ~1.19e-7 rad.
// Exact 2-part float32 Cody-Waite decomposition of 2*pi (48-bit precision via FMA TwoProd, 0 FP64).
inline constexpr float kRopeTwoPiHi  = 6.2831854820251465f;     // float32(2*pi)
inline constexpr float kRopeTwoPiLo  = -1.7484555314695172e-7f; // float32(2*pi - kRopeTwoPiHi)
inline constexpr float kRopeInvTwoPi = 0.15915493667125702f;

STRATA_T7_HD float rope_angle_cody_waite_f32(int64_t pos, float freq_hi, float freq_lo = 0.0f) noexcept {
    // Split 64-bit pos into exact hi + lo and reduce each via FMA TwoProd mod 2*pi (<= 2e-7 rad at 1M tokens).
    const int64_t pos_hi_i = pos & ~int64_t{0xFFFF};
    const int64_t pos_lo_i = pos - pos_hi_i;
    const float p_hi = static_cast<float>(pos_hi_i);
    const float p_lo = static_cast<float>(pos_lo_i);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    auto reduce_prod = [](float a, float b) noexcept -> float {
        const float prod = a * b;
        const float prod_err = fmaf(a, b, -prod);
        const float q = rintf(prod * kRopeInvTwoPi);
        const float q_tp = q * kRopeTwoPiHi;
        const float q_tp_err = fmaf(q, kRopeTwoPiHi, -q_tp);
        float r = (prod - q_tp) - q_tp_err;
        r = fmaf(-q, kRopeTwoPiLo, r);
        return r + prod_err;
    };
    float r = reduce_prod(p_hi, freq_hi) + reduce_prod(p_lo, freq_hi);
    r = fmaf(p_hi, freq_lo, r);
    r = fmaf(p_lo, freq_lo, r);
    const float qf = rintf(r * kRopeInvTwoPi);
    r = fmaf(-qf, kRopeTwoPiHi, r);
    r = fmaf(-qf, kRopeTwoPiLo, r);
    return r;
#else
    auto reduce_prod = [](float a, float b) noexcept -> float {
        const float prod = a * b;
        const float prod_err = std::fmaf(a, b, -prod);
        const float q = std::rint(prod * kRopeInvTwoPi);
        const float q_tp = q * kRopeTwoPiHi;
        const float q_tp_err = std::fmaf(q, kRopeTwoPiHi, -q_tp);
        float r = (prod - q_tp) - q_tp_err;
        r = std::fmaf(-q, kRopeTwoPiLo, r);
        return r + prod_err;
    };
    float r = reduce_prod(p_hi, freq_hi) + reduce_prod(p_lo, freq_hi);
    r = std::fmaf(p_hi, freq_lo, r);
    r = std::fmaf(p_lo, freq_lo, r);
    const float qf = std::rint(r * kRopeInvTwoPi);
    r = std::fmaf(-qf, kRopeTwoPiHi, r);
    r = std::fmaf(-qf, kRopeTwoPiLo, r);
    return r;
#endif
}

STRATA_T7_HD constexpr bool is_sink_pos(int64_t pos, int32_t n_sink = kSinkTokens) noexcept {
    return pos >= 0 && pos < static_cast<int64_t>(n_sink);
}

STRATA_T7_HD constexpr int64_t kv_row_index(int64_t layer, int64_t head, int64_t pos,
                                            int64_t n_kv_heads, int64_t stride_pos) noexcept {
#if defined(STRATA_T7_HAS_EXT_WAVE4)
    const int64_t lh = ::strata::gfx1101::ext_wave4::safe_row_offset(layer, n_kv_heads) + head;
    return ::strata::gfx1101::ext_wave4::safe_row_offset(lh, stride_pos) + pos;
#else
    return (layer * n_kv_heads + head) * stride_pos + pos;
#endif
}

STRATA_T7_HD constexpr int64_t sink_bf16_byte_offset(int64_t layer, int64_t head, int64_t pos,
                                                     const KvLayout& layout) noexcept {
    return kv_row_index(layer, head, pos, layout.n_kv_heads, static_cast<int64_t>(layout.n_sink)) *
           layout.head_dim * static_cast<int64_t>(sizeof(uint16_t));
}

STRATA_T7_HD constexpr int64_t k5v4_k_byte_offset(int64_t layer, int64_t head, int64_t pos,
                                                  const KvLayout& layout) noexcept {
    return kv_row_index(layer, head, pos, layout.n_kv_heads, layout.max_pos) *
           static_cast<int64_t>(kK5v4KRowBytes);
}

STRATA_T7_HD constexpr int64_t k5v4_v_byte_offset(int64_t layer, int64_t head, int64_t pos,
                                                  const KvLayout& layout) noexcept {
#if defined(STRATA_T7_HAS_EXT_WAVE4)
    return ::strata::gfx1101::ext_wave4::safe_row_offset(
        kv_row_index(layer, head, pos, layout.n_kv_heads, layout.max_pos),
        static_cast<int64_t>(kK5v4VRowBytes));
#else
    return kv_row_index(layer, head, pos, layout.n_kv_heads, layout.max_pos) *
           static_cast<int64_t>(kK5v4VRowBytes);
#endif
}

#if defined(STRATA_T7_HAS_EXT_WAVE4)
STRATA_T7_HD constexpr ::strata::gfx1101::ext_wave4::RmsNormLaunchConfig qknorm_launch_config(
    uint32_t n_cols = static_cast<uint32_t>(kHeadDim), uint32_t elem_bytes = sizeof(float)) noexcept {
    return ::strata::gfx1101::ext_wave4::rmsnorm_launch_config(n_cols, elem_bytes);
}
#endif

// -----------------------------------------------------------------------------
// Portable Math & Bit-Conversion Helpers
// -----------------------------------------------------------------------------
STRATA_T7_HD float sanitize_finite(float x) noexcept {
    return std::isfinite(x) ? x : 0.0f;
}

STRATA_T7_HD int clamp_i32(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

STRATA_T7_HD int round_ties_even_i32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float2int_rn(x);
#else
    return static_cast<int>(std::rint(x));
#endif
}

STRATA_T7_HD uint16_t f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

STRATA_T7_HD float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

STRATA_T7_HD uint16_t f32_to_f16_bits(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round = (mant >> (shift - 1u)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7bffu);
    }
    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    uint32_t out = sign | (static_cast<uint32_t>(exp) << 10) | half_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        out += 1u;
    }
    return static_cast<uint16_t>(out);
#endif
}

STRATA_T7_HD float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// -----------------------------------------------------------------------------
// Stage Helpers: Host C++20 Reference (Unfused 4-Stage Pipeline & Fused Single-Pass)
// -----------------------------------------------------------------------------

// Stage (a): Per-head RMSNorm (QK-Norm, head_dim = 128)
inline void host_qknorm_hd128(const float in[kHeadDim],
                              const float weight[kHeadDim],
                              float eps,
                              float out[kHeadDim]) noexcept {
    // Wave s11p33: amax-scaled FP64 RMSNorm (immune to FLT_MAX square overflow & subnormal flush).
    double amax = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
        const double a = std::fabs(static_cast<double>(sanitize_finite(in[d])));
        if (a > amax) amax = a;
    }
    const double eps_safe = (std::isfinite(eps) && eps >= 0.0f) ? static_cast<double>(eps) : 0.0;
    double inv_rms_d = 0.0;
    if (amax > 0.0) {
        const double inv_amax = 1.0 / amax;
        double ss = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const double u = static_cast<double>(sanitize_finite(in[d])) * inv_amax;
            ss += u * u;
        }
        inv_rms_d = (1.0 / std::sqrt(ss / static_cast<double>(kHeadDim) + eps_safe * inv_amax * inv_amax)) * inv_amax;
    } else if (eps_safe > 0.0) {
        inv_rms_d = 1.0 / std::sqrt(eps_safe);
    }
    const float inv_rms = std::isfinite(inv_rms_d) ? static_cast<float>(inv_rms_d) : 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float v = sanitize_finite(in[d]);
        const float w = (weight != nullptr) ? weight[d] : 1.0f;
        out[d] = v * inv_rms * w;
    }
}

// Stage (b): RoPE (Neox half-split & interleaved)
inline void host_rope_hd128(const float in[kHeadDim],
                            int64_t pos,
                            float rope_base,
                            RopeMode mode,
                            float out[kHeadDim]) noexcept {
    // Wave s11p33: FP64 range-reduced angle mod 2*pi eliminates 1M-token FP32 phase drift.
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double base_d = (rope_base > 1.0f && std::isfinite(rope_base)) ? static_cast<double>(rope_base) : 1.0e7;
    const double pos_d = static_cast<double>(pos);
    if (mode == RopeMode::NeoxHalfSplit) {
        for (int i = 0; i < kHalfDim; ++i) {
            const double freq = std::pow(base_d, -static_cast<double>(2 * i) / static_cast<double>(kHeadDim));
            const double theta = pos_d * freq;
            const double r = std::fma(-std::nearbyint(theta * kInvTwoPi), kTwoPi, theta);
            const float c = static_cast<float>(std::cos(r));
            const float s = static_cast<float>(std::sin(r));
            const float x0 = in[i];
            const float x1 = in[i + kHalfDim];
            out[i]            = x0 * c - x1 * s;
            out[i + kHalfDim] = x0 * s + x1 * c;
        }
    } else {
        for (int i = 0; i < kHalfDim; ++i) {
            const double freq = std::pow(base_d, -static_cast<double>(2 * i) / static_cast<double>(kHeadDim));
            const double theta = pos_d * freq;
            const double r = std::fma(-std::nearbyint(theta * kInvTwoPi), kTwoPi, theta);
            const float c = static_cast<float>(std::cos(r));
            const float s = static_cast<float>(std::sin(r));
            const float x0 = in[2 * i];
            const float x1 = in[2 * i + 1];
            out[2 * i]     = x0 * c - x1 * s;
            out[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

// Stage (c): Orthonormal Walsh-Hadamard-128 (signed Sylvester for K5V4, unsigned for K8V4)
inline void host_fwht128(const float in[kHeadDim], float out[kHeadDim], bool signed_k5v4 = false) noexcept {
    for (int d = 0; d < kHeadDim; ++d) {
        const float x = sanitize_finite(in[d]);
        const float s = (signed_k5v4 && ::strata::kernels::hip_k5v4::k5v4_sign_flip(d)) ? -kInvSqrt128 : kInvSqrt128;
        out[d] = x * s;
    }
    for (int len = 1; len < kHeadDim; len <<= 1) {
        for (int i = 0; i < kHeadDim; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = out[i + j];
                const float v = out[i + j + len];
                out[i + j]       = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
}

// Stage (d1): canonical K5V4 hierarchical quantization matching gfx1101_kv_k5v4_hadamard.cuh
inline void host_pack_k5v4_row(const float y[kHeadDim], bool is_v, uint8_t* dst) noexcept {
    float clean[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) clean[d] = sanitize_finite(y[d]);
    ::strata::kernels::hip_k5v4::quantize_k5v4_row_host_hd(clean, kHeadDim, is_v, dst);
}

inline void host_dequant_k5v4_row(const uint8_t* src, bool is_v, float out[kHeadDim]) noexcept {
    ::strata::kernels::hip_k5v4::dequantize_k5v4_row_host_hd(src, kHeadDim, is_v, out);
}

// Stage (d2): k8v4 quantization matching gfx1101_kv_k8v4_hadamard.cuh
inline void host_pack_k8_row(const float y[kHeadDim], int8_t dst_q[kHeadDim], uint16_t dst_s[kK8v4KGroups]) noexcept {
    for (int g = 0; g < kK8v4KGroups; ++g) {
        const int base = g * kK8v4KGroupSize;
        float amax = 0.0f;
        for (int j = 0; j < kK8v4KGroupSize; ++j) {
            amax = std::max(amax, std::fabs(sanitize_finite(y[base + j])));
        }
        float sc = amax * (1.0f / 127.0f);
        if (!std::isfinite(sc) || sc < kFp16MinSubnormal) sc = 0.0f;
        else if (sc > kQ8ScaleMaxFinite) sc = kQ8ScaleMaxFinite;
        const uint16_t sbits = f32_to_f16_bits(sc);
        const float sf = f16_bits_to_f32(sbits);
        const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        dst_s[g] = sbits;
        for (int j = 0; j < kK8v4KGroupSize; ++j) {
            dst_q[base + j] = static_cast<int8_t>(
                clamp_i32(round_ties_even_i32(sanitize_finite(y[base + j]) * inv_s), -127, 127));
        }
    }
}

inline void host_pack_v4_row(const float y[kHeadDim], uint8_t dst_q[kHeadDim / 2], uint16_t dst_s[kK8v4VGroups]) noexcept {
    for (int b = 0; b < kK8v4VGroups; ++b) {
        const int base = b * kK8v4VGroupSize;
        float amax = 0.0f;
        float mval = 0.0f;
        for (int j = 0; j < kK8v4VGroupSize; ++j) {
            const float xf = sanitize_finite(y[base + j]);
            const float a = std::fabs(xf);
            if (j == 0 || a > amax || (a == amax && xf > mval)) {
                amax = a;
                mval = xf;
            }
        }
        float d = mval * (-0.125f);
        if (!std::isfinite(d) || std::fabs(d) < kFp16MinSubnormal) d = 0.0f;
        else if (std::fabs(d) > kQ4ScaleMaxFinite) d = (d > 0.0f) ? kQ4ScaleMaxFinite : -kQ4ScaleMaxFinite;
        const uint16_t dbits = f32_to_f16_bits(d);
        const float df = f16_bits_to_f32(dbits);
        const float inv_d = (df != 0.0f) ? (1.0f / df) : 0.0f;
        dst_s[b] = dbits;
        for (int lane = 0; lane < 16; ++lane) {
            const uint32_t qlo = static_cast<uint32_t>(
                clamp_i32(static_cast<int>(sanitize_finite(y[base + lane]) * inv_d + 8.5f), 0, 15));
            const uint32_t qhi = static_cast<uint32_t>(
                clamp_i32(static_cast<int>(sanitize_finite(y[base + lane + 16]) * inv_d + 8.5f), 0, 15));
            dst_q[b * 16 + lane] = static_cast<uint8_t>(qlo | (qhi << 4));
        }
    }
}

// Reference 4-stage unfused pipeline (writes intermediate buffers between stages)
inline void unfused_4stage_qknorm_rope_hadamard_kv_host(
    const float k_in[kHeadDim],
    const float v_in[kHeadDim],
    const float k_norm_w[kHeadDim],
    const float v_norm_w[kHeadDim],
    float rms_eps,
    float rope_base,
    RopeMode rope_mode,
    KvQuantMode quant_mode,
    const KvLayout& layout,
    int64_t layer,
    int64_t kv_head,
    int64_t pos,
    KvBufferSet& out,
    float* k_rot_out = nullptr,
    float* v_rot_out = nullptr) noexcept {
    // Stage 1: QK-Norm
    float k_s1[kHeadDim], v_s1[kHeadDim];
    host_qknorm_hd128(k_in, k_norm_w, rms_eps, k_s1);
    host_qknorm_hd128(v_in, v_norm_w, rms_eps, v_s1);

    // Stage 2: RoPE (applied to K; V passes through)
    float k_s2[kHeadDim];
    host_rope_hd128(k_s1, pos, rope_base, rope_mode, k_s2);

    // Stage 3: Hadamard-128 (signed Sylvester for K5V4, unsigned for K8V4)
    float k_s3[kHeadDim], v_s3[kHeadDim];
    const bool use_signed_fwht = (quant_mode == KvQuantMode::K5V4);
    host_fwht128(k_s2, k_s3, use_signed_fwht);
    host_fwht128(v_s1, v_s3, use_signed_fwht);

    if (k_rot_out != nullptr) std::memcpy(k_rot_out, k_s3, sizeof(k_s3));
    if (v_rot_out != nullptr) std::memcpy(v_rot_out, v_s3, sizeof(v_s3));

    // Stage 4: Sink-16 BF16 bypass vs quantized KV write
    if (is_sink_pos(pos, layout.n_sink)) {
        const int64_t elem_off = kv_row_index(layer, kv_head, pos, layout.n_kv_heads, layout.n_sink) * layout.head_dim;
        for (int d = 0; d < kHeadDim; ++d) {
            out.k_sink_bf16[elem_off + d] = f32_to_bf16_rn(k_s3[d]);
            out.v_sink_bf16[elem_off + d] = f32_to_bf16_rn(v_s3[d]);
        }
        return;
    }

    const int64_t row = kv_row_index(layer, kv_head, pos, layout.n_kv_heads, layout.max_pos);
    if (quant_mode == KvQuantMode::K5V4) {
        host_pack_k5v4_row(k_s3, false, out.k_k5 + row * kK5v4KRowBytes);
        host_pack_k5v4_row(v_s3, true,  out.v_k4 + row * kK5v4VRowBytes);
    } else {
        host_pack_k8_row(k_s3, out.k_q8 + row * kHeadDim, out.k_s8 + row * kK8v4KGroups);
        host_pack_v4_row(v_s3, out.v_q4 + row * kHalfDim, out.v_s4 + row * kK8v4VGroups);
    }
}

// Single-pass fused host reference (mirrors Wave32 lane-major register layout, zero intermediate buffers)
inline void fused_single_pass_qknorm_rope_hadamard_kv_host(
    const float k_in[kHeadDim],
    const float v_in[kHeadDim],
    const float k_norm_w[kHeadDim],
    const float v_norm_w[kHeadDim],
    float rms_eps,
    float rope_base,
    RopeMode rope_mode,
    KvQuantMode quant_mode,
    const KvLayout& layout,
    int64_t layer,
    int64_t kv_head,
    int64_t pos,
    KvBufferSet& out,
    float* k_rot_out = nullptr,
    float* v_rot_out = nullptr) noexcept {
    // 1. In-register QK-Norm (amax-scaled to prevent FP32 overflow / zero-eps NaN)
    const float safe_eps = (std::isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1e-6f;
    float k_reg[kHeadDim], v_reg[kHeadDim];
    float k_amax = 0.0f, v_amax = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float kv = sanitize_finite(k_in[d]);
        const float vv = sanitize_finite(v_in[d]);
        k_reg[d] = kv;
        v_reg[d] = vv;
        k_amax = std::max(k_amax, std::fabs(kv));
        v_amax = std::max(v_amax, std::fabs(vv));
    }
    const float k_inv_a = (k_amax > 0.0f) ? (1.0f / k_amax) : 0.0f;
    const float v_inv_a = (v_amax > 0.0f) ? (1.0f / v_amax) : 0.0f;
    float k_ss = 0.0f, v_ss = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float ks = k_reg[d] * k_inv_a;
        const float vs = v_reg[d] * v_inv_a;
        k_ss += ks * ks;
        v_ss += vs * vs;
    }
    const float k_inv = (k_amax > 0.0f)
        ? (k_inv_a / std::sqrt(k_ss * (1.0f / static_cast<float>(kHeadDim)) + safe_eps * k_inv_a * k_inv_a))
        : 0.0f;
    const float v_inv = (v_amax > 0.0f)
        ? (v_inv_a / std::sqrt(v_ss * (1.0f / static_cast<float>(kHeadDim)) + safe_eps * v_inv_a * v_inv_a))
        : 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        k_reg[d] = (k_reg[d] * k_inv) * ((k_norm_w != nullptr) ? sanitize_finite(k_norm_w[d]) : 1.0f);
        v_reg[d] = (v_reg[d] * v_inv) * ((v_norm_w != nullptr) ? sanitize_finite(v_norm_w[d]) : 1.0f);
    }

    // 2. In-register RoPE on K (sanitized rope_base + Cody-Waite reduction)
    const float safe_base = (std::isfinite(rope_base) && rope_base > 1.0f) ? rope_base : 10000.0f;
    for (int i = 0; i < kHalfDim; ++i) {
        const float freq = 1.0f / std::pow(safe_base, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
        const float ang = rope_angle_cody_waite_f32(pos, freq);
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        if (rope_mode == RopeMode::NeoxHalfSplit) {
            const float x0 = k_reg[i];
            const float x1 = k_reg[i + kHalfDim];
            k_reg[i]            = x0 * c - x1 * s;
            k_reg[i + kHalfDim] = x0 * s + x1 * c;
        } else {
            const float x0 = k_reg[2 * i];
            const float x1 = k_reg[2 * i + 1];
            k_reg[2 * i]     = x0 * c - x1 * s;
            k_reg[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    // 3. In-register orthonormal Hadamard-128 on K and V (signed Sylvester for K5V4)
    const bool use_signed_fwht = (quant_mode == KvQuantMode::K5V4);
    for (int d = 0; d < kHeadDim; ++d) {
        const float s = (use_signed_fwht && ::strata::kernels::hip_k5v4::k5v4_sign_flip(d)) ? -kInvSqrt128 : kInvSqrt128;
        k_reg[d] = sanitize_finite(k_reg[d]) * s;
        v_reg[d] = sanitize_finite(v_reg[d]) * s;
    }
    for (int len = 1; len < kHeadDim; len <<= 1) {
        for (int i = 0; i < kHeadDim; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float ku = k_reg[i + j], kv = k_reg[i + j + len];
                k_reg[i + j] = ku + kv;
                k_reg[i + j + len] = ku - kv;
                const float vu = v_reg[i + j], vv = v_reg[i + j + len];
                v_reg[i + j] = vu + vv;
                v_reg[i + j + len] = vu - vv;
            }
        }
    }

    if (k_rot_out != nullptr) std::memcpy(k_rot_out, k_reg, sizeof(k_reg));
    if (v_rot_out != nullptr) std::memcpy(v_rot_out, v_reg, sizeof(v_reg));

    // 4. Sink-16 BF16 bypass vs quantized KV epilogue write (SCR = 0 B)
    if (is_sink_pos(pos, layout.n_sink)) {
        const int64_t elem_off = kv_row_index(layer, kv_head, pos, layout.n_kv_heads, layout.n_sink) * layout.head_dim;
        for (int d = 0; d < kHeadDim; ++d) {
            out.k_sink_bf16[elem_off + d] = f32_to_bf16_rn(k_reg[d]);
            out.v_sink_bf16[elem_off + d] = f32_to_bf16_rn(v_reg[d]);
        }
        return;
    }

    const int64_t row = kv_row_index(layer, kv_head, pos, layout.n_kv_heads, layout.max_pos);
    if (quant_mode == KvQuantMode::K5V4) {
        host_pack_k5v4_row(k_reg, false, out.k_k5 + row * kK5v4KRowBytes);
        host_pack_k5v4_row(v_reg, true,  out.v_k4 + row * kK5v4VRowBytes);
    } else {
        host_pack_k8_row(k_reg, out.k_q8 + row * kHeadDim, out.k_s8 + row * kK8v4KGroups);
        host_pack_v4_row(v_reg, out.v_q4 + row * kHalfDim, out.v_s4 + row * kK8v4VGroups);
    }
}

// -----------------------------------------------------------------------------
// AMD HIP RDNA3 Wave32 Device Kernels (gfx1101, ROCm 10.2)
//   LDS = 0 B (<= 4 KiB), SCR = 0 B, zero intermediate global round-trips.
// -----------------------------------------------------------------------------
#ifdef __HIPCC__

inline constexpr unsigned long long kWave32Mask = 0xffffffffull;

template <int MASK>
STRATA_T7_DEV float wave32_xor_dpp(float v) noexcept {
#if defined(STRATA_T7_HAS_WAVE32_PRIM)
    return ::strata::core::wave32_shfl_xor_f32<MASK>(v);
#else
    return __shfl_xor_sync(kWave32Mask, v, MASK, 32);
#endif
}

STRATA_T7_DEV float wave32_sum_dpp(float v) noexcept {
#if defined(STRATA_T7_HAS_WAVE32_PRIM)
    return ::strata::core::wave32_reduce_sum_f32(v);
#else
    v += wave32_xor_dpp<16>(v);
    v += wave32_xor_dpp<8>(v);
    v += wave32_xor_dpp<4>(v);
    v += wave32_xor_dpp<2>(v);
    v += wave32_xor_dpp<1>(v);
    return v;
#endif
}

STRATA_T7_DEV float wave32_max_dpp(float v) noexcept {
#if defined(STRATA_T7_HAS_WAVE32_PRIM)
    return ::strata::core::wave32_reduce_max_f32(v);
#else
    v = fmaxf(v, wave32_xor_dpp<16>(v));
    v = fmaxf(v, wave32_xor_dpp<8>(v));
    v = fmaxf(v, wave32_xor_dpp<4>(v));
    v = fmaxf(v, wave32_xor_dpp<2>(v));
    v = fmaxf(v, wave32_xor_dpp<1>(v));
    return v;
#endif
}

template <int MASK>
STRATA_T7_DEV float fwht_dpp_stage(float a, int lane) noexcept {
    const bool hi = (lane & MASK) != 0;
    const float b = wave32_xor_dpp<MASK>(a);
    return hi ? (b - a) : (a + b);
}

// In-register Wave32 Hadamard-128 (lane holds elements { j*32 + lane | j in [0..3] }).
template <bool SIGNED_K5V4 = false>
STRATA_T7_DEV void fwht128_wave32_inplace(float (&reg)[kElemsPerLane], int lane) noexcept {
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        const int d = j * 32 + lane;
        const float s = (SIGNED_K5V4 && ::strata::kernels::hip_k5v4::k5v4_sign_flip(d)) ? -kInvSqrt128 : kInvSqrt128;
        reg[j] = sanitize_finite(reg[j]) * s;
    }
    // Cross-lane butterflies (strides 1, 2, 4, 8, 16) via RDNA3 DPP + permlanex16
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        float v = reg[j];
        v = fwht_dpp_stage<1>(v, lane);
        v = fwht_dpp_stage<2>(v, lane);
        v = fwht_dpp_stage<4>(v, lane);
        v = fwht_dpp_stage<8>(v, lane);
        v = fwht_dpp_stage<16>(v, lane);
        reg[j] = v;
    }
    // Local register butterflies (strides 32, 64)
    {
        const float u0 = reg[0], v0 = reg[1];
        reg[0] = u0 + v0; reg[1] = u0 - v0;
        const float u1 = reg[2], v1 = reg[3];
        reg[2] = u1 + v1; reg[3] = u1 - v1;
    }
    {
        const float u0 = reg[0], v0 = reg[2];
        reg[0] = u0 + v0; reg[2] = u0 - v0;
        const float u1 = reg[1], v1 = reg[3];
        reg[1] = u1 + v1; reg[3] = u1 - v1;
    }
}

// Single-pass Wave32 fused epilogue kernel:
//   Grid:  (n_kv_heads, n_tokens, 2)  [z=0 => K, z=1 => V]
//   Block: 32 (1 Wave32), Shared Memory: 0 B (<= 4 KiB)
template <RopeMode ROPE_MODE, KvQuantMode QUANT_MODE>
__global__ void __launch_bounds__(32, 8)
fused_qknorm_rope_hadamard_kv_wave32_kernel(
    const float* __restrict__ k_in,      // [n_tokens, n_kv_heads, 128]
    const float* __restrict__ v_in,      // [n_tokens, n_kv_heads, 128]
    const float* __restrict__ k_norm_w,  // [128] or nullptr
    const float* __restrict__ v_norm_w,  // [128] or nullptr
    const int32_t* __restrict__ pos_arr, // [n_tokens] or nullptr (uses pos0 + tok)
    int64_t layer,
    int64_t pos0,
    int n_tokens,
    float rms_eps,
    float rope_base,
    KvLayout layout,
    KvBufferSet out) {
    const int kvh   = static_cast<int>(blockIdx.x);
    const int tok   = static_cast<int>(blockIdx.y);
    const bool is_v = (blockIdx.z == 1);
    const int lane  = static_cast<int>(threadIdx.x);

    if (tok < 0 || tok >= n_tokens || kvh < 0 || kvh >= layout.n_kv_heads ||
        layer < 0 || layer >= layout.n_layers) return;
    const int64_t pos = (pos_arr != nullptr) ? static_cast<int64_t>(__ldg(pos_arr + tok)) : (pos0 + tok);
    if (pos < 0 || (!is_sink_pos(pos, layout.n_sink) && pos >= layout.max_pos)) return;

    const float* src = (is_v ? v_in : k_in) + (static_cast<int64_t>(tok) * layout.n_kv_heads + kvh) * kHeadDim;
    const float* nw  = is_v ? v_norm_w : k_norm_w;

    // 1. Load into registers & Wave32 DPP amax-scaled RMSNorm (QK-Norm)
    const float safe_eps = (isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1e-6f;
    float reg[kElemsPerLane];
    float amax_local = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        const float x = sanitize_finite(__ldg(src + j * 32 + lane));
        reg[j] = x;
        amax_local = fmaxf(amax_local, fabsf(x));
    }
    const float amax = wave32_max_dpp(amax_local);
    const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
    float ss_local = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        const float xs = reg[j] * inv_amax;
        ss_local = fmaf(xs, xs, ss_local);
    }
    const float inv_rms = (amax > 0.0f)
        ? (inv_amax * rsqrtf(wave32_sum_dpp(ss_local) * (1.0f / static_cast<float>(kHeadDim)) + safe_eps * inv_amax * inv_amax))
        : 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        const int d = j * 32 + lane;
        reg[j] *= inv_rms * ((nw != nullptr) ? sanitize_finite(__ldg(nw + d)) : 1.0f);
    }

    // 2. In-register RoPE on K (Neox half-split or interleaved)
    // Wave s11p34: pure-FP32 Cody-Waite 2*pi reduction eliminates 1M-token phase drift with 0 FP64.
    if (!is_v) {
        if constexpr (ROPE_MODE == RopeMode::NeoxHalfSplit) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = j * 32 + lane;
                const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
                const float ang = rope_angle_cody_waite_f32(pos, freq);
                float s, c;
                __sincosf(ang, &s, &c);
                const uint32_t partner_dim = rope_partner_index(static_cast<uint32_t>(i), static_cast<uint32_t>(kHalfDim));
                const int j_partner = static_cast<int>(partner_dim >> 5);
                const float x0 = reg[j];
                const float x1 = reg[j_partner];
                reg[j]         = fmaf(x0, c, -x1 * s);
                reg[j_partner] = fmaf(x0, s,  x1 * c);
            }
        } else {
            // Interleaved: pair adjacent lanes (2*k, 2*k+1) within each 32-lane slice
            const bool is_odd = (lane & 1) != 0;
            const int pair_base = lane & ~1;
            #pragma unroll
            for (int j = 0; j < kElemsPerLane; ++j) {
                const int i = (j * 32 + pair_base) >> 1;
                const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
                const float ang = rope_angle_cody_waite_f32(pos, freq);
                float s, c;
                __sincosf(ang, &s, &c);
                const float x = reg[j];
                const float xp = wave32_xor_dpp<1>(x);
                reg[j] = is_odd ? fmaf(xp, s, x * c) : fmaf(x, c, -xp * s);
            }
        }
    }

    // 3. In-register Wave32 Hadamard-128 (0 B LDS; signed Sylvester for K5V4)
    fwht128_wave32_inplace<QUANT_MODE == KvQuantMode::K5V4>(reg, lane);

    // 4. Sink-16 BF16 bypass vs quantized KV epilogue (SCR = 0 B)
    if (is_sink_pos(pos, layout.n_sink)) {
        uint16_t* sink_dst = is_v ? out.v_sink_bf16 : out.k_sink_bf16;
        if (sink_dst != nullptr) {
            const int64_t elem_off = kv_row_index(layer, kvh, pos, layout.n_kv_heads, layout.n_sink) * kHeadDim;
            #pragma unroll
            for (int j = 0; j < kElemsPerLane; ++j) {
                sink_dst[elem_off + j * 32 + lane] = f32_to_bf16_rn(reg[j]);
            }
        }
        return;
    }

    const int64_t row = kv_row_index(layer, kvh, pos, layout.n_kv_heads, layout.max_pos);
    if constexpr (QUANT_MODE == KvQuantMode::K5V4) {
        namespace k5 = ::strata::kernels::hip_k5v4;
        uint8_t* dst = is_v ? (out.v_k4 + row * kK5v4VRowBytes) : (out.k_k5 + row * kK5v4KRowBytes);
        const int cbits = is_v ? 4 : 5;
        float am_g[kK5v4NumGroups];
        float am_vec = 0.0f;
        #pragma unroll
        for (int g = 0; g < kK5v4NumGroups; ++g) {
            am_g[g] = wave32_max_dpp(fabsf(reg[g]));
            am_vec = fmaxf(am_vec, am_g[g]);
        }
        uint8_t r_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int g = 0; g < kK5v4NumGroups; ++g) {
            if (am_vec > 0.0f && am_g[g] > 0.0f) {
                const float rr = rintf(63.0f * am_g[g] / am_vec);
                r_g[g] = static_cast<uint8_t>(fminf(63.0f, fmaxf(1.0f, rr)));
            }
        }
        int best_mode = 0;
        uint16_t best_sh = 0;
        float best_err = 0.0f;
        if (am_vec > 0.0f) {
            for (int mode = 0; mode < 2; ++mode) {
                const float* clips = (mode == 0) ? k5::kK5v4MidRiseClips : k5::kK5v4GaussClips;
                for (int cj = 0; cj < k5::kK5v4NumClipCands; ++cj) {
                    const uint16_t sh = static_cast<uint16_t>(
                        k5::f32_to_f16_bits(fminf(am_vec * clips[cj], 65504.0f)) & 0x7FFFu);
                    const float s_vec = k5::f16_bits_to_f32(sh);
                    float err_local = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < kK5v4NumGroups; ++g) {
                        const float s_g = s_vec * (static_cast<float>(r_g[g]) * (1.0f / 63.0f));
                        const float inv = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
                        const int u = k5::k5v4_nearest_code(cbits, mode, reg[g] * inv);
                        const float q = k5::k5v4_level(cbits, mode, u);
                        const float diff = fmaf(q, s_g, -reg[g]);
                        err_local = fmaf(diff, diff, err_local);
                    }
                    const float err = wave32_sum_dpp(err_local);
                    if ((mode == 0 && cj == 0) || err < best_err) {
                        best_err = err;
                        best_mode = mode;
                        best_sh = sh;
                    }
                }
            }
        }
        const float s_vec = k5::f16_bits_to_f32(best_sh);
        #pragma unroll
        for (int g = 0; g < kK5v4NumGroups; ++g) {
            const float s_g = s_vec * (static_cast<float>(r_g[g]) * (1.0f / 63.0f));
            const float inv = (s_g > 0.0f) ? (1.0f / s_g) : 0.0f;
            const uint32_t u = static_cast<uint32_t>(k5::k5v4_nearest_code(cbits, best_mode, reg[g] * inv));
            const uint32_t u_lo = u & 0x0Fu;
#if defined(STRATA_T7_HAS_WAVE32_PRIM)
            const uint32_t partner_lo = ::strata::core::wave32_shfl_xor_u32<1>(u_lo);
#else
            const uint32_t partner_lo = static_cast<uint32_t>(__shfl_xor_sync(kWave32Mask, static_cast<int>(u_lo), 1, 32));
#endif
            if ((lane & 1) == 0) {
                dst[(g * 32 + lane) >> 1] = static_cast<uint8_t>(u_lo | (partner_lo << 4));
            }
            if (!is_v) {
                const uint32_t msb_mask = static_cast<uint32_t>(__ballot_sync(kWave32Mask, (u & 0x10u) != 0u));
                if (lane == 0) {
                    const uint32_t base_byte = kHeadDim / 2 + g * 4;
                    dst[base_byte + 0] = static_cast<uint8_t>(msb_mask & 0xFFu);
                    dst[base_byte + 1] = static_cast<uint8_t>((msb_mask >> 8) & 0xFFu);
                    dst[base_byte + 2] = static_cast<uint8_t>((msb_mask >> 16) & 0xFFu);
                    dst[base_byte + 3] = static_cast<uint8_t>((msb_mask >> 24) & 0xFFu);
                }
            }
        }
        if (lane == 0) {
            const int hdr_off = is_v ? kK5v4VHdrOffset : kK5v4KHdrOffset;
            const uint64_t hdr = k5::pack_k5v4_hdr(best_sh, static_cast<uint8_t>(best_mode), r_g, kK5v4NumGroups);
            *reinterpret_cast<uint64_t*>(dst + hdr_off) = hdr;
        }
    } else {
        if (!is_v) {
            int8_t*   dst_q = out.k_q8 + row * kHeadDim;
            uint16_t* dst_s = out.k_s8 + row * kK8v4KGroups;
            #pragma unroll
            for (int g = 0; g < kK8v4KGroups; ++g) {
                const float x0 = reg[2 * g];
                const float x1 = reg[2 * g + 1];
                const float amax = wave32_max_dpp(fmaxf(fabsf(x0), fabsf(x1)));
                float sc = amax * (1.0f / 127.0f);
                if (!isfinite(sc) || sc < kFp16MinSubnormal) sc = 0.0f;
                else if (sc > kQ8ScaleMaxFinite) sc = kQ8ScaleMaxFinite;
                const uint16_t sbits = f32_to_f16_bits(sc);
                const float sf = f16_bits_to_f32(sbits);
                const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                dst_q[(2 * g) * 32 + lane]     = static_cast<int8_t>(clamp_i32(round_ties_even_i32(x0 * inv_s), -127, 127));
                dst_q[(2 * g + 1) * 32 + lane] = static_cast<int8_t>(clamp_i32(round_ties_even_i32(x1 * inv_s), -127, 127));
                if (lane == 0) dst_s[g] = sbits;
            }
        } else {
            uint8_t*  dst_q = out.v_q4 + row * kHalfDim;
            uint16_t* dst_s = out.v_s4 + row * kK8v4VGroups;
            #pragma unroll
            for (int b = 0; b < kK8v4VGroups; ++b) {
                const float xf = reg[b];
                float amax = fabsf(xf), mval = xf;
                auto reduce_tie = [&](auto mask_tag) {
                    constexpr int M = decltype(mask_tag)::value;
                    const float a = wave32_xor_dpp<M>(amax);
                    const float v = wave32_xor_dpp<M>(mval);
                    if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
                };
                reduce_tie(std::integral_constant<int, 16>{});
                reduce_tie(std::integral_constant<int, 8>{});
                reduce_tie(std::integral_constant<int, 4>{});
                reduce_tie(std::integral_constant<int, 2>{});
                reduce_tie(std::integral_constant<int, 1>{});
                float d = mval * (-0.125f);
                if (!isfinite(d) || fabsf(d) < kFp16MinSubnormal) d = 0.0f;
                else if (fabsf(d) > kQ4ScaleMaxFinite) d = (d > 0.0f) ? kQ4ScaleMaxFinite : -kQ4ScaleMaxFinite;
                const uint16_t dbits = f32_to_f16_bits(d);
                const float df = f16_bits_to_f32(dbits);
                const float inv_d = (df != 0.0f) ? (1.0f / df) : 0.0f;
                const uint32_t qc = static_cast<uint32_t>(clamp_i32(__float2int_rz(xf * inv_d + 8.5f), 0, 15));
                // Wave s11p34: RDNA3 v_permlanex16_b32 avoids DS-pipe cross-half shuffle.
#if defined(STRATA_T7_HAS_WAVE32_PRIM)
                const uint32_t qhi = ::strata::core::wave32_shfl_xor_u32<16>(qc);
#else
                const uint32_t qhi = __shfl_down_sync(kWave32Mask, qc, 16, 32);
#endif
                if (lane < 16) {
                    dst_q[b * 16 + lane] = static_cast<uint8_t>(qc | (qhi << 4));
                }
                if (lane == 0) dst_s[b] = dbits;
            }
        }
    }
}

#endif  // __HIPCC__

}  // namespace strata::kernels::hip_fused_t7
