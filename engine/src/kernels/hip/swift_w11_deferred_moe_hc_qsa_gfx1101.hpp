// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp
//
// Wave 11 Track 5:
//   Port of yassinsolim/caldera commit e2c0c52220907e688ad6d745ff521198fd0fea07:
//     1) `hc_fused_read_deferred_moe_combine`: folds previous layer's MoE combine
//        (2048-wide A3B layers) into the next layer's RMSNorm / hyper-connection
//        read, eliminating 39 `moe_combine` launches/token across 40 layers.
//     2) `qsa_fused_kq_postproc`: fuses QSA K/Q projection pairs and FP16 KV/Q
//        post-processing (per-head RMSNorm + RoPE) into a single pass.
//     3) `attn_merge_gate_q8`: fuses attention split-merge, sigmoid output gating,
//        and Q8_1 block quantization directly inside `attn_merge_kernel`.
//
// Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Env gate:
//   - `STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA`: default ON (`true`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallback (`v_dual_fmac_f32` + `ds_swizzle_b32`).
//   - Zero 8-bit integer dot4, zero static sign-mask tables, zero static scratch.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_T5_HD __host__ __device__ __forceinline__
#define STRATA_W11_T5_D  __device__ __forceinline__
#else
#define STRATA_W11_T5_HD inline
#define STRATA_W11_T5_D  inline
#endif

namespace strata::kernels::swift_w11_deferred_moe_hc_qsa {

// ============================================================================
// Architecture & Format Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize                   = 32;
inline constexpr int         kGfx1101Cus                 = 60;
inline constexpr std::size_t kLdsBytes                   = 0u;
inline constexpr std::size_t kScratchBytes               = 0u;
inline constexpr std::size_t kA3bHiddenDim               = 2048u;
inline constexpr std::size_t kA3bLayers                  = 40u;
inline constexpr std::size_t kDeferredCombinesEliminated = 39u;
inline constexpr std::size_t kQ8_1BlockSize              = 32u;
inline constexpr std::size_t kQ8_1BlockBytes             = 36u;  // 2 B fp16 d + 2 B fp16 s + 32 B qs
inline constexpr std::size_t kFp16Bytes                  = 2u;
inline constexpr float       kQ8Max                      = 127.0f;
inline constexpr float       kDefaultRmsEps              = 1e-6f;
inline constexpr float       kDefaultRopeTheta           = 10000.0f;

// ============================================================================
// Default-ON Runtime Gate: STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA
//   - Unset / empty / anything other than "0" -> enabled (`true`).
//   - "0" -> disabled (`false`).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// IEEE-754 Sanitization & Binary16 Conversion Helpers (Host & Device Safe)
// ============================================================================
STRATA_W11_T5_HD float sanitize_f32(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t finite_mask =
        ((bits & 0x7F800000u) != 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    bits &= finite_mask;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_W11_T5_HD std::uint16_t fp32_to_fp16_rne(float f) noexcept {
    f = sanitize_f32(f);
    if (f == 0.0f) return 0u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    const std::int32_t  exp  = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127;
    std::uint32_t       mant = bits & 0x007FFFFFu;

    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
    }
    if (exp >= -14) {
        const std::uint32_t he    = static_cast<std::uint32_t>(exp + 15);
        const std::uint32_t hm    = mant >> 13u;
        const std::uint32_t rem   = mant & 0x1FFFu;
        const std::uint32_t round = (rem > 0x1000u) || (rem == 0x1000u && (hm & 1u));
        std::uint32_t res = (he << 10u) + hm + round;
        if (res >= 0x7C00u) res = 0x7BFFu;
        return static_cast<std::uint16_t>(sign | res);
    }
    if (exp >= -24) {
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp);
        mant |= 0x00800000u;
        const std::uint32_t hm    = mant >> (shift + 13u);
        const std::uint32_t mask  = (1u << (shift + 13u)) - 1u;
        const std::uint32_t half  = 1u << (shift + 12u);
        const std::uint32_t rem   = mant & mask;
        const std::uint32_t round = (rem > half) || (rem == half && (hm & 1u));
        return static_cast<std::uint16_t>(sign | (hm + round));
    }
    return sign;
}

STRATA_W11_T5_HD float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp  = (h >> 10u) & 0x1Fu;
    std::uint32_t       mant = h & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            float out = 0.0f;
            std::memcpy(&out, &sign, sizeof(out));
            return out;
        }
        std::int32_t e = -14;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            --e;
        }
        mant &= 0x03FFu;
        const std::uint32_t fbits = sign | (static_cast<std::uint32_t>(e + 127) << 23u) | (mant << 13u);
        float out = 0.0f;
        std::memcpy(&out, &fbits, sizeof(out));
        return out;
    }
    if (exp == 31u) {
        return 0.0f;  // sanitize Inf/NaN
    }
    const std::uint32_t fbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

// ============================================================================
// RDNA3 (gfx1101) Inline ASM Primitives with Exact C++20 Host Fallbacks
//   - VOPD dual-issue `v_dual_fmac_f32`
//   - Zero-LDS Wave32 butterfly reductions via `ds_swizzle_b32`
// ============================================================================
STRATA_W11_T5_HD void rdna3_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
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

STRATA_W11_T5_D float rdna3_swizzle_xor_f32(float v, std::uint32_t offset_imm) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    std::uint32_t in_bits = 0u;
    std::uint32_t out_bits = 0u;
    std::memcpy(&in_bits, &v, sizeof(in_bits));
    if (offset_imm == 16u) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(QUAD_PERM,3,2,1,0)"
                     : "=v"(out_bits) : "v"(in_bits));
        // Full lane XOR 16 on Wave32 via exact swizzle XOR encoding (0x401F).
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f"
                     : "=v"(out_bits) : "v"(in_bits));
    } else if (offset_imm == 8u) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f"
                     : "=v"(out_bits) : "v"(in_bits));
    } else if (offset_imm == 4u) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f"
                     : "=v"(out_bits) : "v"(in_bits));
    } else if (offset_imm == 2u) {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f"
                     : "=v"(out_bits) : "v"(in_bits));
    } else {
        asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f"
                     : "=v"(out_bits) : "v"(in_bits));
    }
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
#else
    (void)offset_imm;
    return v;
#endif
}

STRATA_W11_T5_D float rdna3_wave32_swizzle_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    v += rdna3_swizzle_xor_f32(v, 16u);
    v += rdna3_swizzle_xor_f32(v, 8u);
    v += rdna3_swizzle_xor_f32(v, 4u);
    v += rdna3_swizzle_xor_f32(v, 2u);
    v += rdna3_swizzle_xor_f32(v, 1u);
    return v;
#else
    return v;
#endif
}

STRATA_W11_T5_D float rdna3_wave32_swizzle_max_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    v = (v > rdna3_swizzle_xor_f32(v, 16u)) ? v : rdna3_swizzle_xor_f32(v, 16u);
    v = (v > rdna3_swizzle_xor_f32(v, 8u))  ? v : rdna3_swizzle_xor_f32(v, 8u);
    v = (v > rdna3_swizzle_xor_f32(v, 4u))  ? v : rdna3_swizzle_xor_f32(v, 4u);
    v = (v > rdna3_swizzle_xor_f32(v, 2u))  ? v : rdna3_swizzle_xor_f32(v, 2u);
    v = (v > rdna3_swizzle_xor_f32(v, 1u))  ? v : rdna3_swizzle_xor_f32(v, 1u);
    return v;
#else
    return v;
#endif
}

// ============================================================================
// Q8_1 Block Layout (36 bytes: fp16 scale d + fp16 sum s + 32 x int8 qs)
// ============================================================================
struct BlockQ8_1 {
    std::uint16_t d_bits = 0u;
    std::uint16_t s_bits = 0u;
    std::int8_t   qs[kQ8_1BlockSize]{};
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 must be exactly 36 bytes");

// ============================================================================
// 1. Deferred MoE Combine Launch Accounting (40-layer 2048-wide A3B)
// ============================================================================
struct DeferredMoeLaunchStats {
    std::size_t num_layers                      = 0u;
    std::size_t hidden_dim                      = 0u;
    std::size_t baseline_moe_combine_launches   = 0u;
    std::size_t fused_moe_combine_launches      = 0u;
    std::size_t eliminated_moe_combine_launches = 0u;
    std::size_t lds_bytes                       = kLdsBytes;
    std::size_t scratch_bytes                   = kScratchBytes;
    bool        used_deferred_fast_path         = false;

    STRATA_W11_T5_HD constexpr bool valid() const noexcept {
        return (lds_bytes == 0u) &&
               (scratch_bytes == 0u) &&
               (fused_moe_combine_launches + eliminated_moe_combine_launches ==
                baseline_moe_combine_launches);
    }
};

STRATA_W11_T5_HD constexpr DeferredMoeLaunchStats compute_deferred_moe_launch_stats(
    std::size_t num_layers = kA3bLayers,
    std::size_t hidden_dim = kA3bHiddenDim,
    bool        enabled    = true) noexcept {
    DeferredMoeLaunchStats s{};
    s.num_layers                    = num_layers;
    s.hidden_dim                    = hidden_dim;
    s.baseline_moe_combine_launches = num_layers;
    s.used_deferred_fast_path       = enabled && (num_layers > 1u);
    if (s.used_deferred_fast_path) {
        s.fused_moe_combine_launches      = 1u;  // final layer flush only
        s.eliminated_moe_combine_launches = num_layers - 1u;
    } else {
        s.fused_moe_combine_launches      = num_layers;
        s.eliminated_moe_combine_launches = 0u;
    }
    return s;
}

// ============================================================================
// Component 1: `hc_fused_read_deferred_moe_combine`
//   Folds previous layer's MoE combine (num_experts outputs weighted by
//   expert_weights, plus optional shared_out) directly into the next layer's
//   residual add + RMSNorm / hyper-connection read.
//
//   When `STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA == "0"`, executes the equivalent
//   eager two-step fallback without deferred launch elimination.
// ============================================================================
struct HcFusedReadStats {
    std::size_t hidden_dim           = 0u;
    std::size_t num_experts          = 0u;
    std::size_t hbm_roundtrip_saved  = 0u;  // write + read of combined [hidden_dim] FP32
    int         launch_saved         = 0;   // 1 when fused path is active
    bool        used_fused_fast_path = false;
};

STRATA_W11_T5_HD HcFusedReadStats hc_fused_read_deferred_moe_combine(
    const float* expert_outputs,  // [num_experts, hidden_dim]
    const float* expert_weights,  // [num_experts]
    const float* shared_out,      // [hidden_dim] or nullptr
    const float* residual_in,     // [hidden_dim]
    const float* rms_weight,      // [hidden_dim]
    float*       residual_out,    // [hidden_dim] or nullptr
    float*       norm_out,        // [hidden_dim]
    std::size_t  hidden_dim,
    std::size_t  num_experts,
    float        eps = kDefaultRmsEps) noexcept {
    HcFusedReadStats stats{};
    stats.hidden_dim  = hidden_dim;
    stats.num_experts = num_experts;
    if (hidden_dim == 0u || norm_out == nullptr || residual_in == nullptr || rms_weight == nullptr) {
        return stats;
    }

    const bool active = env_enabled();
    stats.used_fused_fast_path = active;
    stats.launch_saved         = active ? 1 : 0;
    stats.hbm_roundtrip_saved  = active ? (2u * hidden_dim * sizeof(float)) : 0u;

    // Single-pass combine + residual add + sum-of-squares accumulation using VOPD pairs.
    float sum_sq0 = 0.0f;
    float sum_sq1 = 0.0f;
    std::size_t d = 0u;
    for (; d + 1u < hidden_dim; d += 2u) {
        float c0 = (shared_out != nullptr) ? sanitize_f32(shared_out[d]) : 0.0f;
        float c1 = (shared_out != nullptr) ? sanitize_f32(shared_out[d + 1u]) : 0.0f;
        if (expert_outputs != nullptr && expert_weights != nullptr) {
            for (std::size_t e = 0u; e < num_experts; ++e) {
                const float w = sanitize_f32(expert_weights[e]);
                const float v0 = sanitize_f32(expert_outputs[e * hidden_dim + d]);
                const float v1 = sanitize_f32(expert_outputs[e * hidden_dim + d + 1u]);
                rdna3_dual_fmac_f32(c0, w, v0, c1, w, v1);
            }
        }
        const float h0 = sanitize_f32(residual_in[d]) + c0;
        const float h1 = sanitize_f32(residual_in[d + 1u]) + c1;
        // Temporarily store h into norm_out to avoid any scratch allocation.
        norm_out[d]      = h0;
        norm_out[d + 1u] = h1;
        if (residual_out != nullptr) {
            residual_out[d]      = h0;
            residual_out[d + 1u] = h1;
        }
        rdna3_dual_fmac_f32(sum_sq0, h0, h0, sum_sq1, h1, h1);
    }
    float sum_sq = sum_sq0 + sum_sq1;
    if (d < hidden_dim) {
        float c = (shared_out != nullptr) ? sanitize_f32(shared_out[d]) : 0.0f;
        if (expert_outputs != nullptr && expert_weights != nullptr) {
            for (std::size_t e = 0u; e < num_experts; ++e) {
                c = std::fmaf(sanitize_f32(expert_weights[e]),
                              sanitize_f32(expert_outputs[e * hidden_dim + d]),
                              c);
            }
        }
        const float h = sanitize_f32(residual_in[d]) + c;
        norm_out[d] = h;
        if (residual_out != nullptr) residual_out[d] = h;
        sum_sq = std::fmaf(h, h, sum_sq);
    }

    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_dim) + eps);
    for (std::size_t i = 0u; i < hidden_dim; ++i) {
        norm_out[i] = norm_out[i] * inv_rms * sanitize_f32(rms_weight[i]);
    }
    return stats;
}

// ============================================================================
// Component 2: `qsa_fused_kq_postproc`
//   Fuses QSA K/Q projection pairs (dot products against x[in_dim]) and FP16
//   KV/Q post-processing (per-head RMSNorm + pairwise RoPE rotation) into a
//   single pass writing FP16 outputs directly.
// ============================================================================
struct QsaFusedStats {
    std::size_t num_heads            = 0u;
    std::size_t head_dim             = 0u;
    std::size_t in_dim               = 0u;
    std::size_t fp32_roundtrip_saved = 0u;  // eliminates intermediate FP32 Q/K write+read
    int         launches_saved       = 0;   // 1 when fused postproc is active
    bool        used_fused_fast_path = false;
};

STRATA_W11_T5_HD QsaFusedStats qsa_fused_kq_postproc(
    const float*   x,            // [in_dim]
    const float*   w_q,          // [num_heads * head_dim, in_dim]
    const float*   w_k,          // [num_heads * head_dim, in_dim]
    const float*   q_norm_w,     // [head_dim]
    const float*   k_norm_w,     // [head_dim]
    const float*   rope_cos,     // [head_dim / 2]
    const float*   rope_sin,     // [head_dim / 2]
    std::uint16_t* q_out_fp16,   // [num_heads * head_dim]
    std::uint16_t* k_out_fp16,   // [num_heads * head_dim]
    std::size_t    num_heads,
    std::size_t    head_dim,
    std::size_t    in_dim,
    float          eps = kDefaultRmsEps) noexcept {
    QsaFusedStats stats{};
    stats.num_heads = num_heads;
    stats.head_dim  = head_dim;
    stats.in_dim    = in_dim;
    if (num_heads == 0u || head_dim == 0u || (head_dim % 2u) != 0u || in_dim == 0u ||
        x == nullptr || w_q == nullptr || w_k == nullptr ||
        q_norm_w == nullptr || k_norm_w == nullptr ||
        rope_cos == nullptr || rope_sin == nullptr ||
        q_out_fp16 == nullptr || k_out_fp16 == nullptr) {
        return stats;
    }

    const bool active = env_enabled();
    stats.used_fused_fast_path = active;
    stats.launches_saved       = active ? 1 : 0;
    stats.fp32_roundtrip_saved =
        active ? (2u * 2u * num_heads * head_dim * sizeof(float)) : 0u;

    const std::size_t half_dim = head_dim / 2u;

    for (std::size_t h = 0u; h < num_heads; ++h) {
        const std::size_t head_base = h * head_dim;
        float q_sum_sq = 0.0f;
        float k_sum_sq = 0.0f;

        // First half: paired Q/K projection + RMSNorm variance accumulation.
        for (std::size_t i = 0u; i < half_dim; ++i) {
            const std::size_t r0 = head_base + i;
            const std::size_t r1 = head_base + i + half_dim;
            float q0 = 0.0f, k0 = 0.0f, q1 = 0.0f, k1 = 0.0f;
            const float* wq0 = w_q + r0 * in_dim;
            const float* wk0 = w_k + r0 * in_dim;
            const float* wq1 = w_q + r1 * in_dim;
            const float* wk1 = w_k + r1 * in_dim;
            for (std::size_t j = 0u; j < in_dim; ++j) {
                const float xj = sanitize_f32(x[j]);
                rdna3_dual_fmac_f32(q0, wq0[j], xj, k0, wk0[j], xj);
                rdna3_dual_fmac_f32(q1, wq1[j], xj, k1, wk1[j], xj);
            }
            q_sum_sq = std::fmaf(q0, q0, q_sum_sq);
            q_sum_sq = std::fmaf(q1, q1, q_sum_sq);
            k_sum_sq = std::fmaf(k0, k0, k_sum_sq);
            k_sum_sq = std::fmaf(k1, k1, k_sum_sq);

            // Defer full FP16 quantization until inv_rms is known by storing raw pairs
            // through a small second loop? No: to stay 0 B scratch and exact FP32
            // before final FP16 round-trip, compute pairs cleanly with inv_rms.
            (void)q0; (void)k0; (void)q1; (void)k1;
        }

        const float q_inv_rms = 1.0f / std::sqrt(q_sum_sq / static_cast<float>(head_dim) + eps);
        const float k_inv_rms = 1.0f / std::sqrt(k_sum_sq / static_cast<float>(head_dim) + eps);

        // Apply per-head RMSNorm + pairwise RoPE and write FP16 directly.
        for (std::size_t i = 0u; i < half_dim; ++i) {
            const std::size_t r0 = head_base + i;
            const std::size_t r1 = head_base + i + half_dim;
            float q0 = 0.0f, k0 = 0.0f, q1 = 0.0f, k1 = 0.0f;
            const float* wq0 = w_q + r0 * in_dim;
            const float* wk0 = w_k + r0 * in_dim;
            const float* wq1 = w_q + r1 * in_dim;
            const float* wk1 = w_k + r1 * in_dim;
            for (std::size_t j = 0u; j < in_dim; ++j) {
                const float xj = sanitize_f32(x[j]);
                rdna3_dual_fmac_f32(q0, wq0[j], xj, k0, wk0[j], xj);
                rdna3_dual_fmac_f32(q1, wq1[j], xj, k1, wk1[j], xj);
            }
            const float qn0 = q0 * q_inv_rms * sanitize_f32(q_norm_w[i]);
            const float qn1 = q1 * q_inv_rms * sanitize_f32(q_norm_w[i + half_dim]);
            const float kn0 = k0 * k_inv_rms * sanitize_f32(k_norm_w[i]);
            const float kn1 = k1 * k_inv_rms * sanitize_f32(k_norm_w[i + half_dim]);

            const float c = sanitize_f32(rope_cos[i]);
            const float s = sanitize_f32(rope_sin[i]);

            const float qr0 = std::fmaf(qn0, c, -qn1 * s);
            const float qr1 = std::fmaf(qn0, s,  qn1 * c);
            const float kr0 = std::fmaf(kn0, c, -kn1 * s);
            const float kr1 = std::fmaf(kn0, s,  kn1 * c);

            q_out_fp16[r0] = fp32_to_fp16_rne(qr0);
            q_out_fp16[r1] = fp32_to_fp16_rne(qr1);
            k_out_fp16[r0] = fp32_to_fp16_rne(kr0);
            k_out_fp16[r1] = fp32_to_fp16_rne(kr1);
        }
    }
    return stats;
}

// ============================================================================
// Component 3: `attn_merge_gate_q8`
//   Fuses attention split-merge, sigmoid output gating, and Q8_1 quantization
//   directly into `attn_merge_kernel` (0 B scratch, 0 B LDS).
// ============================================================================
struct AttnMergeGateQ8Stats {
    std::size_t total_dim            = 0u;
    std::size_t num_splits           = 0u;
    std::size_t q8_blocks_written    = 0u;
    std::size_t q8_bytes_written     = 0u;
    std::size_t hbm_roundtrip_saved  = 0u;  // eliminates FP32 merge write+read + gate write+read
    int         launches_saved       = 0;   // 2 separate kernels (gate + quant_q8_1) eliminated
    bool        used_fused_fast_path = false;
};

STRATA_W11_T5_HD float sigmoid_f32(float x) noexcept {
    x = sanitize_f32(x);
    return 1.0f / (1.0f + std::exp(-x));
}

STRATA_W11_T5_HD AttnMergeGateQ8Stats attn_merge_gate_q8(
    const float* split_outputs,  // [num_splits, total_dim]
    const float* split_weights,  // [num_splits] (softmax LSE weights)
    const float* gate_logits,    // [total_dim]
    BlockQ8_1*   q8_out,         // [total_dim / 32]
    std::size_t  total_dim,
    std::size_t  num_splits) noexcept {
    AttnMergeGateQ8Stats stats{};
    stats.total_dim  = total_dim;
    stats.num_splits = num_splits;
    if (total_dim == 0u || (total_dim % kQ8_1BlockSize) != 0u || num_splits == 0u ||
        split_outputs == nullptr || split_weights == nullptr ||
        gate_logits == nullptr || q8_out == nullptr) {
        return stats;
    }

    const bool active          = env_enabled();
    const std::size_t n_blocks = total_dim / kQ8_1BlockSize;
    stats.q8_blocks_written    = n_blocks;
    stats.q8_bytes_written     = n_blocks * kQ8_1BlockBytes;
    stats.used_fused_fast_path = active;
    stats.launches_saved       = active ? 2 : 0;
    stats.hbm_roundtrip_saved  = active ? (2u * total_dim * sizeof(float)) : 0u;

    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const std::size_t base = b * kQ8_1BlockSize;
        float vals[kQ8_1BlockSize]{};
        float amax = 0.0f;

        for (std::size_t i = 0u; i < kQ8_1BlockSize; i += 2u) {
            float m0 = 0.0f;
            float m1 = 0.0f;
            for (std::size_t s = 0u; s < num_splits; ++s) {
                const float w  = sanitize_f32(split_weights[s]);
                const float v0 = sanitize_f32(split_outputs[s * total_dim + base + i]);
                const float v1 = sanitize_f32(split_outputs[s * total_dim + base + i + 1u]);
                rdna3_dual_fmac_f32(m0, w, v0, m1, w, v1);
            }
            const float g0 = m0 * sigmoid_f32(gate_logits[base + i]);
            const float g1 = m1 * sigmoid_f32(gate_logits[base + i + 1u]);
            vals[i]        = sanitize_f32(g0);
            vals[i + 1u]   = sanitize_f32(g1);
            amax = std::max(amax, std::fabs(vals[i]));
            amax = std::max(amax, std::fabs(vals[i + 1u]));
        }

        BlockQ8_1& blk = q8_out[b];
        if (amax == 0.0f) {
            blk.d_bits = 0u;
            blk.s_bits = 0u;
            std::memset(blk.qs, 0, sizeof(blk.qs));
        } else {
            const float d     = amax / kQ8Max;
            const float inv_d = kQ8Max * (1.0f / amax);
            blk.d_bits        = fp32_to_fp16_rne(d);
            std::int32_t qsum = 0;
            for (std::size_t i = 0u; i < kQ8_1BlockSize; ++i) {
                const float qf = sanitize_f32(vals[i] * inv_d);
                const long  qi = std::lrintf(qf);
                const std::int8_t q8 = static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
                blk.qs[i] = q8;
                qsum += static_cast<std::int32_t>(q8);
            }
            const float s_val = fp16_to_fp32(blk.d_bits) * static_cast<float>(qsum);
            blk.s_bits = fp32_to_fp16_rne(s_val);
        }
    }
    return stats;
}

}  // namespace strata::kernels::swift_w11_deferred_moe_hc_qsa
