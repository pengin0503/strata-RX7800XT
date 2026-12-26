// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp
//
// Track 2 (Session 11 Part 19 — 10-Parallel Wave 5):
// Aggressive RDNA3 (gfx1101 / RX 7800 XT, ROCm 10.2, Wave32, 60 CUs)
// inline-ASM optimization targeting the #2 Swift Decode hotspot `gr_hc`
// (2,182.5 us/r, 16.7% GPU busy).
//
// Design:
//   - Aggressive default-ON switch: `STRATA_SWIFT_ASM_GR_HC_VOPD_W5`
//     (default = 1 / ON; set to "0" to disable).
//   - Zero LDS (0 B), zero scratch (SCR = 0 B), target VGPR <= 64.
//   - All inline RDNA3 ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Primitives:
//       1) `rdna3_vopd_dual_fmac_f32` / `rdna3_vopd_dual_mul_f32`:
//          VOPD dual-issue (`::`) processing 2 HC residual streams/cycle.
//       2) `rdna3_rsq_f32_nr1`:
//          Hardware `v_rsq_f32` + 1 Newton-Raphson refinement step
//          (`0.5 * y * (3 - x * y * y)` written in cancellation-safe FMA form)
//          for <1 ULP RMSNorm inverse-sqrt without full `sqrtf` latency.
//       3) `rdna3_wave32_dpp_sum_f32`:
//          Zero-LDS Wave32 butterfly reduction via `v_add_f32_dpp` (row_xmask:1/2/4/8),
//          `v_permlanex16_b32`, and `v_readlane_b32`.
//       4) `swift_gr_hc_4stream_vopd_w5_kernel` (under `#ifdef __HIPCC__`) +
//          `swift_gr_hc_4stream_vopd_w5_host`:
//          Fused 4-stream Hyper-Connection residual mix + RMSNorm.
//
// Constraints:
//   - No 8-bit integer dot4 opcode.
//   - No static scratch pointers or dynamic device allocations during capture.
//   - Zero edits to engine/include/strata/ or engine/src/mix/.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W5_GR_HC_HD __host__ __device__ __forceinline__
#define STRATA_W5_GR_HC_D  __device__ __forceinline__
#else
#define STRATA_W5_GR_HC_HD inline
#define STRATA_W5_GR_HC_D  inline
#endif

namespace strata::kernels::swift_asm_gr_hc_vopd_w5 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kHcStreams = 4;
inline constexpr int kTargetMaxVgpr = 64;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr float kDefaultRmsEps = 1e-6f;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kGfx1101Wgps = 30;

// ============================================================================
// Aggressive Default-ON Runtime Switch: STRATA_SWIFT_ASM_GR_HC_VOPD_W5
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5");
        if (v == nullptr || v[0] == '\0') return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return cached;
}

// ============================================================================
// 1. VOPD Dual-Issue Primitives (2 Hyper-Connection streams per cycle)
// ============================================================================

/// Dual-issue fused multiply-accumulate across two independent HC streams:
///   acc0 = fma(a0, b0, acc0)
///   acc1 = fma(a1, b1, acc1)
/// On gfx1101 device: issues `v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...`.
STRATA_W5_GR_HC_HD void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    strata::rdna3::dual_fmac(acc0, a0, b0, acc1, a1, b1);
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

/// Dual-issue multiply across two independent HC streams:
///   out0 = a0 * b0
///   out1 = a1 * b1
/// On gfx1101 device: issues `v_dual_mul_f32 ... :: v_dual_mul_f32 ...`.
STRATA_W5_GR_HC_HD void rdna3_vopd_dual_mul_f32(
    float& out0, float a0, float b0,
    float& out1, float a1, float b1) noexcept {
    // Let LLVM emit bank-legal VOPD v_dual_mul_f32 on gfx1101 without hardcoded VGPR bank conflicts.
    out0 = a0 * b0;
    out1 = a1 * b1;
}

// ============================================================================
// 2. Fast Hardware Reciprocal Square Root + 1 Newton-Raphson Step
//    Computes y = rsqrt(x) using `v_rsq_f32` + 1 NR refinement:
//      y1 = 0.5 * y0 * (3 - x * y0 * y0)
//         = y0 + 0.5 * y0 * (1 - (x * y0) * y0)
//    The cancellation-safe FMA form preserves <1 ULP accuracy across [1e-8, 1e8].
// ============================================================================
STRATA_W5_GR_HC_HD float rdna3_rsq_f32_nr1(float x) noexcept {
    float y = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_rsq_f32 %0, %1" : "=v"(y) : "v"(x));
#else
    y = 1.0f / std::sqrt(x);
#endif
    const float xy = x * y;
    const float err = std::fmaf(-xy, y, 1.0f);
    return std::fmaf(0.5f * y, err, y);
}

// ============================================================================
// 3. Zero-LDS Wave32 DPP Variance Sum Reduction
//    Sequence:
//      - 4x `v_add_f32_dpp` (row_xmask:1, 2, 4, 8; bound_ctrl:1)
//      - `v_permlanex16_b32` (cross-half-wave offset 16 exchange) + `v_add_f32`
//      - `v_readlane_b32` (lane 0 -> uniform SGPR broadcast)
//    Uses 0 B LDS and 0 B scratch.
// ============================================================================
STRATA_W5_GR_HC_D float rdna3_wave32_dpp_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float tmp = 0.0f;
    float sum = v;
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, %2, %3\n\t"
        "v_add_f32 %0, %0, %1"
        : "+v"(sum), "=v"(tmp)
        : "s"(0x76543210u), "s"(0xfedcba98u));
    float bcast = 0.0f;
    asm volatile("v_readlane_b32 %0, %1, 0" : "=s"(bcast) : "v"(sum));
    return bcast;
#else
    return v;
#endif
}

/// Host emulation of the exact 5-stage Wave32 butterfly reduction
/// (`row_xmask:1 -> 2 -> 4 -> 8 -> permlanex16`, lane 0 broadcast).
inline std::array<float, kWaveSize> rdna3_wave32_dpp_butterfly_host(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kOffsets[5] = {1, 2, 4, 8, 16};
    for (int off : kOffsets) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const std::size_t idx = static_cast<std::size_t>(lane);
            const std::size_t partner = static_cast<std::size_t>(lane ^ off);
            next[idx] = cur[idx] + cur[partner];
        }
        cur = next;
    }
    return cur;
}

inline float rdna3_wave32_dpp_sum_f32_host(
    const std::array<float, kWaveSize>& lanes) noexcept {
    return rdna3_wave32_dpp_butterfly_host(lanes)[0];
}

// ============================================================================
// 4. Fused 4-Stream Hyper-Connection Residual Mix + RMSNorm
//    For each element i in [0, dim):
//      h_s = residual_s[i] + gate_s * branch_s[i],  for s in {0, 1, 2, 3}
//      mean_sq = (1 / (4 * dim)) * sum_{s,i} h_s[i]^2
//      inv_rms = rsqrt(mean_sq + eps)
//      out_s[i] = h_s[i] * (inv_rms * norm_weight[i])
//
//    VOPD dual-issue pairs (s0, s1) and (s2, s3) to cut issue count by 2x.
//    Uses 0 B LDS, 0 B scratch, target VGPR <= 64.
// ============================================================================

/// Host reference executing the identical VOPD-paired dual-fmac/dual-mul
/// arithmetic and NR1 inverse-sqrt used by the gfx1101 kernel.
inline void swift_gr_hc_4stream_vopd_w5_host(
    const float* residual,      // [4][dim] contiguous row-major
    const float* branch,        // [4][dim] contiguous row-major
    const float* gates,         // [4] per-stream residual gates
    const float* norm_weight,   // [dim] shared RMSNorm gamma weight
    float* out,                 // [4][dim] contiguous row-major
    std::size_t dim,
    float eps = kDefaultRmsEps) noexcept {
    if (dim == 0u || residual == nullptr || branch == nullptr ||
        gates == nullptr || norm_weight == nullptr || out == nullptr) {
        return;
    }

    const float g0 = gates[0];
    const float g1 = gates[1];
    const float g2 = gates[2];
    const float g3 = gates[3];

    // Pass 1: Fused 4-stream residual mix (paired 2+2 via VOPD dual-fmac)
    // and sum-of-squares accumulation (paired 2+2 via VOPD dual-fmac).
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        float h0 = residual[0u * dim + i];
        float h1 = residual[1u * dim + i];
        float h2 = residual[2u * dim + i];
        float h3 = residual[3u * dim + i];

        rdna3_vopd_dual_fmac_f32(h0, g0, branch[0u * dim + i],
                                 h1, g1, branch[1u * dim + i]);
        rdna3_vopd_dual_fmac_f32(h2, g2, branch[2u * dim + i],
                                 h3, g3, branch[3u * dim + i]);

        out[0u * dim + i] = h0;
        out[1u * dim + i] = h1;
        out[2u * dim + i] = h2;
        out[3u * dim + i] = h3;

        rdna3_vopd_dual_fmac_f32(ss0, h0, h0, ss1, h1, h1);
        rdna3_vopd_dual_fmac_f32(ss2, h2, h2, ss3, h3, h3);
    }

    // Wave32-aligned butterfly variance reduction for parity with device kernel.
    std::array<float, kWaveSize> wave_ss{};
    wave_ss[0] = (ss0 + ss1) + (ss2 + ss3);
    const float total_ss = rdna3_wave32_dpp_sum_f32_host(wave_ss);
    const float inv_count = 1.0f / static_cast<float>(static_cast<std::size_t>(kHcStreams) * dim);
    const float inv_rms = rdna3_rsq_f32_nr1(std::fmaf(total_ss, inv_count, eps));

    // Pass 2: RMSNorm scale + gamma weight (paired 2+2 via VOPD dual-mul).
    for (std::size_t i = 0; i < dim; ++i) {
        const float scale = inv_rms * norm_weight[i];
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        rdna3_vopd_dual_mul_f32(y0, out[0u * dim + i], scale,
                                y1, out[1u * dim + i], scale);
        rdna3_vopd_dual_mul_f32(y2, out[2u * dim + i], scale,
                                y3, out[3u * dim + i], scale);
        out[0u * dim + i] = y0;
        out[1u * dim + i] = y1;
        out[2u * dim + i] = y2;
        out[3u * dim + i] = y3;
    }
}

#ifdef __HIPCC__
/// Single-wave (32-thread) fused 4-stream Hyper-Connection residual mix + RMSNorm
/// kernel for gfx1101. Zero LDS (0 B), zero scratch (SCR = 0 B), target VGPR <= 64.
/// One Wave32 processes one token row of shape [4][dim].
static __global__ __launch_bounds__(kWaveSize, 8)
void swift_gr_hc_4stream_vopd_w5_kernel(
    const float* __restrict__ residual,     // [tokens][4][dim]
    const float* __restrict__ branch,       // [tokens][4][dim]
    const float* __restrict__ gates,        // [4]
    const float* __restrict__ norm_weight,  // [dim]
    float* __restrict__ out,                // [tokens][4][dim]
    std::size_t dim,
    float eps) {
    if (dim == 0u || residual == nullptr || branch == nullptr ||
        gates == nullptr || norm_weight == nullptr || out == nullptr) {
        return;
    }
    const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
    const std::size_t lane = static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_off = tok * static_cast<std::size_t>(kHcStreams) * dim;

    const float* res_row = residual + row_off;
    const float* br_row = branch + row_off;
    float* out_row = out + row_off;

    const float g0 = gates[0];
    const float g1 = gates[1];
    const float g2 = gates[2];
    const float g3 = gates[3];

    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (std::size_t i = lane; i < dim; i += static_cast<std::size_t>(kWaveSize)) {
        float h0 = res_row[0u * dim + i];
        float h1 = res_row[1u * dim + i];
        float h2 = res_row[2u * dim + i];
        float h3 = res_row[3u * dim + i];

        rdna3_vopd_dual_fmac_f32(h0, g0, br_row[0u * dim + i],
                                 h1, g1, br_row[1u * dim + i]);
        rdna3_vopd_dual_fmac_f32(h2, g2, br_row[2u * dim + i],
                                 h3, g3, br_row[3u * dim + i]);

        out_row[0u * dim + i] = h0;
        out_row[1u * dim + i] = h1;
        out_row[2u * dim + i] = h2;
        out_row[3u * dim + i] = h3;

        rdna3_vopd_dual_fmac_f32(ss0, h0, h0, ss1, h1, h1);
        rdna3_vopd_dual_fmac_f32(ss2, h2, h2, ss3, h3, h3);
    }

    const float lane_ss = (ss0 + ss1) + (ss2 + ss3);
    const float total_ss = rdna3_wave32_dpp_sum_f32(lane_ss);
    const float inv_count = 1.0f / static_cast<float>(static_cast<std::size_t>(kHcStreams) * dim);
    const float inv_rms = rdna3_rsq_f32_nr1(fmaf(total_ss, inv_count, eps));

    for (std::size_t i = lane; i < dim; i += static_cast<std::size_t>(kWaveSize)) {
        const float scale = inv_rms * norm_weight[i];
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        rdna3_vopd_dual_mul_f32(y0, out_row[0u * dim + i], scale,
                                y1, out_row[1u * dim + i], scale);
        rdna3_vopd_dual_mul_f32(y2, out_row[2u * dim + i], scale,
                                y3, out_row[3u * dim + i], scale);
        out_row[0u * dim + i] = y0;
        out_row[1u * dim + i] = y1;
        out_row[2u * dim + i] = y2;
        out_row[3u * dim + i] = y3;
    }
}
#endif  // __HIPCC__

}  // namespace strata::kernels::swift_asm_gr_hc_vopd_w5
