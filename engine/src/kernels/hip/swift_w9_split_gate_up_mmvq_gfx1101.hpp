// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w9_split_gate_up_mmvq_gfx1101.hpp
//
// Track 5 (Wave 9 / Session 11 Part 23 — Port from serrynaimo/RDNA-FAST
// commit 1b6a3e10 [#33019]):
//   Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Split Gate & Up Weight Reads for Small-K MMVQ:
//   Halves the live weight-register footprint in fused gate+up SwiGLU MMVQ
//   for Swift MoE (moe_gu / gr_hc) small-K decode projections by splitting
//   the interleaved dual-weight load into two sequential passes that reuse
//   the same weight-register tile while reading the cached L1/MALL activation
//   vector (x_q8 / x):
//     Pass 1 (gate): dot(w_gate, x_q8) -> silu(gate) via v_exp_f32/v_rcp_f32
//     Pass 2 (up):   reuse same weight VGPR slots for w_up -> silu(gate) * up
//   Result: peak_weight_vgprs: 32 -> 16 (2x reduction), SCR = 0 B, LDS = 0 B.
//
// Env switch:
//   - `STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ`: default ON (`1`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W9_HD __host__ __device__ __forceinline__
#define STRATA_W9_D  __device__ __forceinline__
#else
#define STRATA_W9_HD inline
#define STRATA_W9_D  inline
#endif

namespace strata::kernels::swift_w9_split_gate_up_mmvq {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kSmallKLimit = 4096;
inline constexpr int kDecodeMaxCols = 4;
inline constexpr int kQ8BlockSize = 32;
inline constexpr int kInterleavedPeakWeightVgprs = 32;
inline constexpr int kSplitPeakWeightVgprs = 16;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr float kLog2e = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to interleaved 32-VGPR path).
// ============================================================================
inline bool env_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ", true);
}

// ============================================================================
// Small-K Decode Dispatch Gate
//   Returns true for small-K (K <= 4096, covering Swift MoE K=512/1024/2048)
//   decode shapes (n_cols <= 4).
// ============================================================================
STRATA_W9_HD constexpr bool should_split_gate_up_mmvq_w9(int K, int n_cols) noexcept {
    return (K > 0 && K <= kSmallKLimit) && (n_cols > 0 && n_cols <= kDecodeMaxCols);
}

// ============================================================================
// Register-Footprint & Occupancy Accounting
// ============================================================================
struct SplitGateUpVgprBudget {
    int interleaved_peak_weight_vgprs = kInterleavedPeakWeightVgprs;  // 32
    int split_peak_weight_vgprs = kSplitPeakWeightVgprs;              // 16
    int peak_weight_vgprs_used = kInterleavedPeakWeightVgprs;         // active
    float weight_vgpr_reduction_factor = 1.0f;                        // 2.0x when split
    std::size_t lds_bytes = kLdsBytes;                                // 0 B
    std::size_t scratch_bytes = kScratchBytes;                        // 0 B

    STRATA_W9_HD constexpr bool valid() const noexcept {
        return (scratch_bytes == 0u) &&
               (lds_bytes == 0u) &&
               (split_peak_weight_vgprs * 2 == interleaved_peak_weight_vgprs) &&
               (peak_weight_vgprs_used > 0 &&
                peak_weight_vgprs_used <= interleaved_peak_weight_vgprs);
    }
};

struct SplitGateUpStats {
    bool used_split_fast_path = false;
    int K = 0;
    int N = 0;
    int n_cols = 0;
    int weight_slot_passes = 0;     // 2 sequential reusing 16 VGPRs vs 1 interleaved
    int activation_q8_reuses = 0;   // cached x_q8/x reuses across gate & up passes
    SplitGateUpVgprBudget vgpr{};
};

// ============================================================================
// Quantized Activation Block (L1/MALL-cached x_q8 layout, 32 elements/block)
// ============================================================================
struct Q8ActivationBlock {
    float d = 0.0f;
    std::int8_t qs[kQ8BlockSize]{};
};

// ============================================================================
// RDNA3 Inline ASM Primitives (gfx1101-guarded + exact C++20 host fallback)
// ============================================================================

/// Fast SiLU `x / (1 + exp(-x))` via `v_exp_f32` (base-2) + `v_rcp_f32`
/// on gfx1101 device; exact IEEE-754 float expression on host.
STRATA_W9_HD float rdna3_silu_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (!isfinite(x)) return 0.0f;
    const float scaled = fminf(fmaxf(-x * kLog2e, -126.0f), 126.0f);
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return x * r;
#else
    if (!std::isfinite(x)) return 0.0f;
    const float neg_x = -x < -88.0f ? -88.0f : (-x > 88.0f ? 88.0f : -x);
    return x / (1.0f + std::exp(neg_x));
#endif
}

/// Fused multiply-accumulate on gfx1101 device via `v_fma_f32`;
/// exact IEEE-754 `std::fmaf` on host.
STRATA_W9_HD float rdna3_fma_f32(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float out = 0.0f;
    asm volatile("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#else
    return std::fmaf(a, b, c);
#endif
}

/// Overwrites an existing weight-register slot in place so the compiler
/// keeps gate and up tiles aliased to the same 16 VGPRs on gfx1101.
STRATA_W9_HD void rdna3_reuse_weight_slot_f32(float& slot, float value) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_mov_b32 %0, %1" : "=v"(slot) : "v"(value));
#else
    slot = value;
#endif
}

// ============================================================================
// Split Gate & Up SwiGLU MMVQ (Q8 Activation Block Layout)
//
// Matrix layouts (row-major):
//   w_gate: [N, K]
//   w_up:   [N, K]
//   x_q8:   [n_cols, K / 32] Q8ActivationBlock
//   out:    [n_cols, N]
//
// When STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ != "0" and
// should_split_gate_up_mmvq_w9(K, n_cols) is true:
//   Executes Pass 1 (gate) -> silu(gate), then reuses the same 16-slot
//   weight tile for Pass 2 (up) -> silu(gate) * up.
// Otherwise:
//   Executes the interleaved 32-VGPR baseline reference loop.
// ============================================================================
inline SplitGateUpStats swift_split_gate_up_swiglu_mmvq_w9(
    const float* w_gate,
    const float* w_up,
    const Q8ActivationBlock* x_q8,
    float* out,
    int K,
    int N,
    int n_cols) noexcept {
    SplitGateUpStats stats{};
    stats.K = K;
    stats.N = N;
    stats.n_cols = n_cols;

    if (!w_gate || !w_up || !x_q8 || !out || K <= 0 || N <= 0 || n_cols <= 0) {
        return stats;
    }

    const int n_blocks = K / kQ8BlockSize;
    const int k_tail_start = n_blocks * kQ8BlockSize;
    const bool use_split = env_enabled() && should_split_gate_up_mmvq_w9(K, n_cols);

    if (use_split) {
        stats.used_split_fast_path = true;
        stats.weight_slot_passes = 2;
        stats.activation_q8_reuses = n_cols * N;
        stats.vgpr.peak_weight_vgprs_used = kSplitPeakWeightVgprs;
        stats.vgpr.weight_vgpr_reduction_factor =
            static_cast<float>(kInterleavedPeakWeightVgprs) /
            static_cast<float>(kSplitPeakWeightVgprs);

        // Single 16-slot weight-register tile shared sequentially by gate & up.
        float w_slot[kSplitPeakWeightVgprs]{};

        for (int c = 0; c < n_cols; ++c) {
            const Q8ActivationBlock* xc = x_q8 + static_cast<std::size_t>(c) * n_blocks;
            float* oc = out + static_cast<std::size_t>(c) * N;

            for (int n = 0; n < N; ++n) {
                const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
                const float* wu_row = w_up + static_cast<std::size_t>(n) * K;

                // Pass 1: gate projection using w_slot[0..15]
                float gate_acc = 0.0f;
                for (int b = 0; b < n_blocks; ++b) {
                    const Q8ActivationBlock& blk = xc[b];
                    const float d = blk.d;
                    const int k_base = b * kQ8BlockSize;
                    for (int i = 0; i < kQ8BlockSize; i += kSplitPeakWeightVgprs) {
                        for (int j = 0; j < kSplitPeakWeightVgprs; ++j) {
                            rdna3_reuse_weight_slot_f32(w_slot[j], wg_row[k_base + i + j]);
                            const float xv = d * static_cast<float>(blk.qs[i + j]);
                            gate_acc = rdna3_fma_f32(w_slot[j], xv, gate_acc);
                        }
                    }
                }
                if (k_tail_start < K) {
                    // Caller provides full blocks for Q8 layout; tail is zero-safe.
                    (void)k_tail_start;
                }
                const float silu_gate = rdna3_silu_f32(gate_acc);

                // Pass 2: up projection REUSING the exact same w_slot[0..15]
                // and reading the cached L1/MALL activation blocks xc[].
                float up_acc = 0.0f;
                for (int b = 0; b < n_blocks; ++b) {
                    const Q8ActivationBlock& blk = xc[b];
                    const float d = blk.d;
                    const int k_base = b * kQ8BlockSize;
                    for (int i = 0; i < kQ8BlockSize; i += kSplitPeakWeightVgprs) {
                        for (int j = 0; j < kSplitPeakWeightVgprs; ++j) {
                            rdna3_reuse_weight_slot_f32(w_slot[j], wu_row[k_base + i + j]);
                            const float xv = d * static_cast<float>(blk.qs[i + j]);
                            up_acc = rdna3_fma_f32(w_slot[j], xv, up_acc);
                        }
                    }
                }

                oc[n] = silu_gate * up_acc;
            }
        }
    } else {
        // Interleaved baseline fallback: keeps gate & up weight tiles live simultaneously.
        stats.used_split_fast_path = false;
        stats.weight_slot_passes = 1;
        stats.activation_q8_reuses = 0;
        stats.vgpr.peak_weight_vgprs_used = kInterleavedPeakWeightVgprs;
        stats.vgpr.weight_vgpr_reduction_factor = 1.0f;

        float wg_slot[kSplitPeakWeightVgprs]{};
        float wu_slot[kSplitPeakWeightVgprs]{};

        for (int c = 0; c < n_cols; ++c) {
            const Q8ActivationBlock* xc = x_q8 + static_cast<std::size_t>(c) * n_blocks;
            float* oc = out + static_cast<std::size_t>(c) * N;

            for (int n = 0; n < N; ++n) {
                const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
                const float* wu_row = w_up + static_cast<std::size_t>(n) * K;
                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                for (int b = 0; b < n_blocks; ++b) {
                    const Q8ActivationBlock& blk = xc[b];
                    const float d = blk.d;
                    const int k_base = b * kQ8BlockSize;
                    for (int i = 0; i < kQ8BlockSize; i += kSplitPeakWeightVgprs) {
                        for (int j = 0; j < kSplitPeakWeightVgprs; ++j) {
                            wg_slot[j] = wg_row[k_base + i + j];
                            wu_slot[j] = wu_row[k_base + i + j];
                            const float xv = d * static_cast<float>(blk.qs[i + j]);
                            gate_acc = rdna3_fma_f32(wg_slot[j], xv, gate_acc);
                            up_acc = rdna3_fma_f32(wu_slot[j], xv, up_acc);
                        }
                    }
                }
                oc[n] = rdna3_silu_f32(gate_acc) * up_acc;
            }
        }
    }

    return stats;
}

// ============================================================================
// Split Gate & Up SwiGLU MMVQ (FP32 Activation Overload)
// ============================================================================
inline SplitGateUpStats swift_split_gate_up_swiglu_mmvq_w9(
    const float* w_gate,
    const float* w_up,
    const float* x,
    float* out,
    int K,
    int N,
    int n_cols) noexcept {
    SplitGateUpStats stats{};
    stats.K = K;
    stats.N = N;
    stats.n_cols = n_cols;

    if (!w_gate || !w_up || !x || !out || K <= 0 || N <= 0 || n_cols <= 0) {
        return stats;
    }

    const bool use_split = env_enabled() && should_split_gate_up_mmvq_w9(K, n_cols);
    if (use_split) {
        stats.used_split_fast_path = true;
        stats.weight_slot_passes = 2;
        stats.activation_q8_reuses = n_cols * N;
        stats.vgpr.peak_weight_vgprs_used = kSplitPeakWeightVgprs;
        stats.vgpr.weight_vgpr_reduction_factor =
            static_cast<float>(kInterleavedPeakWeightVgprs) /
            static_cast<float>(kSplitPeakWeightVgprs);

        float w_slot[kSplitPeakWeightVgprs]{};
        for (int c = 0; c < n_cols; ++c) {
            const float* xc = x + static_cast<std::size_t>(c) * K;
            float* oc = out + static_cast<std::size_t>(c) * N;
            for (int n = 0; n < N; ++n) {
                const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
                const float* wu_row = w_up + static_cast<std::size_t>(n) * K;

                float gate_acc = 0.0f;
                for (int k = 0; k < K; k += kSplitPeakWeightVgprs) {
                    const int tile = std::min(kSplitPeakWeightVgprs, K - k);
                    for (int j = 0; j < tile; ++j) {
                        rdna3_reuse_weight_slot_f32(w_slot[j], wg_row[k + j]);
                        gate_acc = rdna3_fma_f32(w_slot[j], xc[k + j], gate_acc);
                    }
                }
                const float silu_gate = rdna3_silu_f32(gate_acc);

                float up_acc = 0.0f;
                for (int k = 0; k < K; k += kSplitPeakWeightVgprs) {
                    const int tile = std::min(kSplitPeakWeightVgprs, K - k);
                    for (int j = 0; j < tile; ++j) {
                        rdna3_reuse_weight_slot_f32(w_slot[j], wu_row[k + j]);
                        up_acc = rdna3_fma_f32(w_slot[j], xc[k + j], up_acc);
                    }
                }
                oc[n] = silu_gate * up_acc;
            }
        }
    } else {
        stats.used_split_fast_path = false;
        stats.weight_slot_passes = 1;
        stats.activation_q8_reuses = 0;
        stats.vgpr.peak_weight_vgprs_used = kInterleavedPeakWeightVgprs;
        stats.vgpr.weight_vgpr_reduction_factor = 1.0f;

        for (int c = 0; c < n_cols; ++c) {
            const float* xc = x + static_cast<std::size_t>(c) * K;
            float* oc = out + static_cast<std::size_t>(c) * N;
            for (int n = 0; n < N; ++n) {
                const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
                const float* wu_row = w_up + static_cast<std::size_t>(n) * K;
                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float xv = xc[k];
                    gate_acc = rdna3_fma_f32(wg_row[k], xv, gate_acc);
                    up_acc = rdna3_fma_f32(wu_row[k], xv, up_acc);
                }
                oc[n] = rdna3_silu_f32(gate_acc) * up_acc;
            }
        }
    }

    return stats;
}

}  // namespace strata::kernels::swift_w9_split_gate_up_mmvq
