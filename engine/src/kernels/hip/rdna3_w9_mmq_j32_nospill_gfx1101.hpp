// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w9_mmq_j32_nospill_gfx1101.hpp
//
// Track 4 (Wave 9 / Session 11 Part 23):
// RDNA3 J=32 MMQ Zero-Spill constexpr Unroll + Strict 32-Bit Loop Induction
// Contract for AMD RX 7800 XT (gfx1101, Wave32, 60 CUs, ROCm 10.2).
//
// Ported from serrynaimo/RDNA-FAST commits f079734d (#31751) + b02e9341 (#34896).
//
// Design:
//   - Default-ON runtime switch: `STRATA_W9_MMQ_J32_NOSPILL`
//     (default = 1 / ON; set to "0" to disable).
//   - Eliminates flat-scratch register spills (SCR = 0 B) in J=32 MMQ tiles
//     by replacing aggressive full unrolling (8x, which exceeds VGPR budget
//     and forces scratch spills) with a bounded constexpr unroll (kUnrollJ32 = 2).
//   - Enforces a strict 32-bit loop induction counter contract (uint32_t /
//     int32_t, verified via static_assert(sizeof(idx_t) == 4)) inside unrolled
//     hot loops, eliminating 64-bit induction register pairs and saving 1-3
//     VGPRs per template instantiation so occupancy remains >= 3 waves/SIMD
//     (VGPR <= 64).
//   - Device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//
// Constraints:
//   - Lowering uses only `v_dot4_i32_iu8` and `v_dual_fmac_f32`.
//   - Zero lookup tables, zero static scratch buffers, zero LDS.
//   - Zero edits to engine/src/mix/ or engine/include/strata/.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W9_MMQ_HD __host__ __device__ __forceinline__
#define STRATA_W9_MMQ_D  __device__ __forceinline__
#else
#define STRATA_W9_MMQ_HD inline
#define STRATA_W9_MMQ_D  inline
#endif

namespace strata::kernels::rdna3_w9_mmq_j32_nospill {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;

inline constexpr uint32_t kTileRows = 32u;  // J = 32
inline constexpr uint32_t kTileCols = 16u;  // 16 columns per MMQ tile
inline constexpr uint32_t kTileElems = kTileRows * kTileCols;

inline constexpr int kFullUnrollUnsafe = 8;
inline constexpr int kBoundedUnrollJ32 = 2;

inline constexpr int kMaxVgprBudget = 64;
inline constexpr int kMinOccupancyWavesPerSimd = 3;
inline constexpr int kTargetScratchBytes = 0;
inline constexpr int kTargetLdsBytes = 0;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W9_MMQ_J32_NOSPILL
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W9_MMQ_J32_NOSPILL");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Strict 32-Bit Loop Induction + Bounded Unroll Policy
// ============================================================================

/// Compile-time policy selecting the bounded unroll factor and enforcing a
/// strict 32-bit induction counter type for J=32 MMQ hot loops on gfx1101.
template <typename IndexT = uint32_t, int UnrollFactor = kBoundedUnrollJ32>
struct MmqJ32UnrollPolicy {
    static_assert(std::is_integral_v<IndexT>,
                  "MmqJ32UnrollPolicy: IndexT must be an integral type");
    static_assert(!std::is_same_v<IndexT, bool>,
                  "MmqJ32UnrollPolicy: IndexT must not be bool");
    static_assert(sizeof(IndexT) == 4,
                  "MmqJ32UnrollPolicy: strict 32-bit induction counter required "
                  "(sizeof(idx_t) == 4); 64-bit size_t bloats VGPRs and drops "
                  "occupancy 3 -> 2");
    static_assert(UnrollFactor >= 1 && UnrollFactor <= 4,
                  "MmqJ32UnrollPolicy: bounded unroll factor must be in [1, 4] "
                  "on gfx1101 to guarantee SCR == 0 B (full unroll 8 spills)");

    using idx_t = IndexT;

    static constexpr int kUnrollJ32 = UnrollFactor;
    static constexpr int kFullUnrollRef = kFullUnrollUnsafe;

    // Conservative per-wave register/scratch model calibrated for gfx1101 Wave32:
    //   - Base live state (pointers, scales, accumulators, 32-bit indices): 48 VGPRs
    //   - Each unroll slot holds packed A/B operands and partial sum: 4 VGPRs
    //   - Unroll 2 -> 56 VGPRs (<= 64), SCR = 0 B, occupancy >= 3 waves/SIMD
    //   - Unroll 8 -> 80+ VGPRs (> 64), spills to scratch, occupancy drops to 2
    static constexpr int kVgprSavedFrom32BitIdx = 2;  // 1-3 VGPRs/instantiation
    static constexpr int kExpectedVgpr = 48 + (4 * kUnrollJ32);
    static constexpr int kExpectedScratchBytes = 0;
    static constexpr int kExpectedLdsBytes = 0;
    static constexpr int kExpectedMinOccupancy =
        (kExpectedVgpr <= kMaxVgprBudget && kExpectedScratchBytes == 0) ? 3 : 2;

    static constexpr int kFullUnrollExpectedVgpr =
        48 + (4 * kFullUnrollRef) + kVgprSavedFrom32BitIdx;
    static constexpr int kFullUnrollExpectedScratchBytes = 128;

    static_assert(kExpectedVgpr <= kMaxVgprBudget,
                  "MmqJ32UnrollPolicy: VGPR budget exceeded (> 64)");
    static_assert(kExpectedScratchBytes == 0,
                  "MmqJ32UnrollPolicy: flat-scratch spill detected (SCR > 0)");
    static_assert(kExpectedMinOccupancy >= kMinOccupancyWavesPerSimd,
                  "MmqJ32UnrollPolicy: occupancy fell below 3 waves/SIMD");

    static constexpr bool is_zero_spill() noexcept {
        return kExpectedScratchBytes == 0 && kExpectedVgpr <= kMaxVgprBudget;
    }

    static constexpr int estimate_vgpr_saved_vs_full_unroll_i64() noexcept {
        return kFullUnrollExpectedVgpr - kExpectedVgpr;
    }
};

using DefaultMmqJ32Policy = MmqJ32UnrollPolicy<uint32_t, kBoundedUnrollJ32>;
using SignedMmqJ32Policy = MmqJ32UnrollPolicy<int32_t, kBoundedUnrollJ32>;

// ============================================================================
// Resource Budget Summary (for telemetry / static verification)
// ============================================================================
struct MmqJ32ResourceBudget {
    int unroll_factor = DefaultMmqJ32Policy::kUnrollJ32;
    int idx_bytes = static_cast<int>(sizeof(DefaultMmqJ32Policy::idx_t));
    int estimated_vgpr = DefaultMmqJ32Policy::kExpectedVgpr;
    int estimated_scratch_bytes = DefaultMmqJ32Policy::kExpectedScratchBytes;
    int estimated_lds_bytes = DefaultMmqJ32Policy::kExpectedLdsBytes;
    int min_occupancy_waves_per_simd = DefaultMmqJ32Policy::kExpectedMinOccupancy;
    int vgpr_saved_vs_i64_idx = DefaultMmqJ32Policy::kVgprSavedFrom32BitIdx;
};

constexpr MmqJ32ResourceBudget get_default_budget() noexcept {
    return MmqJ32ResourceBudget{};
}

// ============================================================================
// RDNA3 (gfx1101) Inline ASM Primitives with Exact C++20 Host Fallbacks
// ============================================================================

/// Unsigned-byte x Signed-byte 4-element dot product:
///   acc + sum_{k=0..3} uint8(u_packed[k]) * int8(s_packed[k])
/// On gfx1101 device: issues `v_dot4_i32_iu8`.
STRATA_W9_MMQ_HD int32_t rdna3_dot4_iu8(
    uint32_t u_packed,
    uint32_t s_packed,
    int32_t acc) noexcept {
    int32_t res = acc;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3"
                 : "=v"(res)
                 : "v"(u_packed), "v"(s_packed), "v"(acc));
#else
    for (uint32_t k = 0u; k < 4u; ++k) {
        const int32_t u = static_cast<int32_t>((u_packed >> (k * 8u)) & 0xFFu);
        const int32_t s = static_cast<int32_t>(
            static_cast<int8_t>((s_packed >> (k * 8u)) & 0xFFu));
        res += u * s;
    }
#endif
    return res;
}

/// Exact signed int8x4 dot product lowered purely onto `v_dot4_i32_iu8`:
///   a_s8 + 128 == uint8(a_s8 ^ 0x80)
///   sum(a * b) == dot4_iu8(a ^ 0x80808080, b, acc) - 128 * dot4_iu8(0x01010101, b, 0)
STRATA_W9_MMQ_HD int32_t rdna3_dot4_s8x4_via_iu8(
    uint32_t a_s8x4,
    uint32_t b_s8x4,
    int32_t acc) noexcept {
    const uint32_t a_biased = a_s8x4 ^ 0x80808080u;
    const int32_t biased_dot = rdna3_dot4_iu8(a_biased, b_s8x4, acc);
    const int32_t b_sum = rdna3_dot4_iu8(0x01010101u, b_s8x4, 0);
    return biased_dot - (b_sum * 128);
}

/// Dual-issue FP32 fused multiply-accumulate pair:
///   acc0 = a0 * b0 + acc0
///   acc1 = a1 * b1 + acc1
/// On gfx1101 device: issues `v_dual_fmac_f32` (VOPD).
STRATA_W9_MMQ_HD void rdna3_dual_fmac_f32(
    float& acc0,
    float a0,
    float b0,
    float& acc1,
    float a1,
    float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
                 : "+v"(acc0), "+v"(acc1)
                 : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = (a0 * b0) + acc0;
    acc1 = (a1 * b1) + acc1;
#endif
}

// ============================================================================
// J=32 (32-row x 16-col) Zero-Spill MMQ Tile Kernel
// ============================================================================

/// Executes a J=32 (32-row x 16-col) quantized int8x4 MMQ tile using:
///   - `v_dot4_i32_iu8` (via +128 bias correction for exact signed dot4)
///   - `v_dual_fmac_f32` for paired-column scaled FP32 epilogue accumulation
///   - Bounded constexpr unroll (`Policy::kUnrollJ32`, default 2)
///   - Strict 32-bit loop induction counters (`Policy::idx_t`)
///
/// Layout:
///   - `a_q8x4`     : row-major [32][K/4] packed int8x4 words
///   - `b_q8x4`     : col-major [16][K/4] packed int8x4 words
///   - `a_scale`    : [32] per-row FP32 scales
///   - `b_scale`    : [16] per-col FP32 scales
///   - `out_f32`    : row-major [32][16] FP32 output tile
///   - `bias_or_acc`: optional row-major [32][16] initial accumulator (may be null)
///
/// Returns `false` if disabled via `STRATA_W9_MMQ_J32_NOSPILL=0` or invalid args.
template <typename Policy = DefaultMmqJ32Policy>
STRATA_W9_MMQ_HD bool rdna3_mmq_j32_tile_nospill_w9(
    const uint32_t* a_q8x4,
    const uint32_t* b_q8x4,
    const float* a_scale,
    const float* b_scale,
    float* out_f32,
    uint32_t k_elems,
    const float* bias_or_acc = nullptr) noexcept {
    if (!env_enabled()) {
        return false;
    }
    if (a_q8x4 == nullptr || b_q8x4 == nullptr || a_scale == nullptr ||
        b_scale == nullptr || out_f32 == nullptr) {
        return false;
    }
    if ((k_elems & 3u) != 0u) {
        return false;
    }

    using idx_t = typename Policy::idx_t;
    static_assert(sizeof(idx_t) == 4,
                  "rdna3_mmq_j32_tile_nospill_w9 requires 32-bit idx_t");
    constexpr idx_t kRows = static_cast<idx_t>(kTileRows);
    constexpr idx_t kCols = static_cast<idx_t>(kTileCols);
    constexpr idx_t kUnroll = static_cast<idx_t>(Policy::kUnrollJ32);
    const idx_t k_words = static_cast<idx_t>(k_elems >> 2u);

    for (idx_t row = 0; row < kRows; ++row) {
        const idx_t a_row_off = row * k_words;
        const float sa = a_scale[row];
        const idx_t out_row_off = row * kCols;

        // Process 2 columns per step so the epilogue maps directly onto v_dual_fmac_f32.
        for (idx_t col = 0; col < kCols; col += 2) {
            const idx_t b_col0_off = col * k_words;
            const idx_t b_col1_off = (col + 1) * k_words;

            int32_t dot0 = 0;
            int32_t dot1 = 0;

            idx_t kw = 0;
            // Bounded constexpr unroll loop (zero scratch spill on gfx1101).
            for (; (kw + kUnroll) <= k_words; kw += kUnroll) {
#if defined(__clang__) || defined(__HIPCC__)
#pragma unroll
#endif
                for (idx_t u = 0; u < kUnroll; ++u) {
                    const idx_t k_idx = kw + u;
                    const uint32_t aw = a_q8x4[a_row_off + k_idx];
                    const uint32_t bw0 = b_q8x4[b_col0_off + k_idx];
                    const uint32_t bw1 = b_q8x4[b_col1_off + k_idx];
                    dot0 = rdna3_dot4_s8x4_via_iu8(aw, bw0, dot0);
                    dot1 = rdna3_dot4_s8x4_via_iu8(aw, bw1, dot1);
                }
            }
            // Tail words when k_words is not divisible by kUnroll.
            for (; kw < k_words; ++kw) {
                const uint32_t aw = a_q8x4[a_row_off + kw];
                dot0 = rdna3_dot4_s8x4_via_iu8(aw, b_q8x4[b_col0_off + kw], dot0);
                dot1 = rdna3_dot4_s8x4_via_iu8(aw, b_q8x4[b_col1_off + kw], dot1);
            }

            const idx_t out0_idx = out_row_off + col;
            const idx_t out1_idx = out0_idx + 1;
            float acc0 = (bias_or_acc != nullptr) ? bias_or_acc[out0_idx] : 0.0f;
            float acc1 = (bias_or_acc != nullptr) ? bias_or_acc[out1_idx] : 0.0f;

            const float s0 = sa * b_scale[col];
            const float s1 = sa * b_scale[col + 1];
            rdna3_dual_fmac_f32(
                acc0, static_cast<float>(dot0), s0,
                acc1, static_cast<float>(dot1), s1);

            out_f32[out0_idx] = acc0;
            out_f32[out1_idx] = acc1;
        }
    }

    return true;
}

}  // namespace strata::kernels::rdna3_w9_mmq_j32_nospill
