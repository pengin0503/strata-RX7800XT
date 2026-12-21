// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w8_mul24_kquant_wmma_gfx1101.hpp
//
// Track 1 (Wave 8 / Session 11 Part 22):
// Port from serrynaimo/RDNA-FAST commit 55f0f28d [TAG_MMQ_FEW_WMMA_MUL24].
// Exact 24-bit scale multiply (v_mul_i32_i24 / v_mul_u32_u24 / v_mad_i32_i24)
// replacing quarter-rate v_mul_lo_u32 in K-Quant (Q4_K / Q5_K / Q6_K) few-row
// WMMA kernels on AMD RX 7800 XT (gfx1101 / RDNA3 / Wave32 / 60 CUs).
//
// Measured impact on RDNA3 (upstream reference): -9% Q4_K, -17% Q6_K.
//
// Design:
//   - Default-ON env switch: STRATA_W8_MUL24_KQUANT_WMMA (default 1, "0" disables).
//   - Zero extra LDS (0 B) and zero scratch (SCR = 0 B).
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact ISA-faithful C++20 host fallbacks.
//   - Compile-time proofs that signed 24-bit operand range [-8388608, 8388607]
//     covers all Q4_K, Q5_K, and Q6_K sub-block dot sums and scales.
//   - Few-row K-Quant (Q4_K, Q6_K) WMMA sub-block scale accumulators using
//     rdna3_mul_i32_i24 + v_dual_fmac_f32 (VOPD dual-issue).
//   - Strictly avoids legacy/unsafe dot4 opcodes and static scratch buffers.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W8_MUL24_HD __host__ __device__ __forceinline__
#define STRATA_W8_MUL24_D  __device__ __forceinline__
#else
#define STRATA_W8_MUL24_HD inline
#define STRATA_W8_MUL24_D  inline
#endif

namespace strata::kernels::w8_mul24_kquant_wmma {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kWmmaVerifyCols = 16;
inline constexpr std::size_t kExtraLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// 24-bit integer operand bounds matching AMD RDNA3 v_mul_{i,u}32_{i,u}24
inline constexpr int64_t kI24Min = -(1LL << 23);         // -8,388,608
inline constexpr int64_t kI24Max = (1LL << 23) - 1LL;    // +8,388,607
inline constexpr uint32_t kU24Max = (1u << 24) - 1u;     // 16,777,215

// ============================================================================
// K-Quant Sub-Block Range Proofs (compile-time verified)
// ============================================================================
// Q4_K: 8 sub-blocks of 32 elements, u4 weight [0..15], s8 activation [-128..127],
//       u6 scale [0..63], u6 min [0..63].
inline constexpr int64_t kQ4KSubBlockElems = 32;
inline constexpr int64_t kQ4KNumSubBlocks = 8;
inline constexpr int64_t kQ4KMaxAbsQ = 15;
inline constexpr int64_t kQ4KMaxAbsX = 128;
inline constexpr int64_t kQ4KMaxAbsDot = kQ4KSubBlockElems * kQ4KMaxAbsQ * kQ4KMaxAbsX;  // 61,440
inline constexpr int64_t kQ4KMaxScale = 63;
inline constexpr int64_t kQ4KMaxMin = 63;
inline constexpr int64_t kQ4KMaxAbsScaledDot = kQ4KMaxAbsDot * kQ4KMaxScale;          // 3,870,720
inline constexpr int64_t kQ4KMaxAbsSumX = kQ4KSubBlockElems * kQ4KMaxAbsX;             // 4,096
inline constexpr int64_t kQ4KMaxAbsScaledMin = kQ4KMaxAbsSumX * kQ4KMaxMin;           // 258,048

// Q5_K: 8 sub-blocks of 32 elements, u5 weight [0..31], s8 activation [-128..127],
//       u6 scale [0..63].
inline constexpr int64_t kQ5KSubBlockElems = 32;
inline constexpr int64_t kQ5KNumSubBlocks = 8;
inline constexpr int64_t kQ5KMaxAbsQ = 31;
inline constexpr int64_t kQ5KMaxAbsDot = kQ5KSubBlockElems * kQ5KMaxAbsQ * kQ4KMaxAbsX;  // 126,976
inline constexpr int64_t kQ5KMaxScale = 63;
inline constexpr int64_t kQ5KMaxAbsScaledDot = kQ5KMaxAbsDot * kQ5KMaxScale;          // 7,999,488

// Q6_K: 16 sub-blocks of 16 elements, s6 weight [-32..31], s8 activation [-128..127],
//       s8 scale [-128..127].
inline constexpr int64_t kQ6KSubBlockElems = 16;
inline constexpr int64_t kQ6KNumSubBlocks = 16;
inline constexpr int64_t kQ6KMaxAbsQ = 32;
inline constexpr int64_t kQ6KMaxAbsX = 128;
inline constexpr int64_t kQ6KMaxAbsDot = kQ6KSubBlockElems * kQ6KMaxAbsQ * kQ4KMaxAbsX;  // 65,536
inline constexpr int64_t kQ6KMinScale = -128;
inline constexpr int64_t kQ6KMaxScale = 127;
inline constexpr int64_t kQ6KMaxAbsScaledDot = kQ6KMaxAbsDot * 128;                   // 8,388,608

// Operands fit strictly within signed 24-bit range [-8388608, 8388607].
static_assert(kQ4KMaxAbsDot == 61440 && kQ4KMaxAbsDot <= kI24Max && -kQ4KMaxAbsDot >= kI24Min,
              "Q4_K sub-block dot sum must fit in signed 24-bit range");
static_assert(kQ4KMaxScale <= kI24Max && 0 >= kI24Min,
              "Q4_K scale must fit in signed 24-bit range");
static_assert(kQ4KMaxAbsScaledDot <= kI24Max && -kQ4KMaxAbsScaledDot >= kI24Min,
              "Q4_K scaled sub-block product must fit in signed 24-bit range");
static_assert(kQ4KMaxAbsSumX <= kI24Max && -kQ4KMaxAbsSumX >= kI24Min,
              "Q4_K activation sum must fit in signed 24-bit range");
static_assert(kQ4KMaxAbsScaledMin <= kI24Max && -kQ4KMaxAbsScaledMin >= kI24Min,
              "Q4_K scaled min term must fit in signed 24-bit range");

static_assert(kQ5KMaxAbsDot == 126976 && kQ5KMaxAbsDot <= kI24Max && -kQ5KMaxAbsDot >= kI24Min,
              "Q5_K sub-block dot sum must fit in signed 24-bit range");
static_assert(kQ5KMaxScale <= kI24Max && 0 >= kI24Min,
              "Q5_K scale must fit in signed 24-bit range");
static_assert(kQ5KMaxAbsScaledDot <= kI24Max && -kQ5KMaxAbsScaledDot >= kI24Min,
              "Q5_K scaled sub-block product must fit in signed 24-bit range");

static_assert(kQ6KMaxAbsDot == 65536 && kQ6KMaxAbsDot <= kI24Max && -kQ6KMaxAbsDot >= kI24Min,
              "Q6_K sub-block dot sum must fit in signed 24-bit range");
static_assert(kQ6KMinScale >= kI24Min && kQ6KMaxScale <= kI24Max,
              "Q6_K scale [-128, 127] must fit in signed 24-bit range");
// Exact 32-bit output of v_mul_i32_i24 holds Q6_K worst-case product without overflow.
static_assert(kQ6KMaxAbsScaledDot == 8388608 &&
                  kQ6KMaxAbsScaledDot * kQ6KNumSubBlocks <= 2147483647LL,
              "Q6_K full-block int32 accumulation must not overflow");

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W8_MUL24_KQUANT_WMMA
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to 32-bit integer multiply).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W8_MUL24_KQUANT_WMMA");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Internal 24-bit Operand Sign/Zero-Extension Helpers (Host ISA Fidelity)
// ============================================================================
STRATA_W8_MUL24_HD constexpr int32_t sign_extend_i24(int32_t x) noexcept {
    const uint32_t u = static_cast<uint32_t>(x) & 0x00FFFFFFu;
    const uint32_t s = (u & 0x00800000u) ? (u | 0xFF000000u) : u;
    return static_cast<int32_t>(s);
}

STRATA_W8_MUL24_HD constexpr uint32_t zero_extend_u24(uint32_t x) noexcept {
    return x & 0x00FFFFFFu;
}

// ============================================================================
// Full-Rate RDNA3 24-bit Multiply / Multiply-Add Primitives
// ============================================================================

/// Exact signed 24x24 -> low-32 multiply (`v_mul_i32_i24` on gfx1101).
STRATA_W8_MUL24_HD int32_t rdna3_mul_i32_i24(int32_t a, int32_t b) noexcept {
    int32_t out = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_mul_i32_i24 %0, %1, %2"
                 : "=v"(out)
                 : "v"(a), "v"(b));
#else
    const int64_t sa = static_cast<int64_t>(sign_extend_i24(a));
    const int64_t sb = static_cast<int64_t>(sign_extend_i24(b));
    out = static_cast<int32_t>(static_cast<uint32_t>(sa * sb));
#endif
    return out;
}

/// Exact unsigned 24x24 -> low-32 multiply (`v_mul_u32_u24` on gfx1101).
STRATA_W8_MUL24_HD uint32_t rdna3_mul_u32_u24(uint32_t a, uint32_t b) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_mul_u32_u24 %0, %1, %2"
                 : "=v"(out)
                 : "v"(a), "v"(b));
#else
    const uint64_t ua = static_cast<uint64_t>(zero_extend_u24(a));
    const uint64_t ub = static_cast<uint64_t>(zero_extend_u24(b));
    out = static_cast<uint32_t>(ua * ub);
#endif
    return out;
}

/// Exact signed 24x24 + 32 -> low-32 multiply-add (`v_mad_i32_i24` on gfx1101).
STRATA_W8_MUL24_HD int32_t rdna3_mad_i32_i24(int32_t a, int32_t b, int32_t c) noexcept {
    int32_t out = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_mad_i32_i24 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(a), "v"(b), "v"(c));
#else
    const int64_t sa = static_cast<int64_t>(sign_extend_i24(a));
    const int64_t sb = static_cast<int64_t>(sign_extend_i24(b));
    const uint32_t prod = static_cast<uint32_t>(sa * sb);
    out = static_cast<int32_t>(prod + static_cast<uint32_t>(c));
#endif
    return out;
}

/// Dual-issue FP32 FMA (`v_dual_fmac_f32` VOPD on gfx1101).
STRATA_W8_MUL24_HD void rdna3_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
                 : "+v"(acc0), "+v"(acc1)
                 : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ============================================================================
// Few-Row K-Quant (Q4_K, Q6_K) WMMA Sub-Block Scale Accumulators
//   - Replaces quarter-rate v_mul_lo_u32 with full-rate rdna3_mul_i32_i24.
//   - Accumulates pairs of outputs with v_dual_fmac_f32 (0 B extra LDS, SCR=0 B).
//   - Respects runtime kill-switch `use_mul24`.
// ============================================================================

/// Accumulates one Q4_K block (8 sub-blocks of 32 elems) for a single output row
/// into two FP32 WMMA column accumulators `(acc_c0, acc_c1)` simultaneously.
STRATA_W8_MUL24_HD void q4k_wmma_subblock_accum_pair(
    const std::array<int32_t, kQ4KNumSubBlocks>& dot_c0,
    const std::array<int32_t, kQ4KNumSubBlocks>& dot_c1,
    const std::array<int32_t, kQ4KNumSubBlocks>& sumx_c0,
    const std::array<int32_t, kQ4KNumSubBlocks>& sumx_c1,
    const std::array<uint8_t, kQ4KNumSubBlocks>& scales,
    const std::array<uint8_t, kQ4KNumSubBlocks>& mins,
    float d_x_c0,
    float d_x_c1,
    float dmin_x_c0,
    float dmin_x_c1,
    float& acc_c0,
    float& acc_c1,
    bool use_mul24 = true) noexcept {
    int32_t scaled_dot_c0 = 0;
    int32_t scaled_dot_c1 = 0;
    int32_t scaled_min_c0 = 0;
    int32_t scaled_min_c1 = 0;

    if (use_mul24) {
        for (std::size_t sb = 0; sb < static_cast<std::size_t>(kQ4KNumSubBlocks); ++sb) {
            const int32_t sc = static_cast<int32_t>(scales[sb] & 0x3Fu);
            const int32_t mn = static_cast<int32_t>(mins[sb] & 0x3Fu);
            scaled_dot_c0 = rdna3_mad_i32_i24(dot_c0[sb], sc, scaled_dot_c0);
            scaled_dot_c1 = rdna3_mad_i32_i24(dot_c1[sb], sc, scaled_dot_c1);
            scaled_min_c0 = rdna3_mad_i32_i24(sumx_c0[sb], mn, scaled_min_c0);
            scaled_min_c1 = rdna3_mad_i32_i24(sumx_c1[sb], mn, scaled_min_c1);
        }
    } else {
        for (std::size_t sb = 0; sb < static_cast<std::size_t>(kQ4KNumSubBlocks); ++sb) {
            const int32_t sc = static_cast<int32_t>(scales[sb] & 0x3Fu);
            const int32_t mn = static_cast<int32_t>(mins[sb] & 0x3Fu);
            scaled_dot_c0 += dot_c0[sb] * sc;
            scaled_dot_c1 += dot_c1[sb] * sc;
            scaled_min_c0 += sumx_c0[sb] * mn;
            scaled_min_c1 += sumx_c1[sb] * mn;
        }
    }

    rdna3_dual_fmac_f32(
        acc_c0, static_cast<float>(scaled_dot_c0), d_x_c0,
        acc_c1, static_cast<float>(scaled_dot_c1), d_x_c1);
    rdna3_dual_fmac_f32(
        acc_c0, -static_cast<float>(scaled_min_c0), dmin_x_c0,
        acc_c1, -static_cast<float>(scaled_min_c1), dmin_x_c1);
}

/// Accumulates one Q6_K block (16 sub-blocks of 16 elems) for a single output row
/// into two FP32 WMMA column accumulators `(acc_c0, acc_c1)` simultaneously.
STRATA_W8_MUL24_HD void q6k_wmma_subblock_accum_pair(
    const std::array<int32_t, kQ6KNumSubBlocks>& dot_c0,
    const std::array<int32_t, kQ6KNumSubBlocks>& dot_c1,
    const std::array<int8_t, kQ6KNumSubBlocks>& scales,
    float d_x_c0,
    float d_x_c1,
    float& acc_c0,
    float& acc_c1,
    bool use_mul24 = true) noexcept {
    int32_t scaled_dot_c0 = 0;
    int32_t scaled_dot_c1 = 0;

    if (use_mul24) {
        for (std::size_t sb = 0; sb < static_cast<std::size_t>(kQ6KNumSubBlocks); ++sb) {
            const int32_t sc = static_cast<int32_t>(scales[sb]);
            const int32_t p0 = rdna3_mul_i32_i24(dot_c0[sb], sc);
            const int32_t p1 = rdna3_mul_i32_i24(dot_c1[sb], sc);
            scaled_dot_c0 += p0;
            scaled_dot_c1 += p1;
        }
    } else {
        for (std::size_t sb = 0; sb < static_cast<std::size_t>(kQ6KNumSubBlocks); ++sb) {
            const int32_t sc = static_cast<int32_t>(scales[sb]);
            scaled_dot_c0 += dot_c0[sb] * sc;
            scaled_dot_c1 += dot_c1[sb] * sc;
        }
    }

    rdna3_dual_fmac_f32(
        acc_c0, static_cast<float>(scaled_dot_c0), d_x_c0,
        acc_c1, static_cast<float>(scaled_dot_c1), d_x_c1);
}

/// 16-column few-row WMMA verify helper for Q4_K blocks.
STRATA_W8_MUL24_HD void q4k_wmma_verify_16col(
    const std::array<std::array<int32_t, kQ4KNumSubBlocks>, kWmmaVerifyCols>& dots,
    const std::array<std::array<int32_t, kQ4KNumSubBlocks>, kWmmaVerifyCols>& sumxs,
    const std::array<uint8_t, kQ4KNumSubBlocks>& scales,
    const std::array<uint8_t, kQ4KNumSubBlocks>& mins,
    const std::array<float, kWmmaVerifyCols>& d_x,
    const std::array<float, kWmmaVerifyCols>& dmin_x,
    std::array<float, kWmmaVerifyCols>& acc,
    bool use_mul24 = true) noexcept {
    for (std::size_t c = 0; c < static_cast<std::size_t>(kWmmaVerifyCols); c += 2u) {
        q4k_wmma_subblock_accum_pair(
            dots[c], dots[c + 1u],
            sumxs[c], sumxs[c + 1u],
            scales, mins,
            d_x[c], d_x[c + 1u],
            dmin_x[c], dmin_x[c + 1u],
            acc[c], acc[c + 1u],
            use_mul24);
    }
}

/// 16-column few-row WMMA verify helper for Q6_K blocks.
STRATA_W8_MUL24_HD void q6k_wmma_verify_16col(
    const std::array<std::array<int32_t, kQ6KNumSubBlocks>, kWmmaVerifyCols>& dots,
    const std::array<int8_t, kQ6KNumSubBlocks>& scales,
    const std::array<float, kWmmaVerifyCols>& d_x,
    std::array<float, kWmmaVerifyCols>& acc,
    bool use_mul24 = true) noexcept {
    for (std::size_t c = 0; c < static_cast<std::size_t>(kWmmaVerifyCols); c += 2u) {
        q6k_wmma_subblock_accum_pair(
            dots[c], dots[c + 1u],
            scales,
            d_x[c], d_x[c + 1u],
            acc[c], acc[c + 1u],
            use_mul24);
    }
}

}  // namespace strata::kernels::w8_mul24_kquant_wmma
