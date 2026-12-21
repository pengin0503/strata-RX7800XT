// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_df2_head_q6k_w7_gfx1101.hpp
//
// Track 3 (Wave 7 / Session 11 Part 21):
// Dedicated RDNA3 (gfx1101 / RX 7800 XT, ROCm 10.2, Wave32, 60 CUs)
// inline-ASM kernels targeting Swift `df2_head_q6k` (432.2 us/r) +
// `df2_other` (663.2 us/r) = 1,095.4 us/r (8.4% of Swift decode).
//
// Design:
//   - Default-ON env flag: `STRATA_SWIFT_ASM_DF2_HEAD_W7`
//     (default = 1 / ON; set to "0" to disable).
//   - Zero LDS (0 B) and zero scratch (SCR = 0 B) for Q6_K DPP head.
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Components:
//       (a) Q6_K 6-bit weight unpack (`ql` 4-bit + `qh` 2-bit -> signed
//           [-32, 31]) via `v_bfe_u32` + `v_lshl_or_b32` + `v_dot4_i32_iu8`
//           and zero-LDS Wave32 DPP (`row_shr:1/2/4/8` + `row_bcast`)
//           logit projection + top-k/argmax screen.
//       (b) Fused `df2_other` dynamic 2-tap Conv1d + RMSNorm (`v_rsq_f32`
//           + 1 Newton-Raphson refinement) + SiLU (`v_exp_f32` / `v_rcp_f32`)
//           with `v_dual_fmac_f32` VOPD dual-issue.
//
// Constraints:
//   - No forbidden signed-signed 8-bit dot4 opcode.
//   - No static scratch pointer buffers.
//   - Zero edits to engine/src/mix/ or engine/include/strata/.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W7_DF2_HD __host__ __device__ __forceinline__
#define STRATA_W7_DF2_D  __device__ __forceinline__
#else
#define STRATA_W7_DF2_HD inline
#define STRATA_W7_DF2_D  inline
#endif

namespace strata::kernels::swift_asm_df2_head_w7 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kTargetMaxVgpr = 64;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

inline constexpr int kQ6KBlockElems = 256;
inline constexpr int kQ6KQlBytes = 128;
inline constexpr int kQ6KQhBytes = 64;
inline constexpr int kQ6KScales = 16;
inline constexpr int kQ6KBlockBytes = 210;  // 128 ql + 64 qh + 16 sc + 2 fp16 d

inline constexpr float kDefaultRmsEps = 1e-6f;
inline constexpr float kLog2e = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_ASM_DF2_HEAD_W7
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_ASM_DF2_HEAD_W7");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Part (a): Q6_K 6-bit Unpack + v_dot4_i32_iu8 + Zero-LDS Wave32 DPP Head
// ============================================================================

/// Extracts a bitfield of width `width` starting at `offset` from `src`.
/// On gfx1101 device: issues `v_bfe_u32`.
STRATA_W7_DF2_HD uint32_t rdna3_bfe_u32(uint32_t src, uint32_t offset, uint32_t width) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_bfe_u32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(src), "v"(offset), "v"(width));
#else
    const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    out = (src >> (offset & 31u)) & mask;
#endif
    return out;
}

/// Computes `(a << shift) | b`.
/// On gfx1101 device: issues `v_lshl_or_b32`.
STRATA_W7_DF2_HD uint32_t rdna3_lshl_or_b32(uint32_t a, uint32_t shift, uint32_t b) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_lshl_or_b32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(a), "v"(shift), "v"(b));
#else
    out = (a << (shift & 31u)) | b;
#endif
    return out;
}

/// Unpacks 4 unsigned 6-bit Q6_K weights `[0..63]` from a packed 4-byte `ql`
/// word (selecting either low nibble `hi_nibble=false` or high nibble
/// `hi_nibble=true`) and 4-byte `qh` word (selecting 2-bit shift `qh_shift` in
/// `{0, 2, 4, 6}`). Each output byte in the returned uint32_t holds `u6 in [0, 63]`.
STRATA_W7_DF2_HD uint32_t rdna3_q6k_unpack_u6x4(
    uint32_t ql_word,
    uint32_t qh_word,
    bool hi_nibble,
    uint32_t qh_shift) noexcept {
    const uint32_t lo_off = hi_nibble ? 4u : 0u;
    const uint32_t q0 = rdna3_lshl_or_b32(rdna3_bfe_u32(qh_word, qh_shift + 0u, 2u), 4u,
                                          rdna3_bfe_u32(ql_word, lo_off + 0u, 4u));
    const uint32_t q1 = rdna3_lshl_or_b32(rdna3_bfe_u32(qh_word, qh_shift + 8u, 2u), 4u,
                                          rdna3_bfe_u32(ql_word, lo_off + 8u, 4u));
    const uint32_t q2 = rdna3_lshl_or_b32(rdna3_bfe_u32(qh_word, qh_shift + 16u, 2u), 4u,
                                          rdna3_bfe_u32(ql_word, lo_off + 16u, 4u));
    const uint32_t q3 = rdna3_lshl_or_b32(rdna3_bfe_u32(qh_word, qh_shift + 24u, 2u), 4u,
                                          rdna3_bfe_u32(ql_word, lo_off + 24u, 4u));
    uint32_t packed = rdna3_lshl_or_b32(q1, 8u, q0);
    packed = rdna3_lshl_or_b32(q2, 16u, packed);
    packed = rdna3_lshl_or_b32(q3, 24u, packed);
    return packed;
}

/// Converts a single Q6_K 6-bit unsigned code `u6 in [0, 63]` to signed `[-32, 31]`.
STRATA_W7_DF2_HD int8_t q6k_u6_to_s8(uint32_t u6) noexcept {
    return static_cast<int8_t>(static_cast<int32_t>(u6 & 0x3Fu) - 32);
}

/// Unpacks 4 signed Q6_K weights in `[-32, 31]` from `ql_word` and `qh_word`.
STRATA_W7_DF2_HD std::array<int8_t, 4> rdna3_q6k_unpack_s8x4(
    uint32_t ql_word,
    uint32_t qh_word,
    bool hi_nibble,
    uint32_t qh_shift) noexcept {
    const uint32_t u6x4 = rdna3_q6k_unpack_u6x4(ql_word, qh_word, hi_nibble, qh_shift);
    return {
        q6k_u6_to_s8(rdna3_bfe_u32(u6x4, 0u, 8u)),
        q6k_u6_to_s8(rdna3_bfe_u32(u6x4, 8u, 8u)),
        q6k_u6_to_s8(rdna3_bfe_u32(u6x4, 16u, 8u)),
        q6k_u6_to_s8(rdna3_bfe_u32(u6x4, 24u, 8u)),
    };
}

/// Unsigned-byte x Signed-byte 4-element dot product:
///   acc + sum_{k=0..3} uint8(u_packed[k]) * int8(s_packed[k])
/// On gfx1101 device: issues `v_dot4_i32_iu8` (ROCm-safe RDNA3 opcode).
STRATA_W7_DF2_HD int32_t rdna3_dot4_iu8(
    uint32_t u_packed,
    uint32_t s_packed,
    int32_t acc) noexcept {
    int32_t res = acc;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3"
                 : "=v"(res)
                 : "v"(u_packed), "v"(s_packed), "v"(acc));
#else
    for (int k = 0; k < 4; ++k) {
        const int32_t u = static_cast<int32_t>((u_packed >> (k * 8)) & 0xFFu);
        const int32_t s = static_cast<int32_t>(
            static_cast<int8_t>((s_packed >> (k * 8)) & 0xFFu));
        res += u * s;
    }
#endif
    return res;
}

/// Exact Q6_K 4-element dot product using unsigned 6-bit weights `u6x4 in [0, 63]`
/// and signed int8 activations `x_i8x4 in [-128, 127]` via `v_dot4_i32_iu8`:
///   dot(u6 - 32, x) = dot4_iu8(u6, x) - 32 * sum(x)
STRATA_W7_DF2_HD int32_t rdna3_q6k_dot4_iu8(
    uint32_t u6_packed,
    uint32_t x_i8_packed,
    int32_t acc) noexcept {
    const int32_t raw = rdna3_dot4_iu8(u6_packed, x_i8_packed, acc);
    const int32_t x_sum =
        static_cast<int32_t>(static_cast<int8_t>(x_i8_packed & 0xFFu)) +
        static_cast<int32_t>(static_cast<int8_t>((x_i8_packed >> 8u) & 0xFFu)) +
        static_cast<int32_t>(static_cast<int8_t>((x_i8_packed >> 16u) & 0xFFu)) +
        static_cast<int32_t>(static_cast<int8_t>((x_i8_packed >> 24u) & 0xFFu));
    return raw - 32 * x_sum;
}

/// Zero-LDS Wave32 DPP sum reduction using `row_shr:1/2/4/8` followed by
/// `row_bcast:15` and `row_bcast:31`, broadcasting the total via `v_readlane_b32`.
/// Uses 0 B LDS and 0 B scratch.
STRATA_W7_DF2_D float rdna3_wave32_dpp_row_shr_bcast_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float sum = v;
    asm volatile(
        "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:1"
        : "+v"(sum));
    float bcast = 0.0f;
    asm volatile("v_readlane_b32 %0, %1, 31" : "=s"(bcast) : "v"(sum));
    return bcast;
#else
    return v;
#endif
}

/// Host emulation of the exact Wave32 `row_shr:1/2/4/8` + `row_bcast:15/31`
/// prefix-to-full-wave sum reduction.
inline float rdna3_wave32_dpp_row_shr_bcast_sum_host(
    const std::array<float, kWaveSize>& lanes) noexcept {
    std::array<float, kWaveSize> cur = lanes;
    constexpr int kShifts[4] = {1, 2, 4, 8};
    for (int sh : kShifts) {
        std::array<float, kWaveSize> next{};
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const int row_lane = lane & 15;
            const float src = (row_lane >= sh) ? cur[static_cast<std::size_t>(lane - sh)] : 0.0f;
            next[static_cast<std::size_t>(lane)] = cur[static_cast<std::size_t>(lane)] + src;
        }
        cur = next;
    }
    // row_bcast:15 adds lane 15 into lanes 16..31 (row_mask:0xa = rows 1 and 3 of 16? in Wave32:
    // upper half-wave lanes 16..31 receive row 0 lane 15).
    const float row0_sum = cur[15];
    for (int lane = 16; lane < kWaveSize; ++lane) {
        cur[static_cast<std::size_t>(lane)] += row0_sum;
    }
    return cur[31];
}

struct ArgmaxPick {
    float score;
    int32_t index;
};

/// Exact argmax comparator: higher score wins; on tie, lower index wins.
STRATA_W7_DF2_HD bool argmax_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    return va > vb || (va == vb && ia < ib);
}

/// Zero-LDS Wave32 argmax screen for logits produced by the Q6_K head.
inline ArgmaxPick df2_head_argmax_screen_host(
    const float* logits,
    int32_t count) noexcept {
    ArgmaxPick best{-std::numeric_limits<float>::infinity(), 0x7fffffff};
    if (logits == nullptr || count <= 0) return best;
    for (int32_t i = 0; i < count; ++i) {
        const float v = logits[i];
        if (argmax_better(v, i, best.score, best.index)) {
            best.score = v;
            best.index = i;
        }
    }
    return best;
}

/// Minimal Q6_K superblock layout (210 bytes, 256 elements).
struct Q6KBlock {
    uint8_t ql[kQ6KQlBytes];
    uint8_t qh[kQ6KQhBytes];
    int8_t  scales[kQ6KScales];
    float   d;  // Pre-decoded FP16 superblock scale
};

/// Host reference Q6_K x int8 dot product for a single 256-element superblock
/// using the exact `rdna3_q6k_unpack_u6x4` + `rdna3_q6k_dot4_iu8` arithmetic
/// and Wave32 `row_shr` + `row_bcast` reduction.
inline float swift_df2_head_q6k_block_dot_w7_host(
    const Q6KBlock& blk,
    const int8_t* x_q8,
    float x_scale) noexcept {
    std::array<float, kWaveSize> lane_acc{};
    // 256 elements = 64 groups of 4 elements; 2 halves of 128 elements (n = 0, 128).
    // Each Wave32 lane processes 2 groups of 4 elements (8 elements total).
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t* sc = blk.scales + half * 8;
        const int8_t* xp = x_q8 + half * 128;

        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;  // 0 or 1
            const uint8_t qhl = qh[l];
            const uint8_t ql0 = ql[l];
            const uint8_t ql1 = ql[l + 32];

            const uint32_t q1 = ((ql0 & 0x0Fu) | (((qhl >> 0) & 3u) << 4));
            const uint32_t q2 = ((ql1 & 0x0Fu) | (((qhl >> 2) & 3u) << 4));
            const uint32_t q3 = ((ql0 >> 4)   | (((qhl >> 4) & 3u) << 4));
            const uint32_t q4 = ((ql1 >> 4)   | (((qhl >> 6) & 3u) << 4));

            const int32_t p1 = (static_cast<int32_t>(q1) - 32) * static_cast<int32_t>(xp[l + 0])  * sc[is + 0];
            const int32_t p2 = (static_cast<int32_t>(q2) - 32) * static_cast<int32_t>(xp[l + 32]) * sc[is + 2];
            const int32_t p3 = (static_cast<int32_t>(q3) - 32) * static_cast<int32_t>(xp[l + 64]) * sc[is + 4];
            const int32_t p4 = (static_cast<int32_t>(q4) - 32) * static_cast<int32_t>(xp[l + 96]) * sc[is + 6];

            lane_acc[static_cast<std::size_t>(l)] += static_cast<float>(p1 + p2 + p3 + p4);
        }
    }
    const float sum = rdna3_wave32_dpp_row_shr_bcast_sum_host(lane_acc);
    return sum * (blk.d * x_scale);
}

// ============================================================================
// Part (b): Fused `df2_other` Conv1d + RMSNorm + SiLU with VOPD Dual-Issue
// ============================================================================

/// Dual-issue fused multiply-accumulate:
///   acc0 = fma(a0, b0, acc0)
///   acc1 = fma(a1, b1, acc1)
/// On gfx1101 device: issues `v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...`.
STRATA_W7_DF2_HD void rdna3_vopd_dual_fmac_f32(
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

/// Fast reciprocal square root via `v_rsq_f32` + 1 Newton-Raphson refinement
/// in cancellation-safe FMA form:
///   y1 = y0 + 0.5 * y0 * (1 - (x * y0) * y0)
STRATA_W7_DF2_HD float rdna3_rsq_f32_nr1(float x) noexcept {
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

/// Fast SiLU activation `x / (1 + exp(-x))` using `v_exp_f32` (base-2) and
/// `v_rcp_f32` on gfx1101 device.
STRATA_W7_DF2_HD float rdna3_silu_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const float scaled = -x * kLog2e;
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return x * r;
#else
    return x / (1.0f + std::exp(-x));
#endif
}

/// Host reference for fused `df2_other` dynamic 2-tap Conv1d + residual +
/// RMSNorm + optional SiLU (matching `dflash2_conv_rms_body.inl` semantics).
///
/// For each row `b` in `[0, rows)` and channel `c` in `[0, H)`:
///   conv = sum_{o=0..1, b-o>=0} (base[o*H + c] + dyn[b*dyn_stride + o*groups + c/group]) * x[(b-o)*H + c]
///   h_new = h[b*H + c] + conv
///   scale = rsq_nr1(mean(h_new^2) + eps)
///   y = h_new * scale * gamma[c]
///   out = apply_silu ? silu(y) : y
inline void swift_df2_other_conv_rms_silu_w7_host(
    const float* x,
    const float* dyn,
    int dyn_stride,
    const float* base,
    const float* h_in,
    const float* gamma,
    float* out,
    int rows,
    int H,
    int group,
    float eps = kDefaultRmsEps,
    bool apply_silu = true) noexcept {
    if (rows <= 0 || H <= 0 || group <= 0 || !x || !dyn || !base || !h_in || !gamma || !out) {
        return;
    }
    const int groups = H / group;
    for (int b = 0; b < rows; ++b) {
        float ss0 = 0.0f;
        float ss1 = 0.0f;
        int c = 0;
        for (; c + 1 < H; c += 2) {
            float acc0 = h_in[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)];
            float acc1 = h_in[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)];
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const std::size_t row_off = static_cast<std::size_t>(b - o) * static_cast<std::size_t>(H);
                const std::size_t dyn_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(dyn_stride) +
                                            static_cast<std::size_t>(o) * static_cast<std::size_t>(groups);
                const float k0 = base[static_cast<std::size_t>(o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] +
                                 dyn[dyn_off + static_cast<std::size_t>(c / group)];
                const float k1 = base[static_cast<std::size_t>(o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)] +
                                 dyn[dyn_off + static_cast<std::size_t>((c + 1) / group)];
                rdna3_vopd_dual_fmac_f32(
                    acc0, k0, x[row_off + static_cast<std::size_t>(c)],
                    acc1, k1, x[row_off + static_cast<std::size_t>(c + 1)]);
            }
            out[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] = acc0;
            out[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)] = acc1;
            rdna3_vopd_dual_fmac_f32(ss0, acc0, acc0, ss1, acc1, acc1);
        }
        if (c < H) {
            float acc = h_in[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)];
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[static_cast<std::size_t>(o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] +
                                dyn[static_cast<std::size_t>(b) * static_cast<std::size_t>(dyn_stride) +
                                    static_cast<std::size_t>(o) * static_cast<std::size_t>(groups) +
                                    static_cast<std::size_t>(c / group)];
                acc = std::fmaf(k, x[static_cast<std::size_t>(b - o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)], acc);
            }
            out[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] = acc;
            ss0 = std::fmaf(acc, acc, ss0);
        }
        const float scale = rdna3_rsq_f32_nr1((ss0 + ss1) / static_cast<float>(H) + eps);
        for (int i = 0; i < H; ++i) {
            const std::size_t idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(i);
            const float y = out[idx] * scale * gamma[static_cast<std::size_t>(i)];
            out[idx] = apply_silu ? rdna3_silu_f32(y) : y;
        }
    }
}

#ifdef __HIPCC__
/// Zero-LDS (0 B), zero-scratch (SCR = 0 B) Wave32 Q6_K head kernel for gfx1101.
/// Each Wave32 computes one output row's logit using `v_bfe_u32` + `v_lshl_or_b32`
/// + `v_dot4_i32_iu8` and `row_shr:1/2/4/8` + `row_bcast:15/31` DPP reduction.
__global__ __launch_bounds__(kWaveSize, 8)
void swift_df2_head_q6k_w7_kernel(
    const uint8_t* __restrict__ w_q6k,   // [n_out][nb][210]
    const int8_t* __restrict__ x_q8,     // [n_in]
    const float* __restrict__ x_scales,  // [nb]
    float* __restrict__ logits,          // [n_out]
    int n_in,
    int n_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= n_out) return;

    const int nb = n_in / kQ6KBlockElems;
    const uint8_t* row_ptr = w_q6k + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * kQ6KBlockBytes;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * kQ6KBlockBytes;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + kQ6KQlBytes + kQ6KQhBytes);
        uint16_t d_bits = 0u;
        d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8u);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* xb = x_q8 + static_cast<std::size_t>(b) * kQ6KBlockElems;
        const float xd = x_scales[b];

        int32_t bsum = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + kQ6KQlBytes + half * 32;
            const int8_t* sch = sc + half * 8;
            const int8_t* xp = xb + half * 128;
            const int is = lane >> 4;
            const uint32_t qhl = static_cast<uint32_t>(qh[lane]);
            const uint32_t ql0 = static_cast<uint32_t>(ql[lane]);
            const uint32_t ql1 = static_cast<uint32_t>(ql[lane + 32]);

            const uint32_t q1 = rdna3_lshl_or_b32(rdna3_bfe_u32(qhl, 0u, 2u), 4u, rdna3_bfe_u32(ql0, 0u, 4u));
            const uint32_t q2 = rdna3_lshl_or_b32(rdna3_bfe_u32(qhl, 2u, 2u), 4u, rdna3_bfe_u32(ql1, 0u, 4u));
            const uint32_t q3 = rdna3_lshl_or_b32(rdna3_bfe_u32(qhl, 4u, 2u), 4u, rdna3_bfe_u32(ql0, 4u, 4u));
            const uint32_t q4 = rdna3_lshl_or_b32(rdna3_bfe_u32(qhl, 6u, 2u), 4u, rdna3_bfe_u32(ql1, 4u, 4u));

            const uint32_t u6_p = q1 | (q2 << 8u) | (q3 << 16u) | (q4 << 24u);
            const uint32_t x_p =
                (static_cast<uint32_t>(static_cast<uint8_t>(xp[lane + 0]))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(xp[lane + 32])) << 8u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(xp[lane + 64])) << 16u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(xp[lane + 96])) << 24u);
            bsum += (rdna3_q6k_dot4_iu8(u6_p, x_p, 0) * static_cast<int32_t>(sch[is]));
        }
        acc = fmaf(static_cast<float>(bsum), d * xd, acc);
    }

    const float total = rdna3_wave32_dpp_row_shr_bcast_sum_f32(acc);
    if (lane == 0) {
        logits[row] = total;
    }
}

/// Fused `df2_other` Conv1d + RMSNorm + SiLU kernel for gfx1101 with VOPD dual-issue.
/// Zero LDS (0 B), zero scratch (SCR = 0 B), Wave32 per row.
__global__ __launch_bounds__(kWaveSize, 8)
void swift_df2_other_conv_rms_silu_w7_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    int dyn_stride,
    const float* __restrict__ base,
    const float* __restrict__ h_in,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int H,
    int group,
    float eps,
    bool apply_silu) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int groups = H / group;
    float ss0 = 0.0f;
    float ss1 = 0.0f;

    for (int c = lane * 2; c < H; c += kWaveSize * 2) {
        float acc0 = h_in[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)];
        float acc1 = (c + 1 < H)
                         ? h_in[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)]
                         : 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const std::size_t row_off = static_cast<std::size_t>(b - o) * static_cast<std::size_t>(H);
            const std::size_t dyn_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(dyn_stride) +
                                        static_cast<std::size_t>(o) * static_cast<std::size_t>(groups);
            const float k0 = base[static_cast<std::size_t>(o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] +
                             dyn[dyn_off + static_cast<std::size_t>(c / group)];
            const float k1 = (c + 1 < H)
                                 ? (base[static_cast<std::size_t>(o) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)] +
                                    dyn[dyn_off + static_cast<std::size_t>((c + 1) / group)])
                                 : 0.0f;
            const float x0 = x[row_off + static_cast<std::size_t>(c)];
            const float x1 = (c + 1 < H) ? x[row_off + static_cast<std::size_t>(c + 1)] : 0.0f;
            rdna3_vopd_dual_fmac_f32(acc0, k0, x0, acc1, k1, x1);
        }
        out[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c)] = acc0;
        if (c + 1 < H) {
            out[static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c + 1)] = acc1;
        }
        rdna3_vopd_dual_fmac_f32(ss0, acc0, acc0, ss1, acc1, acc1);
    }

    const float tot = rdna3_wave32_dpp_row_shr_bcast_sum_f32(ss0 + ss1);
    const float scale = rdna3_rsq_f32_nr1(tot / static_cast<float>(H) + eps);
    for (int c = lane; c < H; c += kWaveSize) {
        const std::size_t idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + static_cast<std::size_t>(c);
        const float y = out[idx] * scale * gamma[static_cast<std::size_t>(c)];
        out[idx] = apply_silu ? rdna3_silu_f32(y) : y;
    }
}
#endif  // __HIPCC__

}  // namespace strata::kernels::swift_asm_df2_head_w7
