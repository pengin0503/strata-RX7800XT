// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w8_mmq_q8_repack_gfx1101.hpp
//
// Track 8 (Wave 8 / Session 11 Part 22):
// On-Load / Tile-Stage Q3_K / IQ2_XS / IQ2_S Upcast & Re-Quant to Q8_0
// (c=2 exact max sub-block) for RDNA3 (gfx1101 / RX 7800 XT, ROCm 10.2,
// Wave32, 60 CUs) v_dot4_i32_iu8 / WMMA MMA path.
//
// Ported from serrynaimo/RDNA-FAST commits 0ab7d439, 215a2470, ce78109f.
//
// Design:
//   - Default-ON env switch: `STRATA_W8_MMQ_Q8_REPACK`
//     (default = 1 / ON; set to "0" to disable).
//   - Zero LDS (0 B) and zero scratch (SCR = 0 B), zero sign-mask LUT.
//   - Device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Components:
//       (a) `rdna3_q3k_upcast_to_q8_w8`: lossless upcast of Q3_K 3-bit signed
//           values [-4, 3] + 6-bit sub-block scales [-32, 31] into Q8_0-
//           compatible int8x4 packed words via `v_bfe_u32` + `v_perm_b32`,
//           directly feeding `v_dot4_i32_iu8`.
//       (b) `rdna3_iq2_requant_q8_c2_w8`: re-quantizes IQ2_XS / IQ2_S
//           sub-blocks using exact max sub-block factor c = 2 into Q8_0
//           byte-permuted MMA layout (SCR = 0 B, zero lookup tables).
//       (c) `rdna3_dot_q8_f32_w8`: signed-signed dot product lowered purely
//           onto `v_dot4_i32_iu8` via +128 unsigned bias correction, verified
//           against FP32 dequantized reference.
//
// Constraints:
//   - Uses only `v_dot4_i32_iu8` (ROCm-safe RDNA3 opcode).
//   - Zero sign-mask lookup tables and zero static scratch buffers.
//   - Zero edits to engine/src/mix/ or engine/include/strata/.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W8_MMQ_HD __host__ __device__ __forceinline__
#define STRATA_W8_MMQ_D  __device__ __forceinline__
#else
#define STRATA_W8_MMQ_HD inline
#define STRATA_W8_MMQ_D  inline
#endif

namespace strata::kernels::rdna3_w8_mmq_q8_repack {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

inline constexpr int kQkK = 256;
inline constexpr int kQ3KSubBlocks = 16;
inline constexpr int kQ3KSubBlockElems = 16;
inline constexpr int kQ8_0BlockElems = 32;
inline constexpr int kQ8_0Words = 8;  // 32 int8 packed 4 per uint32_t
inline constexpr int kIQ2SubBlocks = 8;
inline constexpr int kIQ2SubBlockElems = 32;
inline constexpr int kIQ2MaxSubBlockFactorC = 2;

// Byte-permute selector for identity 4-byte pack from two uint32_t registers:
// dst byte i = src0[i] for i in {0, 1, 2, 3}.
inline constexpr uint32_t kPermIdentity = 0x03020100u;
// MMA byte-permute selector swapping 16-bit halves for RDNA3 tile staging:
// dst = {src0[2], src0[3], src0[0], src0[1]}.
inline constexpr uint32_t kPermMmaSwap16 = 0x01000302u;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W8_MMQ_Q8_REPACK
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W8_MMQ_Q8_REPACK");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Data Structures
// ============================================================================

/// Canonical Q3_K super-block (256 weights = 16 sub-blocks of 16 weights).
struct Q3KBlock {
    std::array<uint8_t, 32> hmask{};   // 1 high bit per weight
    std::array<uint8_t, 64> qs{};      // 2 low bits per weight
    std::array<uint8_t, 12> scales{};  // 16 packed 6-bit scales (offset by 32)
    float d = 0.0f;                    // super-block scale (fp16 in GGUF)
};

/// Q8_0-compatible packed block (up to 32 signed int8 packed 4 per uint32_t).
struct Q8_0PackedBlock {
    float d = 0.0f;
    std::array<uint32_t, kQ8_0Words> qs_i8x4{};
};

/// Lossless Q3_K upcast output: 16 Q8_0-compatible sub-blocks (16 elems each).
/// Keeping each 16-element sub-block scale in `d = blk.d * sc` avoids int8
/// overflow at the extreme corner `(q3 = -4, sc = -32) -> +128`.
struct Q3KUpcastQ8 {
    std::array<Q8_0PackedBlock, kQ3KSubBlocks> subblocks{};
};

/// Decoded 32-element IQ2_XS / IQ2_S sub-block input for c=2 re-quant.
struct IQ2SubBlockInput {
    float d_super = 0.0f;
    uint8_t scale4 = 0u;  // 4-bit scale in [0, 15], effective (0.5f + scale4)
    std::array<int8_t, kIQ2SubBlockElems> q_vals{};  // signed grid values
};

/// Metadata emitted by c=2 IQ2 -> Q8_0 re-quantization.
struct IQ2RequantMeta {
    int c_factor = kIQ2MaxSubBlockFactorC;
    float amax_c2 = 0.0f;
    float d_q8 = 0.0f;
    float max_abs_err = 0.0f;
    bool mma_permuted = true;
};

// ============================================================================
// RDNA3 (gfx1101) Inline ASM Primitives with Exact C++20 Host Fallbacks
// ============================================================================

/// Extracts a bitfield of width `width` starting at `offset` from `src`.
/// On gfx1101 device: issues `v_bfe_u32`.
STRATA_W8_MMQ_HD uint32_t rdna3_bfe_u32(
    uint32_t src,
    uint32_t offset,
    uint32_t width) noexcept {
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

/// Selects 4 bytes from `{src1 (bytes 4..7), src0 (bytes 0..3)}` according to `sel`.
/// On gfx1101 device: issues `v_perm_b32`.
STRATA_W8_MMQ_HD uint32_t rdna3_perm_b32(
    uint32_t src1,
    uint32_t src0,
    uint32_t sel) noexcept {
    uint32_t out = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(out)
                 : "v"(src1), "v"(src0), "v"(sel));
#else
    const uint64_t combined =
        (static_cast<uint64_t>(src1) << 32) | static_cast<uint64_t>(src0);
    uint32_t r = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (i * 8)) & 0xFFu;
        uint32_t byte_val = 0u;
        if (s < 8u) {
            byte_val = static_cast<uint32_t>((combined >> (s * 8u)) & 0xFFu);
        } else if (s == 0x0Cu) {
            byte_val = 0x00u;
        } else {
            byte_val = 0xFFu;
        }
        r |= (byte_val << (i * 8));
    }
    out = r;
#endif
    return out;
}

/// Unsigned-byte x Signed-byte 4-element dot product:
///   acc + sum_{k=0..3} uint8(u_packed[k]) * int8(s_packed[k])
/// On gfx1101 device: issues `v_dot4_i32_iu8` (ROCm-safe RDNA3 opcode).
STRATA_W8_MMQ_HD int32_t rdna3_dot4_iu8(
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

/// Exact signed int8x4 dot product lowered purely onto `v_dot4_i32_iu8`:
///   a_s8 + 128 == uint8(a_s8 ^ 0x80)
///   sum(a * b) == dot4_iu8(a ^ 0x80808080, b, acc) - 128 * dot4_iu8(0x01010101, b, 0)
STRATA_W8_MMQ_HD int32_t rdna3_dot4_s8x4_via_iu8(
    uint32_t a_s8x4,
    uint32_t b_s8x4,
    int32_t acc) noexcept {
    const uint32_t a_biased = a_s8x4 ^ 0x80808080u;
    const int32_t biased_dot = rdna3_dot4_iu8(a_biased, b_s8x4, acc);
    const int32_t b_sum = rdna3_dot4_iu8(0x01010101u, b_s8x4, 0);
    return biased_dot - (b_sum * 128);
}

/// Packs 4 signed int8 values into a single little-endian uint32_t word
/// using `v_perm_b32` (no memory scratch, no LUT).
STRATA_W8_MMQ_HD uint32_t pack_i8x4_perm(
    int8_t v0,
    int8_t v1,
    int8_t v2,
    int8_t v3) noexcept {
    const uint32_t lo = static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8);
    const uint32_t hi = static_cast<uint32_t>(static_cast<uint8_t>(v2)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 8);
    return rdna3_perm_b32(hi, lo, 0x05040100u);
}

/// Branchlessly applies sign bit `sign_bit` (0 -> +mag, 1 -> -mag).
/// Zero lookup table.
STRATA_W8_MMQ_HD int8_t apply_sign_branchless(int32_t mag, uint32_t sign_bit) noexcept {
    const int32_t mask = -static_cast<int32_t>(sign_bit & 1u);
    return static_cast<int8_t>((mag ^ mask) - mask);
}

// ============================================================================
// Part (a): Lossless Q3_K -> Q8_0 Upcast (v_bfe_u32 + v_perm_b32)
// ============================================================================

/// Unpacks the 6-bit signed Q3_K sub-block scale `sb in [0, 15]` into `[-32, 31]`.
STRATA_W8_MMQ_HD int8_t q3k_unpack_scale(
    const std::array<uint8_t, 12>& scales,
    int sb) noexcept {
    const uint32_t low_byte = static_cast<uint32_t>(scales[static_cast<std::size_t>(sb & 7)]);
    const uint32_t low_off = (sb < 8) ? 0u : 4u;
    const uint32_t low4 = rdna3_bfe_u32(low_byte, low_off, 4u);

    const uint32_t hi_byte = static_cast<uint32_t>(scales[static_cast<std::size_t>(8 + (sb & 3))]);
    const uint32_t hi_off = static_cast<uint32_t>((sb >> 2) * 2);
    const uint32_t hi2 = rdna3_bfe_u32(hi_byte, hi_off, 2u);

    const int32_t raw = static_cast<int32_t>(low4 | (hi2 << 4));
    return static_cast<int8_t>(raw - 32);
}

/// Packs 16 signed Q3_K scales in `[-32, 31]` into the canonical 12-byte format.
STRATA_W8_MMQ_HD std::array<uint8_t, 12> q3k_pack_scales(
    const std::array<int8_t, kQ3KSubBlocks>& sc) noexcept {
    std::array<uint8_t, 12> out{};
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        const uint32_t raw = static_cast<uint32_t>(
            std::clamp<int32_t>(static_cast<int32_t>(sc[static_cast<std::size_t>(sb)]) + 32, 0, 63));
        const uint32_t low4 = raw & 0x0Fu;
        const uint32_t hi2 = (raw >> 4) & 0x03u;
        const std::size_t low_idx = static_cast<std::size_t>(sb & 7);
        if (sb < 8) {
            out[low_idx] |= static_cast<uint8_t>(low4);
        } else {
            out[low_idx] |= static_cast<uint8_t>(low4 << 4);
        }
        const std::size_t hi_idx = static_cast<std::size_t>(8 + (sb & 3));
        out[hi_idx] |= static_cast<uint8_t>(hi2 << ((sb >> 2) * 2));
    }
    return out;
}

/// Extracts a single signed 3-bit Q3_K weight `q3 in [-4, 3]` at index `idx in [0, 255]`.
STRATA_W8_MMQ_HD int8_t q3k_extract_q3(const Q3KBlock& blk, int idx) noexcept {
    const uint32_t qbyte = static_cast<uint32_t>(blk.qs[static_cast<std::size_t>(idx >> 2)]);
    const uint32_t lo2 = rdna3_bfe_u32(qbyte, static_cast<uint32_t>((idx & 3) * 2), 2u);
    const uint32_t hbyte = static_cast<uint32_t>(blk.hmask[static_cast<std::size_t>(idx >> 3)]);
    const uint32_t hi1 = rdna3_bfe_u32(hbyte, static_cast<uint32_t>(idx & 7), 1u);
    // In GGML Q3_K, hmask bit == 0 subtracts 4 from low2, hmask bit == 1 adds 0.
    return static_cast<int8_t>(static_cast<int32_t>(lo2) - (hi1 ? 0 : 4));
}

/// Packs 4 consecutive signed 3-bit Q3_K weights into a Q8_0 int8x4 word via
/// `v_bfe_u32` + `v_perm_b32`, directly feeding `v_dot4_i32_iu8`.
STRATA_W8_MMQ_HD uint32_t rdna3_q3k_unpack_i8x4(
    const Q3KBlock& blk,
    int base_idx) noexcept {
    const int8_t q0 = q3k_extract_q3(blk, base_idx + 0);
    const int8_t q1 = q3k_extract_q3(blk, base_idx + 1);
    const int8_t q2 = q3k_extract_q3(blk, base_idx + 2);
    const int8_t q3 = q3k_extract_q3(blk, base_idx + 3);
    return pack_i8x4_perm(q0, q1, q2, q3);
}

/// Lossless upcast of a 256-element Q3_K super-block into 16 Q8_0-compatible
/// sub-blocks (16 signed int8 weights packed into 4 uint32_t words each).
/// Returns false if killed by `STRATA_W8_MMQ_Q8_REPACK=0`.
inline bool rdna3_q3k_upcast_to_q8_w8(
    const Q3KBlock& blk,
    Q3KUpcastQ8& out_q8) noexcept {
    if (!env_enabled()) return false;
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        Q8_0PackedBlock& dst = out_q8.subblocks[static_cast<std::size_t>(sb)];
        const int8_t sc = q3k_unpack_scale(blk.scales, sb);
        dst.d = blk.d * static_cast<float>(sc);
        dst.qs_i8x4.fill(0u);
        const int base = sb * kQ3KSubBlockElems;
        for (int w = 0; w < 4; ++w) {
            dst.qs_i8x4[static_cast<std::size_t>(w)] =
                rdna3_q3k_unpack_i8x4(blk, base + w * 4);
        }
    }
    return true;
}

/// Exact FP32 dequantization of a Q3_K super-block (reference path).
inline std::array<float, kQkK> q3k_dequant_f32_ref(const Q3KBlock& blk) noexcept {
    std::array<float, kQkK> out{};
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        const float sc = blk.d * static_cast<float>(q3k_unpack_scale(blk.scales, sb));
        const int base = sb * kQ3KSubBlockElems;
        for (int i = 0; i < kQ3KSubBlockElems; ++i) {
            const int idx = base + i;
            out[static_cast<std::size_t>(idx)] =
                sc * static_cast<float>(q3k_extract_q3(blk, idx));
        }
    }
    return out;
}

/// Exact FP32 dequantization of an upcast Q3KUpcastQ8 structure.
inline std::array<float, kQkK> q3k_upcast_dequant_f32(const Q3KUpcastQ8& q8) noexcept {
    std::array<float, kQkK> out{};
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        const Q8_0PackedBlock& src = q8.subblocks[static_cast<std::size_t>(sb)];
        const int base = sb * kQ3KSubBlockElems;
        for (int w = 0; w < 4; ++w) {
            const uint32_t packed = src.qs_i8x4[static_cast<std::size_t>(w)];
            for (int k = 0; k < 4; ++k) {
                const int8_t v = static_cast<int8_t>((packed >> (k * 8)) & 0xFFu);
                out[static_cast<std::size_t>(base + w * 4 + k)] =
                    src.d * static_cast<float>(v);
            }
        }
    }
    return out;
}

// ============================================================================
// Part (b): IQ2_XS / IQ2_S -> Q8_0 Re-Quantization with Exact c=2 Max Sub-Block
// ============================================================================

/// Dequantizes a single 32-element IQ2_XS / IQ2_S sub-block to FP32.
inline std::array<float, kIQ2SubBlockElems> iq2_dequant_subblock_f32(
    const IQ2SubBlockInput& sub) noexcept {
    std::array<float, kIQ2SubBlockElems> out{};
    const float sc = sub.d_super * (0.5f + static_cast<float>(sub.scale4 & 0x0Fu));
    for (int i = 0; i < kIQ2SubBlockElems; ++i) {
        out[static_cast<std::size_t>(i)] =
            sc * static_cast<float>(sub.q_vals[static_cast<std::size_t>(i)]);
    }
    return out;
}

/// Re-quantizes a pair of IQ2_XS / IQ2_S 32-element sub-blocks using exact
/// max sub-block factor `c = 2` into Q8_0 byte-permuted MMA layout.
/// Uses `v_perm_b32` and zero scratch memory / zero lookup tables.
/// Returns false if killed by `STRATA_W8_MMQ_Q8_REPACK=0`.
inline bool rdna3_iq2_requant_q8_c2_w8(
    const IQ2SubBlockInput& sub_a,
    const IQ2SubBlockInput& sub_b,
    Q8_0PackedBlock& out_a,
    Q8_0PackedBlock& out_b,
    IQ2RequantMeta& meta,
    bool mma_permute = true) noexcept {
    if (!env_enabled()) return false;

    const auto fa = iq2_dequant_subblock_f32(sub_a);
    const auto fb = iq2_dequant_subblock_f32(sub_b);

    float amax = 0.0f;
    for (int i = 0; i < kIQ2SubBlockElems; ++i) {
        amax = std::max(amax, std::fabs(fa[static_cast<std::size_t>(i)]));
        amax = std::max(amax, std::fabs(fb[static_cast<std::size_t>(i)]));
    }

    const float d_q8 = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (d_q8 > 0.0f) ? (1.0f / d_q8) : 0.0f;

    out_a.d = d_q8;
    out_b.d = d_q8;

    float max_err = 0.0f;
    const uint32_t perm_sel = mma_permute ? kPermMmaSwap16 : kPermIdentity;

    auto pack_one = [&](const std::array<float, kIQ2SubBlockElems>& src,
                        Q8_0PackedBlock& dst) {
        for (int w = 0; w < kQ8_0Words; ++w) {
            std::array<int8_t, 4> q4{};
            for (int k = 0; k < 4; ++k) {
                const float x = src[static_cast<std::size_t>(w * 4 + k)];
                const int32_t qi = std::clamp<int32_t>(
                    static_cast<int32_t>(std::lrintf(x * inv_d)), -127, 127);
                q4[static_cast<std::size_t>(k)] = static_cast<int8_t>(qi);
                const float recon = d_q8 * static_cast<float>(qi);
                max_err = std::max(max_err, std::fabs(recon - x));
            }
            const uint32_t packed = pack_i8x4_perm(q4[0], q4[1], q4[2], q4[3]);
            dst.qs_i8x4[static_cast<std::size_t>(w)] =
                rdna3_perm_b32(packed, packed, perm_sel);
        }
    };

    pack_one(fa, out_a);
    pack_one(fb, out_b);

    meta.c_factor = kIQ2MaxSubBlockFactorC;
    meta.amax_c2 = amax;
    meta.d_q8 = d_q8;
    meta.max_abs_err = max_err;
    meta.mma_permuted = mma_permute;
    return true;
}

/// Unpermutes a word from the byte-permuted MMA layout back to linear int8x4.
STRATA_W8_MMQ_HD uint32_t rdna3_unperm_mma_word(
    uint32_t word,
    bool mma_permuted) noexcept {
    return mma_permuted ? rdna3_perm_b32(word, word, kPermMmaSwap16) : word;
}

// ============================================================================
// Part (c): Dot-Product Helper via v_dot4_i32_iu8 + Reference Check
// ============================================================================

/// Computes `sum_{i=0..count-1} (w.d * w_i) * (x.d * x_i)` using strictly
/// `v_dot4_i32_iu8` via `rdna3_dot4_s8x4_via_iu8`.
/// `count` must be a multiple of 4 in `[0, 32]`.
STRATA_W8_MMQ_HD float rdna3_dot_q8_f32_w8(
    const Q8_0PackedBlock& w_q8,
    const Q8_0PackedBlock& x_q8,
    int count = kQ8_0BlockElems,
    bool mma_permuted = false) noexcept {
    const int words = std::clamp(count / 4, 0, kQ8_0Words);
    int32_t acc = 0;
    for (int w = 0; w < words; ++w) {
        const uint32_t ww = rdna3_unperm_mma_word(
            w_q8.qs_i8x4[static_cast<std::size_t>(w)], mma_permuted);
        const uint32_t xw = x_q8.qs_i8x4[static_cast<std::size_t>(w)];
        acc = rdna3_dot4_s8x4_via_iu8(ww, xw, acc);
    }
    return (w_q8.d * x_q8.d) * static_cast<float>(acc);
}

/// Computes full 256-element Q3_K x Q8_0 dot product using the upcast Q3KUpcastQ8
/// representation and `v_dot4_i32_iu8`.
inline float rdna3_q3k_upcast_dot_q8_w8(
    const Q3KUpcastQ8& w_up,
    const std::array<Q8_0PackedBlock, kQ3KSubBlocks>& x_q8_16) noexcept {
    float total = 0.0f;
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        total += rdna3_dot_q8_f32_w8(
            w_up.subblocks[static_cast<std::size_t>(sb)],
            x_q8_16[static_cast<std::size_t>(sb)],
            kQ3KSubBlockElems,
            false);
    }
    return total;
}

/// FP32 reference dot product for a 256-element Q3_K block and 256 FP32 activations.
inline float q3k_dot_f32_ref(
    const Q3KBlock& blk,
    const std::array<float, kQkK>& x) noexcept {
    const auto wf = q3k_dequant_f32_ref(blk);
    float total = 0.0f;
    for (int i = 0; i < kQkK; ++i) {
        total += wf[static_cast<std::size_t>(i)] * x[static_cast<std::size_t>(i)];
    }
    return total;
}

}  // namespace strata::kernels::rdna3_w8_mmq_q8_repack
