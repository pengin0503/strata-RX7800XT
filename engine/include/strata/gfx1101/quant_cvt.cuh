// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/include/strata/gfx1101/quant_cvt.cuh
// Canonical AMD RDNA3 (gfx1101) low-precision conversions, OCP MXFP4/FP8/E8M0
// decoders, Q4_K scale/min unpacking, ROCm#6126-safe sudot4, and order-preserving
// float<->uint32 key transforms.
//
// Header-only C++20 / HIP dual-compile with bit-exact host fallbacks.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>

#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::gfx1101::cvt {

// Wave s11p74: Marlin/EXL2 INT4->FP16 magic-bias & RDNA3 v_and_or_b32 helpers.
using ::strata::gfx1101::ext_wave3::kInt4Fp16MagicExp;
using ::strata::gfx1101::ext_wave3::kInt4Fp16MagicBias;
using ::strata::gfx1101::ext_wave3::kInt4LoNibbleMask;
using ::strata::gfx1101::ext_wave3::rdna3_and_or_b32;
using ::strata::gfx1101::ext_wave3::extract_int4x2_to_fp16x2_magic;

// Wave s11p75 (Wave 4 Track 6): MXFP4 E2M1 / E8M0 / nibble / nested-absmax / grid resonance guard.
using ::strata::gfx1101::ext_wave4::mxfp4_e2m1_to_f32_branchless;
using ::strata::gfx1101::ext_wave4::e8m0_to_f32;
using ::strata::gfx1101::ext_wave4::e8m0_to_rcp_f32;
using ::strata::gfx1101::ext_wave4::pack_nibble_bnb;
using ::strata::gfx1101::ext_wave4::pack_nibble_ao;
using ::strata::gfx1101::ext_wave4::decode_nested_absmax;
using ::strata::gfx1101::ext_wave4::rdna3_guard_grid_n;

// ============================================================================
// 1. IEEE-754 FP32 <-> FP16 (Binary16, RNE)
// ============================================================================

/// Converts IEEE-754 FP32 to FP16 raw bits using round-to-nearest-even (RNE).
STRATA_GFX1101_HD uint16_t f32_to_f16_rne(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const _Float16 h = static_cast<_Float16>(f);
    return std::bit_cast<uint16_t>(h);
#else
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // NaN or Inf
    if (abs_bits >= 0x7F800000u) {
        if (abs_bits > 0x7F800000u) {
            const uint32_t nan_payload = (abs_bits >> 13u) & 0x03FFu;
            return static_cast<uint16_t>(sign | 0x7E00u | nan_payload);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Overflow to Inf (>= 65520.0f; 65504.0f is 0x477FE000u and must remain finite 0x7BFF)
    if (abs_bits >= 0x477FF000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow to zero (< 2^-14)
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = abs_bits >> 23u;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;  // in [14, 24]
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t sub = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal FP16 with RNE rounding
    const uint32_t biased = abs_bits - 0x38000000u;
    const uint32_t rounding_bias = 0x00000FFFu + ((biased >> 13u) & 1u);
    return static_cast<uint16_t>(sign | ((biased + rounding_bias) >> 13u));
#endif
}

/// Converts IEEE-754 FP16 raw bits to FP32.
STRATA_GFX1101_HD float f16_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(std::bit_cast<_Float16>(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize subnormal
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23u) | (m << 13u));
    }

    if (exp == 31u) {
        const uint32_t bits = sign | 0x7F800000u | (mant << 13u) | (mant ? 0x00400000u : 0u);
        return std::bit_cast<float>(bits);
    }

    const uint32_t f_exp = (exp + (127u - 15u)) << 23u;
    return std::bit_cast<float>(sign | f_exp | (mant << 13u));
#endif
}

// ============================================================================
// 2. IEEE-754 FP32 <-> BF16 (RNE) & Packed BF16x2
// ============================================================================

/// Converts IEEE-754 FP32 to BF16 raw bits using round-to-nearest-even (RNE).
/// Preserves signed zero, infinities, and quiets NaNs.
STRATA_GFX1101_HD uint16_t f32_to_bf16_rne(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16u) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16u);
}

/// Converts BF16 raw bits to IEEE-754 FP32 (exact zero-extension).
STRATA_GFX1101_HD float bf16_to_f32(uint16_t bf16_bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bf16_bits) << 16u);
}

/// Packs two FP32 values into a single 32-bit BF16x2 word (`lo` in [15:0], `hi` in [31:16]).
STRATA_GFX1101_HD uint32_t pack_bf16x2_rne(float lo, float hi) noexcept {
    return static_cast<uint32_t>(f32_to_bf16_rne(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_rne(hi)) << 16u);
}

// ============================================================================
// 3. OCP FP8 E4M3FN <-> FP32 (Bias=7, Max=448.0, No Inf, NaN=0x7F/0xFF)
// ============================================================================

/// Converts FP32 to OCP FP8 E4M3FN with RNE rounding and saturation to +/-448.0f.
STRATA_GFX1101_HD uint8_t f32_to_fp8_e4m3fn(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24u) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // NaN -> sign | 0x7F
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    // Saturate >= 448.0f (0x43E00000) or Inf to max finite E4M3FN (0x7E)
    if (abs_bits >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Subnormal or zero (< 2^-6 = 0x3C800000)
    if (abs_bits < 0x3C800000u) {
        // Below half of smallest subnormal (2^-10 = 0x3A800000) -> signed zero
        if (abs_bits <= 0x3A800000u) {
            return sign;
        }
        const uint32_t exp = abs_bits >> 23u;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 141u - exp;  // aligns mantissa to 2^-9 units (shift in [21, 24])
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t sub = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint8_t>(sign | sub);
    }

    // Normal E4M3FN: rebias from 127 to 7 (subtract 120 << 23 = 0x3C000000)
    const uint32_t biased = abs_bits - 0x3C000000u;
    const uint32_t rounding_bias = 0x0007FFFFu + ((biased >> 20u) & 1u);
    uint32_t code = (biased + rounding_bias) >> 20u;
    if (code > 0x7Eu) {
        code = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | code);
}

/// Exact OCP FP8 E4M3FN -> IEEE-754 FP32 decode (matches torch.float8_e4m3fn).
STRATA_GFX1101_HD float fp8_e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }

    if (exp == 15u && mant == 7u) {
        return std::bit_cast<float>(sign | 0x7FC00000u);  // quiet NaN
    }

    const uint32_t f_exp = (exp + 120u) << 23u;
    return std::bit_cast<float>(sign | f_exp | (mant << 20u));
}

// ============================================================================
// 4. OCP MX E8M0 Scale & MXFP4 E2M1 Decoders
// ============================================================================

/// Safe OCP MX UE8M0 scale byte -> FP32 (`2^(e - 127)`).
/// Maps `e == 255` (MX NaN) to `0.0f` and `e == 0` to `2^-127` (`0x00400000`).
STRATA_GFX1101_HD float e8m0_to_f32_safe(uint8_t e) noexcept {
    if (e == 255u) {
        return 0.0f;
    }
    return ::strata::gfx1101::ext_wave4::e8m0_to_f32(e);
}

/// Branchless OCP MXFP4 E2M1 4-bit nibble -> FP32 decode via 16-entry LUT.
STRATA_GFX1101_HD constexpr float e2m1_decode_f32(uint8_t nibble) noexcept {
    if (!std::is_constant_evaluated()) {
        return ::strata::gfx1101::ext_wave4::mxfp4_e2m1_to_f32_branchless(
            static_cast<uint32_t>(nibble) & 0x0Fu);
    }
    constexpr float kE2m1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kE2m1Lut[static_cast<unsigned int>(nibble) & 0x0Fu];
}

/// Branchless OCP MXFP4 E2M1 pair unpack: low nibble [3:0] -> `lo`, high nibble [7:4] -> `hi`.
STRATA_GFX1101_HD constexpr void unpack_e2m1_pair_f32(
    uint8_t packed_byte,
    float& lo,
    float& hi) noexcept {
    lo = e2m1_decode_f32(packed_byte);
    hi = e2m1_decode_f32(static_cast<uint8_t>(packed_byte >> 4u));
}

/// Zero-LDS in-VGPR unpack of 8 packed OCP MXFP4 E2M1 nibbles from a single `uint32_t`
/// into 8 scaled FP32 values.
STRATA_GFX1101_HD constexpr void unpack_mxfp4_u32_in_vgpr(
    uint32_t packed_8x4b,
    float (&out)[8],
    float scale = 1.0f) noexcept {
    for (unsigned int i = 0u; i < 8u; ++i) {
        const uint8_t nib = static_cast<uint8_t>((packed_8x4b >> (i * 4u)) & 0x0Fu);
        out[i] = e2m1_decode_f32(nib) * scale;
    }
}

/// Array-returning overload of `unpack_mxfp4_u32_in_vgpr`.
STRATA_GFX1101_HD constexpr std::array<float, 8> unpack_mxfp4_u32_in_vgpr(
    uint32_t packed_8x4b,
    float scale = 1.0f) noexcept {
    std::array<float, 8> out{};
    for (unsigned int i = 0u; i < 8u; ++i) {
        const uint8_t nib = static_cast<uint8_t>((packed_8x4b >> (i * 4u)) & 0x0Fu);
        out[i] = e2m1_decode_f32(nib) * scale;
    }
    return out;
}

// ============================================================================
// 5. Q4_K 6-bit Scale/Min Unpacking & ROCm#6126-Safe sudot4
// ============================================================================

/// Unpacks 6-bit sub-block scale and min for Q4_K sub-block `j` in [0, 7]
/// from the 12-byte packed `scales12` array (ggml `get_scale_min_k4` layout).
STRATA_GFX1101_HD constexpr void q4k_unpack_scale_min(
    int j,
    const uint8_t* scales12,
    uint8_t& out_scale,
    uint8_t& out_min) noexcept {
    if (j < 4) {
        out_scale = static_cast<uint8_t>(scales12[j] & 63u);
        out_min   = static_cast<uint8_t>(scales12[j + 4] & 63u);
    } else {
        out_scale = static_cast<uint8_t>((scales12[j + 4] & 0x0Fu) |
                                         ((scales12[j - 4] >> 6u) << 4u));
        out_min   = static_cast<uint8_t>((scales12[j + 4] >> 4u) |
                                         ((scales12[j] >> 6u) << 4u));
    }
}

// Tile16 Q4_K/Q5_K stores metadata in three little-endian words per lane.
// Each output byte holds one six-bit value for subblocks 0..3 or 4..7.
struct QkScaleMinWords {
    uint32_t sc_lo, sc_hi, m_lo, m_hi;
};

STRATA_GFX1101_HD constexpr QkScaleMinWords qk_unpack_scale_min_words(
    uint32_t scales, uint32_t mins, uint32_t nibbles) noexcept {
    return {
        scales & 0x3f3f3f3fu,
        (nibbles & 0x0f0f0f0fu) | ((scales >> 2) & 0x30303030u),
        mins & 0x3f3f3f3fu,
        ((nibbles >> 4) & 0x0f0f0f0fu) | ((mins >> 2) & 0x30303030u),
    };
}

/// Signed 4xINT8 dot product accumulated into `acc`:
///   `acc + sum_{i=0..3} int8(a[i]) * int8(b[i])`
/// Uses `__builtin_amdgcn_sudot4(true, a, true, b, acc, false)` on GFX11
/// (ROCm#6126 safe; never uses raw inline asm `v_dot4_i32_i8`).
STRATA_GFX1101_HD int32_t sudot4_safe(int32_t a, int32_t b, int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t uacc = static_cast<uint32_t>(acc);
    for (unsigned int i = 0u; i < 4u; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((ua >> (i * 8u)) & 0xffu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((ub >> (i * 8u)) & 0xffu));
        uacc += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int32_t>(uacc);
#endif
}

// ============================================================================
// 6. Order-Preserving IEEE-754 Float <-> Uint32 Bijection
// ============================================================================

/// Maps IEEE-754 FP32 to an unsigned 32-bit integer preserving total order
/// (`a < b` => `float_to_ordered_u32(a) < float_to_ordered_u32(b)`).
/// Normalizes `-0.0f` to `+0.0f`; maps NaN to `0u`.
STRATA_GFX1101_HD uint32_t float_to_ordered_u32(float f) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (bits == 0x80000000u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/// Inverse of `float_to_ordered_u32`: restores the IEEE-754 FP32 value.
STRATA_GFX1101_HD float ordered_u32_to_float(uint32_t u) noexcept {
    const uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return std::bit_cast<float>(bits);
}

}  // namespace strata::gfx1101::cvt
