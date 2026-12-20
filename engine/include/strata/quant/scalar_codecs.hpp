// engine/include/strata/quant/scalar_codecs.hpp
// Single source of truth for scalar quantization codecs, LUTs, and bit-level helpers.
#pragma once

#if __has_include("strata/kernels/bf16_bits.hpp")
#include "strata/kernels/bf16_bits.hpp"
#else
#include "../kernels/bf16_bits.hpp"
#endif
#if __has_include("strata/quant/fp16.hpp")
#include "strata/quant/fp16.hpp"
#else
#include "fp16.hpp"
#endif

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::quant {

// Re-export canonical BF16 scalar conversions into strata::quant.
using strata::kernels::bf16_from_f32;
using strata::kernels::f32_from_bf16;

/// Exact IEEE-754 binary16 -> binary32 with finite guard (Inf/NaN -> 0.0f).
/// Delegates finite values directly to canonical strata::quant::fp16_to_fp32().
inline float fp16_to_fp32_finite(uint16_t h) noexcept {
  if ((h & 0x7C00u) == 0x7C00u) {
    return 0.0f;
  }
  return fp16_to_fp32(h);
}

/// Exact OCP MX E8M0 power-of-two scale -> IEEE-754 binary32 with finite guard:
///   e == 0   -> 2^-127 (exact float32 subnormal 0x00400000)
///   1..254   -> 2^(e - 127)
///   e == 255 -> OCP MX NaN, guarded to 0.0f
inline constexpr float e8m0_to_fp32(uint8_t e) noexcept {
  if (e == 255u) {
    return 0.0f;
  }
  if (e == 0u) {
    return std::bit_cast<float>(uint32_t{0x00400000u});
  }
  const uint32_t bits = static_cast<uint32_t>(e) << 23u;
  return std::bit_cast<float>(bits);
}

/// Halved E8M0 (MXFP4) decoder matching ggml's ggml_e8m0_to_fp32_half convention.
inline constexpr float e8m0_to_fp32_half(uint8_t e) noexcept {
  if (e == 255u) {
    return 0.0f;
  }
  const uint32_t bits =
      (e < 2u) ? (uint32_t{0x00200000u} << e) : (static_cast<uint32_t>(e - 1u) << 23u);
  return std::bit_cast<float>(bits);
}

/// Encodes a positive float32 scale into the nearest power-of-two E8M0 exponent.
inline uint8_t fp32_to_e8m0(float v) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x80000000u) != 0u || (bits & 0x7FFFFFFFu) == 0u) {
    return 0u;
  }
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    return (bits & 0x007FFFFFu) != 0u ? 0u : 254u;
  }
  int exp = 0;
  const float mant = std::frexp(v, &exp);  // v = mant * 2^exp, mant in [0.5, 1.0)
  int p = exp - 1;
  if (mant >= 0.70710678f) {  // sqrt(2)/2 geometric midpoint
    ++p;
  }
  const int biased = p + 127;
  if (biased <= 0) {
    return 0u;
  }
  if (biased >= 254) {
    return 254u;
  }
  return static_cast<uint8_t>(biased);
}

/// Halved UE4M3 (NVFP4 sub-block scale) formula matching ggml's ggml_table_f32_ue4m3.
inline float ue4m3_formula(uint8_t b) noexcept {
  const uint8_t u = static_cast<uint8_t>(b & 0x7Fu);
  if (u == 0u || u == 0x7Fu) {
    return 0.0f;
  }
  const int exp = (static_cast<int>(b) >> 3) & 0xF;
  const int man = static_cast<int>(b) & 0x7;
  const float raw = (exp == 0)
                        ? std::ldexp(static_cast<float>(man), -9)
                        : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  return raw * 0.5f;
}

/// O(1) table-backed UE4M3 -> float32 decoder (halved, matching engine/src/quant/internal.hpp).
inline float ue4m3_to_fp32(uint8_t b) noexcept {
  static const std::array<float, 256> kTable = []() {
    std::array<float, 256> t{};
    for (std::size_t i = 0; i < 256u; ++i) {
      t[i] = ue4m3_formula(static_cast<uint8_t>(i));
    }
    return t;
  }();
  return kTable[b];
}

/// Exact 16-entry FP4 E2M1 LUT (OCP MXFP4 specification):
/// codes 0..7 positive, codes 8..15 negative (bit 3 = sign).
inline constexpr float kMxfp4E2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/// Exact 2x-scaled int8 FP4 E2M1 LUT ([-12, +12]) for halved-scale SIMD/VNNI paths.
inline constexpr int8_t kMxfp4E2M1Lut2xInt8[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

/// Unpacks 6-bit scale `d` and min `m` for sub-block `j` (0..7) from a 12-byte Q4_K scales array.
inline void unpack_q4_k_scales_mins(const uint8_t* scales, int j, uint8_t& d, uint8_t& m) noexcept {
  if (scales == nullptr || j < 0 || j >= 8) {
    d = 0u;
    m = 0u;
    return;
  }
  if (j < 4) {
    d = static_cast<uint8_t>(scales[j] & 63u);
    m = static_cast<uint8_t>(scales[j + 4] & 63u);
  } else {
    d = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6u) << 4u));
    m = static_cast<uint8_t>((scales[j + 4] >> 4u) | ((scales[j] >> 6u) << 4u));
  }
}

/// Expands a 7-bit IQ3_XXS sign code into an 8-bit even-parity sign mask (bit 7 = parity of bits 0..6).
inline constexpr uint8_t iq3_xxs_expand_sign7(uint8_t s7) noexcept {
  const uint32_t x = static_cast<uint32_t>(s7) & 0x7Fu;
  uint32_t p = x ^ (x >> 4u);
  p ^= (p >> 2u);
  p ^= (p >> 1u);
  return static_cast<uint8_t>(x | ((p & 1u) << 7u));
}

}  // namespace strata::quant
