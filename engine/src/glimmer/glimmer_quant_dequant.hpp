#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 1: Quantized Weight Dequantization & Dot Product
//
// Provides exact align-safe host dequantizers and FP64-accumulated dot products
// across all Muse Glimmer 1.5 GGUF tensor formats:
//   - F32, F16, BF16
//   - Q4_0 (18 B / 32), Q8_0 (34 B / 32)
//   - Q3_K (110 B / 256), Q4_K (144 B / 256), Q5_K (176 B / 256), Q6_K (210 B / 256)
//   - IQ3_XXS (98 B / 256), IQ3_S (110 B / 256)
//
// Zero-copy binding: consumes LoadedTensorView::payload() directly via
// glimmer_mckp_quant_dispatch.hpp without expanding 30B weights to F32.
// Read-only reuse of strata/quant/strata-quant-common.h codebooks.
// ============================================================================

#include "glimmer_mckp_quant_dispatch.hpp"
#include "glimmer_weight_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace strata::glimmer::quant {

// ============================================================================
// Align-Safe Little-Endian Readers & FP16 / BF16 Sanitized Converters
// ============================================================================
[[nodiscard]] inline uint16_t read_le_u16(const uint8_t* p) noexcept {
  uint16_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline uint32_t read_le_u32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float read_le_f32(const uint8_t* p) noexcept {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return std::isfinite(v) ? v : 0.0f;
}

[[nodiscard]] inline float sanitize_f32(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

// IEEE-754 binary16 -> binary32 with NaN/Inf/negative-zero/subnormal safety.
[[nodiscard]] inline float fp16_to_fp32_safe(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

  if (exp == 0x1FU) {
    // NaN or Inf -> sanitize to 0.0f
    return 0.0f;
  }
  if (exp == 0U) {
    if (mant == 0U) {
      // +0.0 or -0.0 -> canonical +0.0f
      return 0.0f;
    }
    // Subnormal binary16: (-1)^s * 2^-14 * (mant / 1024) (exact power-of-2 multiply, no libm)
    const float val = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (sign != 0U) ? -val : val;
  }
  const uint32_t f32_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return std::isfinite(out) ? out : 0.0f;
}

[[nodiscard]] inline float bf16_to_fp32_safe(uint16_t b) noexcept {
  const uint32_t exp = static_cast<uint32_t>((b >> 7U) & 0xFFU);
  if (exp == 0xFFU) return 0.0f;  // NaN / Inf
  if (exp == 0U && (b & 0x7FU) == 0U) return 0.0f;
  const uint32_t bits = static_cast<uint32_t>(b) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return std::isfinite(out) ? out : 0.0f;
}

[[nodiscard]] inline uint16_t fp32_to_fp16_safe(float f) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
  const uint32_t mag = bits & 0x7FFFFFFFU;
  // Wave s11p34: single-range branchless normal FP16 RNE fast path (mag in [2^-14, 65504]).
  if ((mag - 0x38800000U) < (0x477FF000U - 0x38800000U)) {
    const uint32_t rounded = mag + 0xC8000FFFU + ((mag >> 13U) & 1U);
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(rounded >> 13U));
  }
  if ((mag & 0x7F800000U) == 0x7F800000U || mag == 0U) return 0U;  // NaN/Inf/0 -> 0
  if (mag >= 0x477FF000U) return static_cast<uint16_t>(sign | 0x7BFFU);  // clamp max finite
  if (mag < 0x33000000U) return 0U;  // below half of min FP16 subnormal
  // Subnormal RNE path: mag in [2^-25, 2^-14)
  const int32_t exp = static_cast<int32_t>(mag >> 23U) - 127;
  const uint32_t mant = (mag & 0x7FFFFFU) | 0x800000U;
  const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
  const uint32_t half = 1U << (shift - 1U);
  const uint32_t rem = mant & ((1U << shift) - 1U);
  uint32_t sub = mant >> shift;
  if (rem > half || (rem == half && (sub & 1U) != 0U)) ++sub;
  return (sub == 0U) ? 0U : static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
}

// ============================================================================
// Exact Row Dequantizers (2-Byte Align-Safe via memcpy)
// ============================================================================
inline bool dequantize_row_f32(const uint8_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = read_le_f32(src + i * 4U);
  }
  return true;
}

inline bool dequantize_row_f16(const uint8_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = fp16_to_fp32_safe(read_le_u16(src + i * 2U));
  }
  return true;
}

inline bool dequantize_row_bf16(const uint8_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = bf16_to_fp32_safe(read_le_u16(src + i * 2U));
  }
  return true;
}

inline bool dequantize_row_q4_0(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 32U) != 0U) return false;
  const size_t nb = n / 32U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q4_0);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint8_t* qs = blk + 2U;
    float* out = dst + b * 32U;
    for (size_t j = 0; j < 16U; ++j) {
      const int32_t lo = static_cast<int32_t>(qs[j] & 0x0FU) - 8;
      const int32_t hi = static_cast<int32_t>(qs[j] >> 4U) - 8;
      out[j] = d * static_cast<float>(lo);
      out[j + 16U] = d * static_cast<float>(hi);
    }
  }
  return true;
}

inline bool dequantize_row_q8_0(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 32U) != 0U) return false;
  const size_t nb = n / 32U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q8_0);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint8_t* qs = blk + 2U;
    float* out = dst + b * 32U;
    for (size_t j = 0; j < 32U; ++j) {
      const int8_t q = static_cast<int8_t>(qs[j]);
      out[j] = d * static_cast<float>(q);
    }
  }
  return true;
}

inline bool dequantize_row_q4_k(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q4_K);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const float dmin = fp16_to_fp32_safe(read_le_u16(blk + 2U));
    const uint8_t* sc = blk + 4U;
    const uint8_t* qs = blk + 16U;
    float* out = dst + b * 256U;

    auto get_scale_min = [&](size_t j, uint8_t& scale, uint8_t& minv) noexcept {
      if (j < 4U) {
        scale = sc[j] & 63U;
        minv = sc[j + 4U] & 63U;
      } else {
        scale = static_cast<uint8_t>((sc[j + 4U] & 0x0FU) | ((sc[j - 4U] >> 6U) << 4U));
        minv = static_cast<uint8_t>((sc[j + 4U] >> 4U) | ((sc[j] >> 6U) << 4U));
      }
    };

    size_t is = 0U;
    for (size_t j = 0; j < 256U; j += 64U) {
      uint8_t sc1 = 0U, m1 = 0U, sc2 = 0U, m2 = 0U;
      get_scale_min(is + 0U, sc1, m1);
      get_scale_min(is + 1U, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float dm1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float dm2 = dmin * static_cast<float>(m2);
      const uint8_t* q = qs + (j / 2U);
      for (size_t l = 0; l < 32U; ++l) {
        out[j + l] = d1 * static_cast<float>(q[l] & 0x0FU) - dm1;
        out[j + 32U + l] = d2 * static_cast<float>(q[l] >> 4U) - dm2;
      }
      is += 2U;
    }
  }
  return true;
}

inline bool dequantize_row_q5_k(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q5_K);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const float dmin = fp16_to_fp32_safe(read_le_u16(blk + 2U));
    const uint8_t* sc = blk + 4U;
    const uint8_t* qh = blk + 16U;
    const uint8_t* qs = blk + 48U;
    float* out = dst + b * 256U;

    auto get_scale_min = [&](size_t j, uint8_t& scale, uint8_t& minv) noexcept {
      if (j < 4U) {
        scale = sc[j] & 63U;
        minv = sc[j + 4U] & 63U;
      } else {
        scale = static_cast<uint8_t>((sc[j + 4U] & 0x0FU) | ((sc[j - 4U] >> 6U) << 4U));
        minv = static_cast<uint8_t>((sc[j + 4U] >> 4U) | ((sc[j] >> 6U) << 4U));
      }
    };

    size_t is = 0U;
    uint8_t u1 = 1U;
    uint8_t u2 = 2U;
    for (size_t j = 0; j < 256U; j += 64U) {
      uint8_t sc1 = 0U, m1 = 0U, sc2 = 0U, m2 = 0U;
      get_scale_min(is + 0U, sc1, m1);
      get_scale_min(is + 1U, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float dm1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float dm2 = dmin * static_cast<float>(m2);
      const uint8_t* q = qs + (j / 2U);
      for (size_t l = 0; l < 32U; ++l) {
        const uint8_t h1 = (qh[l] & u1) ? 16U : 0U;
        const uint8_t h2 = (qh[l] & u2) ? 16U : 0U;
        out[j + l] = d1 * static_cast<float>((q[l] & 0x0FU) + h1) - dm1;
        out[j + 32U + l] = d2 * static_cast<float>((q[l] >> 4U) + h2) - dm2;
      }
      is += 2U;
      u1 = static_cast<uint8_t>(u1 << 2U);
      u2 = static_cast<uint8_t>(u2 << 2U);
    }
  }
  return true;
}

inline bool dequantize_row_q3_k(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q3_K);
    const uint8_t* hmask = blk;          // 32 B
    const uint8_t* qs = blk + 32U;       // 64 B
    const uint8_t* sc_raw = blk + 96U;   // 12 B
    const float d_all = fp16_to_fp32_safe(read_le_u16(blk + 108U));

    uint32_t aux[4] = {};
    aux[0] = read_le_u32(sc_raw + 0U);
    aux[1] = read_le_u32(sc_raw + 4U);
    aux[2] = read_le_u32(sc_raw + 8U);
    constexpr uint32_t kmask1 = 0x03030303U;
    constexpr uint32_t kmask2 = 0x0F0F0F0FU;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
    aux[3] = ((aux[1] >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2U) & kmask1) << 4U);

    int8_t scales[16] = {};
    for (size_t i = 0; i < 4U; ++i) {
      scales[i * 4U + 0U] = static_cast<int8_t>((aux[i] >> 0U) & 0xFFU);
      scales[i * 4U + 1U] = static_cast<int8_t>((aux[i] >> 8U) & 0xFFU);
      scales[i * 4U + 2U] = static_cast<int8_t>((aux[i] >> 16U) & 0xFFU);
      scales[i * 4U + 3U] = static_cast<int8_t>((aux[i] >> 24U) & 0xFFU);
    }

    float* out = dst + b * 256U;
    size_t is = 0U;
    uint8_t m = 1U;
    for (size_t n128 = 0; n128 < 256U; n128 += 128U) {
      const uint8_t* q = qs + (n128 / 4U);
      int shift = 0;
      for (size_t j = 0; j < 4U; ++j) {
        const float dl0 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
        for (size_t l = 0; l < 16U; ++l) {
          const int32_t v = static_cast<int32_t>((q[l] >> shift) & 3U) -
                            ((hmask[l] & m) ? 0 : 4);
          out[n128 + j * 32U + l] = dl0 * static_cast<float>(v);
        }
        const float dl1 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
        for (size_t l = 0; l < 16U; ++l) {
          const int32_t v = static_cast<int32_t>((q[l + 16U] >> shift) & 3U) -
                            ((hmask[l + 16U] & m) ? 0 : 4);
          out[n128 + j * 32U + 16U + l] = dl1 * static_cast<float>(v);
        }
        shift += 2;
        m = static_cast<uint8_t>(m << 1U);
      }
    }
  }
  return true;
}

inline bool dequantize_row_q6_k(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_q6_K);
    const uint8_t* ql = blk;              // 128 B
    const uint8_t* qh = blk + 128U;       // 64 B
    const uint8_t* sc_raw = blk + 192U;   // 16 B
    const float d = fp16_to_fp32_safe(read_le_u16(blk + 208U));
    float* out = dst + b * 256U;

    for (size_t n128 = 0; n128 < 256U; n128 += 128U) {
      const uint8_t* ql_p = ql + (n128 / 2U);
      const uint8_t* qh_p = qh + (n128 / 4U);
      const uint8_t* sc_p = sc_raw + (n128 / 16U);
      float* y = out + n128;
      for (size_t l = 0; l < 32U; ++l) {
        const size_t is = l / 16U;
        const int32_t q1 = static_cast<int32_t>((ql_p[l] & 0x0FU) | (((qh_p[l] >> 0U) & 3U) << 4U)) - 32;
        const int32_t q2 = static_cast<int32_t>((ql_p[l + 32U] & 0x0FU) | (((qh_p[l] >> 2U) & 3U) << 4U)) - 32;
        const int32_t q3 = static_cast<int32_t>((ql_p[l] >> 4U) | (((qh_p[l] >> 4U) & 3U) << 4U)) - 32;
        const int32_t q4 = static_cast<int32_t>((ql_p[l + 32U] >> 4U) | (((qh_p[l] >> 6U) & 3U) << 4U)) - 32;
        y[l + 0U]  = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 0U])) * static_cast<float>(q1);
        y[l + 32U] = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 2U])) * static_cast<float>(q2);
        y[l + 64U] = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 4U])) * static_cast<float>(q3);
        y[l + 96U] = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 6U])) * static_cast<float>(q4);
      }
    }
  }
  return true;
}

inline bool dequantize_row_iq3_xxs(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_iq3_xxs);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint8_t* q3 = blk + 2U;
    const uint8_t* ss = blk + 66U;
    float* out = dst + b * 256U;
    for (size_t ib32 = 0; ib32 < 8U; ++ib32) {
      const uint32_t aux32 = read_le_u32(ss + ib32 * 4U);
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
      for (size_t l = 0; l < 4U; ++l) {
        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7U * l)) & 0x7FU];
        const uint32_t g1 = iq3xxs_grid[q3[ib32 * 8U + 2U * l]];
        const uint32_t g2 = iq3xxs_grid[q3[ib32 * 8U + 2U * l + 1U]];
        float* y = out + ib32 * 32U + l * 8U;
        for (size_t j = 0; j < 4U; ++j) {
          const float v1 = static_cast<float>((g1 >> (8U * j)) & 0xFFU);
          const float v2 = static_cast<float>((g2 >> (8U * j)) & 0xFFU);
          y[j] = db * v1 * (((signs & kmask_iq2xs[j]) != 0U) ? -1.0f : 1.0f);
          y[j + 4U] = db * v2 * (((signs & kmask_iq2xs[j + 4U]) != 0U) ? -1.0f : 1.0f);
        }
      }
    }
  }
  return true;
}

inline bool dequantize_row_iq3_s(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % 256U) != 0U) return false;
  const size_t nb = n / 256U;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * sizeof(block_iq3_s);
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint8_t* qs = blk + 2U;       // 64 B
    const uint8_t* qh = blk + 66U;      // 8 B
    const uint8_t* signs = blk + 74U;   // 32 B
    const uint8_t* scales = blk + 106U; // 4 B
    float* out = dst + b * 256U;

    for (size_t ib32 = 0; ib32 < 8U; ++ib32) {
      const uint8_t sc_byte = scales[ib32 / 2U];
      const uint8_t sc4 = ((ib32 & 1U) == 0U) ? (sc_byte & 0x0FU) : (sc_byte >> 4U);
      const float db = d * (1.0f + 2.0f * static_cast<float>(sc4));
      const uint8_t qh_byte = qh[ib32];
      for (size_t l = 0; l < 4U; ++l) {
        const uint32_t i1 = static_cast<uint32_t>(qs[ib32 * 8U + 2U * l]) |
                            (static_cast<uint32_t>((qh_byte >> (2U * l)) & 1U) << 8U);
        const uint32_t i2 = static_cast<uint32_t>(qs[ib32 * 8U + 2U * l + 1U]) |
                            (static_cast<uint32_t>((qh_byte >> (2U * l + 1U)) & 1U) << 8U);
        const uint32_t g1 = iq3s_grid[i1 & 511U];
        const uint32_t g2 = iq3s_grid[i2 & 511U];
        const uint8_t sg = signs[ib32 * 4U + l];
        float* y = out + ib32 * 32U + l * 8U;
        for (size_t j = 0; j < 4U; ++j) {
          const float v1 = static_cast<float>((g1 >> (8U * j)) & 0xFFU);
          const float v2 = static_cast<float>((g2 >> (8U * j)) & 0xFFU);
          y[j] = db * v1 * (((sg & kmask_iq2xs[j]) != 0U) ? -1.0f : 1.0f);
          y[j + 4U] = db * v2 * (((sg & kmask_iq2xs[j + 4U]) != 0U) ? -1.0f : 1.0f);
        }
      }
    }
  }
  return true;
}

[[nodiscard]] inline bool dequantize_row(mckp::GgmlType type,
                                         const uint8_t* src,
                                         size_t src_bytes,
                                         float* dst,
                                         size_t n) noexcept {
  if (n == 0U) return true;
  if (src == nullptr || dst == nullptr) return false;
  const size_t need = mckp::row_bytes(type, n);
  if (need == 0U || src_bytes < need) return false;

  switch (type) {
    case mckp::GgmlType::kF32:     return dequantize_row_f32(src, dst, n);
    case mckp::GgmlType::kF16:     return dequantize_row_f16(src, dst, n);
    case mckp::GgmlType::kBF16:    return dequantize_row_bf16(src, dst, n);
    case mckp::GgmlType::kQ4_0:    return dequantize_row_q4_0(src, dst, n);
    case mckp::GgmlType::kQ8_0:    return dequantize_row_q8_0(src, dst, n);
    case mckp::GgmlType::kQ3_K:    return dequantize_row_q3_k(src, dst, n);
    case mckp::GgmlType::kQ4_K:    return dequantize_row_q4_k(src, dst, n);
    case mckp::GgmlType::kQ5_K:    return dequantize_row_q5_k(src, dst, n);
    case mckp::GgmlType::kQ6_K:    return dequantize_row_q6_k(src, dst, n);
    case mckp::GgmlType::kIQ3_XXS: return dequantize_row_iq3_xxs(src, dst, n);
    case mckp::GgmlType::kIQ3_S:   return dequantize_row_iq3_s(src, dst, n);
    case mckp::GgmlType::kQ4_1:
    case mckp::GgmlType::kQ5_0:
    case mckp::GgmlType::kQ5_1:
    case mckp::GgmlType::kIQ4_NL:
    case mckp::GgmlType::kQ2_0:
    case mckp::GgmlType::kQ2_K:
    case mckp::GgmlType::kIQ2_XXS:
    case mckp::GgmlType::kIQ2_XS:
    case mckp::GgmlType::kIQ2_S:
    case mckp::GgmlType::kIQ1_S:
    case mckp::GgmlType::kIQ1_M:
    case mckp::GgmlType::kIQ4_XS: {
      if (!mckp::dequantize_row_f32(
              type, std::span<const uint8_t>(src, need), std::span<float>(dst, n))) {
        return false;
      }
      for (size_t i = 0; i < n; ++i) {
        dst[i] = sanitize_f32(dst[i]);
      }
      return true;
    }
  }
  return false;
}

// ============================================================================
// FP64-Accumulated Quantized Dot Product & Zero-Copy Matrix-Vector Multiply
// ============================================================================
[[nodiscard]] inline bool vec_dot_quant_f32(mckp::GgmlType type,
                                            const uint8_t* w_row,
                                            size_t w_row_bytes,
                                            const float* x,
                                            size_t k,
                                            float& out_dot) noexcept {
  out_dot = 0.0f;
  if (k == 0U) return true;
  if (w_row == nullptr || x == nullptr) return false;
  const size_t need = mckp::row_bytes(type, k);
  if (need == 0U || w_row_bytes < need) return false;

  double acc = 0.0;
  // Stream in stack-local 256-float chunks (zero heap allocation on hot path)
  float buf[256];
  const auto spec = mckp::quant_spec(type);
  const size_t qk_sz = static_cast<size_t>(spec.qk);
  const size_t chunk_elems = (qk_sz == 0U || qk_sz >= 256U) ? 256U : ((256U / qk_sz) * qk_sz);
  size_t pos = 0U;
  while (pos < k) {
    const size_t rem = k - pos;
    const size_t step = (rem >= chunk_elems) ? chunk_elems : rem;
    const size_t byte_off = (pos / spec.qk) * spec.block_bytes;
    const size_t step_bytes = (step / spec.qk) * spec.block_bytes;
    if (!dequantize_row(type, w_row + byte_off, step_bytes, buf, step)) {
      return false;
    }
    for (size_t i = 0; i < step; ++i) {
      acc += static_cast<double>(buf[i]) * static_cast<double>(sanitize_f32(x[pos + i]));
    }
    pos += step;
  }
  out_dot = sanitize_f32(static_cast<float>(acc));
  return true;
}

// Zero-copy quantized matvec directly from a LoadedTensorView (no F32 weight expansion).
[[nodiscard]] inline bool matmul_quant_f32(const loader::LoadedTensorView& w_view,
                                           std::span<const float> x,
                                           std::span<float> y) noexcept {
  if (w_view.host_ptr == nullptr || w_view.byte_size == 0ULL ||
      !mckp::is_supported_ggml_type(static_cast<uint32_t>(w_view.ggml_type))) {
    return false;
  }
  const auto type = w_view.ggml_type;
  const size_t k = x.size();
  const size_t n_out = y.size();
  if (k == 0U || n_out == 0U) return false;

  const size_t rb = mckp::row_bytes(type, k);
  if (rb == 0U) return false;
  if (n_out > (std::numeric_limits<size_t>::max() / rb)) return false;
  const size_t total_need = n_out * rb;
  const auto payload = w_view.payload();
  if (payload.size() < total_need) return false;

  for (size_t row = 0; row < n_out; ++row) {
    float dot = 0.0f;
    if (!vec_dot_quant_f32(type, payload.data() + row * rb, rb, x.data(), k, dot)) {
      return false;
    }
    y[row] = dot;
  }
  return true;
}

// Zero-copy single-row embedding lookup from quantized or F16/F32 tok_embeddings.
[[nodiscard]] inline bool lookup_embedding_row(const loader::LoadedTensorView& emb_view,
                                               uint32_t token_id,
                                               std::span<float> out_h) noexcept {
  if (emb_view.host_ptr == nullptr || emb_view.byte_size == 0ULL ||
      !mckp::is_supported_ggml_type(static_cast<uint32_t>(emb_view.ggml_type))) {
    return false;
  }
  const auto type = emb_view.ggml_type;
  const size_t h = out_h.size();
  const size_t rb = mckp::row_bytes(type, h);
  if (rb == 0U) return false;
  const auto payload = emb_view.payload();
  if (static_cast<uint64_t>(token_id) > (static_cast<uint64_t>(payload.size()) / static_cast<uint64_t>(rb))) {
    return false;
  }
  const uint64_t off64 = static_cast<uint64_t>(token_id) * static_cast<uint64_t>(rb);
  if ((payload.size() - static_cast<size_t>(off64)) < rb) {
    return false;
  }
  return dequantize_row(type, payload.data() + static_cast<size_t>(off64), rb, out_h.data(), h);
}

}  // namespace strata::glimmer::quant
