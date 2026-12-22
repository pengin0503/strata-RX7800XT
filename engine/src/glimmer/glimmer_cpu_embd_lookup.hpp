#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// ============================================================================
// Muse Glimmer 1.5 30B — Wave s11p59: CPU-Resident Embedding Lookup Helper
//
// Header-only, zero-allocation, zero-static-scratch host row dequantizer for
// token_embd.weight across the 6 supported GGUF embedding formats:
//   - F32    (ggml_type =  0):   1 elem /   4 B
//   - F16    (ggml_type =  1):   1 elem /   2 B
//   - Q4_K   (ggml_type = 12): 256 elem / 144 B
//   - Q6_K   (ggml_type = 14): 256 elem / 210 B
//   - IQ4_XS (ggml_type = 23): 256 elem / 136 B
//   - BF16   (ggml_type = 30):   1 elem /   2 B
//
// Features:
//   - Strict token_id bounds guard: 0 <= token_id < vocab_size (no wraparound)
//   - Checked row-stride & total-table overflow math (no size_t wraparound)
//   - Align-safe little-endian reads via std::memcpy (safe for 2 B rows/blocks)
//   - Full NaN / Inf / -0.0f sanitization on scales and dequantized outputs
//   - Single-token (M=1, H*4 B = 26,624 B for H=6656) and batched M-token
//     lookup directly into a caller-supplied preallocated staging buffer
//     ready for hipMemcpyAsync(..., hipMemcpyHostToDevice, stream).
//
// Pure C++20, zero heap allocation, zero static mutable scratch.
// Compile target: -std=c++20 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include "glimmer_quant_dequant.hpp"

namespace strata::glimmer::embd {

// Canonical GGML tensor type IDs matching strata::glimmer::mckp::GgmlType.
enum class EmbQType : uint32_t {
  kF32    = 0U,
  kF16    = 1U,
  kQ8_0   = 8U,
  kQ4_K   = 12U,
  kQ6_K   = 14U,
  kIQ4_XS = 23U,
  kBF16   = 30U,
};

enum class LookupStatus : uint8_t {
  kOk = 0,
  kNullPointer,
  kUnsupportedType,
  kInvalidGeometry,      // hidden_size == 0, vocab_size == 0, or hidden_size % qk != 0
  kOverflow,             // row_bytes, table_bytes, or dst_elems overflow size_t
  kTableTooSmall,        // table_bytes < vocab_size * row_stride
  kTokenOutOfRange,      // token_id < 0 or token_id >= vocab_size
  kOutputBufferTooSmall, // dst_floats < M * hidden_size
};

struct RowGeometry {
  uint32_t qk = 0U;          // elements per block (1 or 256)
  uint32_t block_bytes = 0U; // bytes per block (2, 4, 136, 144, 210)
};

// Descriptor bound once at GGUF load time when STRATA_GLIMMER_EMBD_CPU=1.
struct HostEmbdTable {
  const uint8_t* data = nullptr;
  std::size_t byte_size = 0U;
  uint32_t qtype = 0U;
  uint32_t vocab_size = 0U;
  uint32_t hidden_size = 0U;
};

[[nodiscard]] constexpr RowGeometry query_row_geometry(uint32_t qtype) noexcept {
  switch (static_cast<EmbQType>(qtype)) {
    case EmbQType::kF32:    return {1U, 4U};
    case EmbQType::kF16:    return {1U, 2U};
    case EmbQType::kBF16:   return {1U, 2U};
    case EmbQType::kQ8_0:   return {32U,  34U};
    case EmbQType::kQ4_K:   return {256U, 144U};
    case EmbQType::kQ6_K:   return {256U, 210U};
    case EmbQType::kIQ4_XS: return {256U, 136U};
  }
  return {0U, 0U};
}

[[nodiscard]] constexpr bool is_supported_qtype(uint32_t qtype) noexcept {
  return query_row_geometry(qtype).qk != 0U;
}

// Checked multiplication returning false on size_t overflow.
[[nodiscard]] constexpr bool checked_mul(std::size_t a,
                                         std::size_t b,
                                         std::size_t& out) noexcept {
  if (a != 0U && b > (std::numeric_limits<std::size_t>::max() / a)) {
    out = 0U;
    return false;
  }
  out = a * b;
  return true;
}

// Computes exact byte stride per row with strict divisibility & overflow checks.
[[nodiscard]] constexpr bool checked_row_bytes(uint32_t qtype,
                                               std::size_t hidden_size,
                                               std::size_t& out_row_bytes) noexcept {
  out_row_bytes = 0U;
  const RowGeometry g = query_row_geometry(qtype);
  if (g.qk == 0U || hidden_size == 0U) {
    return false;
  }
  const std::size_t qk = static_cast<std::size_t>(g.qk);
  if ((hidden_size % qk) != 0U) {
    return false;
  }
  const std::size_t blocks = hidden_size / qk;
  return checked_mul(blocks, static_cast<std::size_t>(g.block_bytes), out_row_bytes);
}

// Validates table pointer, qtype, geometry, overflow, and backing byte_size.
[[nodiscard]] constexpr LookupStatus validate_table(const HostEmbdTable& table,
                                                    std::size_t& out_row_stride) noexcept {
  out_row_stride = 0U;
  if (table.data == nullptr) {
    return LookupStatus::kNullPointer;
  }
  if (!is_supported_qtype(table.qtype)) {
    return LookupStatus::kUnsupportedType;
  }
  if (table.vocab_size == 0U || table.hidden_size == 0U) {
    return LookupStatus::kInvalidGeometry;
  }
  std::size_t row_stride = 0U;
  if (!checked_row_bytes(table.qtype, static_cast<std::size_t>(table.hidden_size), row_stride)) {
    const RowGeometry g = query_row_geometry(table.qtype);
    const bool bad_div = (static_cast<std::size_t>(table.hidden_size) % static_cast<std::size_t>(g.qk)) != 0U;
    return bad_div ? LookupStatus::kInvalidGeometry : LookupStatus::kOverflow;
  }
  std::size_t required_bytes = 0U;
  if (!checked_mul(static_cast<std::size_t>(table.vocab_size), row_stride, required_bytes)) {
    return LookupStatus::kOverflow;
  }
  if (table.byte_size < required_bytes) {
    return LookupStatus::kTableTooSmall;
  }
  out_row_stride = row_stride;
  return LookupStatus::kOk;
}

namespace detail {

// Canonical ggml-common.h kvalues_iq4nl[16] codebook.
inline constexpr std::array<int8_t, 16> kValuesIq4Nl = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Wave s11p67: delegate align-safe LE reads and FP16/BF16 converters to glimmer_quant_dequant.hpp.
using strata::glimmer::quant::read_le_u16;

[[nodiscard]] inline float sanitize_f32(float x) noexcept {
  if (!std::isfinite(x) || x == 0.0f) {
    return 0.0f;  // canonicalizes NaN, +/-Inf, and -0.0f -> +0.0f
  }
  return x;
}

[[nodiscard]] inline float read_le_f32_safe(const uint8_t* p) noexcept {
  return sanitize_f32(strata::glimmer::quant::read_le_f32(p));
}

[[nodiscard]] inline float fp16_to_fp32_safe(uint16_t h) noexcept {
  return sanitize_f32(strata::glimmer::quant::fp16_to_fp32_safe(h));
}

[[nodiscard]] inline float bf16_to_fp32_safe(uint16_t b) noexcept {
  return sanitize_f32(strata::glimmer::quant::bf16_to_fp32_safe(b));
}

inline void dequant_row_f32(const uint8_t* src, float* dst, std::size_t n) noexcept {
  for (std::size_t i = 0U; i < n; ++i) {
    dst[i] = read_le_f32_safe(src + i * 4U);
  }
}

inline void dequant_row_f16(const uint8_t* src, float* dst, std::size_t n) noexcept {
  for (std::size_t i = 0U; i < n; ++i) {
    dst[i] = fp16_to_fp32_safe(read_le_u16(src + i * 2U));
  }
}

inline void dequant_row_bf16(const uint8_t* src, float* dst, std::size_t n) noexcept {
  for (std::size_t i = 0U; i < n; ++i) {
    dst[i] = bf16_to_fp32_safe(read_le_u16(src + i * 2U));
  }
}

inline void dequant_row_q8_0(
    const uint8_t* src, float* dst, std::size_t n) noexcept {
  constexpr std::size_t kBlockElems = 32U;
  constexpr std::size_t kBlockBytes = 34U;
  const std::size_t nb = n / kBlockElems;
  for (std::size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = src + b * kBlockBytes;
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint8_t* qs = blk + 2U;
    float* out = dst + b * kBlockElems;
    for (std::size_t j = 0; j < kBlockElems; ++j) {
      out[j] = (d * static_cast<float>(static_cast<int8_t>(qs[j]))) + 0.0f;
    }
  }
}

inline void dequant_row_q4_k(const uint8_t* src, float* dst, std::size_t n) noexcept {
  constexpr std::size_t kBlockElems = 256U;
  constexpr std::size_t kBlockBytes = 144U;
  const std::size_t nb = n / kBlockElems;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = src + b * kBlockBytes;
    const float d    = fp16_to_fp32_safe(read_le_u16(blk));
    const float dmin = fp16_to_fp32_safe(read_le_u16(blk + 2U));
    const uint8_t* sc = blk + 4U;   // 12 B
    const uint8_t* qs = blk + 16U;  // 128 B
    float* out = dst + b * kBlockElems;

    auto get_scale_min = [sc](std::size_t j, uint8_t& scale, uint8_t& minv) noexcept {
      if (j < 4U) {
        scale = static_cast<uint8_t>(sc[j] & 63U);
        minv  = static_cast<uint8_t>(sc[j + 4U] & 63U);
      } else {
        scale = static_cast<uint8_t>((sc[j + 4U] & 0x0FU) | ((sc[j - 4U] >> 6U) << 4U));
        minv  = static_cast<uint8_t>((sc[j + 4U] >> 4U) | ((sc[j] >> 6U) << 4U));
      }
    };

    std::size_t is = 0U;
    for (std::size_t j = 0U; j < kBlockElems; j += 64U) {
      uint8_t sc1 = 0U, m1 = 0U, sc2 = 0U, m2 = 0U;
      get_scale_min(is + 0U, sc1, m1);
      get_scale_min(is + 1U, sc2, m2);
      const float d1  = sanitize_f32(d * static_cast<float>(sc1));
      const float dm1 = sanitize_f32(dmin * static_cast<float>(m1));
      const float d2  = sanitize_f32(d * static_cast<float>(sc2));
      const float dm2 = sanitize_f32(dmin * static_cast<float>(m2));
      const uint8_t* q = qs + (j / 2U);
      // d1/dm1/d2/dm2 are finite FP16-derived scales (<= 65504 * 63), so outputs stay finite.
      for (std::size_t l = 0U; l < 32U; ++l) {
        out[j + l]       = (d1 * static_cast<float>(q[l] & 0x0FU) - dm1) + 0.0f;
        out[j + 32U + l] = (d2 * static_cast<float>(q[l] >> 4U) - dm2) + 0.0f;
      }
      is += 2U;
    }
  }
}

inline void dequant_row_q6_k(const uint8_t* src, float* dst, std::size_t n) noexcept {
  constexpr std::size_t kBlockElems = 256U;
  constexpr std::size_t kBlockBytes = 210U;
  const std::size_t nb = n / kBlockElems;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk    = src + b * kBlockBytes;
    const uint8_t* ql     = blk;         // 128 B
    const uint8_t* qh     = blk + 128U;  // 64 B
    const uint8_t* sc_raw = blk + 192U;  // 16 B
    const float d = fp16_to_fp32_safe(read_le_u16(blk + 208U));
    float* out = dst + b * kBlockElems;

    for (std::size_t n128 = 0U; n128 < kBlockElems; n128 += 128U) {
      const uint8_t* ql_p = ql + (n128 / 2U);
      const uint8_t* qh_p = qh + (n128 / 4U);
      const uint8_t* sc_p = sc_raw + (n128 / 16U);
      float* y = out + n128;
      for (std::size_t is = 0U; is < 2U; ++is) {
        const float dl0 = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 0U]));
        const float dl1 = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 2U]));
        const float dl2 = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 4U]));
        const float dl3 = d * static_cast<float>(static_cast<int8_t>(sc_p[is + 6U]));
        const std::size_t l0 = is * 16U;
        for (std::size_t l = l0; l < l0 + 16U; ++l) {
          const int32_t q1 = static_cast<int32_t>((ql_p[l] & 0x0FU)       | (((qh_p[l] >> 0U) & 3U) << 4U)) - 32;
          const int32_t q2 = static_cast<int32_t>((ql_p[l + 32U] & 0x0FU) | (((qh_p[l] >> 2U) & 3U) << 4U)) - 32;
          const int32_t q3 = static_cast<int32_t>((ql_p[l] >> 4U)         | (((qh_p[l] >> 4U) & 3U) << 4U)) - 32;
          const int32_t q4 = static_cast<int32_t>((ql_p[l + 32U] >> 4U)   | (((qh_p[l] >> 6U) & 3U) << 4U)) - 32;
          y[l + 0U]  = (dl0 * static_cast<float>(q1)) + 0.0f;
          y[l + 32U] = (dl1 * static_cast<float>(q2)) + 0.0f;
          y[l + 64U] = (dl2 * static_cast<float>(q3)) + 0.0f;
          y[l + 96U] = (dl3 * static_cast<float>(q4)) + 0.0f;
        }
      }
    }
  }
}

inline void dequant_row_iq4_xs(const uint8_t* src, float* dst, std::size_t n) noexcept {
  constexpr std::size_t kBlockElems = 256U;
  constexpr std::size_t kBlockBytes = 136U;
  const std::size_t nb = n / kBlockElems;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = src + b * kBlockBytes;
    const float d = fp16_to_fp32_safe(read_le_u16(blk));
    const uint16_t scales_h = read_le_u16(blk + 2U);
    const uint8_t* scales_l = blk + 4U;  // 4 B
    const uint8_t* qs       = blk + 8U;  // 128 B
    float* y = dst + b * kBlockElems;

    for (std::size_t ib = 0U; ib < 8U; ++ib) {
      const uint32_t sl = static_cast<uint32_t>((scales_l[ib / 2U] >> (4U * (ib % 2U))) & 0x0FU);
      const uint32_t sh = static_cast<uint32_t>(((scales_h >> (2U * ib)) & 0x03U) << 4U);
      const int32_t ls  = static_cast<int32_t>(sl | sh) - 32;
      const float dl = sanitize_f32(d * static_cast<float>(ls));
      for (std::size_t j = 0U; j < 16U; ++j) {
        y[j]       = (dl * static_cast<float>(kValuesIq4Nl[qs[j] & 0x0FU])) + 0.0f;
        y[j + 16U] = (dl * static_cast<float>(kValuesIq4Nl[qs[j] >> 4U])) + 0.0f;
      }
      y  += 32U;
      qs += 16U;
    }
  }
}

inline void dispatch_dequant_row(uint32_t qtype,
                                 const uint8_t* src,
                                 float* dst,
                                 std::size_t hidden_size) noexcept {
  switch (static_cast<EmbQType>(qtype)) {
    case EmbQType::kF32:    dequant_row_f32(src, dst, hidden_size);    return;
    case EmbQType::kF16:    dequant_row_f16(src, dst, hidden_size);    return;
    case EmbQType::kBF16:   dequant_row_bf16(src, dst, hidden_size);   return;
    case EmbQType::kQ8_0:   dequant_row_q8_0(src, dst, hidden_size);   return;
    case EmbQType::kQ4_K:   dequant_row_q4_k(src, dst, hidden_size);   return;
    case EmbQType::kQ6_K:   dequant_row_q6_k(src, dst, hidden_size);   return;
    case EmbQType::kIQ4_XS: dequant_row_iq4_xs(src, dst, hidden_size); return;
  }
}

}  // namespace detail

// Single-token lookup (M = 1). Writes exactly table.hidden_size floats
// (for Glimmer 1.5 30B H=6656 -> 26,624 B) into caller-supplied dst_row.
// Zero allocation, zero static scratch, strict token_id in [0, vocab_size).
[[nodiscard]] inline LookupStatus lookup_embd_row(const HostEmbdTable& table,
                                                  int32_t token_id,
                                                  std::span<float> dst_row) noexcept {
  std::size_t row_stride = 0U;
  const LookupStatus vs = validate_table(table, row_stride);
  if (vs != LookupStatus::kOk) {
    return vs;
  }
  if (dst_row.data() == nullptr) {
    return LookupStatus::kNullPointer;
  }
  const std::size_t h = static_cast<std::size_t>(table.hidden_size);
  if (dst_row.size() < h) {
    return LookupStatus::kOutputBufferTooSmall;
  }
  if (token_id < 0 || static_cast<uint32_t>(token_id) >= table.vocab_size) {
    return LookupStatus::kTokenOutOfRange;
  }
  std::size_t byte_off = 0U;
  if (!checked_mul(static_cast<std::size_t>(static_cast<uint32_t>(token_id)), row_stride, byte_off)) {
    return LookupStatus::kOverflow;
  }
  detail::dispatch_dequant_row(table.qtype, table.data + byte_off, dst_row.data(), h);
  return LookupStatus::kOk;
}

// Batched M-token lookup directly into a caller-supplied preallocated host
// staging buffer (row-major [M, hidden_size], ready for hipMemcpyAsync H2D).
// Validates ALL token IDs and total output capacity before writing any row.
[[nodiscard]] inline LookupStatus lookup_embd_batch(const HostEmbdTable& table,
                                                    std::span<const int32_t> token_ids,
                                                    std::span<float> dst_staging) noexcept {
  std::size_t row_stride = 0U;
  const LookupStatus vs = validate_table(table, row_stride);
  if (vs != LookupStatus::kOk) {
    return vs;
  }
  const std::size_t m = token_ids.size();
  if (m == 0U) {
    return LookupStatus::kOk;
  }
  if (dst_staging.data() == nullptr) {
    return LookupStatus::kNullPointer;
  }
  const std::size_t h = static_cast<std::size_t>(table.hidden_size);
  std::size_t total_floats = 0U;
  if (!checked_mul(m, h, total_floats)) {
    return LookupStatus::kOverflow;
  }
  if (dst_staging.size() < total_floats) {
    return LookupStatus::kOutputBufferTooSmall;
  }
  // Pre-validate every token_id before mutating staging memory.
  for (std::size_t t = 0U; t < m; ++t) {
    const int32_t tid = token_ids[t];
    if (tid < 0 || static_cast<uint32_t>(tid) >= table.vocab_size) {
      return LookupStatus::kTokenOutOfRange;
    }
  }
  for (std::size_t t = 0U; t < m; ++t) {
    const std::size_t tid = static_cast<std::size_t>(static_cast<uint32_t>(token_ids[t]));
    // validate_table() already proved vocab_size * row_stride <= table.n_bytes and tid < vocab_size.
    const std::size_t byte_off = tid * row_stride;
    detail::dispatch_dequant_row(table.qtype,
                                 table.data + byte_off,
                                 dst_staging.data() + t * h,
                                 h);
  }
  return LookupStatus::kOk;
}

}  // namespace strata::glimmer::embd
