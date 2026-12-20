#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 6: Integer-Only Trellis Dequantization
//
// Opt-in high-efficiency port of ikawrakow/ik_llama.cpp Trellis quantization
// formats alongside Magnitude-IQ3_XXS:
//   - IQ2_KT (type 153, QK_K=256, 68 B/block + 4 B FP32 row scale)
//   - IQ3_KT (type 154, QK_K=256, 100 B/block + 4 B FP32 row scale)
//   - IQ4_KT (type 155, QK_K=256, 128 B/block + 4 B FP32 row scale; layout/spec)
//   - IQ3_KS (type 156, QK_K=256, 102 B/block + 2 B FP16 row scale)
//
// Reference commit:
//   ikawrakow/ik_llama.cpp @ bd8c4cde42e7974922c4a43ea3d5232f36090b60
//     - ggml/include/ggml.h           (enum GGML_TYPE_IQ{2,3,4}_KT, IQ3_KS)
//     - ggml/src/ggml-common.h        (block_*, iq4k_values, iq3nl_values)
//     - ggml/src/ggml-cuda/convert.cu (trellis_next_int, dequantize_block_*)
//
// Safety guarantees:
//   - Align-safe reads exclusively via std::memcpy (zero UB, zero strict aliasing)
//   - Integer-only trellis state transition (unsigned 32-bit modular LCG + dp4a sum)
//   - Strict bounds/alignment/truncation rejection on every entry point
//   - Zero heap allocations on dequantize / dot / matvec hot paths
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_quant_dequant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>

namespace strata::glimmer::trellis {

// ============================================================================
// Exact GGML Type IDs (verified from ik_llama.cpp ggml/include/ggml.h)
// ============================================================================
inline constexpr int32_t kGgmlTypeIq2Kt = 153;
inline constexpr int32_t kGgmlTypeIq3Kt = 154;
inline constexpr int32_t kGgmlTypeIq4Kt = 155;
inline constexpr int32_t kGgmlTypeIq3Ks = 156;

inline constexpr std::size_t kTrellisSuperBlockSize = 256U;  // QK_K

enum class TrellisFormat : int32_t {
  kIq2Kt = kGgmlTypeIq2Kt,
  kIq3Kt = kGgmlTypeIq3Kt,
  kIq4Kt = kGgmlTypeIq4Kt,
  kIq3Ks = kGgmlTypeIq3Ks,
};

struct TrellisBlockSpec {
  TrellisFormat format;
  std::string_view name;
  uint16_t qk;                 // elements per super-block (256)
  uint16_t block_bytes;        // exact sizeof(block_*) without row scale prefix
  uint16_t row_scale_bytes;    // 4 B FP32 for KT, 2 B FP16 for KS
  float effective_bpw;         // asymptotic bits/weight (excl. per-row scale)
  bool has_dequantizer;        // true for IQ2_KT, IQ3_KT, IQ3_KS
};

[[nodiscard]] constexpr TrellisBlockSpec trellis_spec(TrellisFormat fmt) noexcept {
  switch (fmt) {
    case TrellisFormat::kIq2Kt:
      return {fmt, "IQ2_KT", 256U, 68U, 4U, 2.125f, true};
    case TrellisFormat::kIq3Kt:
      return {fmt, "IQ3_KT", 256U, 100U, 4U, 3.125f, true};
    case TrellisFormat::kIq4Kt:
      return {fmt, "IQ4_KT", 256U, 128U, 4U, 4.000f, false};
    case TrellisFormat::kIq3Ks:
      return {fmt, "IQ3_KS", 256U, 102U, 2U, 3.1875f, true};
  }
  return {fmt, "UNKNOWN", 0U, 0U, 0U, 0.0f, false};
}

[[nodiscard]] constexpr bool is_trellis_ggml_type(int32_t raw_type) noexcept {
  return raw_type == kGgmlTypeIq2Kt || raw_type == kGgmlTypeIq3Kt ||
         raw_type == kGgmlTypeIq4Kt || raw_type == kGgmlTypeIq3Ks;
}

[[nodiscard]] constexpr bool is_supported_trellis_decode_type(int32_t raw_type) noexcept {
  return raw_type == kGgmlTypeIq2Kt || raw_type == kGgmlTypeIq3Kt ||
         raw_type == kGgmlTypeIq3Ks;
}

// Exact encoded byte size for a single row of `n_in` elements:
//   row_bytes = row_scale_bytes + (n_in / QK_K) * block_bytes
// Returns 0 on invalid format, non-multiple of QK_K, zero n_in, or overflow.
[[nodiscard]] constexpr std::size_t trellis_row_bytes(TrellisFormat fmt,
                                                      std::size_t n_in) noexcept {
  const auto spec = trellis_spec(fmt);
  if (spec.qk == 0U || spec.block_bytes == 0U || n_in == 0U ||
      (n_in % static_cast<std::size_t>(spec.qk)) != 0U) {
    return 0U;
  }
  const std::size_t nb = n_in / static_cast<std::size_t>(spec.qk);
  const std::size_t bb = static_cast<std::size_t>(spec.block_bytes);
  const std::size_t prefix = static_cast<std::size_t>(spec.row_scale_bytes);
  if (nb > (std::numeric_limits<std::size_t>::max() / bb)) {
    return 0U;
  }
  const std::size_t blocks_bytes = nb * bb;
  if (blocks_bytes > (std::numeric_limits<std::size_t>::max() - prefix)) {
    return 0U;
  }
  return prefix + blocks_bytes;
}

// ============================================================================
// Exact Align-Safe Super-Block Layouts (QK_K = 256)
// Mirrors ikawrakow/ik_llama.cpp ggml/src/ggml-common.h byte-for-byte.
// ============================================================================
struct BlockIq2Kt {
  uint8_t scales[kTrellisSuperBlockSize / 64U];  // 4 B: packed 4-bit scale indices into kIq4kValues[0..15]
  uint8_t ql[kTrellisSuperBlockSize / 4U];       // 64 B: 32 x uint16_t little-endian trellis seeds
};
static_assert(sizeof(BlockIq2Kt) == 68U, "BlockIq2Kt must be 68 bytes");
static_assert(sizeof(BlockIq2Kt) == trellis_spec(TrellisFormat::kIq2Kt).block_bytes);

struct BlockIq3Kt {
  uint8_t scales[kTrellisSuperBlockSize / 64U];  // 4 B: packed 4-bit linear scales [0..15]
  uint8_t ql[kTrellisSuperBlockSize / 4U];       // 64 B: 32 x uint16_t little-endian trellis seeds
  uint8_t qh[kTrellisSuperBlockSize / 8U];       // 32 B: sign bits (1 bit/element, striped by group)
};
static_assert(sizeof(BlockIq3Kt) == 100U, "BlockIq3Kt must be 100 bytes");
static_assert(sizeof(BlockIq3Kt) == trellis_spec(TrellisFormat::kIq3Kt).block_bytes);

struct BlockIq4Kt {
  uint32_t qs[kTrellisSuperBlockSize / 8U];      // 128 B: packed 4-bit trellis state & scales
};
static_assert(sizeof(BlockIq4Kt) == 128U, "BlockIq4Kt must be 128 bytes");
static_assert(sizeof(BlockIq4Kt) == trellis_spec(TrellisFormat::kIq4Kt).block_bytes);

struct BlockIq3Ks {
  uint16_t extra;                                // 2 B: 5th scale bits (low byte) + codebook select (high byte)
  uint8_t scales[kTrellisSuperBlockSize / 64U];  // 4 B: packed 4-bit low scale bits
  uint8_t qs[kTrellisSuperBlockSize / 4U];       // 64 B: 2 low quant bits per element
  uint8_t qh[kTrellisSuperBlockSize / 8U];       // 32 B: 1 high quant bit per element
};
static_assert(sizeof(BlockIq3Ks) == 102U, "BlockIq3Ks must be 102 bytes");
static_assert(sizeof(BlockIq3Ks) == trellis_spec(TrellisFormat::kIq3Ks).block_bytes);

// ============================================================================
// Exact Integer Codebooks from ikawrakow/ik_llama.cpp ggml/src/ggml-common.h
// ============================================================================
inline constexpr std::array<int8_t, 16> kIq3nlValues = {
    -63, -40, -23, -10, 1, 13, 28, 47,
    -59, -36, -19,  -6, 5, 17, 32, 51,
};

inline constexpr std::array<int8_t, 32> kIq4kValues = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    -123, -100, -79, -61, -45, -31, -18,  -6, 5, 17, 29, 42, 57, 73, 93, 117,
};

// ============================================================================
// Integer-Only Trellis State-Transition Decoder (zero float LUTs, zero UB)
// Exact port of ik_llama.cpp trellis_next_int(uint32_t& val):
//   val = 0xCBAC1FEDu * val;
//   return dp4a(val & 0x3F3F3F3Fu, 0x01010101u, -126);
// Unsigned 32-bit multiplication is strictly defined mod 2^32 in C++20.
// Output range: [-126, +126].
// ============================================================================
inline constexpr uint32_t kTrellisLcgMult = 0xCBAC1FEDU;
inline constexpr uint32_t kTrellisSeedOffset = 4096U;
inline constexpr float kIq2KtScaleMult = 1.05f;
inline constexpr float kIq3KtScaleMult = 1.01f;

[[nodiscard]] constexpr int32_t trellis_next_int(uint32_t& state) noexcept {
  state *= kTrellisLcgMult;
  const uint32_t masked = state & 0x3F3F3F3FU;
  const int32_t sum = static_cast<int32_t>((masked >> 0U) & 0xFFU) +
                      static_cast<int32_t>((masked >> 8U) & 0xFFU) +
                      static_cast<int32_t>((masked >> 16U) & 0xFFU) +
                      static_cast<int32_t>((masked >> 24U) & 0xFFU);
  return sum - 126;
}

[[nodiscard]] constexpr uint32_t trellis_abs_i32(int32_t v) noexcept {
  // Avoid signed overflow even if called with INT32_MIN (trellis output is [-126, 126]).
  return (v < 0) ? (0U - static_cast<uint32_t>(v)) : static_cast<uint32_t>(v);
}

// ============================================================================
// Align-Safe Little-Endian Row Dequantizers (256-element super-blocks)
// ============================================================================

// IQ2_KT: row layout = [float row_scale (4 B)] [BlockIq2Kt x (n / 256)]
[[nodiscard]] inline bool dequantize_row_iq2_kt(const uint8_t* src,
                                                std::size_t src_bytes,
                                                float* dst,
                                                std::size_t n) noexcept {
  if (n == 0U) return true;
  if (src == nullptr || dst == nullptr) return false;
  const std::size_t need = trellis_row_bytes(TrellisFormat::kIq2Kt, n);
  if (need == 0U || src_bytes < need) return false;

  const float row_scale = quant::read_le_f32(src);
  const uint8_t* blk_base = src + sizeof(float);
  const std::size_t nb = n / kTrellisSuperBlockSize;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = blk_base + b * sizeof(BlockIq2Kt);
    const uint8_t* scales = blk;       // 4 B
    const uint8_t* ql = blk + 4U;      // 64 B (32 x uint16_t LE)
    float* out = dst + b * kTrellisSuperBlockSize;

    for (std::size_t ib = 0U; ib < 32U; ++ib) {
      uint32_t state = static_cast<uint32_t>(quant::read_le_u16(ql + ib * 2U)) +
                       kTrellisSeedOffset;
      const uint8_t sc_byte = scales[(ib / 4U) % 4U];
      const uint8_t sc_nibble = static_cast<uint8_t>((sc_byte >> (4U * (ib / 16U))) & 0x0FU);
      const float dl = quant::sanitize_f32(
          row_scale * static_cast<float>(kIq4kValues[sc_nibble]) * kIq2KtScaleMult);
      float* y = out + ib * 8U;
      for (std::size_t j = 0U; j < 8U; ++j) {
        y[j] = quant::sanitize_f32(dl * static_cast<float>(trellis_next_int(state)));
      }
    }
  }
  return true;
}

// IQ3_KT: row layout = [float row_scale (4 B)] [BlockIq3Kt x (n / 256)]
[[nodiscard]] inline bool dequantize_row_iq3_kt(const uint8_t* src,
                                                std::size_t src_bytes,
                                                float* dst,
                                                std::size_t n) noexcept {
  if (n == 0U) return true;
  if (src == nullptr || dst == nullptr) return false;
  const std::size_t need = trellis_row_bytes(TrellisFormat::kIq3Kt, n);
  if (need == 0U || src_bytes < need) return false;

  const float row_scale = quant::read_le_f32(src);
  const uint8_t* blk_base = src + sizeof(float);
  const std::size_t nb = n / kTrellisSuperBlockSize;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = blk_base + b * sizeof(BlockIq3Kt);
    const uint8_t* scales = blk;        // 4 B
    const uint8_t* ql = blk + 4U;       // 64 B (32 x uint16_t LE)
    const uint8_t* qh = blk + 68U;      // 32 B (sign bit planes)
    float* out = dst + b * kTrellisSuperBlockSize;

    for (std::size_t ib = 0U; ib < 32U; ++ib) {
      uint32_t state = static_cast<uint32_t>(quant::read_le_u16(ql + ib * 2U)) +
                       kTrellisSeedOffset;
      const uint8_t sc_byte = scales[(ib / 4U) % 4U];
      const uint8_t sc_nibble = static_cast<uint8_t>((sc_byte >> (4U * (ib / 16U))) & 0x0FU);
      const float dl = quant::sanitize_f32(
          row_scale * static_cast<float>(sc_nibble) * kIq3KtScaleMult);
      const uint8_t sign_mask = static_cast<uint8_t>(1U << (ib / 4U));
      float* y = out + ib * 8U;
      for (std::size_t j = 0U; j < 8U; ++j) {
        const uint32_t mag = trellis_abs_i32(trellis_next_int(state));
        const float sign = ((qh[(8U * ib + j) % 32U] & sign_mask) != 0U) ? -1.0f : 1.0f;
        y[j] = quant::sanitize_f32(dl * static_cast<float>(mag) * sign);
      }
    }
  }
  return true;
}

// IQ3_KS: row layout = [fp16 row_scale (2 B)] [BlockIq3Ks x (n / 256)]
[[nodiscard]] inline bool dequantize_row_iq3_ks(const uint8_t* src,
                                                std::size_t src_bytes,
                                                float* dst,
                                                std::size_t n) noexcept {
  if (n == 0U) return true;
  if (src == nullptr || dst == nullptr) return false;
  const std::size_t need = trellis_row_bytes(TrellisFormat::kIq3Ks, n);
  if (need == 0U || src_bytes < need) return false;

  const float row_scale = quant::fp16_to_fp32_safe(quant::read_le_u16(src));
  const uint8_t* blk_base = src + sizeof(uint16_t);
  const std::size_t nb = n / kTrellisSuperBlockSize;

  for (std::size_t b = 0U; b < nb; ++b) {
    const uint8_t* blk = blk_base + b * sizeof(BlockIq3Ks);
    const uint16_t extra_raw = quant::read_le_u16(blk);
    const uint8_t* scales = blk + 2U;   // 4 B
    const uint8_t* qs = blk + 6U;       // 64 B
    const uint8_t* qh = blk + 70U;      // 32 B
    float* out = dst + b * kTrellisSuperBlockSize;

    for (std::size_t is = 0U; is < 2U; ++is) {
      const uint32_t shift = static_cast<uint32_t>(4U * is);
      uint16_t extra = static_cast<uint16_t>(extra_raw >> shift);
      const float d0 = quant::sanitize_f32(
          row_scale * static_cast<float>(
                          static_cast<int32_t>(((scales[0] >> shift) & 0x0FU) |
                                               ((extra << 4U) & 0x10U)) -
                          16));
      const float d1 = quant::sanitize_f32(
          row_scale * static_cast<float>(
                          static_cast<int32_t>(((scales[1] >> shift) & 0x0FU) |
                                               ((extra << 3U) & 0x10U)) -
                          16));
      const float d2 = quant::sanitize_f32(
          row_scale * static_cast<float>(
                          static_cast<int32_t>(((scales[2] >> shift) & 0x0FU) |
                                               ((extra << 2U) & 0x10U)) -
                          16));
      const float d3 = quant::sanitize_f32(
          row_scale * static_cast<float>(
                          static_cast<int32_t>(((scales[3] >> shift) & 0x0FU) |
                                               ((extra << 1U) & 0x10U)) -
                          16));

      extra = static_cast<uint16_t>(extra >> 8U);
      const int8_t* v0 = kIq3nlValues.data() + ((extra & 1U) << 3U);
      const int8_t* v1 = kIq3nlValues.data() + ((extra & 2U) << 2U);
      const int8_t* v2 = kIq3nlValues.data() + ((extra & 4U) << 1U);
      const int8_t* v3 = kIq3nlValues.data() + ((extra & 8U) << 0U);

      for (std::size_t il = 0U; il < 16U; ++il) {
        const uint8_t* qp = qs + 32U * is + 2U * il;
        const uint8_t* hp = qh + 2U * il;
        float* y = out + 128U * is + 2U * il;
        for (std::size_t j = 0U; j < 2U; ++j) {
          const uint8_t q = qp[j];
          const uint8_t h = static_cast<uint8_t>(hp[j] >> shift);
          y[j + 0U]  = quant::sanitize_f32(d0 * static_cast<float>(v0[((q >> 0U) & 3U) | ((h << 2U) & 4U)]));
          y[j + 32U] = quant::sanitize_f32(d1 * static_cast<float>(v1[((q >> 2U) & 3U) | ((h << 1U) & 4U)]));
          y[j + 64U] = quant::sanitize_f32(d2 * static_cast<float>(v2[((q >> 4U) & 3U) | ((h >> 0U) & 4U)]));
          y[j + 96U] = quant::sanitize_f32(d3 * static_cast<float>(v3[((q >> 6U) & 3U) | ((h >> 1U) & 4U)]));
        }
      }
    }
  }
  return true;
}

[[nodiscard]] inline bool dequantize_row_trellis(TrellisFormat fmt,
                                                 const uint8_t* src,
                                                 std::size_t src_bytes,
                                                 float* dst,
                                                 std::size_t n) noexcept {
  switch (fmt) {
    case TrellisFormat::kIq2Kt:
      return dequantize_row_iq2_kt(src, src_bytes, dst, n);
    case TrellisFormat::kIq3Kt:
      return dequantize_row_iq3_kt(src, src_bytes, dst, n);
    case TrellisFormat::kIq3Ks:
      return dequantize_row_iq3_ks(src, src_bytes, dst, n);
    case TrellisFormat::kIq4Kt:
      return false;  // spec/layout only; decoder not enabled in Phase 6
  }
  return false;
}

// ============================================================================
// FP64-Accumulated Trellis Dot Product (stack-local 256-float chunking, zero alloc)
// ============================================================================
namespace detail {

[[nodiscard]] inline double dot_block_iq2_kt(float row_scale,
                                             const uint8_t* blk,
                                             const float* x) noexcept {
  const uint8_t* scales = blk;
  const uint8_t* ql = blk + 4U;
  double acc = 0.0;
  for (std::size_t ib = 0U; ib < 32U; ++ib) {
    uint32_t state = static_cast<uint32_t>(quant::read_le_u16(ql + ib * 2U)) +
                     kTrellisSeedOffset;
    const uint8_t sc_byte = scales[(ib / 4U) % 4U];
    const uint8_t sc_nibble = static_cast<uint8_t>((sc_byte >> (4U * (ib / 16U))) & 0x0FU);
    const float dl = quant::sanitize_f32(
        row_scale * static_cast<float>(kIq4kValues[sc_nibble]) * kIq2KtScaleMult);
    const float* xp = x + ib * 8U;
    for (std::size_t j = 0U; j < 8U; ++j) {
      const float w = quant::sanitize_f32(dl * static_cast<float>(trellis_next_int(state)));
      acc += static_cast<double>(w) * static_cast<double>(quant::sanitize_f32(xp[j]));
    }
  }
  return acc;
}

[[nodiscard]] inline double dot_block_iq3_kt(float row_scale,
                                             const uint8_t* blk,
                                             const float* x) noexcept {
  const uint8_t* scales = blk;
  const uint8_t* ql = blk + 4U;
  const uint8_t* qh = blk + 68U;
  double acc = 0.0;
  for (std::size_t ib = 0U; ib < 32U; ++ib) {
    uint32_t state = static_cast<uint32_t>(quant::read_le_u16(ql + ib * 2U)) +
                     kTrellisSeedOffset;
    const uint8_t sc_byte = scales[(ib / 4U) % 4U];
    const uint8_t sc_nibble = static_cast<uint8_t>((sc_byte >> (4U * (ib / 16U))) & 0x0FU);
    const float dl = quant::sanitize_f32(
        row_scale * static_cast<float>(sc_nibble) * kIq3KtScaleMult);
    const uint8_t sign_mask = static_cast<uint8_t>(1U << (ib / 4U));
    const float* xp = x + ib * 8U;
    for (std::size_t j = 0U; j < 8U; ++j) {
      const uint32_t mag = trellis_abs_i32(trellis_next_int(state));
      const float sign = ((qh[(8U * ib + j) % 32U] & sign_mask) != 0U) ? -1.0f : 1.0f;
      const float w = quant::sanitize_f32(dl * static_cast<float>(mag) * sign);
      acc += static_cast<double>(w) * static_cast<double>(quant::sanitize_f32(xp[j]));
    }
  }
  return acc;
}

[[nodiscard]] inline double dot_block_iq3_ks(float row_scale,
                                             const uint8_t* blk,
                                             const float* x) noexcept {
  const uint16_t extra_raw = quant::read_le_u16(blk);
  const uint8_t* scales = blk + 2U;
  const uint8_t* qs = blk + 6U;
  const uint8_t* qh = blk + 70U;
  double acc = 0.0;

  for (std::size_t is = 0U; is < 2U; ++is) {
    const uint32_t shift = static_cast<uint32_t>(4U * is);
    uint16_t extra = static_cast<uint16_t>(extra_raw >> shift);
    const float d0 = quant::sanitize_f32(
        row_scale * static_cast<float>(
                        static_cast<int32_t>(((scales[0] >> shift) & 0x0FU) |
                                             ((extra << 4U) & 0x10U)) -
                        16));
    const float d1 = quant::sanitize_f32(
        row_scale * static_cast<float>(
                        static_cast<int32_t>(((scales[1] >> shift) & 0x0FU) |
                                             ((extra << 3U) & 0x10U)) -
                        16));
    const float d2 = quant::sanitize_f32(
        row_scale * static_cast<float>(
                        static_cast<int32_t>(((scales[2] >> shift) & 0x0FU) |
                                             ((extra << 2U) & 0x10U)) -
                        16));
    const float d3 = quant::sanitize_f32(
        row_scale * static_cast<float>(
                        static_cast<int32_t>(((scales[3] >> shift) & 0x0FU) |
                                             ((extra << 1U) & 0x10U)) -
                        16));

    extra = static_cast<uint16_t>(extra >> 8U);
    const int8_t* v0 = kIq3nlValues.data() + ((extra & 1U) << 3U);
    const int8_t* v1 = kIq3nlValues.data() + ((extra & 2U) << 2U);
    const int8_t* v2 = kIq3nlValues.data() + ((extra & 4U) << 1U);
    const int8_t* v3 = kIq3nlValues.data() + ((extra & 8U) << 0U);

    for (std::size_t il = 0U; il < 16U; ++il) {
      const uint8_t* qp = qs + 32U * is + 2U * il;
      const uint8_t* hp = qh + 2U * il;
      const float* xp = x + 128U * is + 2U * il;
      for (std::size_t j = 0U; j < 2U; ++j) {
        const uint8_t q = qp[j];
        const uint8_t h = static_cast<uint8_t>(hp[j] >> shift);
        const float w0 = quant::sanitize_f32(d0 * static_cast<float>(v0[((q >> 0U) & 3U) | ((h << 2U) & 4U)]));
        const float w1 = quant::sanitize_f32(d1 * static_cast<float>(v1[((q >> 2U) & 3U) | ((h << 1U) & 4U)]));
        const float w2 = quant::sanitize_f32(d2 * static_cast<float>(v2[((q >> 4U) & 3U) | ((h >> 0U) & 4U)]));
        const float w3 = quant::sanitize_f32(d3 * static_cast<float>(v3[((q >> 6U) & 3U) | ((h >> 1U) & 4U)]));
        acc += static_cast<double>(w0) * static_cast<double>(quant::sanitize_f32(xp[j + 0U]));
        acc += static_cast<double>(w1) * static_cast<double>(quant::sanitize_f32(xp[j + 32U]));
        acc += static_cast<double>(w2) * static_cast<double>(quant::sanitize_f32(xp[j + 64U]));
        acc += static_cast<double>(w3) * static_cast<double>(quant::sanitize_f32(xp[j + 96U]));
      }
    }
  }
  return acc;
}

}  // namespace detail

[[nodiscard]] inline bool dot_trellis_f32(TrellisFormat fmt,
                                          const uint8_t* w_row,
                                          std::size_t w_row_bytes,
                                          const float* x,
                                          std::size_t k,
                                          float& out_dot) noexcept {
  out_dot = 0.0f;
  if (k == 0U) return true;
  if (w_row == nullptr || x == nullptr) return false;
  const std::size_t need = trellis_row_bytes(fmt, k);
  if (need == 0U || w_row_bytes < need) return false;

  const std::size_t nb = k / kTrellisSuperBlockSize;
  double acc = 0.0;

  switch (fmt) {
    case TrellisFormat::kIq2Kt: {
      const float row_scale = quant::read_le_f32(w_row);
      const uint8_t* blk_base = w_row + sizeof(float);
      for (std::size_t b = 0U; b < nb; ++b) {
        acc += detail::dot_block_iq2_kt(
            row_scale, blk_base + b * sizeof(BlockIq2Kt), x + b * kTrellisSuperBlockSize);
      }
      break;
    }
    case TrellisFormat::kIq3Kt: {
      const float row_scale = quant::read_le_f32(w_row);
      const uint8_t* blk_base = w_row + sizeof(float);
      for (std::size_t b = 0U; b < nb; ++b) {
        acc += detail::dot_block_iq3_kt(
            row_scale, blk_base + b * sizeof(BlockIq3Kt), x + b * kTrellisSuperBlockSize);
      }
      break;
    }
    case TrellisFormat::kIq3Ks: {
      const float row_scale = quant::fp16_to_fp32_safe(quant::read_le_u16(w_row));
      const uint8_t* blk_base = w_row + sizeof(uint16_t);
      for (std::size_t b = 0U; b < nb; ++b) {
        acc += detail::dot_block_iq3_ks(
            row_scale, blk_base + b * sizeof(BlockIq3Ks), x + b * kTrellisSuperBlockSize);
      }
      break;
    }
    case TrellisFormat::kIq4Kt:
      return false;
  }

  out_dot = quant::sanitize_f32(static_cast<float>(acc));
  return true;
}

// ============================================================================
// Zero-Copy Trellis Matrix-Vector Multiply (y[n_out] = W[n_out, k] * x[k])
// ============================================================================
[[nodiscard]] inline bool matmul_trellis_f32(TrellisFormat fmt,
                                             std::span<const uint8_t> weights,
                                             std::span<const float> x,
                                             std::span<float> y) noexcept {
  const std::size_t k = x.size();
  const std::size_t n_out = y.size();
  if (k == 0U || n_out == 0U || weights.data() == nullptr) return false;

  const std::size_t rb = trellis_row_bytes(fmt, k);
  if (rb == 0U) return false;
  if (n_out > (std::numeric_limits<std::size_t>::max() / rb)) return false;
  const std::size_t total_need = n_out * rb;
  if (weights.size() < total_need) return false;

  for (std::size_t row = 0U; row < n_out; ++row) {
    float dot = 0.0f;
    if (!dot_trellis_f32(fmt, weights.data() + row * rb, rb, x.data(), k, dot)) {
      return false;
    }
    y[row] = dot;
  }
  return true;
}

// Zero-copy overload bound directly to a LoadedTensorView from glimmer_weight_loader.hpp.
[[nodiscard]] inline bool matmul_trellis_f32(const loader::LoadedTensorView& w_view,
                                             std::span<const float> x,
                                             std::span<float> y) noexcept {
  const int32_t raw_type = static_cast<int32_t>(w_view.ggml_type);
  if (w_view.host_ptr == nullptr || w_view.byte_size == 0ULL ||
      !is_supported_trellis_decode_type(raw_type)) {
    return false;
  }
  return matmul_trellis_f32(static_cast<TrellisFormat>(raw_type),
                            w_view.payload(), x, y);
}

// ============================================================================
// VRAM Footprint Estimator — Muse Glimmer 1.5 30B Dense on RX 7800 XT (16 GiB)
// Computes exact byte counts across all 52 decoder layers + embeddings/head.
// ============================================================================
struct TrellisVramEstimate {
  TrellisFormat trunk_format;
  uint64_t trunk_weight_bytes = 0ULL;      // 52L attn + gated + FFN matrices
  uint64_t kv_proj_bytes = 0ULL;           // Q8_0 k_proj / v_proj option if kept high-precision
  uint64_t embd_head_bytes = 0ULL;         // Q6_K tok_embeddings + output head (untied)
  uint64_t norm_bytes = 0ULL;              // F32 pre/post/output RMSNorm weights
  uint64_t total_weight_bytes = 0ULL;
  double total_gib = 0.0;
  double rx7800xt_headroom_gib = 0.0;      // relative to 16.0 GiB VRAM
  bool fits_with_4gib_headroom = false;
};

[[nodiscard]] inline TrellisVramEstimate estimate_glimmer_30b_vram(
    TrellisFormat trunk_fmt,
    bool keep_kv_proj_q8_0 = true,
    double device_vram_gib = 16.0) noexcept {
  TrellisVramEstimate est{};
  est.trunk_format = trunk_fmt;

  const std::size_t h = GlimmerConfig::kHiddenSize;            // 6656
  const std::size_t inter = GlimmerConfig::kIntermediateSize;  // 19968
  const std::size_t q_dim = GlimmerConfig::kQDim;              // 4096
  const std::size_t kv_dim = GlimmerConfig::kKvDim;            // 256
  const std::size_t vocab = GlimmerConfig::kVocabSize;         // 202048
  const uint64_t n_layers = GlimmerConfig::kNumLayers;         // 52

  // Per-layer linear projections (all dimensions are multiples of 256):
  //   q_proj    [q_dim, h]
  //   gate_proj [q_dim, h]  (gated attention)
  //   o_proj    [h, q_dim]
  //   ffn_gate  [inter, h]
  //   ffn_up    [inter, h]
  //   ffn_down  [h, inter]
  const uint64_t q_bytes = static_cast<uint64_t>(q_dim) * trellis_row_bytes(trunk_fmt, h);
  const uint64_t g_bytes = static_cast<uint64_t>(q_dim) * trellis_row_bytes(trunk_fmt, h);
  const uint64_t o_bytes = static_cast<uint64_t>(h) * trellis_row_bytes(trunk_fmt, q_dim);
  const uint64_t fg_bytes = static_cast<uint64_t>(inter) * trellis_row_bytes(trunk_fmt, h);
  const uint64_t fu_bytes = static_cast<uint64_t>(inter) * trellis_row_bytes(trunk_fmt, h);
  const uint64_t fd_bytes = static_cast<uint64_t>(h) * trellis_row_bytes(trunk_fmt, inter);

  const uint64_t k_row_bytes = keep_kv_proj_q8_0
                                   ? static_cast<uint64_t>((h / 32U) * 34U)
                                   : static_cast<uint64_t>(trellis_row_bytes(trunk_fmt, h));
  const uint64_t kv_bytes_per_layer = 2ULL * static_cast<uint64_t>(kv_dim) * k_row_bytes;

  est.trunk_weight_bytes =
      n_layers * (q_bytes + g_bytes + o_bytes + fg_bytes + fu_bytes + fd_bytes);
  est.kv_proj_bytes = n_layers * kv_bytes_per_layer;

  // Untied tok_embeddings + lm_head in Q6_K (210 B / 256 elems)
  const uint64_t q6k_row_bytes = static_cast<uint64_t>((h / 256U) * 210U);
  est.embd_head_bytes = 2ULL * static_cast<uint64_t>(vocab) * q6k_row_bytes;

  // 4 centered RMSNorm vectors per layer + 1 output norm in F32
  est.norm_bytes = (n_layers * 4ULL + 1ULL) * static_cast<uint64_t>(h) * sizeof(float);

  est.total_weight_bytes =
      est.trunk_weight_bytes + est.kv_proj_bytes + est.embd_head_bytes + est.norm_bytes;

  constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
  est.total_gib = static_cast<double>(est.total_weight_bytes) / kBytesPerGiB;
  est.rx7800xt_headroom_gib = device_vram_gib - est.total_gib;
  est.fits_with_4gib_headroom = (est.rx7800xt_headroom_gib >= 4.0);
  return est;
}

}  // namespace strata::glimmer::trellis
