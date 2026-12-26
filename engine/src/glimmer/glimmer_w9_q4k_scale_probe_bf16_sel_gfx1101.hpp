#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 6 (Wave 9 / Session 11 Part 23)
// Load-Time Q4_K Uniform-Scale Super-Block Prober +
// Q8_0 -> BF16 Drafter Selector Table Converter
// for AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2)
//
// Ported from kazuho/citri-museglimmer15-rx7900xtx commits:
//   - 5c676108 (load-time Q4_K uniform-scale super-block prober)
//   - 3811e7b5 (Q8_0 -> BF16 drafter selector table conversion at load time)
//
// Environment switch (default-ON):
//   STRATA_GLIMMER_W9_SCALE_PROBE_BF16=1 (default) -> enabled
//   STRATA_GLIMMER_W9_SCALE_PROBE_BF16=0           -> disabled (safe fallback)
// ============================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace strata::glimmer::w9_q4k_bf16 {

inline constexpr const char* kEnvScaleProbeBf16 =
    "STRATA_GLIMMER_W9_SCALE_PROBE_BF16";

inline constexpr std::size_t kQ4KBlockElems = 256;
inline constexpr std::size_t kQ4KSubBlocks = 8;
inline constexpr std::size_t kQ4KScalesBytes = 12;
inline constexpr std::size_t kQ4KQuantBytes = 128;

inline constexpr std::size_t kQ8_0BlockElems = 32;

// Default-ON kill-switch: returns true unless
// STRATA_GLIMMER_W9_SCALE_PROBE_BF16 == "0".
[[nodiscard]] inline bool env_w9_scale_probe_bf16_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* val = std::getenv(kEnvScaleProbeBf16);
    if (val == nullptr || val[0] == '\0') {
      return true;
    }
    return !(val[0] == '0' && val[1] == '\0');
  }();
  return enabled;
}

// GGML binary layout: block_q4_K (144 bytes, 256 elements).
struct BlockQ4K {
  uint16_t d = 0;                       // FP16 super-block scale
  uint16_t dmin = 0;                    // FP16 super-block min
  uint8_t scales[kQ4KScalesBytes]{};    // Packed 6-bit scales & mins for 8 sub-blocks
  uint8_t qs[kQ4KQuantBytes]{};         // Packed 4-bit quants
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must match GGML 144-byte layout");

// GGML binary layout: block_q8_0 (34 bytes, 32 elements).
struct BlockQ8_0 {
  uint16_t d = 0;                       // FP16 delta/scale
  int8_t qs[kQ8_0BlockElems]{};         // Signed 8-bit quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must match GGML 34-byte layout");

// ============================================================================
// (a) Load-Time Q4_K Uniform-Scale Super-Block Prober
// ============================================================================

enum class Q4KDispatchRoute : uint8_t {
  kFastUniformInt8Wmma = 0,  // All super-blocks have uniform sub-scales & sub-mins
  kMixedScaleF16Wmma = 1,    // Safe fallback (mixed scales/mins, non-Q4_K, or disabled)
};

[[nodiscard]] constexpr std::string_view to_string(
    Q4KDispatchRoute route) noexcept {
  switch (route) {
    case Q4KDispatchRoute::kFastUniformInt8Wmma:
      return "kFastUniformInt8Wmma";
    case Q4KDispatchRoute::kMixedScaleF16Wmma:
      return "kMixedScaleF16Wmma";
  }
  return "unknown";
}

// Unpacks one sub-block's 6-bit scale and 6-bit min from GGML Q4_K scales[12].
constexpr void unpack_q4k_scale_min_6bit(
    std::size_t sub_idx,
    const uint8_t scales[kQ4KScalesBytes],
    uint8_t& out_scale,
    uint8_t& out_min) noexcept {
  if (sub_idx < 4) {
    out_scale = static_cast<uint8_t>(scales[sub_idx] & 0x3Fu);
    out_min = static_cast<uint8_t>(scales[sub_idx + 4] & 0x3Fu);
  } else {
    out_scale = static_cast<uint8_t>(
        (scales[sub_idx + 4] & 0x0Fu) | ((scales[sub_idx - 4] >> 6) << 4));
    out_min = static_cast<uint8_t>(
        (scales[sub_idx + 4] >> 4) | ((scales[sub_idx] >> 6) << 4));
  }
}

// Packs 8 x 6-bit scales and 8 x 6-bit mins into GGML Q4_K scales[12].
constexpr void pack_q4k_scales_mins_6bit(
    const std::array<uint8_t, kQ4KSubBlocks>& sub_scales,
    const std::array<uint8_t, kQ4KSubBlocks>& sub_mins,
    uint8_t out_scales[kQ4KScalesBytes]) noexcept {
  for (std::size_t i = 0; i < kQ4KScalesBytes; ++i) {
    out_scales[i] = 0u;
  }
  for (std::size_t j = 0; j < 4; ++j) {
    out_scales[j] = static_cast<uint8_t>(sub_scales[j] & 0x3Fu);
    out_scales[j + 4] = static_cast<uint8_t>(sub_mins[j] & 0x3Fu);
  }
  for (std::size_t j = 4; j < 8; ++j) {
    out_scales[j - 4] = static_cast<uint8_t>(
        out_scales[j - 4] | (((sub_scales[j] >> 4) & 0x03u) << 6));
    out_scales[j] = static_cast<uint8_t>(
        out_scales[j] | (((sub_mins[j] >> 4) & 0x03u) << 6));
    out_scales[j + 4] = static_cast<uint8_t>(
        (sub_scales[j] & 0x0Fu) | ((sub_mins[j] & 0x0Fu) << 4));
  }
}

// Diagnostic summary from probing a Q4_K tensor's super-blocks.
struct Q4KProbeReport {
  Q4KDispatchRoute route = Q4KDispatchRoute::kMixedScaleF16Wmma;
  std::size_t blocks_scanned = 0;
  std::size_t first_mixed_block = 0;
  bool has_mixed_block = false;
  bool env_enabled = true;
};

// Scans Q4_K super-blocks' 8 packed 6-bit scales (scales[0..7]) and 8 packed
// 6-bit mins (mins[0..7]). Returns kFastUniformInt8Wmma iff every super-block
// has identical sub-scales and identical sub-mins (Meta INT4 QAD property);
// otherwise safely routes to kMixedScaleF16Wmma (Unsloth UD-Q4_K_M / Q5_K / IQ).
[[nodiscard]] inline Q4KProbeReport probe_q4k_uniform_superblocks_w9_report(
    const BlockQ4K* blocks,
    std::size_t num_blocks) noexcept {
  Q4KProbeReport report{};
  report.env_enabled = env_w9_scale_probe_bf16_enabled();
  if (!report.env_enabled || blocks == nullptr || num_blocks == 0) {
    report.route = Q4KDispatchRoute::kMixedScaleF16Wmma;
    return report;
  }

  for (std::size_t b = 0; b < num_blocks; ++b) {
    report.blocks_scanned = b + 1;
    uint8_t s0 = 0;
    uint8_t m0 = 0;
    unpack_q4k_scale_min_6bit(0, blocks[b].scales, s0, m0);

    for (std::size_t j = 1; j < kQ4KSubBlocks; ++j) {
      uint8_t sj = 0;
      uint8_t mj = 0;
      unpack_q4k_scale_min_6bit(j, blocks[b].scales, sj, mj);
      if (sj != s0 || mj != m0) {
        report.route = Q4KDispatchRoute::kMixedScaleF16Wmma;
        report.has_mixed_block = true;
        report.first_mixed_block = b;
        return report;
      }
    }
  }

  report.route = Q4KDispatchRoute::kFastUniformInt8Wmma;
  return report;
}

[[nodiscard]] inline Q4KDispatchRoute probe_q4k_uniform_superblocks_w9(
    const BlockQ4K* blocks,
    std::size_t num_blocks) noexcept {
  return probe_q4k_uniform_superblocks_w9_report(blocks, num_blocks).route;
}

// ============================================================================
// (b) Q8_0 -> BF16 Drafter Selector Table Converter (load-time RNE)
// ============================================================================

// Exact IEEE-754 binary16 (FP16) -> binary32 (FP32) conversion (no UB).
[[nodiscard]] constexpr float fp16_bits_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;

  if (exp == 0u) {
    if (mant == 0u) {
      return std::bit_cast<float>(sign);
    }
    // Subnormal FP16 -> normalized FP32
    uint32_t m = mant;
    uint32_t e = 127u - 14u;
    while ((m & 0x0400u) == 0u) {
      m <<= 1;
      --e;
    }
    m &= 0x03FFu;
    return std::bit_cast<float>(sign | (e << 23) | (m << 13));
  }
  if (exp == 31u) {
    // Inf or NaN (preserve payload in upper mantissa bits)
    return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  }
  const uint32_t f32_exp = (exp + (127u - 15u)) << 23;
  return std::bit_cast<float>(sign | f32_exp | (mant << 13));
}

// Exact IEEE-754 FP32 -> BF16 with round-to-nearest-even (RNE).
[[nodiscard]] constexpr uint16_t fp32_to_bf16_rne(float v) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  // Preserve NaN as quiet BF16 NaN.
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// Exact BF16 -> FP32 (upper 16 bits, zero-padded lower 16 bits).
[[nodiscard]] constexpr float bf16_bits_to_fp32(uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Converts Q8_0 quantized drafter selector tables (d * q[i]) to IEEE-754 BF16
// (round-to-nearest-even) at load time into caller-provided output buffer.
// Returns the number of BF16 elements written (0 if disabled or invalid).
[[nodiscard]] inline std::size_t convert_q8_0_selector_to_bf16_w9(
    const BlockQ8_0* src_blocks,
    std::size_t num_blocks,
    uint16_t* dst_bf16,
    std::size_t dst_capacity) noexcept {
  if (!env_w9_scale_probe_bf16_enabled() || src_blocks == nullptr ||
      dst_bf16 == nullptr || num_blocks == 0) {
    return 0;
  }
  const std::size_t total_elems = num_blocks * kQ8_0BlockElems;
  if (dst_capacity < total_elems) {
    return 0;
  }

  for (std::size_t b = 0; b < num_blocks; ++b) {
    const float d = fp16_bits_to_fp32(src_blocks[b].d);
    uint16_t* out = dst_bf16 + b * kQ8_0BlockElems;
    for (std::size_t i = 0; i < kQ8_0BlockElems; ++i) {
      const float val = d * static_cast<float>(src_blocks[b].qs[i]);
      out[i] = fp32_to_bf16_rne(val);
    }
  }
  return total_elems;
}

// Convenience vector-returning overload for load-time table conversion.
[[nodiscard]] inline std::vector<uint16_t> convert_q8_0_selector_to_bf16_w9(
    const BlockQ8_0* src_blocks,
    std::size_t num_blocks) {
  if (!env_w9_scale_probe_bf16_enabled() || src_blocks == nullptr ||
      num_blocks == 0) {
    return {};
  }
  std::vector<uint16_t> out(num_blocks * kQ8_0BlockElems, 0u);
  const std::size_t written =
      convert_q8_0_selector_to_bf16_w9(src_blocks, num_blocks, out.data(), out.size());
  if (written != out.size()) {
    out.clear();
  }
  return out;
}

}  // namespace strata::glimmer::w9_q4k_bf16
