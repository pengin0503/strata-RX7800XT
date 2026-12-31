#pragma once

#include "nemochonk_builtin_mtp.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gguf_reader.hpp"
#include "nemochonk_quant_codec.hpp"
#include "nemochonk_sampler.hpp"
#include "nemochonk_spec_sam_bridge.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Port of vllm-project/vllm#75378:
//   [Spec Decode] Allow draft_lm_head_quantization with an fp32 target head
// ============================================================================
// Mistral 5 NemoChonk-Nano-95B-A7B-Preview uses a 262,144 x 3,072 FP32 lm_head
// (3,072 MiB unquantized). Previously, speculative decoding rejected quantized
// draft lm_head configurations whenever the target model's head_dtype was FP32.
//
// This module permits quantizing ONLY the MTP draft lm_head (FP8_PerChannel,
// MXFP4_Block32, or Q4_0_Block32) while explicitly upcasting draft logits to
// float32 (`HeadDtype::Float32`) to populate the drafter's FP32 logits cache.
// The target model's lm_head remains strictly unquantized FP32, and lossless
// speculative rejection sampling verifies every draft token against the exact
// FP32 target distribution (Delta-KLD == 0.0 invariant).

inline constexpr uint32_t kDraftLmHeadBlockSize = 32U;
inline constexpr uint32_t kDraftLmHeadFp8E4M3Max = 448U;
inline constexpr float kDraftLmHeadFp8E4M3MaxF32 = 448.0f;
inline constexpr float kDraftLmHeadMxfp4E2M1MaxF32 = 6.0f;
inline constexpr double kRx7800XtMemoryBandwidthGbps = 624.0; // 256-bit GDDR6 @ 19.5 Gbps

enum class HeadDtype : uint8_t {
  Float32 = 0,
  BFloat16 = 1,
  Float16 = 2,
};

inline constexpr std::string_view head_dtype_name(HeadDtype dtype) noexcept {
  switch (dtype) {
    case HeadDtype::Float32:
      return "float32";
    case HeadDtype::BFloat16:
      return "bfloat16";
    case HeadDtype::Float16:
      return "float16";
  }
  return "float32";
}

enum class DraftLmHeadQuantMode : uint8_t {
  None_FP32 = 0,
  FP8_PerChannel = 1,
  MXFP4_Block32 = 2,
  Q4_0_Block32 = 3,
};

inline constexpr std::string_view draft_lm_head_quant_mode_name(
    DraftLmHeadQuantMode mode) noexcept {
  switch (mode) {
    case DraftLmHeadQuantMode::None_FP32:
      return "none_fp32";
    case DraftLmHeadQuantMode::FP8_PerChannel:
      return "fp8_per_channel";
    case DraftLmHeadQuantMode::MXFP4_Block32:
      return "mxfp4_block32";
    case DraftLmHeadQuantMode::Q4_0_Block32:
      return "q4_0_block32";
  }
  return "none_fp32";
}

inline bool parse_draft_lm_head_quant_mode(std::string_view sv,
                                           DraftLmHeadQuantMode& out) noexcept {
  if (sv == "none" || sv == "fp32" || sv == "none_fp32") {
    out = DraftLmHeadQuantMode::None_FP32;
    return true;
  }
  if (sv == "fp8" || sv == "fp8_e4m3" || sv == "fp8_per_channel") {
    out = DraftLmHeadQuantMode::FP8_PerChannel;
    return true;
  }
  if (sv == "mxfp4" || sv == "mxfp4_block32") {
    out = DraftLmHeadQuantMode::MXFP4_Block32;
    return true;
  }
  if (sv == "q4_0" || sv == "q4_0_block32") {
    out = DraftLmHeadQuantMode::Q4_0_Block32;
    return true;
  }
  return false;
}

// ============================================================================
// Configuration & vllm#75378 FP32-Target Compatibility Guard
// ============================================================================

struct DraftLmHeadQuantConfig {
  DraftLmHeadQuantMode mode = DraftLmHeadQuantMode::MXFP4_Block32;
  HeadDtype target_head_dtype = HeadDtype::Float32;
  uint32_t vocab_size = kVocabSize;
  uint32_t hidden_size = kDim;
  bool upcast_draft_logits_to_fp32 = true;
  bool enforce_fp32_target_head = true;
};

struct DraftLmHeadCompatResult {
  bool allowed = false;
  DraftLmHeadQuantMode draft_mode = DraftLmHeadQuantMode::None_FP32;
  HeadDtype target_head_dtype = HeadDtype::Float32;
  HeadDtype draft_logits_cache_dtype = HeadDtype::Float32;
  bool requires_fp32_upcast = false;
  std::string reason;
};

// Core vllm#75378 policy check:
// Explicitly permits quantized draft lm_head modes alongside an FP32 target
// lm_head (target_head_dtype == HeadDtype::Float32), provided draft projection
// outputs are cast/upcast to float32 before writing to the drafter's logits cache.
inline DraftLmHeadCompatResult allow_quantized_draft_with_fp32_target(
    DraftLmHeadQuantMode mode,
    HeadDtype target_head_dtype = HeadDtype::Float32,
    uint32_t hidden_size = kDim,
    bool upcast_draft_logits_to_fp32 = true) {
  DraftLmHeadCompatResult res{};
  res.draft_mode = mode;
  res.target_head_dtype = target_head_dtype;
  res.draft_logits_cache_dtype = HeadDtype::Float32;

  if (hidden_size == 0U) {
    res.allowed = false;
    res.reason = "hidden_size must be > 0.";
    return res;
  }

  const bool block32_mode = (mode == DraftLmHeadQuantMode::MXFP4_Block32 ||
                             mode == DraftLmHeadQuantMode::Q4_0_Block32);
  if (block32_mode && (hidden_size % kDraftLmHeadBlockSize) != 0U) {
    res.allowed = false;
    res.reason = "Block-32 quantized draft lm_head requires hidden_size divisible by 32.";
    return res;
  }

  if (mode != DraftLmHeadQuantMode::None_FP32 &&
      target_head_dtype == HeadDtype::Float32 && !upcast_draft_logits_to_fp32) {
    res.allowed = false;
    res.reason = "Quantized draft lm_head with FP32 target head requires explicit upcast to FP32.";
    return res;
  }

  res.allowed = true;
  res.requires_fp32_upcast = (mode != DraftLmHeadQuantMode::None_FP32);
  res.draft_logits_cache_dtype = HeadDtype::Float32;
  res.reason = "Allowed (vllm#75378): quantized draft lm_head upcasts logits to FP32 cache; "
               "target lm_head remains unquantized FP32.";
  return res;
}

inline DraftLmHeadCompatResult allow_quantized_draft_with_fp32_target(
    const DraftLmHeadQuantConfig& cfg) {
  if (cfg.enforce_fp32_target_head && cfg.target_head_dtype != HeadDtype::Float32) {
    DraftLmHeadCompatResult res{};
    res.allowed = false;
    res.draft_mode = cfg.mode;
    res.target_head_dtype = cfg.target_head_dtype;
    res.draft_logits_cache_dtype = HeadDtype::Float32;
    res.reason = "enforce_fp32_target_head is enabled, but target_head_dtype is not float32.";
    return res;
  }
  return allow_quantized_draft_with_fp32_target(cfg.mode, cfg.target_head_dtype, cfg.hidden_size,
                                                cfg.upcast_draft_logits_to_fp32);
}

// ============================================================================
// Low-Level Scalar Codecs: FP8 E4M3FN, OCP MXFP4 E2M1 + E8M0, IEEE FP16
// ============================================================================

namespace detail {

inline float sanitize_f32_qlm(float x) noexcept {
  return std::isfinite(x) ? x : 0.0f;
}

inline uint16_t f32_to_f16_bits(float f) noexcept { return f32_to_fp16_bits_canonical(f); }
inline float f16_bits_to_f32(uint16_t h) noexcept { return fp16_bits_to_f32_canonical(h); }

// OCP FP8 E4M3FN decode (1 sign, 4 exponent bias=7, 3 mantissa; 0x7F/0xFF = NaN, max = 448.0).
inline float decode_fp8_e4m3fn(uint8_t code) noexcept {
  const uint8_t mag = static_cast<uint8_t>(code & 0x7FU);
  if (mag == 0x7FU) return 0.0f; // Sanitize NaN to 0.0f
  const bool neg = (code & 0x80U) != 0U;
  const int exp_field = static_cast<int>((mag >> 3U) & 0x0FU);
  const int mant = static_cast<int>(mag & 0x07U);

  float val = 0.0f;
  if (exp_field == 0) {
    val = std::ldexp(static_cast<float>(mant), -9); // subnormal: mant * 2^-9
  } else {
    val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp_field - 7);
  }
  return neg ? -val : val;
}

inline const std::array<float, 256>& fp8_e4m3fn_lut() noexcept {
  static const std::array<float, 256> kLut = []() {
    std::array<float, 256> t{};
    for (size_t i = 0U; i < 256U; ++i) {
      t[i] = decode_fp8_e4m3fn(static_cast<uint8_t>(i));
    }
    return t;
  }();
  return kLut;
}

// Encode finite float (clamped to [-448, 448]) to nearest OCP FP8 E4M3FN byte.
inline uint8_t encode_fp8_e4m3fn(float x) noexcept {
  if (!std::isfinite(x) || x == 0.0f) return 0U;
  const uint8_t sign_bit = (x < 0.0f) ? 0x80U : 0x00U;
  const float ax = std::clamp(std::fabs(x), 0.0f, kDraftLmHeadFp8E4M3MaxF32);

  // Subnormal range: ax < 2^-6 = 0.015625
  if (ax < 0.015625f) {
    const int q = static_cast<int>(std::lround(static_cast<double>(ax) * 512.0));
    if (q <= 0) return 0U;
    if (q >= 8) return static_cast<uint8_t>(sign_bit | 0x08U); // smallest normal 2^-6
    return static_cast<uint8_t>(sign_bit | static_cast<uint8_t>(q));
  }

  int exp_unbiased = 0;
  const float frac = std::frexp(ax, &exp_unbiased); // ax = frac * 2^exp_unbiased, frac in [0.5, 1)
  // Convert to [1.0, 2.0) * 2^e
  int e = exp_unbiased - 1;
  float m = frac * 2.0f - 1.0f; // in [0, 1)
  int mant = static_cast<int>(std::lround(static_cast<double>(m) * 8.0));
  if (mant >= 8) {
    mant = 0;
    ++e;
  }

  int exp_biased = e + 7;
  if (exp_biased >= 15) {
    exp_biased = 15;
    if (mant > 6) mant = 6; // 0x7E = 448.0f (0x7F is NaN)
  } else if (exp_biased <= 0) {
    return static_cast<uint8_t>(sign_bit | 0x08U);
  }

  return static_cast<uint8_t>(sign_bit |
                              static_cast<uint8_t>(exp_biased << 3) |
                              static_cast<uint8_t>(mant & 0x07));
}

inline constexpr const std::array<float, 16>& kMxfp4E2M1Lut = kSharedMxfp4E2M1Lut;

// Nearest E2M1 4-bit code for a scaled float in [-6, 6].
inline uint8_t encode_mxfp4_e2m1(float x) noexcept {
  if (!std::isfinite(x) || x == 0.0f) return 0U;
  const uint8_t sign = (x < 0.0f) ? 8U : 0U;
  const float ax = std::fabs(x);

  // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
  //   0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
  uint8_t mag = 0U;
  if (ax < 0.25f) {
    mag = 0U;
  } else if (ax < 0.75f) {
    mag = 1U;
  } else if (ax < 1.25f) {
    mag = 2U;
  } else if (ax < 1.75f) {
    mag = 3U;
  } else if (ax < 2.5f) {
    mag = 4U;
  } else if (ax < 3.5f) {
    mag = 5U;
  } else if (ax < 5.0f) {
    mag = 6U;
  } else {
    mag = 7U;
  }
  return (mag == 0U) ? 0U : static_cast<uint8_t>(sign | mag);
}

inline float decode_e8m0_scale(uint8_t e8m0) noexcept { return decode_e8m0_scale_canonical(e8m0); }

inline uint8_t encode_e8m0_scale_for_amax(float amax) noexcept {
  if (!std::isfinite(amax) || amax <= 0.0f) return 127U; // scale = 1.0f for all-zero block
  const double needed = static_cast<double>(amax) / static_cast<double>(kDraftLmHeadMxfp4E2M1MaxF32);
  const int exp_ceil = static_cast<int>(std::ceil(std::log2(needed)));
  const int biased = std::clamp(exp_ceil + 127, 0, 254);
  return static_cast<uint8_t>(biased);
}

} // namespace detail

// ============================================================================
// Block Structures & Packed Quantized Draft LM Head Container
// ============================================================================

struct Mxfp4Block32 {
  uint8_t e8m0_scale = 127U;     // 1 byte shared E8M0 exponent scale
  std::array<uint8_t, 16> qs{};  // 16 bytes = 32 x 4-bit E2M1 codes
};
static_assert(sizeof(Mxfp4Block32) == 17U, "MXFP4 block32 must be exactly 17 bytes");

struct Q4_0Block32 {
  uint16_t d_fp16 = 0U;          // 2 bytes IEEE binary16 block scale
  std::array<uint8_t, 16> qs{};  // 16 bytes = 32 x 4-bit offset-8 nibbles
};
static_assert(sizeof(Q4_0Block32) == 18U, "Q4_0 block32 must be exactly 18 bytes");

// ============================================================================
// RX 7800 XT VRAM & Bandwidth Savings Calculator (vllm#75378 Model)
// ============================================================================

struct DraftLmHeadMemoryMetrics {
  DraftLmHeadQuantMode mode = DraftLmHeadQuantMode::None_FP32;
  uint32_t vocab_size = kVocabSize;
  uint32_t effective_vocab_size = kVocabSize;
  uint32_t hidden_size = kDim;
  uint64_t bytes_per_row = 0ULL;
  uint64_t fp32_total_bytes = 0ULL;
  uint64_t weight_payload_bytes = 0ULL;
  uint64_t scale_metadata_bytes = 0ULL;
  uint64_t total_bytes = 0ULL;
  uint64_t vram_saved_bytes = 0ULL;
  double fp32_total_mib = 0.0;
  double weight_payload_mib = 0.0;
  double scale_metadata_mib = 0.0;
  double total_mib = 0.0;
  double vram_saved_mib = 0.0;
  double compression_ratio = 1.0;
  double bandwidth_reduction_ratio = 0.0;
  double fp32_read_ms_rx7800xt = 0.0;
  double quant_read_ms_rx7800xt = 0.0;
  double saved_ms_per_spec_step = 0.0;
  double estimated_decode_speedup_pct = 0.0;
  bool fits_rx7800xt_mall_64mib = false;
};

inline uint64_t draft_lm_head_row_payload_bytes(DraftLmHeadQuantMode mode,
                                                uint32_t hidden_size) noexcept {
  const uint64_t h = static_cast<uint64_t>(hidden_size);
  switch (mode) {
    case DraftLmHeadQuantMode::None_FP32:
      return h * 4ULL;
    case DraftLmHeadQuantMode::FP8_PerChannel:
      return h;
    case DraftLmHeadQuantMode::MXFP4_Block32:
    case DraftLmHeadQuantMode::Q4_0_Block32: {
      const uint64_t n_blocks = (h + kDraftLmHeadBlockSize - 1ULL) / kDraftLmHeadBlockSize;
      return n_blocks * 16ULL;
    }
  }
  return h * 4ULL;
}

inline uint64_t draft_lm_head_row_scale_bytes(DraftLmHeadQuantMode mode,
                                              uint32_t hidden_size) noexcept {
  const uint64_t h = static_cast<uint64_t>(hidden_size);
  switch (mode) {
    case DraftLmHeadQuantMode::None_FP32:
      return 0ULL;
    case DraftLmHeadQuantMode::FP8_PerChannel:
      return 4ULL; // 1 FP32 scale per output channel
    case DraftLmHeadQuantMode::MXFP4_Block32: {
      const uint64_t n_blocks = (h + kDraftLmHeadBlockSize - 1ULL) / kDraftLmHeadBlockSize;
      return n_blocks * 1ULL; // 1B E8M0 scale per 32 weights
    }
    case DraftLmHeadQuantMode::Q4_0_Block32: {
      const uint64_t n_blocks = (h + kDraftLmHeadBlockSize - 1ULL) / kDraftLmHeadBlockSize;
      return n_blocks * 2ULL; // 2B FP16 scale per 32 weights
    }
  }
  return 0ULL;
}

inline DraftLmHeadMemoryMetrics estimate_rx7800xt_draft_lm_head_metrics(
    DraftLmHeadQuantMode mode,
    uint32_t vocab_size = kVocabSize,
    uint32_t hidden_size = kDim,
    uint32_t shortlist_vocab_size = 0U,
    uint32_t draft_k = kMtpDefaultDraftK,
    double baseline_spec_step_ms = 70.0,
    double memory_bw_gbps = kRx7800XtMemoryBandwidthGbps) noexcept {
  DraftLmHeadMemoryMetrics m{};
  m.mode = mode;
  m.vocab_size = vocab_size;
  m.hidden_size = hidden_size;
  m.effective_vocab_size =
      (shortlist_vocab_size > 0U && shortlist_vocab_size < vocab_size) ? shortlist_vocab_size
                                                                       : vocab_size;

  const uint64_t full_v = static_cast<uint64_t>(vocab_size);
  const uint64_t eff_v = static_cast<uint64_t>(m.effective_vocab_size);
  const uint64_t h = static_cast<uint64_t>(hidden_size);

  const uint64_t row_payload = draft_lm_head_row_payload_bytes(mode, hidden_size);
  const uint64_t row_scale = draft_lm_head_row_scale_bytes(mode, hidden_size);
  m.bytes_per_row = row_payload + row_scale;

  bool fp32_ovf = false;
  m.fp32_total_bytes = checked_mul_u64(checked_mul_u64(full_v, h, &fp32_ovf), 4ULL, &fp32_ovf);
  if (fp32_ovf) m.fp32_total_bytes = std::numeric_limits<uint64_t>::max();
  m.weight_payload_bytes = eff_v * row_payload;
  m.scale_metadata_bytes = eff_v * row_scale;
  m.total_bytes = m.weight_payload_bytes + m.scale_metadata_bytes;
  m.vram_saved_bytes =
      (m.fp32_total_bytes > m.total_bytes) ? (m.fp32_total_bytes - m.total_bytes) : 0ULL;

  constexpr double kBytesPerMiB = 1024.0 * 1024.0;
  m.fp32_total_mib = static_cast<double>(m.fp32_total_bytes) / kBytesPerMiB;
  m.weight_payload_mib = static_cast<double>(m.weight_payload_bytes) / kBytesPerMiB;
  m.scale_metadata_mib = static_cast<double>(m.scale_metadata_bytes) / kBytesPerMiB;
  m.total_mib = static_cast<double>(m.total_bytes) / kBytesPerMiB;
  m.vram_saved_mib = static_cast<double>(m.vram_saved_bytes) / kBytesPerMiB;

  m.compression_ratio =
      (m.total_bytes > 0ULL)
          ? (static_cast<double>(m.fp32_total_bytes) / static_cast<double>(m.total_bytes))
          : 0.0;
  m.bandwidth_reduction_ratio =
      (m.fp32_total_bytes > 0ULL && m.fp32_total_bytes >= m.total_bytes)
          ? (static_cast<double>(m.fp32_total_bytes - m.total_bytes) /
             static_cast<double>(m.fp32_total_bytes))
          : 0.0;

  const double bw_bytes_per_ms =
      (std::isfinite(memory_bw_gbps) && memory_bw_gbps > 0.0) ? (memory_bw_gbps * 1.0e6) : 1.0;
  m.fp32_read_ms_rx7800xt = static_cast<double>(m.fp32_total_bytes) / bw_bytes_per_ms;
  m.quant_read_ms_rx7800xt = static_cast<double>(m.total_bytes) / bw_bytes_per_ms;

  const double saved_per_draft =
      std::max(0.0, m.fp32_read_ms_rx7800xt - m.quant_read_ms_rx7800xt);
  m.saved_ms_per_spec_step = static_cast<double>(draft_k) * saved_per_draft;

  if (std::isfinite(baseline_spec_step_ms) && baseline_spec_step_ms > m.saved_ms_per_spec_step &&
      m.saved_ms_per_spec_step > 0.0) {
    const double new_step_ms = baseline_spec_step_ms - m.saved_ms_per_spec_step;
    m.estimated_decode_speedup_pct = ((baseline_spec_step_ms / new_step_ms) - 1.0) * 100.0;
  } else {
    m.estimated_decode_speedup_pct = 0.0;
  }

  m.fits_rx7800xt_mall_64mib = (m.total_bytes <= kRx7800XtMallBytes);
  return m;
}

// ============================================================================
// Strictly Unquantized FP32 Target LM Head Projection
// ============================================================================

inline bool fp32_target_project(std::span<const float> target_lm_head_weights,
                                std::span<const float> hidden,
                                uint32_t vocab_size,
                                uint32_t hidden_size,
                                std::vector<float>& out_fp32_logits,
                                std::string* out_error = nullptr) {
  if (vocab_size == 0U || hidden_size == 0U) {
    if (out_error) *out_error = "fp32_target_project: vocab_size and hidden_size must be > 0.";
    return false;
  }
  const size_t expected = static_cast<size_t>(vocab_size) * static_cast<size_t>(hidden_size);
  if (target_lm_head_weights.size() != expected) {
    if (out_error) *out_error = "fp32_target_project: weight matrix size mismatch.";
    return false;
  }
  if (hidden.size() != static_cast<size_t>(hidden_size)) {
    if (out_error) *out_error = "fp32_target_project: hidden vector size mismatch.";
    return false;
  }

  out_fp32_logits.resize(vocab_size);
  const float* w_ptr = target_lm_head_weights.data();
  const float* h_ptr = hidden.data();
  for (uint32_t r = 0U; r < vocab_size; ++r) {
    const float* row = w_ptr + static_cast<size_t>(r) * hidden_size;
    double acc = 0.0;
    for (uint32_t c = 0U; c < hidden_size; ++c) {
      acc += static_cast<double>(row[c]) * static_cast<double>(h_ptr[c]);
    }
    out_fp32_logits[r] = detail::sanitize_f32_qlm(static_cast<float>(acc));
  }
  return true;
}

// ============================================================================
// Drafter FP32 Logits Cache (Explicit HeadDtype::Float32 Contract)
// ============================================================================

class DraftFp32LogitsCache {
 public:
  HeadDtype head_dtype() const noexcept { return HeadDtype::Float32; }

  void clear() {
    // Keep at most the largest valid row count seen on this cache.
    spare_.reserve(std::max(spare_.size(),rows_.size()));
    for(size_t i=0;i<rows_.size();++i){if(i<spare_.size())spare_[i]=std::move(rows_[i]);else spare_.push_back(std::move(rows_[i]));}
    rows_.clear();
  }
  std::vector<float> take_spare() {
    if(spare_.empty())return {};
    auto row=std::move(spare_.back());spare_.pop_back();return row;
  }
  void release() {std::vector<std::vector<float>>{}.swap(rows_);std::vector<std::vector<float>>{}.swap(spare_);}
  void reserve(size_t k) { rows_.reserve(k); }

  void push_fp32_logits(std::vector<float> logits) { rows_.push_back(std::move(logits)); }

  size_t size() const noexcept { return rows_.size(); }
  bool empty() const noexcept { return rows_.empty(); }

  const std::vector<std::vector<float>>& rows() const noexcept { return rows_; }
  const std::vector<float>& at(size_t idx) const { return rows_.at(idx); }

 private:
  std::vector<std::vector<float>> rows_,spare_;
};

// ============================================================================
// Quantized Draft LM Head: Packing + Dequant-Dot Projection (Upcast to FP32)
// ============================================================================

class QuantizedDraftLmHead {
 public:
  QuantizedDraftLmHead() = default;

  // Packs FP32 source lm_head weights [vocab_size, hidden_size] into the chosen
  // DraftLmHeadQuantMode after verifying vllm#75378 FP32-target compatibility.
  bool pack_from_fp32(const DraftLmHeadQuantConfig& cfg,
                      std::span<const float> fp32_weights,
                      std::string* out_error = nullptr) {
    reset();

    const DraftLmHeadCompatResult compat = allow_quantized_draft_with_fp32_target(cfg);
    if (!compat.allowed) {
      if (out_error) *out_error = compat.reason;
      return false;
    }
    if (cfg.vocab_size == 0U || cfg.hidden_size == 0U) {
      if (out_error) *out_error = "vocab_size and hidden_size must be > 0.";
      return false;
    }

    if (cfg.vocab_size>std::numeric_limits<size_t>::max()/cfg.hidden_size) {if(out_error)*out_error="Draft head dimensions overflow addressable size.";return false;}
    const size_t expected = static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size);
    if (fp32_weights.size() != expected) {
      if (out_error) *out_error = "FP32 lm_head weight size does not match vocab_size * hidden_size.";
      return false;
    }

    cfg_ = cfg;
    compat_ = compat;

    switch (cfg_.mode) {
      case DraftLmHeadQuantMode::None_FP32:
        fp32_weights_.assign(fp32_weights.begin(), fp32_weights.end());
        break;
      case DraftLmHeadQuantMode::FP8_PerChannel:
        pack_fp8_per_channel(fp32_weights);
        break;
      case DraftLmHeadQuantMode::MXFP4_Block32:
        pack_mxfp4_block32(fp32_weights);
        break;
      case DraftLmHeadQuantMode::Q4_0_Block32:
        pack_q4_0_block32(fp32_weights);
        break;
    }

    packed_ = true;
    return true;
  }

  // Load the tensor's actual GGUF wire type and shape without widening
  // or requantizing an already quantized draft head. This is a real reader
  // entry point; it does not claim to start full Nano95B inference.
  bool pack_from_gguf(const GgufReader& reader,std::string_view tensor_name,
                      DraftLmHeadQuantConfig cfg,std::string* err=nullptr) {
    reset();
    auto fail=[&](const char* why){if(err)*err=why;reset();return false;};
    const auto* t=reader.find_tensor(tensor_name);
    if(!t || t->dims.size()!=2U || !t->dims[0] || !t->dims[1] ||
       t->dims[0]>UINT32_MAX || t->dims[1]>UINT32_MAX)return fail("Draft head requires a row-major matrix tensor.");
    cfg.hidden_size=static_cast<uint32_t>(t->dims[0]);
    cfg.vocab_size=static_cast<uint32_t>(t->dims[1]);
    const uint64_t elements=t->num_elements;
    uint64_t blocks=0, bytes=0;
    size_t block=0;
    switch(t->ggml_type_id) {
      case 0: cfg.mode=DraftLmHeadQuantMode::None_FP32; block=4;blocks=elements;break;
      case 1: case 30: cfg.mode=DraftLmHeadQuantMode::None_FP32; block=2;blocks=elements;break;
      case 2: cfg.mode=DraftLmHeadQuantMode::Q4_0_Block32; block=18;blocks=elements/32U;break;
      case 39: cfg.mode=DraftLmHeadQuantMode::MXFP4_Block32; block=17;blocks=elements/32U;break;
      default:return fail("This draft head wire format has no exact direct-load codec.");
    }
    const auto compat=allow_quantized_draft_with_fp32_target(cfg);
    if(!compat.allowed)return fail("Draft head wire shape or FP32-logit contract is incompatible.");
    if(!strata::common::checked_mul_u64(blocks,block,bytes) || bytes!=t->byte_size ||
       blocks>std::numeric_limits<size_t>::max() ||
       (cfg.mode==DraftLmHeadQuantMode::None_FP32 && elements>fp32_weights_.max_size()))
      return fail("Draft head wire byte extent exceeds the tensor payload.");
    cfg_=cfg;compat_=compat;
    try {
      if(cfg.mode==DraftLmHeadQuantMode::Q4_0_Block32)q4_0_blocks_.resize(static_cast<size_t>(blocks));
      else if(cfg.mode==DraftLmHeadQuantMode::MXFP4_Block32)mxfp4_blocks_.resize(static_cast<size_t>(blocks));
      else fp32_weights_.resize(static_cast<size_t>(elements));
      if(t->ggml_type_id==0 && std::endian::native==std::endian::little) {
        if(!reader.read_tensor_range(*t,0,fp32_weights_.data(),static_cast<size_t>(bytes)))
          return fail("Short FP32 draft head payload.");
      }else{
        // Small bounded transient independent of vocabulary size.
        constexpr size_t chunk=4096;
        std::vector<uint8_t> raw(chunk*block);
        for(uint64_t i=0;i<blocks;) {
          const size_t n=static_cast<size_t>(std::min<uint64_t>(chunk,blocks-i));
          if(!reader.read_tensor_range(*t,i*block,raw.data(),n*block))
            return fail("Short draft head wire block payload.");
          for(size_t b=0;b<n;++b) {
            const uint8_t* src=raw.data()+b*block;
            const size_t out=static_cast<size_t>(i)+b;
            if(t->ggml_type_id==2) {
              auto& dst=q4_0_blocks_[out];
              dst.d_fp16=static_cast<uint16_t>(uint16_t(src[0]) | (uint16_t(src[1])<<8U));
              std::copy_n(src+2,16,dst.qs.begin());
            }else if(t->ggml_type_id==39) {
              auto& dst=mxfp4_blocks_[out];dst.e8m0_scale=src[0];
              // GGUF low/high nibbles encode first/second halves. The local
              // projector expects adjacent positions; repack codes losslessly.
              for(size_t j=0;j<16;++j) {
                const size_t p=2*j;
                const size_t idx=p%16U;
                const unsigned shift=p>=16U ? 4U : 0U;
                dst.qs[j]=static_cast<uint8_t>(((src[1+idx]>>shift)&15U) |
                                             (((src[2+idx]>>shift)&15U)<<4U));
              }
            }else if(t->ggml_type_id==30){
              const uint32_t bits=(uint32_t(src[0])<<16U)|(uint32_t(src[1])<<24U);
              fp32_weights_[out]=std::bit_cast<float>(bits);
            }else if(t->ggml_type_id==1){
              const uint16_t half=static_cast<uint16_t>(uint16_t(src[0])|(uint16_t(src[1])<<8U));
              fp32_weights_[out]=strata::quant::fp16_to_fp32(half);
            }else{
              const uint32_t bits=uint32_t(src[0])|(uint32_t(src[1])<<8U)|
                                  (uint32_t(src[2])<<16U)|(uint32_t(src[3])<<24U);
              fp32_weights_[out]=std::bit_cast<float>(bits);
            }
          }
          i+=n;
        }
      }
    }catch(const std::bad_alloc&){return fail("Draft head storage allocation failed.");}
     catch(const std::length_error&){return fail("Draft head storage extent exceeds addressable capacity.");}
    packed_=true;
    return true;
  }

  void reset() {
    packed_ = false;
    // clear() retained full old precision's capacity alongside the newly
    // packed representation. Release inactive weights, not just logical size.
    decltype(fp32_weights_){}.swap(fp32_weights_);
    decltype(fp8_codes_){}.swap(fp8_codes_);
    decltype(fp8_row_scales_){}.swap(fp8_row_scales_);
    decltype(mxfp4_blocks_){}.swap(mxfp4_blocks_);
    decltype(q4_0_blocks_){}.swap(q4_0_blocks_);
  }

  bool is_packed() const noexcept { return packed_; }
  DraftLmHeadQuantMode mode() const noexcept { return cfg_.mode; }
  const DraftLmHeadQuantConfig& config() const noexcept { return cfg_; }
  const DraftLmHeadCompatResult& compatibility() const noexcept { return compat_; }
  HeadDtype output_logits_dtype() const noexcept { return HeadDtype::Float32; }

  uint64_t storage_bytes() const noexcept {
    if (!packed_) return 0ULL;
    switch (cfg_.mode) {
      case DraftLmHeadQuantMode::None_FP32:
        return static_cast<uint64_t>(fp32_weights_.size()) * sizeof(float);
      case DraftLmHeadQuantMode::FP8_PerChannel:
        return static_cast<uint64_t>(fp8_codes_.size()) * sizeof(uint8_t) +
               static_cast<uint64_t>(fp8_row_scales_.size()) * sizeof(float);
      case DraftLmHeadQuantMode::MXFP4_Block32:
        return static_cast<uint64_t>(mxfp4_blocks_.size()) * sizeof(Mxfp4Block32);
      case DraftLmHeadQuantMode::Q4_0_Block32:
        return static_cast<uint64_t>(q4_0_blocks_.size()) * sizeof(Q4_0Block32);
    }
    return 0ULL;
  }

  uint64_t allocated_bytes() const noexcept {
    return uint64_t(fp32_weights_.capacity())*sizeof(float)+fp8_codes_.capacity()+
           uint64_t(fp8_row_scales_.capacity())*sizeof(float)+
           uint64_t(mxfp4_blocks_.capacity())*sizeof(Mxfp4Block32)+uint64_t(q4_0_blocks_.capacity())*sizeof(Q4_0Block32);
  }

  // Projects hidden [hidden_size] -> full vocab FP32 logits [vocab_size].
  // Output is explicitly cast/upcast to float (float32).
  bool project_to_fp32(std::span<const float> hidden,
                       std::vector<float>& out_fp32_logits,
                       std::string* out_error = nullptr) const {
    if (!packed_) {
      if (out_error) *out_error = "QuantizedDraftLmHead is not packed.";
      return false;
    }
    if (hidden.size() != static_cast<size_t>(cfg_.hidden_size)) {
      if (out_error) *out_error = "QuantizedDraftLmHead::project_to_fp32 hidden size mismatch.";
      return false;
    }

    out_fp32_logits.resize(cfg_.vocab_size);
    const float* h_ptr = hidden.data();
    for (uint32_t r = 0U; r < cfg_.vocab_size; ++r) {
      out_fp32_logits[r] = project_row_fp32(r, h_ptr);
    }
    return true;
  }

  // Projects hidden [hidden_size] onto an FR-Spec shortlist subset of vocab IDs.
  // Cold tokens receive -inf; hot tokens receive explicitly upcast FP32 logits.
  bool project_shortlist_to_fp32(std::span<const float> hidden,
                                 std::span<const uint32_t> shortlist_ids,
                                 std::vector<float>& out_fp32_logits,
                                 std::string* out_error = nullptr) const {
    if (!packed_) {
      if (out_error) *out_error = "QuantizedDraftLmHead is not packed.";
      return false;
    }
    if (hidden.size() != static_cast<size_t>(cfg_.hidden_size)) {
      if (out_error) {
        *out_error = "QuantizedDraftLmHead::project_shortlist_to_fp32 hidden size mismatch.";
      }
      return false;
    }
    if (shortlist_ids.empty()) {
      return project_to_fp32(hidden, out_fp32_logits, out_error);
    }

    for(uint32_t id:shortlist_ids)if(id>=cfg_.vocab_size) {
      if(out_error)*out_error="Shortlist token ID out of vocabulary range.";
      return false;
    }
    const float cold=-std::numeric_limits<float>::infinity();
    out_fp32_logits.assign(cfg_.vocab_size,cold);
    const float* h_ptr=hidden.data();
    for(uint32_t id:shortlist_ids)
      if(out_fp32_logits[id]==cold)out_fp32_logits[id]=project_row_fp32(id,h_ptr);
    return true;
  }

  // Convenience overload accepting FrSpecMallPruner directly.
  bool project_to_fp32_with_fr_spec(std::span<const float> hidden,
                                    const FrSpecMallPruner& pruner,
                                    std::vector<float>& out_fp32_logits,
                                    std::string* out_error = nullptr) const {
    if (pruner.is_active()) {
      return project_shortlist_to_fp32(hidden, pruner.hot_vocab_ids(), out_fp32_logits, out_error);
    }
    return project_to_fp32(hidden, out_fp32_logits, out_error);
  }

  // Projects and appends the upcast FP32 logits row directly into the drafter's FP32 cache.
  bool project_and_cache(std::span<const float> hidden,
                         DraftFp32LogitsCache& cache,
                         std::span<const uint32_t> shortlist_ids = {},
                         std::string* out_error = nullptr) const {
    auto logits=cache.take_spare();
    const bool ok = shortlist_ids.empty()
                        ? project_to_fp32(hidden, logits, out_error)
                        : project_shortlist_to_fp32(hidden, shortlist_ids, logits, out_error);
    if (!ok) return false;
    cache.push_fp32_logits(std::move(logits));
    return true;
  }

 private:
  void pack_fp8_per_channel(std::span<const float> fp32_weights) {
    const size_t v = cfg_.vocab_size;
    const size_t h = cfg_.hidden_size;
    fp8_codes_.resize(v * h);
    fp8_row_scales_.resize(v);

    for (size_t r = 0U; r < v; ++r) {
      const float* row = fp32_weights.data() + r * h;
      float amax = 0.0f;
      for (size_t c = 0U; c < h; ++c) {
        const float a = std::fabs(detail::sanitize_f32_qlm(row[c]));
        if (a > amax) amax = a;
      }
      const double scale_d = (amax > 0.0f)
                                 ? (static_cast<double>(amax) / static_cast<double>(kDraftLmHeadFp8E4M3MaxF32))
                                 : 1.0;
      const float scale = (scale_d > 0.0 && std::isfinite(scale_d)) ? static_cast<float>(scale_d) : 1.0f;
      const double inv_scale_d = (amax > 0.0f && scale_d > 0.0 && std::isfinite(scale_d)) ? (1.0 / scale_d) : 0.0;
      fp8_row_scales_[r] = scale;

      uint8_t* dst = fp8_codes_.data() + r * h;
      for (size_t c = 0U; c < h; ++c) {
        dst[c] = detail::encode_fp8_e4m3fn(static_cast<float>(static_cast<double>(detail::sanitize_f32_qlm(row[c])) * inv_scale_d));
      }
    }
  }

  void pack_mxfp4_block32(std::span<const float> fp32_weights) {
    const size_t v = cfg_.vocab_size;
    const size_t h = cfg_.hidden_size;
    const size_t blocks_per_row = h / kDraftLmHeadBlockSize;
    mxfp4_blocks_.resize(v * blocks_per_row);

    for (size_t r = 0U; r < v; ++r) {
      const float* row = fp32_weights.data() + r * h;
      Mxfp4Block32* row_blks = mxfp4_blocks_.data() + r * blocks_per_row;
      for (size_t b = 0U; b < blocks_per_row; ++b) {
        const float* src = row + b * kDraftLmHeadBlockSize;
        float amax = 0.0f;
        for (size_t i = 0U; i < kDraftLmHeadBlockSize; ++i) {
          const float a = std::fabs(detail::sanitize_f32_qlm(src[i]));
          if (a > amax) amax = a;
        }
        const uint8_t e8m0 = detail::encode_e8m0_scale_for_amax(amax);
        const float scale = detail::decode_e8m0_scale(e8m0);
        const float inv_scale = (scale > 0.0f && amax > 0.0f) ? (1.0f / scale) : 0.0f;

        Mxfp4Block32 blk{};
        blk.e8m0_scale = e8m0;
        for (size_t j = 0U; j < 16U; ++j) {
          const uint8_t q0 =
              detail::encode_mxfp4_e2m1(detail::sanitize_f32_qlm(src[2U * j]) * inv_scale);
          const uint8_t q1 =
              detail::encode_mxfp4_e2m1(detail::sanitize_f32_qlm(src[2U * j + 1U]) * inv_scale);
          blk.qs[j] = static_cast<uint8_t>((q0 & 0x0FU) | static_cast<uint8_t>((q1 & 0x0FU) << 4U));
        }
        row_blks[b] = blk;
      }
    }
  }

  void pack_q4_0_block32(std::span<const float> fp32_weights) {
    const size_t v = cfg_.vocab_size;
    const size_t h = cfg_.hidden_size;
    const size_t blocks_per_row = h / kDraftLmHeadBlockSize;
    q4_0_blocks_.resize(v * blocks_per_row);

    for (size_t r = 0U; r < v; ++r) {
      const float* row = fp32_weights.data() + r * h;
      Q4_0Block32* row_blks = q4_0_blocks_.data() + r * blocks_per_row;
      for (size_t b = 0U; b < blocks_per_row; ++b) {
        const float* src = row + b * kDraftLmHeadBlockSize;
        float max_v = 0.0f;
        float amax = 0.0f;
        for (size_t i = 0U; i < kDraftLmHeadBlockSize; ++i) {
          const float val = detail::sanitize_f32_qlm(src[i]);
          const float a = std::fabs(val);
          if (a > amax) {
            amax = a;
            max_v = val;
          }
        }
        const float d = std::clamp(max_v / -8.0f, -65504.0f, 65504.0f);
        const uint16_t d_fp16 = detail::f32_to_f16_bits(d);
        const float d_quant = strata::quant::fp16_to_fp32_finite(d_fp16);
        const float inv_d = (d_quant != 0.0f) ? (1.0f / d_quant) : 0.0f;

        Q4_0Block32 blk{};
        blk.d_fp16 = d_fp16;
        for (size_t j = 0U; j < 16U; ++j) {
          const double v0 = static_cast<double>(detail::sanitize_f32_qlm(src[j])) * inv_d;
          const double v1 = static_cast<double>(detail::sanitize_f32_qlm(src[j + 16U])) * inv_d;
          const int q0 = std::clamp(static_cast<int>(std::clamp(std::floor(v0 + 8.5), 0.0, 15.0)), 0, 15);
          const int q1 = std::clamp(static_cast<int>(std::clamp(std::floor(v1 + 8.5), 0.0, 15.0)), 0, 15);
          blk.qs[j] = static_cast<uint8_t>(static_cast<uint8_t>(q0) |
                                           static_cast<uint8_t>(q1 << 4));
        }
        row_blks[b] = blk;
      }
    }
  }

  float project_row_fp32(uint32_t row_idx, const float* hidden) const noexcept {
    const size_t h = cfg_.hidden_size;
    switch (cfg_.mode) {
      case DraftLmHeadQuantMode::None_FP32: {
        const float* row = fp32_weights_.data() + static_cast<size_t>(row_idx) * h;
        double acc = 0.0;
        for (size_t c = 0U; c < h; ++c) {
          acc += static_cast<double>(row[c]) * static_cast<double>(hidden[c]);
        }
        return detail::sanitize_f32_qlm(static_cast<float>(acc));
      }
      case DraftLmHeadQuantMode::FP8_PerChannel: {
        const uint8_t* row = fp8_codes_.data() + static_cast<size_t>(row_idx) * h;
        const auto& lut = detail::fp8_e4m3fn_lut();
        double acc = 0.0;
        for (size_t c = 0U; c < h; ++c) {
          acc += static_cast<double>(lut[row[c]]) * static_cast<double>(hidden[c]);
        }
        const double scaled = acc * static_cast<double>(fp8_row_scales_[row_idx]);
        return detail::sanitize_f32_qlm(static_cast<float>(scaled));
      }
      case DraftLmHeadQuantMode::MXFP4_Block32: {
        const size_t blocks_per_row = h / kDraftLmHeadBlockSize;
        const Mxfp4Block32* row_blks =
            mxfp4_blocks_.data() + static_cast<size_t>(row_idx) * blocks_per_row;
        double acc = 0.0;
        for (size_t b = 0U; b < blocks_per_row; ++b) {
          const Mxfp4Block32& blk = row_blks[b];
          const double scale = static_cast<double>(detail::decode_e8m0_scale(blk.e8m0_scale));
          const float* hx = hidden + b * kDraftLmHeadBlockSize;
          double blk_dot = 0.0;
          for (size_t j = 0U; j < 16U; ++j) {
            const uint8_t packed = blk.qs[j];
            const float w0 = detail::kMxfp4E2M1Lut[packed & 0x0FU];
            const float w1 = detail::kMxfp4E2M1Lut[(packed >> 4U) & 0x0FU];
            blk_dot += static_cast<double>(w0) * static_cast<double>(hx[2U * j]) +
                       static_cast<double>(w1) * static_cast<double>(hx[2U * j + 1U]);
          }
          acc += scale * blk_dot;
        }
        return detail::sanitize_f32_qlm(static_cast<float>(acc));
      }
      case DraftLmHeadQuantMode::Q4_0_Block32: {
        const size_t blocks_per_row = h / kDraftLmHeadBlockSize;
        const Q4_0Block32* row_blks =
            q4_0_blocks_.data() + static_cast<size_t>(row_idx) * blocks_per_row;
        double acc = 0.0;
        for (size_t b = 0U; b < blocks_per_row; ++b) {
          const Q4_0Block32& blk = row_blks[b];
          const double d = static_cast<double>(strata::quant::fp16_to_fp32_finite(blk.d_fp16));
          const float* hx = hidden + b * kDraftLmHeadBlockSize;
          double blk_dot = 0.0;
          for (size_t j = 0U; j < 16U; ++j) {
            const uint8_t packed = blk.qs[j];
            const int q0 = static_cast<int>(packed & 0x0FU) - 8;
            const int q1 = static_cast<int>((packed >> 4U) & 0x0FU) - 8;
            blk_dot += static_cast<double>(q0) * static_cast<double>(hx[j]) +
                       static_cast<double>(q1) * static_cast<double>(hx[j + 16U]);
          }
          acc += d * blk_dot;
        }
        return detail::sanitize_f32_qlm(static_cast<float>(acc));
      }
    }
    return 0.0f;
  }

  DraftLmHeadQuantConfig cfg_{};
  DraftLmHeadCompatResult compat_{};
  bool packed_ = false;
  std::vector<float> fp32_weights_;
  std::vector<uint8_t> fp8_codes_;
  std::vector<float> fp8_row_scales_;
  std::vector<Mxfp4Block32> mxfp4_blocks_;
  std::vector<Q4_0Block32> q4_0_blocks_;
};

// ============================================================================
// End-to-End Quantized Draft + Unquantized FP32 Target Lossless Verification
// ============================================================================

struct QuantDraftSpecVerifyOutcome {
  bool ok = false;
  DraftLmHeadQuantMode draft_mode = DraftLmHeadQuantMode::None_FP32;
  HeadDtype target_head_dtype = HeadDtype::Float32;
  HeadDtype draft_cache_dtype = HeadDtype::Float32;
  std::vector<uint32_t> draft_tokens;
  DraftFp32LogitsCache draft_logits_cache;
  std::vector<std::vector<float>> target_fp32_logits;
  SpeculativeVerifyResult verify{};
  std::string error;
};

// Runs K quantized draft lm_head projections (upcast to FP32 cache) and K+1 strictly
// unquantized FP32 target lm_head projections, then executes lossless speculative
// rejection sampling (`Delta-KLD == 0.0`).
inline QuantDraftSpecVerifyOutcome verify_quantized_draft_against_fp32_target(
    const QuantizedDraftLmHead& draft_head,
    std::span<const float> target_fp32_lm_head_weights,
    std::span<const std::vector<float>> draft_hidden_states,
    std::span<const std::vector<float>> target_hidden_states,
    const SamplingConfig& sampling,
    Xoshiro256PlusPlus& rng,
    std::span<const uint32_t> shortlist_ids = {}) {
  QuantDraftSpecVerifyOutcome out{};
  out.draft_mode = draft_head.mode();
  out.target_head_dtype = HeadDtype::Float32;
  out.draft_cache_dtype = draft_head.output_logits_dtype();

  if (!draft_head.is_packed()) {
    out.error = "QuantizedDraftLmHead is not packed.";
    return out;
  }
  const size_t k = draft_hidden_states.size();
  if (target_hidden_states.size() != k + 1U) {
    out.error = "Expected K+1 target_hidden_states for K draft_hidden_states.";
    return out;
  }

  const uint32_t vocab = draft_head.config().vocab_size;
  const uint32_t hidden = draft_head.config().hidden_size;

  out.draft_tokens.reserve(k);
  out.draft_logits_cache.reserve(k);
  for (size_t i = 0U; i < k; ++i) {
    std::string err;
    if (!draft_head.project_and_cache(draft_hidden_states[i], out.draft_logits_cache, shortlist_ids,
                                      &err)) {
      out.error = std::move(err);
      return out;
    }
    const uint32_t tok = sample_token(out.draft_logits_cache.at(i), sampling, rng);
    out.draft_tokens.push_back(tok);
  }

  out.target_fp32_logits.resize(k + 1U);
  for (size_t i = 0U; i <= k; ++i) {
    std::string err;
    if (!fp32_target_project(target_fp32_lm_head_weights, target_hidden_states[i], vocab, hidden,
                             out.target_fp32_logits[i], &err)) {
      out.error = std::move(err);
      return out;
    }
  }

  out.verify = verify_mtp_draft_step_from_logits(
      out.draft_tokens, out.target_fp32_logits, out.draft_logits_cache.rows(), sampling, rng);
  if (!out.verify.valid) {
    out.error = out.verify.error;
    return out;
  }

  out.ok = true;
  return out;
}

// ============================================================================
// Exact Analytical Lossless Rejection Distribution & KL Divergence Helpers
// ============================================================================

// Computes the exact single-token marginal distribution emitted by Leviathan et al.
// speculative rejection sampling when drafting from `draft_q` and verifying against
// exact FP32 target distribution `target_p`. Mathematically identical to `target_p`
// (Delta-KLD == 0.0) regardless of quantization perturbation in `draft_q`.
inline std::vector<double> compute_exact_speculative_marginal(
    std::span<const float> target_p,
    std::span<const float> draft_q) {
  const size_t n = target_p.size();
  std::vector<double> out(n, 0.0);
  if (n == 0U || draft_q.size() != n) return out;

  double sum_p = 0.0;
  double sum_q = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    sum_p += (std::isfinite(target_p[i]) && target_p[i] > 0.0f) ? static_cast<double>(target_p[i])
                                                                : 0.0;
    sum_q += (std::isfinite(draft_q[i]) && draft_q[i] > 0.0f) ? static_cast<double>(draft_q[i])
                                                              : 0.0;
  }
  if (!(sum_p > 0.0) || !(sum_q > 0.0)) return out;

  double accept_mass = 0.0;
  double residual_sum = 0.0;
  std::vector<double> p_norm(n, 0.0);
  std::vector<double> q_norm(n, 0.0);
  for (size_t i = 0U; i < n; ++i) {
    p_norm[i] = (std::isfinite(target_p[i]) && target_p[i] > 0.0f)
                    ? (static_cast<double>(target_p[i]) / sum_p)
                    : 0.0;
    q_norm[i] = (std::isfinite(draft_q[i]) && draft_q[i] > 0.0f)
                    ? (static_cast<double>(draft_q[i]) / sum_q)
                    : 0.0;
    accept_mass += std::min(p_norm[i], q_norm[i]);
    const double diff = p_norm[i] - q_norm[i];
    if (diff > 0.0) residual_sum += diff;
  }

  const double reject_mass = std::max(0.0, 1.0 - accept_mass);
  for (size_t i = 0U; i < n; ++i) {
    const double acc_prob =
        (q_norm[i] > 0.0) ? std::min(1.0, p_norm[i] / q_norm[i]) : ((p_norm[i] > 0.0) ? 1.0 : 0.0);
    const double accept_term = q_norm[i] * acc_prob;
    const double res_num = std::max(0.0, p_norm[i] - q_norm[i]);
    const double reject_term =
        (residual_sum > 0.0) ? (reject_mass * (res_num / residual_sum)) : 0.0;
    out[i] = accept_term + reject_term;
  }
  return out;
}

// Same probabilistic diagnostic as compute_exact_speculative_marginal
// followed by KL, without materializing three vocab-sized double arrays.
// Keep the exact summation and acceptance/rejection formulas, not a forced 0.
inline double compute_exact_speculative_kld_nats(std::span<const float> p,
                                                  std::span<const float> q) {
  if(p.empty())return std::numeric_limits<double>::infinity();
  double sp=0.0,sq=0.0;
  auto mass=[](float v){return std::isfinite(v)&&v>0.0f?static_cast<double>(v):0.0;};
  for(float v:p)sp+=mass(v);
  if(!(sp>0.0))return 0.0;
  if(p.size()!=q.size())return std::numeric_limits<double>::infinity();
  for(float v:q)sq+=mass(v);
  if(!(sq>0.0))return std::numeric_limits<double>::infinity();
  double accept=0.0,residual=0.0;
  for(size_t i=0;i<p.size();++i){
    const double pn=mass(p[i])/sp,qn=mass(q[i])/sq;
    accept+=std::min(pn,qn);
    const double diff=pn-qn;
    if(diff>0.0)residual+=diff;
  }
  const double reject=std::max(0.0,1.0-accept);
  double kl=0.0;
  for(size_t i=0;i<p.size();++i){
    const double pn=mass(p[i])/sp;
    if(pn<=0.0)continue;
    const double qn=mass(q[i])/sq;
    const double prob=qn>0.0?std::min(1.0,pn/qn):1.0;
    const double accept_term=qn*prob;
    const double reject_term=residual>0.0?reject*(std::max(0.0,pn-qn)/residual):0.0;
    const double emitted=accept_term+reject_term;
    if(!(emitted>0.0))return std::numeric_limits<double>::infinity();
    kl+=pn*std::log(pn/emitted);
  }
  return std::max(0.0,kl);
}

// Computes KL(target_p || emitted_dist) in nats. Returns 0.0 for identical distributions.
inline double compute_kl_divergence_nats(std::span<const float> target_p,
                                         std::span<const double> emitted_dist) {
  if (target_p.size() != emitted_dist.size() || target_p.empty()) {
    return std::numeric_limits<double>::infinity();
  }
  double sum_p = 0.0;
  for (float v : target_p) {
    if (std::isfinite(v) && v > 0.0f) sum_p += static_cast<double>(v);
  }
  if (!(sum_p > 0.0)) return 0.0;

  double kl = 0.0;
  for (size_t i = 0U; i < target_p.size(); ++i) {
    const double p = (std::isfinite(target_p[i]) && target_p[i] > 0.0f)
                         ? (static_cast<double>(target_p[i]) / sum_p)
                         : 0.0;
    if (p <= 0.0) continue;
    const double q = emitted_dist[i];
    if (!(q > 0.0)) return std::numeric_limits<double>::infinity();
    kl += p * std::log(p / q);
  }
  return std::max(0.0, kl);
}

} // namespace strata::nemochonk
