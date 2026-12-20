#pragma once

// R22 Lane 08 — Track B (Opt-In Experimental ONLY, isolated from Track A)
// Adaptive Tiered KV-Cache Compression with Sink+Recent Lossless Protection
// & Per-Head Attention-Mass Kill-Switch targeting the 32K Decode bottleneck
// on AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 624 GB/s GDDR6).
//
// Hard Invariants:
// - Default-OFF opt-in: STRATA_R22_TRACKB_TIERED_KV=0
// - Uncached dynamic env lookup (never static-cached) (uncached dynamic parsing per query)
// - Strict strtoul/strtof env parsing with endptr validation (strict strtol / strtof with endptr validation)
// - Zero unsafe DPP bound-control hazards
// - alignas(16) enforced on every public/internal struct

#include <cerrno>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::kv::r22 {

// ---------------------------------------------------------------------------
// Constants & Hardware Reference (RX 7800 XT / gfx1101)
// ---------------------------------------------------------------------------
inline constexpr const char* kEnvTrackBEnable = "STRATA_R22_TRACKB_TIERED_KV";
inline constexpr const char* kEnvSinkTokens = "STRATA_R22_TRACKB_KV_SINK";
inline constexpr const char* kEnvRecentTokens = "STRATA_R22_TRACKB_KV_RECENT";
inline constexpr const char* kEnvColdMassMax = "STRATA_R22_TRACKB_KV_COLD_MASS_MAX";
inline constexpr const char* kEnvKldMax = "STRATA_R22_TRACKB_KV_KLD_MAX";

inline constexpr std::uint32_t kQuantBlockElems = 32U;
// Packed VRAM byte footprints per 32-element block:
// - FP16: 32 * 2 = 64 bytes (2.0000 B/elem)
// - Q8_0: 2B fp16 scale + 32B int8 = 34 bytes (1.0625 B/elem)
// - Q4_0: 2B fp16 scale + 16B packed 4-bit = 18 bytes (0.5625 B/elem)
inline constexpr std::size_t kFp16PackedBytesPerBlock = 64U;
inline constexpr std::size_t kQ8_0PackedBytesPerBlock = 34U;
inline constexpr std::size_t kQ4_0PackedBytesPerBlock = 18U;
inline constexpr double kRx7800XtPeakBandwidthGBs = 624.0;

enum class LosslessTier : std::uint32_t {
  FP16 = 0U,
  Q8_0 = 1U,
};

enum class TokenTier : std::uint32_t {
  LosslessSink = 0U,
  LosslessRecent = 1U,
  LosslessHot = 2U,  // Default-OFF, short seq, or active fallback
  ColdQ4_0 = 3U,
};

enum class ActiveHeadTier : std::uint32_t {
  Lossless = 0U,
  TieredColdQ4_0 = 1U,
};

enum class FallbackReason : std::uint32_t {
  None = 0U,
  OptInDisabled = 1U,
  SequenceBelowColdThreshold = 2U,
  ColdAttentionMassSpike = 3U,
  KldDriftGuardTripped = 4U,
  NonFiniteMetric = 5U,
  CooldownActive = 6U,
  StickyLosslessLocked = 7U,
};

// ---------------------------------------------------------------------------
// Uncached, Safe Environment Variable Parsing (Uncached dynamic lookup, strict strtoul/strtof)
// ---------------------------------------------------------------------------
inline bool parse_env_bool_uncached(const char* env_name, bool default_value) noexcept {
  if (env_name == nullptr) {
    return default_value;
  }
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || raw[0] == '\0') {
    return default_value;
  }
  const std::string_view sv(raw);
  if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" ||
      sv == "yes" || sv == "YES") {
    return true;
  }
  if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "off" || sv == "OFF" ||
      sv == "no" || sv == "NO") {
    return false;
  }
  return default_value;
}

inline std::uint32_t parse_env_u32_uncached(const char* env_name,
                                            std::uint32_t default_value,
                                            std::uint32_t min_val,
                                            std::uint32_t max_val) noexcept {
  if (env_name == nullptr) {
    return default_value;
  }
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || raw[0] == '\0') {
    return default_value;
  }
  if (raw[0] == '-') {
    return default_value;
  }
  errno = 0;
  char* end_ptr = nullptr;
  const unsigned long parsed = std::strtoul(raw, &end_ptr, 10);
  if (errno == ERANGE || end_ptr == raw || (end_ptr != nullptr && *end_ptr != '\0')) {
    return default_value;
  }
  if (parsed < static_cast<unsigned long>(min_val) ||
      parsed > static_cast<unsigned long>(max_val)) {
    return default_value;
  }
  return static_cast<std::uint32_t>(parsed);
}

inline float parse_env_f32_uncached(const char* env_name,
                                    float default_value,
                                    float min_val,
                                    float max_val) noexcept {
  if (env_name == nullptr) {
    return default_value;
  }
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || raw[0] == '\0') {
    return default_value;
  }
  char* end_ptr = nullptr;
  const float parsed = std::strtof(raw, &end_ptr);
  if (end_ptr == raw || (end_ptr != nullptr && *end_ptr != '\0') ||
      !std::isfinite(parsed)) {
    return default_value;
  }
  if (parsed < min_val || parsed > max_val) {
    return default_value;
  }
  return parsed;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 Binary16 (FP16) Conversion Helpers
// ---------------------------------------------------------------------------
inline std::uint16_t fp32_to_fp16(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
  const std::uint32_t frac = bits & 0x007FFFFFU;

  if (exp == 128) {
    // Inf or NaN
    return static_cast<std::uint16_t>(sign | 0x7C00U | (frac != 0U ? 0x0200U : 0U));
  }
  if (exp > 15) {
    // Clamp overflow to max finite FP16 (65504.0)
    return static_cast<std::uint16_t>(sign | 0x7BFFU);
  }
  if (exp < -14) {
    // Subnormal or underflow to signed zero
    if (exp < -24) {
      return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t mant = frac | 0x00800000U;
    const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
    const std::uint32_t rounded = (mant + (1U << (shift - 1U))) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  // Normal FP16 with round-to-nearest
  const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15) << 10U;
  const std::uint32_t h_frac = (frac + 0x00001000U) >> 13U;
  if (h_frac == 0x0400U) {
    const std::uint32_t next_exp = h_exp + 0x0400U;
    if (next_exp >= 0x7C00U) {
      return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<std::uint16_t>(sign | next_exp);
  }
  return static_cast<std::uint16_t>(sign | h_exp | (h_frac & 0x03FFU));
}

inline float fp16_to_fp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t frac = h & 0x03FFU;

  std::uint32_t out_bits = 0U;
  if (exp == 0U) {
    if (frac == 0U) {
      out_bits = sign;
    } else {
      // Subnormal
      std::uint32_t m = frac;
      std::int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      out_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23U) | (m << 13U);
    }
  } else if (exp == 31U) {
    out_bits = sign | 0x7F800000U | (frac << 13U);
  } else {
    out_bits = sign | ((exp + 112U) << 23U) | (frac << 13U);
  }
  return std::bit_cast<float>(out_bits);
}

// ---------------------------------------------------------------------------
// 16-Byte Aligned Quantization Block Structs
// ---------------------------------------------------------------------------
struct alignas(16) BlockQ4_0 {
  static constexpr std::size_t kPackedBytes = kQ4_0PackedBytesPerBlock;
  std::uint16_t d_fp16{0U};
  std::array<std::uint8_t, 16U> qs{};
};
static_assert(alignof(BlockQ4_0) >= 16U, "BlockQ4_0 must be 16-byte aligned");

struct alignas(16) BlockQ8_0 {
  static constexpr std::size_t kPackedBytes = kQ8_0PackedBytesPerBlock;
  std::uint16_t d_fp16{0U};
  std::array<std::int8_t, 32U> qs{};
};
static_assert(alignof(BlockQ8_0) >= 16U, "BlockQ8_0 must be 16-byte aligned");

// Symmetric 32-element Q4_0 quantizer (range [-7, +7] encoded as nibble [1, 15], 0 -> 8).
inline BlockQ4_0 quantize_block_q4_0(const float* src32) noexcept {
  BlockQ4_0 blk{};
  float amax = 0.0f;
  for (std::uint32_t i = 0U; i < kQuantBlockElems; ++i) {
    const float v = std::fabs(src32[i]);
    if (v > amax) {
      amax = v;
    }
  }
  const float d = amax / 7.0f;
  blk.d_fp16 = fp32_to_fp16(d);
  const float d_eff = fp16_to_fp32(blk.d_fp16);
  const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

  for (std::uint32_t i = 0U; i < 16U; ++i) {
    const float raw0 = src32[2U * i] * inv_d;
    const float raw1 = src32[2U * i + 1U] * inv_d;
    const float f0 = std::isfinite(raw0) ? std::clamp(raw0, -7.0f, 7.0f) : 0.0f;
    const float f1 = std::isfinite(raw1) ? std::clamp(raw1, -7.0f, 7.0f) : 0.0f;
    const int q0 = std::clamp(static_cast<int>(std::lround(f0)), -7, 7);
    const int q1 = std::clamp(static_cast<int>(std::lround(f1)), -7, 7);
    const std::uint8_t u0 = static_cast<std::uint8_t>(q0 + 8);
    const std::uint8_t u1 = static_cast<std::uint8_t>(q1 + 8);
    blk.qs[i] = static_cast<std::uint8_t>((u0 & 0x0FU) | ((u1 & 0x0FU) << 4U));
  }
  return blk;
}

inline void dequantize_block_q4_0(const BlockQ4_0& blk, float* dst32) noexcept {
  const float d = fp16_to_fp32(blk.d_fp16);
  for (std::uint32_t i = 0U; i < 16U; ++i) {
    const int q0 = static_cast<int>(blk.qs[i] & 0x0FU) - 8;
    const int q1 = static_cast<int>((blk.qs[i] >> 4U) & 0x0FU) - 8;
    dst32[2U * i] = static_cast<float>(q0) * d;
    dst32[2U * i + 1U] = static_cast<float>(q1) * d;
  }
}

inline BlockQ8_0 quantize_block_q8_0(const float* src32) noexcept {
  BlockQ8_0 blk{};
  float amax = 0.0f;
  for (std::uint32_t i = 0U; i < kQuantBlockElems; ++i) {
    const float v = std::fabs(src32[i]);
    if (v > amax) {
      amax = v;
    }
  }
  const float d = amax / 127.0f;
  blk.d_fp16 = fp32_to_fp16(d);
  const float d_eff = fp16_to_fp32(blk.d_fp16);
  const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

  for (std::uint32_t i = 0U; i < kQuantBlockElems; ++i) {
    const float raw = src32[i] * inv_d;
    const float clamped = std::isfinite(raw) ? std::clamp(raw, -127.0f, 127.0f) : 0.0f;
    const int q = std::clamp(static_cast<int>(std::lround(clamped)), -127, 127);
    blk.qs[i] = static_cast<std::int8_t>(q);
  }
  return blk;
}

inline void dequantize_block_q8_0(const BlockQ8_0& blk, float* dst32) noexcept {
  const float d = fp16_to_fp32(blk.d_fp16);
  for (std::uint32_t i = 0U; i < kQuantBlockElems; ++i) {
    dst32[i] = static_cast<float>(blk.qs[i]) * d;
  }
}

// ---------------------------------------------------------------------------
// Configuration, Per-Head State, Decision, Telemetry & Bandwidth Structs
// ---------------------------------------------------------------------------
struct alignas(16) TieredKvConfig {
  bool enabled{false};  // Default OFF: STRATA_R22_TRACKB_TIERED_KV=0
  bool sticky_fallback_on_trip{false};
  std::uint16_t reserved_pad{0U};
  std::uint32_t sink_tokens{64U};
  std::uint32_t recent_window_tokens{1024U};
  std::uint32_t num_layers{32U};
  std::uint32_t num_kv_heads{8U};
  std::uint32_t head_dim{128U};
  LosslessTier lossless_tier{LosslessTier::FP16};
  float cold_attn_mass_threshold{0.05f};  // 5% cold attention mass kill-switch
  float kld_threshold{0.005f};            // KLD drift guard threshold
  float max_abs_drift_threshold{0.15f};   // Max attention output L-inf drift
  std::uint32_t fallback_cooldown_steps{64U};

  static TieredKvConfig from_env_uncached() noexcept {
    TieredKvConfig cfg{};
    cfg.enabled = parse_env_bool_uncached(kEnvTrackBEnable, false);
    cfg.sink_tokens = parse_env_u32_uncached(kEnvSinkTokens, 64U, 0U, 4096U);
    cfg.recent_window_tokens =
        parse_env_u32_uncached(kEnvRecentTokens, 1024U, 32U, 16384U);
    cfg.cold_attn_mass_threshold =
        parse_env_f32_uncached(kEnvColdMassMax, 0.05f, 1e-4f, 0.99f);
    cfg.kld_threshold = parse_env_f32_uncached(kEnvKldMax, 0.005f, 1e-6f, 1.0f);
    return cfg;
  }
};
static_assert(alignof(TieredKvConfig) >= 16U, "TieredKvConfig must be 16-byte aligned");

struct alignas(16) HeadGuardState {
  ActiveHeadTier active_tier{ActiveHeadTier::Lossless};
  FallbackReason last_fallback_reason{FallbackReason::OptInDisabled};
  std::uint32_t cooldown_remaining{0U};
  std::uint32_t kill_switch_trips{0U};
  std::uint32_t kld_guard_trips{0U};
  std::uint32_t compressed_steps{0U};
  std::uint32_t lossless_steps{0U};
  float last_cold_attn_mass{0.0f};
  float last_kld{0.0f};
  float last_max_abs_drift{0.0f};
  bool sticky_lossless{false};
};
static_assert(alignof(HeadGuardState) >= 16U, "HeadGuardState must be 16-byte aligned");

struct alignas(16) HeadKillSwitchDecision {
  ActiveHeadTier tier{ActiveHeadTier::Lossless};
  FallbackReason reason{FallbackReason::OptInDisabled};
  bool triggered_instant_fallback{false};
  float observed_cold_attn_mass{0.0f};
  float observed_kld{0.0f};
  float observed_max_abs_drift{0.0f};
};
static_assert(alignof(HeadKillSwitchDecision) >= 16U,
              "HeadKillSwitchDecision must be 16-byte aligned");

struct alignas(16) KldDriftMetrics {
  double kld{0.0};
  double max_abs_prob_diff{0.0};
  double max_abs_value_drift{0.0};
  double cosine_similarity{1.0};
};
static_assert(alignof(KldDriftMetrics) >= 16U, "KldDriftMetrics must be 16-byte aligned");

struct alignas(16) BandwidthReport {
  std::uint32_t seq_len{0U};
  std::uint32_t sink_tokens_protected{0U};
  std::uint32_t recent_tokens_protected{0U};
  std::uint32_t cold_tokens{0U};
  std::uint32_t total_kv_heads{0U};
  std::uint32_t compressed_kv_heads{0U};
  std::uint64_t baseline_bytes_per_step{0U};
  std::uint64_t tiered_bytes_per_step{0U};
  std::uint64_t bytes_saved_per_step{0U};
  double baseline_bytes_per_elem{0.0};
  double effective_bytes_per_elem{0.0};
  double bandwidth_reduction_pct{0.0};
  double bandwidth_speedup_x{1.0};
  double rx7800xt_peak_read_ms_baseline{0.0};
  double rx7800xt_peak_read_ms_tiered{0.0};
};
static_assert(alignof(BandwidthReport) >= 16U,
              "BandwidthReport must be 16-byte aligned");

// ---------------------------------------------------------------------------
// KLD & Attention Distribution Drift Calculators
// ---------------------------------------------------------------------------
inline double compute_softmax_kld(const float* p_ref,
                                  const float* q_approx,
                                  std::size_t n) noexcept {
  if (n == 0U) {
    return 0.0;
  }
  if (p_ref == nullptr || q_approx == nullptr) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  constexpr double kEps = 1e-12;
  double kld = 0.0;
  for (std::size_t i = 0U; i < n; ++i) {
    const double p = static_cast<double>(p_ref[i]);
    const double q_raw = static_cast<double>(q_approx[i]);
    if (!std::isfinite(p) || !std::isfinite(q_raw)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (p <= kEps) {
      continue;
    }
    const double q = (std::max)(q_raw, kEps);
    kld += p * std::log(p / q);
  }
  return std::isfinite(kld) ? (std::max)(0.0, kld)
                            : std::numeric_limits<double>::quiet_NaN();
}

inline KldDriftMetrics compute_logits_kld_metrics(const float* logits_ref,
                                                  const float* logits_approx,
                                                  std::size_t n) {
  KldDriftMetrics m{};
  if (n == 0U) {
    return m;
  }
  if (logits_ref == nullptr || logits_approx == nullptr) {
    m.kld = std::numeric_limits<double>::quiet_NaN();
    m.max_abs_prob_diff = std::numeric_limits<double>::quiet_NaN();
    m.max_abs_value_drift = std::numeric_limits<double>::quiet_NaN();
    m.cosine_similarity = std::numeric_limits<double>::quiet_NaN();
    return m;
  }
  double max_ref = -std::numeric_limits<double>::infinity();
  double max_app = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0U; i < n; ++i) {
    const double lr = static_cast<double>(logits_ref[i]);
    const double la = static_cast<double>(logits_approx[i]);
    if (!std::isfinite(lr) || !std::isfinite(la)) {
      m.kld = std::numeric_limits<double>::quiet_NaN();
      m.max_abs_prob_diff = std::numeric_limits<double>::quiet_NaN();
      m.max_abs_value_drift = std::numeric_limits<double>::quiet_NaN();
      m.cosine_similarity = std::numeric_limits<double>::quiet_NaN();
      return m;
    }
    max_ref = (std::max)(max_ref, lr);
    max_app = (std::max)(max_app, la);
  }
  std::vector<float> p(n);
  std::vector<float> q(n);
  double sum_p = 0.0;
  double sum_q = 0.0;
  for (std::size_t i = 0U; i < n; ++i) {
    const double ep = std::exp(static_cast<double>(logits_ref[i]) - max_ref);
    const double eq = std::exp(static_cast<double>(logits_approx[i]) - max_app);
    p[i] = static_cast<float>(ep);
    q[i] = static_cast<float>(eq);
    sum_p += ep;
    sum_q += eq;
  }
  const double inv_p = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
  const double inv_q = (sum_q > 0.0) ? (1.0 / sum_q) : 0.0;
  double dot = 0.0;
  double norm_p = 0.0;
  double norm_q = 0.0;
  for (std::size_t i = 0U; i < n; ++i) {
    const double pi = static_cast<double>(p[i]) * inv_p;
    const double qi = static_cast<double>(q[i]) * inv_q;
    p[i] = static_cast<float>(pi);
    q[i] = static_cast<float>(qi);
    m.max_abs_prob_diff = (std::max)(m.max_abs_prob_diff, std::fabs(pi - qi));
    m.max_abs_value_drift = (std::max)(
        m.max_abs_value_drift,
        std::fabs(static_cast<double>(logits_ref[i]) -
                  static_cast<double>(logits_approx[i])));
    dot += pi * qi;
    norm_p += pi * pi;
    norm_q += qi * qi;
  }
  m.kld = compute_softmax_kld(p.data(), q.data(), n);
  const double denom = std::sqrt(norm_p * norm_q);
  if (!std::isfinite(denom) || !std::isfinite(dot)) {
    m.cosine_similarity = std::numeric_limits<double>::quiet_NaN();
  } else {
    m.cosine_similarity = (denom > 0.0) ? std::clamp(dot / denom, -1.0, 1.0) : 1.0;
  }
  return m;
}

// ---------------------------------------------------------------------------
// Adaptive Tiered KV Compression Guard (Per-Head State Machine)
// ---------------------------------------------------------------------------
class TieredKvCompressionGuard {
 public:
  explicit TieredKvCompressionGuard(const TieredKvConfig& cfg)
      : config_(cfg), head_states_(cfg.num_kv_heads) {
    for (auto& st : head_states_) {
      st.active_tier = ActiveHeadTier::Lossless;
      st.last_fallback_reason =
          cfg.enabled ? FallbackReason::None : FallbackReason::OptInDisabled;
    }
  }

  static TieredKvCompressionGuard from_env_uncached() {
    return TieredKvCompressionGuard(TieredKvConfig::from_env_uncached());
  }

  const TieredKvConfig& config() const noexcept { return config_; }

  bool is_enabled() const noexcept { return config_.enabled; }

  // Classify a token index into Sink / Recent / ColdQ4_0 / LosslessHot.
  TokenTier classify_token(std::uint32_t token_pos,
                           std::uint32_t seq_len,
                           ActiveHeadTier head_tier) const noexcept {
    if (!config_.enabled || head_tier == ActiveHeadTier::Lossless) {
      return TokenTier::LosslessHot;
    }
    const std::uint64_t protected_tokens =
        static_cast<std::uint64_t>(config_.sink_tokens) +
        static_cast<std::uint64_t>(config_.recent_window_tokens);
    if (static_cast<std::uint64_t>(seq_len) <= protected_tokens) {
      return TokenTier::LosslessHot;
    }
    if (token_pos < config_.sink_tokens) {
      return TokenTier::LosslessSink;
    }
    if (token_pos >= (seq_len - config_.recent_window_tokens)) {
      return TokenTier::LosslessRecent;
    }
    return TokenTier::ColdQ4_0;
  }

  // Evaluate per-head cold attention mass and KLD/drift guard for the current step.
  HeadKillSwitchDecision evaluate_head(std::uint32_t head_idx,
                                       std::uint32_t seq_len,
                                       float cold_attn_mass,
                                       float estimated_kld,
                                       float max_abs_drift) noexcept {
    HeadKillSwitchDecision dec{};
    dec.observed_cold_attn_mass = cold_attn_mass;
    dec.observed_kld = estimated_kld;
    dec.observed_max_abs_drift = max_abs_drift;

    if (head_idx >= head_states_.size()) {
      dec.tier = ActiveHeadTier::Lossless;
      dec.reason = FallbackReason::OptInDisabled;
      return dec;
    }

    HeadGuardState& st = head_states_[head_idx];
    const ActiveHeadTier prev_tier = st.active_tier;
    st.last_cold_attn_mass = cold_attn_mass;
    st.last_kld = estimated_kld;
    st.last_max_abs_drift = max_abs_drift;

    auto engage_fallback = [&](FallbackReason reason, bool is_trip, bool is_kld_trip) {
      st.active_tier = ActiveHeadTier::Lossless;
      st.last_fallback_reason = reason;
      st.lossless_steps += 1U;
      if (is_trip) {
        st.kill_switch_trips += 1U;
        if (is_kld_trip) {
          st.kld_guard_trips += 1U;
        }
        st.cooldown_remaining = config_.fallback_cooldown_steps;
        if (config_.sticky_fallback_on_trip) {
          st.sticky_lossless = true;
        }
        (void)prev_tier;
        dec.triggered_instant_fallback = true;
      }
      dec.tier = ActiveHeadTier::Lossless;
      dec.reason = reason;
    };

    if (!config_.enabled) {
      engage_fallback(FallbackReason::OptInDisabled, false, false);
      return dec;
    }

    const std::uint64_t protected_tokens =
        static_cast<std::uint64_t>(config_.sink_tokens) +
        static_cast<std::uint64_t>(config_.recent_window_tokens);
    if (static_cast<std::uint64_t>(seq_len) <= protected_tokens) {
      engage_fallback(FallbackReason::SequenceBelowColdThreshold, false, false);
      return dec;
    }

    if (!std::isfinite(cold_attn_mass) || !std::isfinite(estimated_kld) ||
        !std::isfinite(max_abs_drift)) {
      engage_fallback(FallbackReason::NonFiniteMetric, true, true);
      return dec;
    }

    // Needle-in-a-haystack instant attention-mass kill-switch
    if (cold_attn_mass > config_.cold_attn_mass_threshold) {
      engage_fallback(FallbackReason::ColdAttentionMassSpike, true, false);
      return dec;
    }

    // KLD / drift quality guard
    if (estimated_kld > config_.kld_threshold ||
        max_abs_drift > config_.max_abs_drift_threshold) {
      engage_fallback(FallbackReason::KldDriftGuardTripped, true, true);
      return dec;
    }

    if (st.sticky_lossless) {
      engage_fallback(FallbackReason::StickyLosslessLocked, false, false);
      return dec;
    }

    if (st.cooldown_remaining > 0U) {
      st.cooldown_remaining -= 1U;
      engage_fallback(FallbackReason::CooldownActive, false, false);
      return dec;
    }

    // All guards passed: allow symmetric Q4_0 compression on cold middle blocks
    st.active_tier = ActiveHeadTier::TieredColdQ4_0;
    st.last_fallback_reason = FallbackReason::None;
    st.compressed_steps += 1U;
    dec.tier = ActiveHeadTier::TieredColdQ4_0;
    dec.reason = FallbackReason::None;
    dec.triggered_instant_fallback = false;
    return dec;
  }

  const HeadGuardState& head_state(std::uint32_t head_idx) const {
    return head_states_.at(head_idx);
  }

  std::uint32_t active_compressed_head_count() const noexcept {
    std::uint32_t count = 0U;
    for (const auto& st : head_states_) {
      if (st.active_tier == ActiveHeadTier::TieredColdQ4_0) {
        ++count;
      }
    }
    return count;
  }

  // Exact KV decode bandwidth calculation (both K and V across all layers).
  BandwidthReport compute_bandwidth_report(
      std::uint32_t seq_len,
      std::uint32_t compressed_heads_override) const noexcept {
    BandwidthReport rep{};
    rep.seq_len = seq_len;
    rep.total_kv_heads = config_.num_kv_heads;

    const std::uint32_t compressed_heads =
        config_.enabled ? (std::min)(compressed_heads_override, config_.num_kv_heads)
                        : 0U;
    rep.compressed_kv_heads = compressed_heads;

    if (config_.head_dim == 0U || (config_.head_dim % kQuantBlockElems) != 0U) {
      return rep;
    }
    const std::uint32_t blocks_per_head_token = config_.head_dim / kQuantBlockElems;
    const std::size_t lossless_bytes_per_block =
        (config_.lossless_tier == LosslessTier::FP16) ? kFp16PackedBytesPerBlock
                                                      : kQ8_0PackedBytesPerBlock;
    const std::size_t cold_bytes_per_block = kQ4_0PackedBytesPerBlock;

    const std::uint64_t kv_factor = 2ULL;  // K + V
    const std::uint64_t layers = static_cast<std::uint64_t>(config_.num_layers);

    const std::uint64_t protected_tokens =
        static_cast<std::uint64_t>(config_.sink_tokens) +
        static_cast<std::uint64_t>(config_.recent_window_tokens);
    if (static_cast<std::uint64_t>(seq_len) <= protected_tokens) {
      rep.sink_tokens_protected = (std::min)(seq_len, config_.sink_tokens);
      rep.recent_tokens_protected = seq_len - rep.sink_tokens_protected;
      rep.cold_tokens = 0U;
    } else {
      rep.sink_tokens_protected = config_.sink_tokens;
      rep.recent_tokens_protected = config_.recent_window_tokens;
      rep.cold_tokens = seq_len - config_.sink_tokens - config_.recent_window_tokens;
    }

    const std::uint64_t hot_tokens =
        static_cast<std::uint64_t>(rep.sink_tokens_protected) +
        static_cast<std::uint64_t>(rep.recent_tokens_protected);
    const std::uint64_t cold_tokens = static_cast<std::uint64_t>(rep.cold_tokens);

    const std::uint64_t bytes_per_lossless_head =
        static_cast<std::uint64_t>(seq_len) * blocks_per_head_token *
        lossless_bytes_per_block;
    const std::uint64_t bytes_per_tiered_head =
        (hot_tokens * blocks_per_head_token * lossless_bytes_per_block) +
        (cold_tokens * blocks_per_head_token * cold_bytes_per_block);

    const std::uint64_t lossless_heads =
        static_cast<std::uint64_t>(config_.num_kv_heads - compressed_heads);

    rep.baseline_bytes_per_step =
        layers * kv_factor * static_cast<std::uint64_t>(config_.num_kv_heads) *
        bytes_per_lossless_head;
    rep.tiered_bytes_per_step =
        layers * kv_factor *
        (lossless_heads * bytes_per_lossless_head +
         static_cast<std::uint64_t>(compressed_heads) * bytes_per_tiered_head);
    rep.bytes_saved_per_step =
        (rep.baseline_bytes_per_step >= rep.tiered_bytes_per_step)
            ? (rep.baseline_bytes_per_step - rep.tiered_bytes_per_step)
            : 0ULL;

    const double total_elems =
        static_cast<double>(layers) * static_cast<double>(kv_factor) *
        static_cast<double>(config_.num_kv_heads) * static_cast<double>(seq_len) *
        static_cast<double>(config_.head_dim);
    if (total_elems > 0.0) {
      rep.baseline_bytes_per_elem =
          static_cast<double>(rep.baseline_bytes_per_step) / total_elems;
      rep.effective_bytes_per_elem =
          static_cast<double>(rep.tiered_bytes_per_step) / total_elems;
    }
    if (rep.baseline_bytes_per_step > 0ULL) {
      rep.bandwidth_reduction_pct =
          100.0 * static_cast<double>(rep.bytes_saved_per_step) /
          static_cast<double>(rep.baseline_bytes_per_step);
    }
    if (rep.tiered_bytes_per_step > 0ULL) {
      rep.bandwidth_speedup_x =
          static_cast<double>(rep.baseline_bytes_per_step) /
          static_cast<double>(rep.tiered_bytes_per_step);
    }
    // Peak memory read time on RX 7800 XT (624 GB/s = 624e9 B/s => B / 624e6 ms)
    const double bytes_per_ms = kRx7800XtPeakBandwidthGBs * 1e6;
    rep.rx7800xt_peak_read_ms_baseline =
        static_cast<double>(rep.baseline_bytes_per_step) / bytes_per_ms;
    rep.rx7800xt_peak_read_ms_tiered =
        static_cast<double>(rep.tiered_bytes_per_step) / bytes_per_ms;
    return rep;
  }

  BandwidthReport compute_live_bandwidth_report(std::uint32_t seq_len) const noexcept {
    return compute_bandwidth_report(seq_len, active_compressed_head_count());
  }

 private:
  TieredKvConfig config_;
  std::vector<HeadGuardState> head_states_;
};

// ---------------------------------------------------------------------------
// Reference Tiered KV Head Buffer (Lossless Shadow + Cold Q4_0 Tier)
// ---------------------------------------------------------------------------
// Stores exact lossless FP16 (or Q8_0) representations for sink+recent AND
// supports instant lossless fallback when the per-head kill-switch trips.
class TieredKvHeadBuffer {
 public:
  TieredKvHeadBuffer(std::uint32_t seq_len,
                     std::uint32_t head_dim,
                     LosslessTier lossless_tier = LosslessTier::FP16)
      : seq_len_((head_dim > 0U && (head_dim % kQuantBlockElems) == 0U) ? seq_len : 0U),
        head_dim_((head_dim > 0U && (head_dim % kQuantBlockElems) == 0U) ? head_dim : 0U),
        blocks_per_token_(head_dim_ / kQuantBlockElems),
        lossless_tier_(lossless_tier),
        lossless_fp16_(lossless_tier == LosslessTier::FP16
                           ? static_cast<std::size_t>(seq_len_) * head_dim_
                           : 0U),
        lossless_q8_(lossless_tier == LosslessTier::Q8_0
                         ? static_cast<std::size_t>(seq_len_) * blocks_per_token_
                         : 0U),
        cold_q4_(static_cast<std::size_t>(seq_len_) * blocks_per_token_),
        is_cold_compressed_(seq_len_, 0U) {}

  void write_token_lossless(std::uint32_t token_pos, const float* vec) {
    if (token_pos >= seq_len_ || vec == nullptr || head_dim_ == 0U) {
      return;
    }
    if (lossless_tier_ == LosslessTier::FP16) {
      const std::size_t base = static_cast<std::size_t>(token_pos) * head_dim_;
      for (std::uint32_t d = 0U; d < head_dim_; ++d) {
        lossless_fp16_[base + d] = fp32_to_fp16(vec[d]);
      }
    } else {
      const std::size_t blk_base =
          static_cast<std::size_t>(token_pos) * blocks_per_token_;
      for (std::uint32_t b = 0U; b < blocks_per_token_; ++b) {
        lossless_q8_[blk_base + b] =
            quantize_block_q8_0(vec + b * kQuantBlockElems);
      }
    }
    is_cold_compressed_[token_pos] = 0U;
  }

  // Compress ONLY cold middle tokens [S, seq_len - W) into Q4_0.
  // Sink [0, S) and Recent [seq_len - W, seq_len) are NEVER touched.
  std::uint32_t compress_cold_middle(const TieredKvCompressionGuard& guard,
                                     ActiveHeadTier head_tier) {
    std::uint32_t compressed_tokens = 0U;
    std::vector<float> tmp(head_dim_);
    for (std::uint32_t t = 0U; t < seq_len_; ++t) {
      const TokenTier tt = guard.classify_token(t, seq_len_, head_tier);
      if (tt == TokenTier::ColdQ4_0) {
        read_token_lossless_only(t, tmp.data());
        const std::size_t blk_base =
            static_cast<std::size_t>(t) * blocks_per_token_;
        for (std::uint32_t b = 0U; b < blocks_per_token_; ++b) {
          cold_q4_[blk_base + b] =
              quantize_block_q4_0(tmp.data() + b * kQuantBlockElems);
        }
        is_cold_compressed_[t] = 1U;
        ++compressed_tokens;
      } else {
        is_cold_compressed_[t] = 0U;
      }
    }
    return compressed_tokens;
  }

  // Read token according to active head tier (instant fallback reads lossless).
  void read_token(std::uint32_t token_pos,
                  const TieredKvCompressionGuard& guard,
                  ActiveHeadTier head_tier,
                  float* out_vec) const {
    if (token_pos >= seq_len_ || out_vec == nullptr || head_dim_ == 0U) {
      return;
    }
    const TokenTier tt = guard.classify_token(token_pos, seq_len_, head_tier);
    if (tt == TokenTier::ColdQ4_0 && is_cold_compressed_[token_pos] != 0U) {
      const std::size_t blk_base =
          static_cast<std::size_t>(token_pos) * blocks_per_token_;
      for (std::uint32_t b = 0U; b < blocks_per_token_; ++b) {
        dequantize_block_q4_0(cold_q4_[blk_base + b],
                              out_vec + b * kQuantBlockElems);
      }
      return;
    }
    read_token_lossless_only(token_pos, out_vec);
  }

  void read_token_lossless_only(std::uint32_t token_pos, float* out_vec) const {
    if (token_pos >= seq_len_ || out_vec == nullptr || head_dim_ == 0U) {
      return;
    }
    if (lossless_tier_ == LosslessTier::FP16) {
      const std::size_t base = static_cast<std::size_t>(token_pos) * head_dim_;
      for (std::uint32_t d = 0U; d < head_dim_; ++d) {
        out_vec[d] = fp16_to_fp32(lossless_fp16_[base + d]);
      }
    } else {
      const std::size_t blk_base =
          static_cast<std::size_t>(token_pos) * blocks_per_token_;
      for (std::uint32_t b = 0U; b < blocks_per_token_; ++b) {
        dequantize_block_q8_0(lossless_q8_[blk_base + b],
                              out_vec + b * kQuantBlockElems);
      }
    }
  }

  bool is_token_compressed(std::uint32_t token_pos) const noexcept {
    return token_pos < seq_len_ && is_cold_compressed_[token_pos] != 0U;
  }

 private:
  std::uint32_t seq_len_{0U};
  std::uint32_t head_dim_{0U};
  std::uint32_t blocks_per_token_{0U};
  LosslessTier lossless_tier_{LosslessTier::FP16};
  std::vector<std::uint16_t> lossless_fp16_;
  std::vector<BlockQ8_0> lossless_q8_;
  std::vector<BlockQ4_0> cold_q4_;
  std::vector<std::uint8_t> is_cold_compressed_;
};

}  // namespace strata::kv::r22
