// SPDX-License-Identifier: MIT
// engine/include/strata/core/adaptive_softcap_turbokv.hpp
//
// Pack 24 Lane 7 — Original Novel Hybrid #14: Adaptive-Softcap-TurboKV
// (Logit-Softcap-Aware Per-Channel Asymmetric INT4/INT8 KV Quantizer + Virtual Sink Guard)
//
// Header-only C++20 implementation in namespace strata::core.
//
// Design Summary:
//   1. Dynamic Runtime Toggle:
//        STRATA_ADAPTIVE_SOFTCAP_KV via adaptive_softcap_kv_enabled()
//        (default OFF; reads std::getenv on every call, NEVER static-const cached).
//   2. Logit-Softcap Sensitivity Model:
//        For softcapped attention f_c(z) = c * tanh(z / c), the local derivative
//        f_c'(z) = sech^2(z / c) = 1 - tanh^2(z / c) attenuates outer-tail logit
//        errors while preserving full sensitivity near z = 0.
//        Our quantizer uses softcap-weighted MSE (SW-MSE) to select per-channel /
//        per-group clipping bounds that maximize near-zero resolution under softcap
//        without sacrificing outer-tail attention fidelity.
//   3. Virtual Attention-Sink FP16 Pinning (Virtual Sink Guard):
//        Pins physical prefix sinks, recent local window, AND dynamically detected
//        mid-sequence virtual sinks (massive-activation / high-attention tokens)
//        in lossless IEEE-754 FP16 up to a strict VRAM-bounded cap.
//   4. Per-Head Outlier-Aware Asymmetric K8V4 / K4V4 Quantization:
//        Routes high-outlier or un-softcapped heads to K8V4 (per-channel asymmetric
//        INT8 keys + per-token asymmetric INT4 values) and smooth/softcapped heads
//        to K4V4 (per-channel softcap-aware asymmetric INT4 keys + INT4 values),
//        with exact reference quantize/dequantize kernels and MSE/SW-MSE metrics.
//   5. Hard Safety Invariants:
//        - Strictly rejects FP8 (STRATA_KV_FP8=0 invariant + enum rejection).
//        - Enforces STRATA_HC_Q8=0 invariant.
//        - Enforces 0-SSD PASS invariant (zero SSD spill/offload).
//        - GDN Linear-Only bypass (NEVER quantizes GDN linear recurrence state).
//   6. Capacity Planning:
//        RX 7800 XT (gfx1101, 16 GiB) and Dual-GPU (gfx1101 + sm_86, 28 GiB)
//        192K-1M context KV capacity & 0-SSD verification.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Constants & Environment Variable Names
// ---------------------------------------------------------------------------

inline constexpr const char* kAdaptiveSoftcapKvEnvVar = "STRATA_ADAPTIVE_SOFTCAP_KV";
inline constexpr const char* kAdaptiveSoftcapRotatedQ4EnvVar = "STRATA_KV_ROTATED_Q4";
inline constexpr const char* kAdaptiveSoftcapFp8EnvVar = "STRATA_KV_FP8";
inline constexpr const char* kAdaptiveSoftcapHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kAdaptiveSoftcapAllowSsdSpillEnvVar = "STRATA_ALLOW_SSD_KV_SPILL";

#ifndef STRATA_CORE_KGIB_DEFINED
#define STRATA_CORE_KGIB_DEFINED
inline constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
#endif
#ifndef STRATA_CORE_KMIB_DEFINED
#define STRATA_CORE_KMIB_DEFINED
inline constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
#endif

namespace adaptive_softcap_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
  const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
  return raw == nullptr || raw[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}

// Portable IEEE-754 binary16 (FP16) conversion helpers (round-to-nearest-even).
inline std::uint16_t f32_to_f16(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
  std::uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 128) {
    if (mant == 0) {
      return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7BFFu);
  }
  if (exp < -14) {
    if (exp < -24) {
      return static_cast<std::uint16_t>(sign);
    }
    mant |= 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
    const std::uint32_t lsb = (mant >> shift) & 1u;
    const std::uint32_t round_bias = (1u << (shift - 1u)) - 1u + lsb;
    const std::uint32_t rounded = (mant + round_bias) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
  }

  const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15) << 10;
  const std::uint32_t lsb = (mant >> 13) & 1u;
  const std::uint32_t round_bias = 0xFFFu + lsb;
  const std::uint32_t h_mant = (mant + round_bias) >> 13;
  if (h_mant == 0x400u) {
    if (exp == 15) {
      return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<std::uint16_t>(sign | (h_exp + 0x400u));
  }
  return static_cast<std::uint16_t>(sign | h_exp | h_mant);
}

inline float f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t mant = h & 0x3FFu;

  if (exp == 0) {
    if (mant == 0) {
      return std::bit_cast<float>(sign);
    }
    std::int32_t e = -14;
    while ((mant & 0x400u) == 0) {
      mant <<= 1;
      --e;
    }
    mant &= 0x3FFu;
    const std::uint32_t f_exp = static_cast<std::uint32_t>(e + 127) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
  }
  if (exp == 31) {
    const std::uint32_t f_mant = (mant == 0) ? 0u : (0x400000u | (mant << 13));
    return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
  }
  const std::uint32_t f_exp = (exp + 112u) << 23;
  return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

inline std::uint64_t sat_double_to_u64(double v) noexcept {
  if (!std::isfinite(v) || v <= 0.0) {
    return (std::isinf(v) && v > 0.0) ? std::numeric_limits<std::uint64_t>::max() : 0ULL;
  }
  constexpr double kMaxU64AsDouble = 18446744073709551616.0;  // 2^64
  if (v >= kMaxU64AsDouble) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return static_cast<std::uint64_t>(v);
}

inline std::uint8_t quantize_code_clamped(float val, float zp, float scale, float max_q) noexcept {
  if (!std::isfinite(val) || !std::isfinite(zp) || !std::isfinite(scale) || scale <= 1e-12f) {
    return 0u;
  }
  const double qd = std::round((static_cast<double>(val) - static_cast<double>(zp)) /
                               static_cast<double>(scale));
  if (!std::isfinite(qd) || qd <= 0.0) {
    return 0u;
  }
  const double max_d = static_cast<double>(max_q);
  if (qd >= max_d) {
    return static_cast<std::uint8_t>(max_q);
  }
  return static_cast<std::uint8_t>(qd);
}

}  // namespace adaptive_softcap_detail

// ---------------------------------------------------------------------------
// Dynamic Runtime Env Toggle & Hard Safety Invariants
// ---------------------------------------------------------------------------

/// Dynamic runtime toggle reading STRATA_ADAPTIVE_SOFTCAP_KV on every call.
/// Default OFF when unset or "0". NEVER static-const cached.
inline bool adaptive_softcap_kv_enabled() noexcept {
  return sota_common::env_flag_enabled(kAdaptiveSoftcapKvEnvVar);
}

/// Dynamic runtime toggle reading STRATA_KV_ROTATED_Q4 on every call.
/// Fail-closed if STRATA_KV_FP8, STRATA_HC_Q8, or SSD spill invariants are violated.
inline bool adaptive_softcap_rotated_q4_enabled() noexcept {
  return !sota_common::runtime_invariants_violated() &&
         sota_common::env_flag_enabled(kAdaptiveSoftcapRotatedQ4EnvVar);
}

/// Returns true iff STRATA_KV_FP8 is unset or explicitly 0/false/off/no.
inline bool adaptive_softcap_fp8_invariant_ok() noexcept {
  return adaptive_softcap_detail::env_zero_or_unset(kAdaptiveSoftcapFp8EnvVar);
}

/// Returns true iff STRATA_HC_Q8 is unset or explicitly 0/false/off/no.
inline bool adaptive_softcap_hc_q8_invariant_ok() noexcept {
  return adaptive_softcap_detail::env_zero_or_unset(kAdaptiveSoftcapHcQ8EnvVar);
}

/// Returns true iff STRATA_ALLOW_SSD_KV_SPILL is unset or explicitly 0/false/off/no.
inline bool adaptive_softcap_zero_ssd_env_ok() noexcept {
  return adaptive_softcap_detail::env_zero_or_unset(kAdaptiveSoftcapAllowSsdSpillEnvVar);
}

// ---------------------------------------------------------------------------
// Formats, Layer Kinds, and Status Enums
// ---------------------------------------------------------------------------

enum class SoftcapKvFormat : std::uint8_t {
  FP16_PINNED = 0,
  ASYM_INT8_PER_CHANNEL = 1,
  ASYM_INT4_PER_CHANNEL = 2,
  ASYM_INT4_PER_TOKEN = 3,
  FP8_E4M3_FORBIDDEN = 4,
  FP8_E5M2_FORBIDDEN = 5,
};

constexpr bool is_forbidden_fp8_format(SoftcapKvFormat fmt) noexcept {
  return fmt == SoftcapKvFormat::FP8_E4M3_FORBIDDEN ||
         fmt == SoftcapKvFormat::FP8_E5M2_FORBIDDEN;
}

constexpr bool is_allowed_softcap_kv_format(SoftcapKvFormat fmt) noexcept {
  return !is_forbidden_fp8_format(fmt) &&
         (fmt == SoftcapKvFormat::FP16_PINNED ||
          fmt == SoftcapKvFormat::ASYM_INT8_PER_CHANNEL ||
          fmt == SoftcapKvFormat::ASYM_INT4_PER_CHANNEL ||
          fmt == SoftcapKvFormat::ASYM_INT4_PER_TOKEN);
}

enum class SoftcapKvLayerKind : std::uint8_t {
  FullAttention = 0,
  SlidingWindowAttention = 1,
  GdnLinearRecurrence = 2,  // Strictly NEVER quantized (Linear-Only bypass)
};

enum class LayerQuantAction : std::uint8_t {
  QuantizeSoftcapTurboKv = 0,
  BypassDisabledEnv = 1,
  BypassGdnLinearOnly = 2,
  RejectInvariantViolation = 3,
};

enum class AsymmetricKvMode : std::uint8_t {
  FP16_PINNED = 0,  // Used for sinks & recent window
  K8V4 = 1,         // Per-channel asymmetric INT8 keys + per-token asymmetric INT4 values
  K4V4 = 2,         // Per-channel softcap-aware asymmetric INT4 keys + per-token INT4 values
};

enum class HeadModePreference : std::uint8_t {
  AutoOutlierAware = 0,
  ForceK8V4 = 1,
  ForceK4V4 = 2,
};

enum class SinkClass : std::uint8_t {
  None = 0,
  PhysicalSink = 1,
  VirtualSink = 2,
  RecentWindow = 3,
};

enum class SoftcapQuantStatus : std::uint8_t {
  Ok = 0,
  BypassedGdnLinearOnly = 1,
  RejectedFp8Forbidden = 2,
  RejectedHcQ8Enabled = 3,
  RejectedZeroSsdViolation = 4,
  RejectedInvalidArgs = 5,
};

enum class ZeroSsdVerdict : std::uint8_t {
  Pass = 0,
  FailSsdOffloadRequested = 1,
  FailVramBudgetExceeded = 2,
};

// ---------------------------------------------------------------------------
// Policy & Invariant Guard
// ---------------------------------------------------------------------------

struct AdaptiveSoftcapKvPolicy {
  // Logit softcapping parameter c in f_c(z) = c * tanh(z / c).
  // 0.0f disables softcap weighting (falls back to uniform sensitivity = 1.0).
  float logit_softcap = 50.0f;

  // Expected query RMS norm used to map key magnitudes to logit scale:
  // z_est = |k| * expected_query_rms / sqrt(head_dim).
  float expected_query_rms = 2.0f;

  // Minimum adaptive clip ratio when softcap strongly compresses outer tails.
  float min_softcap_clip_ratio = 0.72f;

  // Per-head outlier threshold: if max(|K|) / RMS(K) >= k8v4_outlier_threshold,
  // route the head to K8V4 instead of K4V4 (in AutoOutlierAware mode).
  float k8v4_outlier_threshold = 4.5f;

  // When softcap is active and <= strong_softcap_threshold, heads with moderate
  // outliers can safely use K4V4 because outer-tail logits are compressed.
  float strong_softcap_threshold = 50.0f;
  float strong_softcap_outlier_bonus = 1.5f;

  HeadModePreference head_mode_pref = HeadModePreference::AutoOutlierAware;

  // Physical sink + recent window + Virtual Sink Guard parameters.
  std::uint32_t physical_sink_tokens = 8;
  std::uint32_t recent_window_tokens = 128;
  std::uint32_t max_virtual_sinks = 64;

  // Virtual sink triggers: token pinned in FP16 if either
  //   token_norm >= virtual_sink_norm_ratio * running_rms
  //   OR attention_mass >= virtual_sink_attn_threshold.
  float virtual_sink_norm_ratio = 3.25f;
  float virtual_sink_attn_threshold = 0.08f;

  // Explicit format slots (validated against FP8 prohibition).
  SoftcapKvFormat key_format_k8 = SoftcapKvFormat::ASYM_INT8_PER_CHANNEL;
  SoftcapKvFormat key_format_k4 = SoftcapKvFormat::ASYM_INT4_PER_CHANNEL;
  SoftcapKvFormat value_format = SoftcapKvFormat::ASYM_INT4_PER_TOKEN;

  // Hard 0-SSD invariant: must remain false and 0 bytes.
  bool allow_ssd_offload = false;
  std::uint64_t requested_ssd_spill_bytes = 0;

  // Enforce runtime env checks for STRATA_KV_FP8=0 and STRATA_HC_Q8=0.
  bool check_runtime_env_invariants = true;
};

inline SoftcapQuantStatus validate_policy_invariants(
    const AdaptiveSoftcapKvPolicy& policy) noexcept {
  if (!is_allowed_softcap_kv_format(policy.key_format_k8) ||
      !is_allowed_softcap_kv_format(policy.key_format_k4) ||
      !is_allowed_softcap_kv_format(policy.value_format)) {
    return SoftcapQuantStatus::RejectedFp8Forbidden;
  }
  if (policy.check_runtime_env_invariants) {
    if (!adaptive_softcap_fp8_invariant_ok()) {
      return SoftcapQuantStatus::RejectedFp8Forbidden;
    }
    if (!adaptive_softcap_hc_q8_invariant_ok()) {
      return SoftcapQuantStatus::RejectedHcQ8Enabled;
    }
    if (!adaptive_softcap_zero_ssd_env_ok()) {
      return SoftcapQuantStatus::RejectedZeroSsdViolation;
    }
  }
  if (policy.allow_ssd_offload || policy.requested_ssd_spill_bytes > 0) {
    return SoftcapQuantStatus::RejectedZeroSsdViolation;
  }
  if (!std::isfinite(policy.logit_softcap) || policy.logit_softcap < 0.0f ||
      !std::isfinite(policy.expected_query_rms) || policy.expected_query_rms <= 0.0f ||
      !std::isfinite(policy.min_softcap_clip_ratio) ||
      policy.min_softcap_clip_ratio <= 0.1f || policy.min_softcap_clip_ratio > 1.0f ||
      !std::isfinite(policy.k8v4_outlier_threshold) || policy.k8v4_outlier_threshold <= 0.0f ||
      !std::isfinite(policy.strong_softcap_threshold) || policy.strong_softcap_threshold < 0.0f ||
      !std::isfinite(policy.strong_softcap_outlier_bonus) || policy.strong_softcap_outlier_bonus < 0.0f ||
      !std::isfinite(policy.virtual_sink_norm_ratio) || policy.virtual_sink_norm_ratio <= 0.0f ||
      !std::isfinite(policy.virtual_sink_attn_threshold) ||
      policy.virtual_sink_attn_threshold <= 0.0f || policy.virtual_sink_attn_threshold > 1.0f) {
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }
  return SoftcapQuantStatus::Ok;
}

/// Decides layer-level quantization action, strictly enforcing:
///   1. GDN Linear-Only bypass (NEVER quantizes GDN linear recurrence state).
///   2. FP8 / HC_Q8 / 0-SSD hard invariants.
///   3. Dynamic STRATA_ADAPTIVE_SOFTCAP_KV env toggle (when require_env_enabled=true).
inline LayerQuantAction decide_layer_quant_action(
    SoftcapKvLayerKind layer_kind,
    const AdaptiveSoftcapKvPolicy& policy,
    bool require_env_enabled = true) noexcept {
  if (layer_kind == SoftcapKvLayerKind::GdnLinearRecurrence) {
    return LayerQuantAction::BypassGdnLinearOnly;
  }
  if (validate_policy_invariants(policy) != SoftcapQuantStatus::Ok) {
    return LayerQuantAction::RejectInvariantViolation;
  }
  if (require_env_enabled && !adaptive_softcap_kv_enabled()) {
    return LayerQuantAction::BypassDisabledEnv;
  }
  return LayerQuantAction::QuantizeSoftcapTurboKv;
}

// ---------------------------------------------------------------------------
// Logit-Softcap Sensitivity Math
// ---------------------------------------------------------------------------

/// Applies Gemma-style attention logit softcapping: f_c(z) = c * tanh(z / c).
/// If softcap <= 0, returns z unchanged.
inline float apply_logit_softcap(float z, float softcap) noexcept {
  if (std::isnan(z)) {
    return 0.0f;
  }
  if (softcap <= 0.0f || !std::isfinite(softcap)) {
    return z;
  }
  return softcap * std::tanh(z / softcap);
}

/// Local derivative of logit softcap: f_c'(z) = sech^2(z / c) = 1 - tanh^2(z / c).
/// Near z = 0 -> sensitivity = 1.0 (high resolution critical).
/// In outer tails |z| >> c -> sensitivity -> 0.0 (quantization error compressed).
/// If softcap <= 0, returns 1.0 (uniform sensitivity).
inline float softcap_sensitivity(float z, float softcap) noexcept {
  if (std::isnan(z)) {
    return 1e-6f;
  }
  if (softcap <= 0.0f || !std::isfinite(softcap)) {
    return 1.0f;
  }
  const float t = std::tanh(z / softcap);
  const float s = 1.0f - t * t;
  return (!std::isfinite(s) || s < 1e-6f) ? 1e-6f : s;
}

/// Maps a key or value element x to its effective softcap sensitivity weight.
inline float element_softcap_weight(float x, float logit_scale, float softcap) noexcept {
  if (!std::isfinite(x) || !std::isfinite(logit_scale)) {
    return 1e-6f;
  }
  if (softcap <= 0.0f || !std::isfinite(softcap)) {
    return 1.0f;
  }
  return softcap_sensitivity(std::fabs(x) * logit_scale, softcap);
}

// ---------------------------------------------------------------------------
// Virtual Attention-Sink Guard
// ---------------------------------------------------------------------------

struct VirtualSinkGuardResult {
  std::vector<SinkClass> token_classes;
  std::uint32_t physical_sink_count = 0;
  std::uint32_t virtual_sink_count = 0;
  std::uint32_t recent_window_count = 0;
  std::uint32_t quantized_token_count = 0;
};

/// Classifies every token in [0, seq_len) into PhysicalSink, VirtualSink,
/// RecentWindow, or None (eligible for INT8/INT4 quantization).
///
/// `keys` has shape [seq_len, head_dim] (row-major).
/// `optional_attn_mass` may be empty or have length `seq_len`.
inline VirtualSinkGuardResult classify_virtual_sinks(
    const float* keys,
    std::size_t seq_len,
    std::size_t head_dim,
    const AdaptiveSoftcapKvPolicy& policy,
    const float* optional_attn_mass = nullptr) {
  VirtualSinkGuardResult res;
  res.token_classes.assign(seq_len, SinkClass::None);
  if (seq_len == 0 || head_dim == 0 || keys == nullptr) {
    return res;
  }

  // Compute per-token L2 norms and running RMS across finite elements only.
  std::vector<float> norms(seq_len, 0.0f);
  double sum_sq_norms = 0.0;
  std::size_t finite_rows = 0;
  for (std::size_t t = 0; t < seq_len; ++t) {
    double acc = 0.0;
    const float* row = keys + t * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      if (std::isfinite(row[d])) {
        const double v = static_cast<double>(row[d]);
        acc += v * v;
      }
    }
    const double nd = std::isfinite(acc) ? std::sqrt(acc) : 0.0;
    const float n = (nd <= static_cast<double>(std::numeric_limits<float>::max()))
                        ? static_cast<float>(nd)
                        : std::numeric_limits<float>::max();
    norms[t] = n;
    if (std::isfinite(nd)) {
      sum_sq_norms += nd * nd;
      ++finite_rows;
    }
  }
  const double rms_d =
      (finite_rows > 0 && std::isfinite(sum_sq_norms))
          ? std::sqrt(sum_sq_norms / static_cast<double>(finite_rows))
          : 0.0;
  const float seq_rms_norm =
      (std::isfinite(rms_d) && rms_d <= static_cast<double>(std::numeric_limits<float>::max()))
          ? static_cast<float>(rms_d)
          : 0.0f;
  const float norm_trigger =
      (seq_rms_norm > 1e-8f && std::isfinite(policy.virtual_sink_norm_ratio) &&
       policy.virtual_sink_norm_ratio > 0.0f)
          ? (policy.virtual_sink_norm_ratio * seq_rms_norm)
          : std::numeric_limits<float>::infinity();

  const std::size_t phys_end =
      std::min<std::size_t>(seq_len, static_cast<std::size_t>(policy.physical_sink_tokens));
  const std::size_t recent_start =
      (seq_len > static_cast<std::size_t>(policy.recent_window_tokens))
          ? (seq_len - static_cast<std::size_t>(policy.recent_window_tokens))
          : 0;

  // Candidate virtual sinks in middle region ranked by salience score.
  struct VirtualCandidate {
    std::size_t pos;
    float score;
  };
  std::vector<VirtualCandidate> candidates;

  for (std::size_t t = 0; t < seq_len; ++t) {
    if (t < phys_end) {
      res.token_classes[t] = SinkClass::PhysicalSink;
      ++res.physical_sink_count;
      continue;
    }
    if (t >= recent_start) {
      res.token_classes[t] = SinkClass::RecentWindow;
      ++res.recent_window_count;
      continue;
    }
    const float attn_val =
        (optional_attn_mass != nullptr && std::isfinite(optional_attn_mass[t]))
            ? optional_attn_mass[t]
            : 0.0f;
    const bool norm_hit = (std::isfinite(norms[t]) && norms[t] >= norm_trigger);
    const bool attn_hit =
        (optional_attn_mass != nullptr && std::isfinite(optional_attn_mass[t]) &&
         attn_val >= policy.virtual_sink_attn_threshold);
    if (norm_hit || attn_hit) {
      const float norm_ratio =
          (seq_rms_norm > 1e-8f && std::isfinite(norms[t])) ? (norms[t] / seq_rms_norm) : 0.0f;
      const float attn_score = attn_val * 10.0f;
      const float total_score = norm_ratio + attn_score;
      const float safe_score = std::isfinite(total_score) ? total_score : 0.0f;
      candidates.push_back(VirtualCandidate{t, safe_score});
    }
  }

  // Cap virtual sinks at policy.max_virtual_sinks keeping highest-salience tokens.
  if (candidates.size() > policy.max_virtual_sinks) {
    std::partial_sort(
        candidates.begin(),
        candidates.begin() + static_cast<std::ptrdiff_t>(policy.max_virtual_sinks),
        candidates.end(),
        [](const VirtualCandidate& a, const VirtualCandidate& b) {
          if (a.score != b.score) return a.score > b.score;
          return a.pos < b.pos;
        });
    candidates.resize(policy.max_virtual_sinks);
  }

  for (const auto& c : candidates) {
    res.token_classes[c.pos] = SinkClass::VirtualSink;
    ++res.virtual_sink_count;
  }

  res.quantized_token_count = static_cast<std::uint32_t>(
      seq_len - res.physical_sink_count - res.virtual_sink_count - res.recent_window_count);
  return res;
}

// ---------------------------------------------------------------------------
// Per-Head Outlier-Aware Mode Selection (K8V4 vs K4V4)
// ---------------------------------------------------------------------------

struct HeadOutlierStats {
  float rms = 0.0f;
  float max_abs = 0.0f;
  float outlier_ratio = 0.0f;  // max_abs / (rms + eps)
  float mean_softcap_sensitivity = 1.0f;
  AsymmetricKvMode selected_mode = AsymmetricKvMode::K8V4;
};

inline HeadOutlierStats analyze_head_and_select_mode(
    const float* keys,
    std::size_t num_tokens,
    std::size_t head_dim,
    const AdaptiveSoftcapKvPolicy& policy) noexcept {
  HeadOutlierStats stats;
  if (keys == nullptr || num_tokens == 0 || head_dim == 0) {
    stats.selected_mode = AsymmetricKvMode::K8V4;
    return stats;
  }

  const std::size_t n = num_tokens * head_dim;
  const float logit_scale =
      policy.expected_query_rms / std::sqrt(static_cast<float>(head_dim));

  double sum_sq = 0.0;
  double sum_sens = 0.0;
  float max_abs = 0.0f;
  bool saw_non_finite = false;
  std::size_t finite_n = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const float x = keys[i];
    if (!std::isfinite(x)) {
      saw_non_finite = true;
      continue;
    }
    const float ax = std::fabs(x);
    if (ax > max_abs) max_abs = ax;
    sum_sq += static_cast<double>(x) * static_cast<double>(x);
    sum_sens += static_cast<double>(
        element_softcap_weight(x, logit_scale, policy.logit_softcap));
    ++finite_n;
  }

  const double rms_d =
      (finite_n > 0 && std::isfinite(sum_sq))
          ? std::sqrt(sum_sq / static_cast<double>(finite_n))
          : 0.0;
  stats.rms = (std::isfinite(rms_d) && rms_d <= static_cast<double>(std::numeric_limits<float>::max()))
                  ? static_cast<float>(rms_d)
                  : 0.0f;
  stats.max_abs = max_abs;
  const double ratio_d = static_cast<double>(max_abs) / (static_cast<double>(stats.rms) + 1e-8);
  stats.outlier_ratio =
      (std::isfinite(ratio_d) && ratio_d <= static_cast<double>(std::numeric_limits<float>::max()))
          ? static_cast<float>(ratio_d)
          : std::numeric_limits<float>::max();
  stats.mean_softcap_sensitivity =
      (finite_n > 0 && std::isfinite(sum_sens))
          ? static_cast<float>(sum_sens / static_cast<double>(finite_n))
          : 1.0f;

  if (policy.head_mode_pref == HeadModePreference::ForceK8V4) {
    stats.selected_mode = AsymmetricKvMode::K8V4;
    return stats;
  }
  if (policy.head_mode_pref == HeadModePreference::ForceK4V4) {
    stats.selected_mode = AsymmetricKvMode::K4V4;
    return stats;
  }

  // AutoOutlierAware: strong logit softcap relaxes outer-tail sensitivity,
  // allowing slightly higher outlier ratios to still use K4V4 safely.
  float effective_threshold = policy.k8v4_outlier_threshold;
  if (policy.logit_softcap > 0.0f &&
      policy.logit_softcap <= policy.strong_softcap_threshold) {
    effective_threshold += policy.strong_softcap_outlier_bonus;
  }
  stats.selected_mode =
      (saw_non_finite || !std::isfinite(stats.outlier_ratio) ||
       !std::isfinite(effective_threshold) || stats.outlier_ratio >= effective_threshold)
          ? AsymmetricKvMode::K8V4
          : AsymmetricKvMode::K4V4;
  return stats;
}

// ---------------------------------------------------------------------------
// Exact Reference Asymmetric INT8 & Softcap-Aware INT4 Quantization Kernels
// ---------------------------------------------------------------------------

struct AsymQuantParams {
  float scale = 0.0f;
  float zero_point = 0.0f;  // minimum representable value (lo)
  float clip_ratio = 1.0f;  // 1.0 = full min-max; <1.0 = softcap-tightened range
};

/// Finds optimal asymmetric clipping bounds (lo, hi) for `n` values using
/// softcap-weighted MSE (SW-MSE). For INT4 (levels = 15), tightening outer tails
/// when softcap compresses high-magnitude logits directly improves near-zero
/// quantization resolution.
inline AsymQuantParams fit_softcap_asym_params(
    const float* data,
    std::size_t n,
    std::size_t stride,
    int max_q_level,
    float logit_scale,
    float softcap,
    float min_clip_ratio) noexcept {
  AsymQuantParams best{};
  if (data == nullptr || n == 0 || max_q_level <= 0) {
    return best;
  }

  bool found_finite = false;
  float vmin = 0.0f;
  float vmax = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float v = data[i * stride];
    if (!std::isfinite(v)) {
      continue;
    }
    if (!found_finite) {
      vmin = v;
      vmax = v;
      found_finite = true;
    } else {
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
  }
  if (!found_finite) {
    return best;
  }

  const double full_span_d = static_cast<double>(vmax) - static_cast<double>(vmin);
  if (!std::isfinite(full_span_d) || full_span_d <= 1e-12) {
    best.scale = 0.0f;
    best.zero_point = vmin;
    best.clip_ratio = 1.0f;
    return best;
  }

  const double full_scale_d = full_span_d / static_cast<double>(max_q_level);
  const float safe_full_scale =
      (std::isfinite(full_scale_d) &&
       full_scale_d <= static_cast<double>(std::numeric_limits<float>::max()))
          ? static_cast<float>(full_scale_d)
          : std::numeric_limits<float>::max();

  // If softcap is disabled or bit-width is INT8 (255 levels already ultra-fine),
  // exact full min-max asymmetric quantization is optimal without clipping.
  if (softcap <= 0.0f || !std::isfinite(softcap) || max_q_level >= 255) {
    best.zero_point = vmin;
    best.scale = safe_full_scale;
    best.clip_ratio = 1.0f;
    return best;
  }

  // Candidate clip grid shrinking symmetrically around the softcap-weighted center
  // (anchored toward zero so near-zero resolution is maximized).
  static constexpr std::array<float, 8> kClipCandidates = {
      1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f};

  double w_sum = 0.0;
  double w_mean = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const float x = data[i * stride];
    if (!std::isfinite(x)) {
      continue;
    }
    const double w = static_cast<double>(element_softcap_weight(x, logit_scale, softcap));
    w_sum += w;
    w_mean += w * static_cast<double>(x);
  }
  const double center_d = (w_sum > 1e-12 && std::isfinite(w_mean)) ? (w_mean / w_sum) : 0.0;
  const double safe_min_clip =
      std::isfinite(min_clip_ratio) ? static_cast<double>(min_clip_ratio) : 1.0;

  double best_sw_mse = std::numeric_limits<double>::infinity();
  for (float gamma : kClipCandidates) {
    if (static_cast<double>(gamma) < safe_min_clip - 1e-6) {
      continue;
    }
    const double lo_d = center_d + static_cast<double>(gamma) * (static_cast<double>(vmin) - center_d);
    const double hi_d = center_d + static_cast<double>(gamma) * (static_cast<double>(vmax) - center_d);
    const double span_d = hi_d - lo_d;
    if (!std::isfinite(span_d) || span_d <= 1e-12) {
      continue;
    }
    const double scale_d = span_d / static_cast<double>(max_q_level);
    if (!std::isfinite(scale_d) || scale_d <= 1e-12 ||
        scale_d > static_cast<double>(std::numeric_limits<float>::max()) ||
        std::fabs(lo_d) > static_cast<double>(std::numeric_limits<float>::max())) {
      continue;
    }
    const double inv_scale_d = 1.0 / scale_d;

    double sw_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const float x = data[i * stride];
      if (!std::isfinite(x)) {
        continue;
      }
      const double q_d = std::round((static_cast<double>(x) - lo_d) * inv_scale_d);
      const double q_clamped =
          std::isfinite(q_d) ? std::clamp(q_d, 0.0, static_cast<double>(max_q_level)) : 0.0;
      const double x_hat = lo_d + q_clamped * scale_d;
      const double diff = static_cast<double>(x) - x_hat;
      const double w =
          static_cast<double>(element_softcap_weight(x, logit_scale, softcap));
      sw_err += w * diff * diff;
    }

    if (std::isfinite(sw_err) && sw_err < best_sw_mse) {
      best_sw_mse = sw_err;
      best.scale = static_cast<float>(scale_d);
      best.zero_point = static_cast<float>(lo_d);
      best.clip_ratio = gamma;
    }
  }
  if (!std::isfinite(best_sw_mse)) {
    best.zero_point = vmin;
    best.scale = safe_full_scale;
    best.clip_ratio = 1.0f;
  }

  return best;
}

/// Quantized KV block for a single attention head across `seq_len` tokens.
/// Pinned tokens (PhysicalSink, VirtualSink, RecentWindow) are stored in FP16.
/// Non-pinned middle tokens are stored in K8V4 or K4V4.
struct AdaptiveSoftcapKvHeadBlock {
  std::size_t seq_len = 0;
  std::size_t head_dim = 0;
  AsymmetricKvMode mode = AsymmetricKvMode::K8V4;
  float logit_softcap = 50.0f;

  // Token classification & mapping.
  std::vector<SinkClass> token_classes;
  std::vector<std::uint32_t> pinned_token_indices;
  std::vector<std::uint32_t> quant_token_indices;

  // FP16 pinned storage: [pinned_count * head_dim] each for K and V.
  std::vector<std::uint16_t> pinned_k_fp16;
  std::vector<std::uint16_t> pinned_v_fp16;

  // Per-channel Key quantization parameters: length `head_dim`.
  std::vector<AsymQuantParams> k_channel_params;
  // Quantized Keys for `quant_token_indices`:
  //   - If mode == K8V4: [quant_count * head_dim] bytes (1 byte/elem).
  //   - If mode == K4V4: [quant_count * ((head_dim + 1) / 2)] bytes (packed nibbles).
  std::vector<std::uint8_t> quant_k_data;

  // Per-token Value quantization parameters: length `quant_count`.
  std::vector<AsymQuantParams> v_token_params;
  // Quantized Values for `quant_token_indices` (always INT4, 2 elems/byte):
  //   [quant_count * ((head_dim + 1) / 2)] bytes.
  std::vector<std::uint8_t> quant_v_data;

  HeadOutlierStats head_stats{};
  bool rotated_q4 = false;
  std::uint64_t rotation_seed = 0x545552424F515631ULL;

  std::size_t total_payload_bytes() const noexcept {
    const std::size_t pinned_bytes =
        (pinned_k_fp16.size() + pinned_v_fp16.size()) * sizeof(std::uint16_t);
    const std::size_t param_bytes =
        (k_channel_params.size() + v_token_params.size()) * (2u * sizeof(std::uint16_t));
    return pinned_bytes + quant_k_data.size() + quant_v_data.size() + param_bytes;
  }
};

/// Quantizes a single attention head's K and V tensors [seq_len, head_dim]
/// with Virtual Sink FP16 Pinning and Logit-Softcap-Aware Per-Channel Asymmetric
/// K8V4 / K4V4 quantization.
///
/// Strictly enforces GDN Linear-Only bypass, FP8 rejection, HC_Q8=0, and 0-SSD.
inline SoftcapQuantStatus quantize_head_kv(
    SoftcapKvLayerKind layer_kind,
    const float* keys,
    const float* values,
    std::size_t seq_len,
    std::size_t head_dim,
    const AdaptiveSoftcapKvPolicy& policy,
    AdaptiveSoftcapKvHeadBlock& out_block,
    const float* optional_attn_mass = nullptr) {
  out_block = AdaptiveSoftcapKvHeadBlock{};

  // Hard GDN Linear-Only bypass: NEVER quantize GDN linear recurrence state.
  if (layer_kind == SoftcapKvLayerKind::GdnLinearRecurrence) {
    return SoftcapQuantStatus::BypassedGdnLinearOnly;
  }

  const SoftcapQuantStatus inv_status = validate_policy_invariants(policy);
  if (inv_status != SoftcapQuantStatus::Ok) {
    return inv_status;
  }
  if (keys == nullptr || values == nullptr || seq_len == 0 || head_dim == 0 ||
      seq_len > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
      seq_len > (std::numeric_limits<std::size_t>::max() / head_dim)) {
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }

  out_block.seq_len = seq_len;
  out_block.head_dim = head_dim;
  out_block.logit_softcap = policy.logit_softcap;

  // Step 1: Virtual Sink Guard classification.
  VirtualSinkGuardResult sink_res =
      classify_virtual_sinks(keys, seq_len, head_dim, policy, optional_attn_mass);
  out_block.token_classes = std::move(sink_res.token_classes);

  for (std::size_t t = 0; t < seq_len; ++t) {
    if (out_block.token_classes[t] == SinkClass::None) {
      out_block.quant_token_indices.push_back(static_cast<std::uint32_t>(t));
    } else {
      out_block.pinned_token_indices.push_back(static_cast<std::uint32_t>(t));
    }
  }

  // Step 2: Store pinned tokens (PhysicalSink, VirtualSink, RecentWindow) in FP16.
  const std::size_t pinned_count = out_block.pinned_token_indices.size();
  out_block.pinned_k_fp16.resize(pinned_count * head_dim);
  out_block.pinned_v_fp16.resize(pinned_count * head_dim);
  for (std::size_t pi = 0; pi < pinned_count; ++pi) {
    const std::size_t t = out_block.pinned_token_indices[pi];
    const float* k_row = keys + t * head_dim;
    const float* v_row = values + t * head_dim;
    std::uint16_t* k_dst = out_block.pinned_k_fp16.data() + pi * head_dim;
    std::uint16_t* v_dst = out_block.pinned_v_fp16.data() + pi * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      k_dst[d] = adaptive_softcap_detail::f32_to_f16(k_row[d]);
      v_dst[d] = adaptive_softcap_detail::f32_to_f16(v_row[d]);
    }
  }

  const std::size_t quant_count = out_block.quant_token_indices.size();
  if (quant_count == 0) {
    out_block.mode = AsymmetricKvMode::FP16_PINNED;
    return SoftcapQuantStatus::Ok;
  }

  // Gather non-pinned K rows into contiguous buffer for outlier analysis and
  // per-channel quantization.
  std::vector<float> qk_buf(quant_count * head_dim);
  for (std::size_t qi = 0; qi < quant_count; ++qi) {
    const std::size_t t = out_block.quant_token_indices[qi];
    std::memcpy(qk_buf.data() + qi * head_dim, keys + t * head_dim,
                head_dim * sizeof(float));
  }

  // Step 3: Per-head outlier-aware mode selection (K8V4 vs K4V4).
  out_block.head_stats =
      analyze_head_and_select_mode(qk_buf.data(), quant_count, head_dim, policy);
  out_block.mode = out_block.head_stats.selected_mode;

  const float logit_scale =
      policy.expected_query_rms / std::sqrt(static_cast<float>(head_dim));
  const std::size_t packed_row_bytes = (head_dim + 1u) / 2u;

  // Step 4: Per-channel asymmetric Key quantization (K8 or softcap-aware K4).
  out_block.k_channel_params.resize(head_dim);
  const int k_max_q = (out_block.mode == AsymmetricKvMode::K8V4) ? 255 : 15;
  for (std::size_t d = 0; d < head_dim; ++d) {
    out_block.k_channel_params[d] = fit_softcap_asym_params(
        qk_buf.data() + d, quant_count, head_dim, k_max_q, logit_scale,
        policy.logit_softcap, policy.min_softcap_clip_ratio);
  }

  if (out_block.mode == AsymmetricKvMode::K8V4) {
    out_block.quant_k_data.resize(quant_count * head_dim, 0u);
    for (std::size_t qi = 0; qi < quant_count; ++qi) {
      const float* row = qk_buf.data() + qi * head_dim;
      std::uint8_t* dst = out_block.quant_k_data.data() + qi * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) {
        const auto& p = out_block.k_channel_params[d];
        dst[d] = adaptive_softcap_detail::quantize_code_clamped(
            row[d], p.zero_point, p.scale, 255.0f);
      }
    }
  } else {
    // K4V4: pack two 4-bit asymmetric codes per byte.
    out_block.quant_k_data.assign(quant_count * packed_row_bytes, 0u);
    for (std::size_t qi = 0; qi < quant_count; ++qi) {
      const float* row = qk_buf.data() + qi * head_dim;
      std::uint8_t* dst = out_block.quant_k_data.data() + qi * packed_row_bytes;
      for (std::size_t d = 0; d < head_dim; ++d) {
        const auto& p = out_block.k_channel_params[d];
        const std::uint8_t q = adaptive_softcap_detail::quantize_code_clamped(
            row[d], p.zero_point, p.scale, 15.0f);
        if ((d & 1u) == 0u) {
          dst[d >> 1u] |= static_cast<std::uint8_t>(q & 0x0Fu);
        } else {
          dst[d >> 1u] |= static_cast<std::uint8_t>((q & 0x0Fu) << 4u);
        }
      }
    }
  }

  // Step 5: Per-token asymmetric INT4 Value quantization.
  out_block.v_token_params.resize(quant_count);
  out_block.quant_v_data.assign(quant_count * packed_row_bytes, 0u);
  for (std::size_t qi = 0; qi < quant_count; ++qi) {
    const std::size_t t = out_block.quant_token_indices[qi];
    const float* v_row = values + t * head_dim;
    // Values are linearly combined by softmax weights (not inside tanh softcap),
    // so use full-range exact asymmetric INT4 per token (softcap = 0.0f).
    const AsymQuantParams vp =
        fit_softcap_asym_params(v_row, head_dim, 1u, 15, 1.0f, 0.0f, 1.0f);
    out_block.v_token_params[qi] = vp;

    std::uint8_t* dst = out_block.quant_v_data.data() + qi * packed_row_bytes;
    for (std::size_t d = 0; d < head_dim; ++d) {
      const std::uint8_t q = adaptive_softcap_detail::quantize_code_clamped(
          v_row[d], vp.zero_point, vp.scale, 15.0f);
      if ((d & 1u) == 0u) {
        dst[d >> 1u] |= static_cast<std::uint8_t>(q & 0x0Fu);
      } else {
        dst[d >> 1u] |= static_cast<std::uint8_t>((q & 0x0Fu) << 4u);
      }
    }
  }

  return SoftcapQuantStatus::Ok;
}

/// Exact reference dequantizer reconstructing [seq_len, head_dim] K and V tensors.
inline SoftcapQuantStatus dequantize_head_kv(
    const AdaptiveSoftcapKvHeadBlock& block,
    std::vector<float>& out_keys,
    std::vector<float>& out_values) {
  if (block.seq_len == 0 || block.head_dim == 0 ||
      block.seq_len > (std::numeric_limits<std::size_t>::max() / block.head_dim)) {
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }
  const std::size_t pinned_count_chk = block.pinned_token_indices.size();
  const std::size_t quant_count_chk = block.quant_token_indices.size();
  const std::size_t packed_row_bytes_chk = (block.head_dim + 1u) / 2u;
  if (pinned_count_chk > block.seq_len || quant_count_chk > block.seq_len ||
      pinned_count_chk > (std::numeric_limits<std::size_t>::max() / block.head_dim) ||
      block.pinned_k_fp16.size() < pinned_count_chk * block.head_dim ||
      block.pinned_v_fp16.size() < pinned_count_chk * block.head_dim) {
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }
  for (std::uint32_t t : block.pinned_token_indices) {
    if (static_cast<std::size_t>(t) >= block.seq_len) {
      return SoftcapQuantStatus::RejectedInvalidArgs;
    }
  }
  if (quant_count_chk > 0) {
    if (block.k_channel_params.size() < block.head_dim ||
        block.v_token_params.size() < quant_count_chk ||
        quant_count_chk > (std::numeric_limits<std::size_t>::max() / packed_row_bytes_chk) ||
        block.quant_v_data.size() < quant_count_chk * packed_row_bytes_chk) {
      return SoftcapQuantStatus::RejectedInvalidArgs;
    }
    if (block.mode == AsymmetricKvMode::K8V4) {
      if (quant_count_chk > (std::numeric_limits<std::size_t>::max() / block.head_dim) ||
          block.quant_k_data.size() < quant_count_chk * block.head_dim) {
        return SoftcapQuantStatus::RejectedInvalidArgs;
      }
    } else if (block.mode == AsymmetricKvMode::K4V4) {
      if (block.quant_k_data.size() < quant_count_chk * packed_row_bytes_chk) {
        return SoftcapQuantStatus::RejectedInvalidArgs;
      }
    } else {
      return SoftcapQuantStatus::RejectedInvalidArgs;
    }
    for (std::uint32_t t : block.quant_token_indices) {
      if (static_cast<std::size_t>(t) >= block.seq_len) {
        return SoftcapQuantStatus::RejectedInvalidArgs;
      }
    }
  }

  const std::size_t total_elems = block.seq_len * block.head_dim;
  out_keys.assign(total_elems, 0.0f);
  out_values.assign(total_elems, 0.0f);

  // Restore FP16 pinned tokens.
  const std::size_t pinned_count = block.pinned_token_indices.size();
  for (std::size_t pi = 0; pi < pinned_count; ++pi) {
    const std::size_t t = block.pinned_token_indices[pi];
    const std::uint16_t* k_src = block.pinned_k_fp16.data() + pi * block.head_dim;
    const std::uint16_t* v_src = block.pinned_v_fp16.data() + pi * block.head_dim;
    float* k_dst = out_keys.data() + t * block.head_dim;
    float* v_dst = out_values.data() + t * block.head_dim;
    for (std::size_t d = 0; d < block.head_dim; ++d) {
      k_dst[d] = adaptive_softcap_detail::f16_to_f32(k_src[d]);
      v_dst[d] = adaptive_softcap_detail::f16_to_f32(v_src[d]);
    }
  }

  // Restore quantized tokens.
  const std::size_t quant_count = block.quant_token_indices.size();
  const std::size_t packed_row_bytes = (block.head_dim + 1u) / 2u;

  for (std::size_t qi = 0; qi < quant_count; ++qi) {
    const std::size_t t = block.quant_token_indices[qi];
    float* k_dst = out_keys.data() + t * block.head_dim;
    float* v_dst = out_values.data() + t * block.head_dim;

    if (block.mode == AsymmetricKvMode::K8V4) {
      const std::uint8_t* k_src = block.quant_k_data.data() + qi * block.head_dim;
      for (std::size_t d = 0; d < block.head_dim; ++d) {
        const auto& p = block.k_channel_params[d];
        k_dst[d] = p.zero_point + static_cast<float>(k_src[d]) * p.scale;
      }
    } else if (block.mode == AsymmetricKvMode::K4V4) {
      const std::uint8_t* k_src = block.quant_k_data.data() + qi * packed_row_bytes;
      for (std::size_t d = 0; d < block.head_dim; ++d) {
        const auto& p = block.k_channel_params[d];
        const std::uint8_t byte = k_src[d >> 1u];
        const std::uint8_t q =
            ((d & 1u) == 0u) ? static_cast<std::uint8_t>(byte & 0x0Fu)
                             : static_cast<std::uint8_t>((byte >> 4u) & 0x0Fu);
        k_dst[d] = p.zero_point + static_cast<float>(q) * p.scale;
      }
    }

    const auto& vp = block.v_token_params[qi];
    const std::uint8_t* v_src = block.quant_v_data.data() + qi * packed_row_bytes;
    for (std::size_t d = 0; d < block.head_dim; ++d) {
      const std::uint8_t byte = v_src[d >> 1u];
      const std::uint8_t q =
          ((d & 1u) == 0u) ? static_cast<std::uint8_t>(byte & 0x0Fu)
                           : static_cast<std::uint8_t>((byte >> 4u) & 0x0Fu);
      v_dst[d] = vp.zero_point + static_cast<float>(q) * vp.scale;
    }
  }

  return SoftcapQuantStatus::Ok;
}

// ---------------------------------------------------------------------------
// MSE, Softcap-Weighted MSE, and Softcapped Logit Verification
// ---------------------------------------------------------------------------

struct SoftcapErrorMetrics {
  double mse = 0.0;
  double normalized_mse = 0.0;
  double softcap_weighted_mse = 0.0;
  double near_zero_mse = 0.0;
  double max_abs_error = 0.0;
  double cosine_similarity = 1.0;
};

inline SoftcapErrorMetrics compute_softcap_error_metrics(
    const float* ref,
    const float* approx,
    std::size_t n,
    float logit_scale,
    float softcap,
    float near_zero_radius = 1.0f) noexcept {
  SoftcapErrorMetrics m{};
  if (ref == nullptr || approx == nullptr || n == 0) {
    return m;
  }

  double err_sq = 0.0;
  double ref_sq = 0.0;
  double approx_sq = 0.0;
  double dot = 0.0;
  double sw_err = 0.0;
  double sw_weight_sum = 0.0;
  double nz_err = 0.0;
  std::size_t nz_count = 0;

  for (std::size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double a = static_cast<double>(approx[i]);
    const double d = r - a;
    const double ad = std::fabs(d);
    if (ad > m.max_abs_error) m.max_abs_error = ad;
    err_sq += d * d;
    ref_sq += r * r;
    approx_sq += a * a;
    dot += r * a;

    const double w = static_cast<double>(
        element_softcap_weight(ref[i], logit_scale, softcap));
    sw_err += w * d * d;
    sw_weight_sum += w;

    if (std::fabs(ref[i]) <= near_zero_radius) {
      nz_err += d * d;
      ++nz_count;
    }
  }

  m.mse = err_sq / static_cast<double>(n);
  m.normalized_mse = (ref_sq > 1e-12) ? (err_sq / ref_sq) : err_sq;
  m.softcap_weighted_mse = (sw_weight_sum > 1e-12) ? (sw_err / sw_weight_sum) : m.mse;
  m.near_zero_mse = (nz_count > 0) ? (nz_err / static_cast<double>(nz_count)) : 0.0;
  const double denom = std::sqrt(ref_sq) * std::sqrt(approx_sq);
  m.cosine_similarity = (denom > 1e-12) ? (dot / denom) : 1.0;
  return m;
}

/// Evaluates end-to-end softcapped attention logit MSE:
///   z_ref(t) = softcap( (q . k_ref(t)) / sqrt(head_dim) )
///   z_hat(t) = softcap( (q . k_hat(t)) / sqrt(head_dim) )
inline double compute_softcapped_logit_mse(
    const float* query,
    const float* ref_keys,
    const float* approx_keys,
    std::size_t seq_len,
    std::size_t head_dim,
    float softcap) noexcept {
  if (query == nullptr || ref_keys == nullptr || approx_keys == nullptr ||
      seq_len == 0 || head_dim == 0) {
    return 0.0;
  }
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  double err_sq = 0.0;
  for (std::size_t t = 0; t < seq_len; ++t) {
    double dot_ref = 0.0;
    double dot_hat = 0.0;
    const float* kr = ref_keys + t * head_dim;
    const float* kh = approx_keys + t * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      const double qd = static_cast<double>(query[d]);
      dot_ref += qd * static_cast<double>(kr[d]);
      dot_hat += qd * static_cast<double>(kh[d]);
    }
    const float z_ref = apply_logit_softcap(static_cast<float>(dot_ref) * inv_sqrt_d, softcap);
    const float z_hat = apply_logit_softcap(static_cast<float>(dot_hat) * inv_sqrt_d, softcap);
    const double diff = static_cast<double>(z_ref) - static_cast<double>(z_hat);
    err_sq += diff * diff;
  }
  return err_sq / static_cast<double>(seq_len);
}

// ---------------------------------------------------------------------------
// Hardware Profiles & 192K-1M KV Capacity Estimation (0-SSD PASS)
// ---------------------------------------------------------------------------

struct HardwareVramProfile {
  const char* name = "";
  const char* arch_tag = "";
  std::uint64_t total_vram_bytes = 0;
  std::uint64_t safe_vram_cap_bytes = 0;  // Leaves OS/WDDM/driver + scratch headroom
  std::uint64_t mall_or_l2_bytes = 0;

  /// Single RX 7800 XT (gfx1101, 16 GiB VRAM, 14.5 GiB safe HIP cap, 64 MiB MALL).
  static constexpr HardwareVramProfile Rx7800XtSingle() noexcept {
    return HardwareVramProfile{
        "RX 7800 XT (Single)",
        "gfx1101",
        16ULL * kGiB,
        14848ULL * kMiB,
        64ULL * kMiB,
    };
  }

  /// Dual-GPU RX 7800 XT (16 GiB, gfx1101) + RTX 3060 (12 GiB, sm_86) = 28 GiB total.
  static constexpr HardwareVramProfile DualGpuRx7800XtRtx3060() noexcept {
    return HardwareVramProfile{
        "Dual-GPU RX 7800 XT + RTX 3060",
        "gfx1101+sm_86",
        28ULL * kGiB,
        26112ULL * kMiB,  // 14.5 GiB (gfx1101) + 11.0 GiB (sm_86) safe cap
        64ULL * kMiB,
    };
  }
};

struct ModelKvGeometry {
  const char* model_name = "";
  std::uint32_t num_attention_kv_layers = 10;  // Only attention layers allocate KV cache
  std::uint32_t num_gdn_linear_layers = 30;    // GDN layers hold fixed FP32 recurrence state
  std::uint32_t num_kv_heads = 2;
  std::uint32_t head_dim = 256;
  std::uint64_t gdn_state_bytes = 60ULL * kMiB;  // Fixed unquantized FP32 GDN state
  std::uint64_t resident_weights_bytes = 0;
  std::uint64_t runtime_workspace_bytes = 512ULL * kMiB;
  float logit_softcap = 50.0f;
  // Fraction of attention heads using K4V4 vs K8V4 (in [0, 1]).
  double k4v4_head_fraction = 0.5;
};

struct KvCapacityEstimate {
  std::uint64_t seq_len = 0;
  std::uint64_t kv_bytes_fp16 = 0;
  std::uint64_t kv_bytes_adaptive = 0;
  std::uint64_t gdn_state_bytes = 0;  // Strictly unquantized (GDN Linear-Only bypass)
  std::uint64_t total_vram_required_bytes = 0;
  std::uint64_t available_kv_vram_budget_bytes = 0;
  std::uint64_t max_tokens_in_vram = 0;
  double compression_ratio = 1.0;
  ZeroSsdVerdict zero_ssd_verdict = ZeroSsdVerdict::Pass;

  bool zero_ssd_pass() const noexcept {
    return zero_ssd_verdict == ZeroSsdVerdict::Pass;
  }
};

/// Computes exact bytes per token across all attention KV layers for FP16, K8V4, K4V4.
inline double bytes_per_token_fp16(const ModelKvGeometry& geom) noexcept {
  // 2 tensors (K + V) * 2 bytes (FP16) * layers * kv_heads * head_dim
  return 4.0 * static_cast<double>(geom.num_attention_kv_layers) *
         static_cast<double>(geom.num_kv_heads) * static_cast<double>(geom.head_dim);
}

inline double bytes_per_token_adaptive_quant(const ModelKvGeometry& geom) noexcept {
  const double k4_frac =
      std::isfinite(geom.k4v4_head_fraction) ? std::clamp(geom.k4v4_head_fraction, 0.0, 1.0) : 0.0;
  const double k8_frac = 1.0 - k4_frac;
  // K8V4: 1.0 B/elem K + 0.5 B/elem V = 1.5 B/elem + 4 B per-token V scale/zp
  // K4V4: 0.5 B/elem K + 0.5 B/elem V = 1.0 B/elem + 4 B per-token V scale/zp
  const double per_head_k8v4 = 1.5 * static_cast<double>(geom.head_dim) + 4.0;
  const double per_head_k4v4 = 1.0 * static_cast<double>(geom.head_dim) + 4.0;
  const double avg_per_head = k8_frac * per_head_k8v4 + k4_frac * per_head_k4v4;
  return avg_per_head * static_cast<double>(geom.num_kv_heads) *
         static_cast<double>(geom.num_attention_kv_layers);
}

/// Estimates KV cache footprint, compression ratio, maximum VRAM-resident context
/// length (192K-1M+), and 0-SSD PASS verdict on RX 7800 XT (16 GiB) or Dual-GPU (28 GiB).
inline KvCapacityEstimate estimate_kv_capacity(
    const HardwareVramProfile& hw,
    const ModelKvGeometry& geom,
    const AdaptiveSoftcapKvPolicy& policy,
    std::uint64_t seq_len) noexcept {
  KvCapacityEstimate est{};
  est.seq_len = seq_len;
  est.gdn_state_bytes = geom.gdn_state_bytes;

  const double bpt_fp16 = bytes_per_token_fp16(geom);
  const double bpt_quant = bytes_per_token_adaptive_quant(geom);

  est.kv_bytes_fp16 =
      adaptive_softcap_detail::sat_double_to_u64(std::ceil(bpt_fp16 * static_cast<double>(seq_len)));

  const std::uint64_t max_pinned = sota_common::saturating_add_u64(
      sota_common::saturating_add_u64(
          static_cast<std::uint64_t>(policy.physical_sink_tokens),
          static_cast<std::uint64_t>(policy.recent_window_tokens)),
      static_cast<std::uint64_t>(policy.max_virtual_sinks));
  const std::uint64_t pinned_tokens = std::min<std::uint64_t>(seq_len, max_pinned);
  const std::uint64_t quant_tokens = seq_len - pinned_tokens;

  // Per-channel K scale/zp overhead (fixed per head, independent of seq_len):
  const std::uint64_t k_channel_meta_bytes = sota_common::saturating_mul_u64(
      sota_common::saturating_mul_u64(
          sota_common::saturating_mul_u64(
              static_cast<std::uint64_t>(geom.num_attention_kv_layers),
              static_cast<std::uint64_t>(geom.num_kv_heads)),
          static_cast<std::uint64_t>(geom.head_dim)),
      4ULL);

  const double adaptive_bytes_d =
      bpt_fp16 * static_cast<double>(pinned_tokens) +
      bpt_quant * static_cast<double>(quant_tokens) +
      static_cast<double>(k_channel_meta_bytes);
  est.kv_bytes_adaptive = adaptive_softcap_detail::sat_double_to_u64(std::ceil(adaptive_bytes_d));
  est.compression_ratio =
      (est.kv_bytes_adaptive > 0)
          ? (static_cast<double>(est.kv_bytes_fp16) / static_cast<double>(est.kv_bytes_adaptive))
          : 1.0;

  const std::uint64_t fixed_non_kv = sota_common::saturating_add_u64(
      sota_common::saturating_add_u64(geom.resident_weights_bytes, geom.gdn_state_bytes),
      geom.runtime_workspace_bytes);
  est.total_vram_required_bytes =
      sota_common::saturating_add_u64(fixed_non_kv, est.kv_bytes_adaptive);

  if (hw.safe_vram_cap_bytes > fixed_non_kv) {
    est.available_kv_vram_budget_bytes = hw.safe_vram_cap_bytes - fixed_non_kv;
  } else {
    est.available_kv_vram_budget_bytes = 0;
  }

  // Compute max_tokens_in_vram under 0-SSD invariant.
  if (est.available_kv_vram_budget_bytes > k_channel_meta_bytes && bpt_quant > 0.0 && bpt_fp16 > 0.0) {
    const double pinned_full_cost =
        bpt_fp16 * static_cast<double>(max_pinned) + static_cast<double>(k_channel_meta_bytes);
    if (static_cast<double>(est.available_kv_vram_budget_bytes) <= pinned_full_cost) {
      est.max_tokens_in_vram = adaptive_softcap_detail::sat_double_to_u64(
          static_cast<double>(est.available_kv_vram_budget_bytes - k_channel_meta_bytes) /
          bpt_fp16);
    } else {
      const double remaining =
          static_cast<double>(est.available_kv_vram_budget_bytes) - pinned_full_cost;
      est.max_tokens_in_vram = sota_common::saturating_add_u64(
          max_pinned,
          adaptive_softcap_detail::sat_double_to_u64(std::floor(remaining / bpt_quant)));
    }
  }

  if (policy.allow_ssd_offload || policy.requested_ssd_spill_bytes > 0 ||
      (policy.check_runtime_env_invariants && !adaptive_softcap_zero_ssd_env_ok())) {
    est.zero_ssd_verdict = ZeroSsdVerdict::FailSsdOffloadRequested;
  } else if (est.total_vram_required_bytes > hw.safe_vram_cap_bytes) {
    est.zero_ssd_verdict = ZeroSsdVerdict::FailVramBudgetExceeded;
  } else {
    est.zero_ssd_verdict = ZeroSsdVerdict::Pass;
  }

  return est;
}


// ---------------------------------------------------------------------------
// Hadamard-Rotated Q4 KV Path (STRATA_KV_ROTATED_Q4, head_dim = 64, 128, 256)
// ---------------------------------------------------------------------------

namespace adaptive_softcap_detail {

inline constexpr bool is_rotated_q4_head_dim(std::size_t dim) noexcept {
  return dim == 64u || dim == 128u || dim == 256u;
}

inline constexpr float rot_rademacher_sign(std::size_t idx, std::uint64_t seed) noexcept {
  std::uint64_t z = seed + (static_cast<std::uint64_t>(idx) + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= (z >> 31);
  return (z & 1ULL) == 0ULL ? 1.0f : -1.0f;
}

inline bool rot_fwht_inplace(float* x, std::size_t dim) noexcept {
  if (!x || !is_rotated_q4_head_dim(dim)) return false;
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) x[i] = 0.0f;
  }
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
  // Unrolled radix-4 stages len=1, 2
  for (std::size_t i = 0; i < dim; i += 4u) {
    const float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
    const float a0 = x0 + x1, a1 = x0 - x1;
    const float a2 = x2 + x3, a3 = x2 - x3;
    x[i + 0] = a0 + a2;
    x[i + 1] = a1 + a3;
    x[i + 2] = a0 - a2;
    x[i + 3] = a1 - a3;
  }
  for (std::size_t len = 4u; len < dim; len <<= 1u) {
    const std::size_t step = len << 1u;
    const bool is_last = (step == dim);
    for (std::size_t i = 0; i < dim; i += step) {
      float* a = x + i;
      float* b = a + len;
      if (is_last) {
        for (std::size_t j = 0; j < len; j += 4u) {
          const float u0 = a[j + 0], v0 = b[j + 0];
          const float u1 = a[j + 1], v1 = b[j + 1];
          const float u2 = a[j + 2], v2 = b[j + 2];
          const float u3 = a[j + 3], v3 = b[j + 3];
          a[j + 0] = (u0 + v0) * inv_sqrt_d;
          b[j + 0] = (u0 - v0) * inv_sqrt_d;
          a[j + 1] = (u1 + v1) * inv_sqrt_d;
          b[j + 1] = (u1 - v1) * inv_sqrt_d;
          a[j + 2] = (u2 + v2) * inv_sqrt_d;
          b[j + 2] = (u2 - v2) * inv_sqrt_d;
          a[j + 3] = (u3 + v3) * inv_sqrt_d;
          b[j + 3] = (u3 - v3) * inv_sqrt_d;
        }
      } else {
        for (std::size_t j = 0; j < len; j += 4u) {
          const float u0 = a[j + 0], v0 = b[j + 0];
          const float u1 = a[j + 1], v1 = b[j + 1];
          const float u2 = a[j + 2], v2 = b[j + 2];
          const float u3 = a[j + 3], v3 = b[j + 3];
          a[j + 0] = u0 + v0;
          b[j + 0] = u0 - v0;
          a[j + 1] = u1 + v1;
          b[j + 1] = u1 - v1;
          a[j + 2] = u2 + v2;
          b[j + 2] = u2 - v2;
          a[j + 3] = u3 + v3;
          b[j + 3] = u3 - v3;
        }
      }
    }
  }
  return true;
}

inline void rot_forward_row(float* row, std::size_t dim, std::uint64_t seed) noexcept {
  for (std::size_t d = 0; d < dim; ++d) {
    row[d] = std::isfinite(row[d]) ? (row[d] * rot_rademacher_sign(d, seed)) : 0.0f;
  }
  (void)rot_fwht_inplace(row, dim);
}

inline void rot_inverse_row(float* row, std::size_t dim, std::uint64_t seed) noexcept {
  (void)rot_fwht_inplace(row, dim);
  for (std::size_t d = 0; d < dim; ++d) {
    row[d] *= rot_rademacher_sign(d, seed);
  }
}

}  // namespace adaptive_softcap_detail

/// Quantizes a head's K/V using Rademacher-Hadamard rotation + softcap-aware K4V4
/// (preserving lossless FP16 pinning for physical sinks, virtual sinks, and recent window).
/// When `require_env_enabled` is true and `STRATA_KV_ROTATED_Q4` is OFF, falls back to
/// unrotated `quantize_head_kv(...)`.
inline SoftcapQuantStatus quantize_head_kv_rotated_q4(
    SoftcapKvLayerKind layer_kind,
    const float* keys,
    const float* values,
    std::size_t seq_len,
    std::size_t head_dim,
    const AdaptiveSoftcapKvPolicy& policy,
    AdaptiveSoftcapKvHeadBlock& out_block,
    const float* optional_attn_mass = nullptr,
    bool require_env_enabled = true,
    std::uint64_t rotation_seed = 0x545552424F515631ULL) {
  if ((require_env_enabled && !adaptive_softcap_rotated_q4_enabled()) ||
      !adaptive_softcap_detail::is_rotated_q4_head_dim(head_dim)) {
    return quantize_head_kv(layer_kind, keys, values, seq_len, head_dim, policy, out_block, optional_attn_mass);
  }
  if (layer_kind == SoftcapKvLayerKind::GdnLinearRecurrence) {
    out_block = AdaptiveSoftcapKvHeadBlock{};
    return SoftcapQuantStatus::BypassedGdnLinearOnly;
  }
  const SoftcapQuantStatus inv_status = validate_policy_invariants(policy);
  if (inv_status != SoftcapQuantStatus::Ok) {
    out_block = AdaptiveSoftcapKvHeadBlock{};
    return inv_status;
  }
  if (keys == nullptr || values == nullptr || seq_len == 0 ||
      seq_len > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
      seq_len > (std::numeric_limits<std::size_t>::max() / head_dim)) {
    out_block = AdaptiveSoftcapKvHeadBlock{};
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }

  // Rotate copies of K and V so outliers are incoherently spread before K4V4 quantization.
  std::vector<float> rot_k(seq_len * head_dim);
  std::vector<float> rot_v(seq_len * head_dim);
  std::memcpy(rot_k.data(), keys, seq_len * head_dim * sizeof(float));
  std::memcpy(rot_v.data(), values, seq_len * head_dim * sizeof(float));
  for (std::size_t t = 0; t < seq_len; ++t) {
    adaptive_softcap_detail::rot_forward_row(rot_k.data() + t * head_dim, head_dim, rotation_seed);
    adaptive_softcap_detail::rot_forward_row(rot_v.data() + t * head_dim, head_dim, rotation_seed);
  }

  AdaptiveSoftcapKvPolicy rot_policy = policy;
  rot_policy.head_mode_pref = HeadModePreference::ForceK4V4;
  const SoftcapQuantStatus st = quantize_head_kv(
      layer_kind, rot_k.data(), rot_v.data(), seq_len, head_dim, rot_policy, out_block, optional_attn_mass);
  if (st != SoftcapQuantStatus::Ok) return st;

  // Store pinned sink/virtual-sink/recent tokens in original unrotated FP16 for bit-exact fidelity.
  for (std::size_t pi = 0; pi < out_block.pinned_token_indices.size(); ++pi) {
    const std::size_t t = out_block.pinned_token_indices[pi];
    const float* k_row = keys + t * head_dim;
    const float* v_row = values + t * head_dim;
    std::uint16_t* k_dst = out_block.pinned_k_fp16.data() + pi * head_dim;
    std::uint16_t* v_dst = out_block.pinned_v_fp16.data() + pi * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      k_dst[d] = adaptive_softcap_detail::f32_to_f16(k_row[d]);
      v_dst[d] = adaptive_softcap_detail::f32_to_f16(v_row[d]);
    }
  }
  out_block.rotated_q4 = true;
  out_block.rotation_seed = rotation_seed;
  return SoftcapQuantStatus::Ok;
}

/// Dequantizes an `AdaptiveSoftcapKvHeadBlock`, applying inverse Rademacher-Hadamard
/// rotation to quantized tokens when `block.rotated_q4 == true`.
inline SoftcapQuantStatus dequantize_head_kv_rotated_q4(
    const AdaptiveSoftcapKvHeadBlock& block,
    std::vector<float>& out_keys,
    std::vector<float>& out_values) {
  const SoftcapQuantStatus st = dequantize_head_kv(block, out_keys, out_values);
  if (st != SoftcapQuantStatus::Ok || !block.rotated_q4) return st;
  if (!adaptive_softcap_detail::is_rotated_q4_head_dim(block.head_dim)) {
    return SoftcapQuantStatus::RejectedInvalidArgs;
  }
  for (std::uint32_t t : block.quant_token_indices) {
    adaptive_softcap_detail::rot_inverse_row(
        out_keys.data() + static_cast<std::size_t>(t) * block.head_dim,
        block.head_dim, block.rotation_seed);
    adaptive_softcap_detail::rot_inverse_row(
        out_values.data() + static_cast<std::size_t>(t) * block.head_dim,
        block.head_dim, block.rotation_seed);
  }
  return SoftcapQuantStatus::Ok;
}

/// Computes exact softmax attention KL divergence D_KL(P_ref || P_approx)
/// under optional logit softcapping to verify KLD <= 0.006.
inline double compute_attention_kld(
    const float* query,
    const float* ref_keys,
    const float* approx_keys,
    std::size_t seq_len,
    std::size_t head_dim,
    float softcap) noexcept {
  if (!query || !ref_keys || !approx_keys || seq_len == 0 || head_dim == 0) return 0.0;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<double> z_ref(seq_len), z_app(seq_len);
  double max_ref = -std::numeric_limits<double>::infinity();
  double max_app = -std::numeric_limits<double>::infinity();
  for (std::size_t t = 0; t < seq_len; ++t) {
    double dr = 0.0, da = 0.0;
    const float* kr = ref_keys + t * head_dim;
    const float* ka = approx_keys + t * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      const double qd = static_cast<double>(query[d]);
      dr += qd * static_cast<double>(kr[d]);
      da += qd * static_cast<double>(ka[d]);
    }
    const double lr = static_cast<double>(apply_logit_softcap(static_cast<float>(dr) * inv_sqrt_d, softcap));
    const double la = static_cast<double>(apply_logit_softcap(static_cast<float>(da) * inv_sqrt_d, softcap));
    z_ref[t] = lr;
    z_app[t] = la;
    if (lr > max_ref) max_ref = lr;
    if (la > max_app) max_app = la;
  }
  double sum_ref = 0.0, sum_app = 0.0;
  for (std::size_t t = 0; t < seq_len; ++t) {
    z_ref[t] = std::exp(z_ref[t] - max_ref);
    z_app[t] = std::exp(z_app[t] - max_app);
    sum_ref += z_ref[t];
    sum_app += z_app[t];
  }
  if (sum_ref <= 0.0 || sum_app <= 0.0) return 0.0;
  double kld = 0.0;
  for (std::size_t t = 0; t < seq_len; ++t) {
    const double p = z_ref[t] / sum_ref;
    const double q = std::max(z_app[t] / sum_app, 1e-18);
    if (p > 1e-18) kld += p * std::log(p / q);
  }
  return std::max(0.0, kld);
}

}  // namespace strata::core
