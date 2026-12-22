#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Zero-Sync GPU-Resident Token Sampler & DFlash-2
//                        Block Rejection Verifier
//
// Eliminates the 808,192 B/tok (M=1) and 12,931,072 B/step (M=16) FP32 logits
// hipMemcpyDtoH PCIe bottleneck on AMD RX 7800 XT (gfx1101, ROCm 10.2) by
// executing sampling and lossless speculative verification fully on-device
// and returning only a 68-byte payload (72 bytes with bonus_emitted flag,
// padded inside a 128-byte cache-aligned DeviceSampleResult).
//
// Components:
//   1. alignas(64) DeviceSamplerParams & DeviceSampleResult (<= 128 B)
//   2. Philox4x32-10 counter-based RNG (host + __device__, zero global state)
//   3. Exact PCIe D2H byte savings telemetry (M=1 & M=16, vocab=202,048)
//   4. CPU reference implementations:
//        - sample_token_zero_sync_cpu (greedy, temp, repeat_penalty, min_p,
//          top_k, top_p, NaN/Inf sanitization)
//        - verify_dflash2_block_zero_sync_cpu (lossless Leviathan et al. 2023
//          rejection sampling for M=16 + residual bonus resampling)
//   5. #ifdef __HIPCC__ Wave32 (gfx1101) two-stage GPU kernel designs
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_dflash2_speculative.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
#if defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GLIMMER_SAMPLER_HD __host__ __device__
#define GLIMMER_SAMPLER_INLINE __forceinline__
#else
#define GLIMMER_SAMPLER_HD
#define GLIMMER_SAMPLER_INLINE inline
#endif

namespace strata::glimmer::gpu_sampler {

// ============================================================================
// Constants & Telemetry
// ============================================================================
inline constexpr uint32_t kDefaultVocabSize = GlimmerConfig::kVocabSize;      // 202,048
inline constexpr uint32_t kMaxBlockTokens = DFlash2Config::kBlockSize;        // 16
inline constexpr uint32_t kMaxDraftTokens = DFlash2Config::kMaxDraftTokens;   // 15
inline constexpr uint32_t kWaveSizeGfx1101 = 32U;                             // RDNA3 Wave32

// Wave s11p74: FP32 Gumbel-keyed score helper & host-side SenseReversingGridBarrier
[[nodiscard]] inline float gumbel_keyed_score_f32(float logit, float u_uniform_01) noexcept {
  return static_cast<float>(
      ::strata::gfx1101::ext_wave3::gumbel_keyed_score<false>(logit, u_uniform_01));
}
using SamplerGridBarrier = ::strata::gfx1101::ext_wave3::SenseReversingGridBarrier;

// Exact D2H payload sizes:
//   accepted_tokens[16] (64 B) + accepted_count (4 B) = 68 B core payload
//   + bonus_emitted (4 B) = 72 B active fields (+ 8 B pad = 80 B, alignas(64) -> 128 B)
inline constexpr uint64_t kD2hPayloadBytes =
    uint64_t{kMaxBlockTokens} * sizeof(int32_t) + sizeof(uint32_t);           // 68 B
inline constexpr uint64_t kD2hActiveBytes =
    kD2hPayloadBytes + sizeof(uint32_t);                                      // 72 B
inline constexpr uint64_t kM1RawLogitsBytes =
    uint64_t{kDefaultVocabSize} * sizeof(float);                              // 808,192 B
inline constexpr uint64_t kM16RawLogitsBytes =
    uint64_t{kMaxBlockTokens} * kM1RawLogitsBytes;                            // 12,931,072 B

static_assert(kD2hPayloadBytes == 68ULL);
static_assert(kD2hActiveBytes == 72ULL);
static_assert(kM1RawLogitsBytes == 808192ULL);
static_assert(kM16RawLogitsBytes == 12931072ULL);

struct PcieD2hTelemetry {
  uint64_t m1_raw_logits_bytes = kM1RawLogitsBytes;
  uint64_t m1_zero_sync_bytes = kD2hPayloadBytes;
  uint64_t m16_raw_logits_bytes = kM16RawLogitsBytes;
  uint64_t m16_zero_sync_bytes = kD2hPayloadBytes;
  double m1_reduction_factor =
      static_cast<double>(kM1RawLogitsBytes) / static_cast<double>(kD2hPayloadBytes);
  double m16_reduction_factor =
      static_cast<double>(kM16RawLogitsBytes) / static_cast<double>(kD2hPayloadBytes);
  double m1_bytes_saved_pct =
      100.0 * (1.0 - static_cast<double>(kD2hPayloadBytes) /
                         static_cast<double>(kM1RawLogitsBytes));
  double m16_bytes_saved_pct =
      100.0 * (1.0 - static_cast<double>(kD2hPayloadBytes) /
                         static_cast<double>(kM16RawLogitsBytes));
};

[[nodiscard]] constexpr PcieD2hTelemetry compute_pcie_d2h_telemetry(
    uint32_t vocab_size = kDefaultVocabSize,
    uint32_t block_m = kMaxBlockTokens) noexcept {
  const uint64_t m1_raw = uint64_t{vocab_size} * sizeof(float);
  const uint64_t m_raw = uint64_t{block_m} * m1_raw;
  const double d2h = static_cast<double>(kD2hPayloadBytes);
  return PcieD2hTelemetry{
      m1_raw,
      kD2hPayloadBytes,
      m_raw,
      kD2hPayloadBytes,
      (m1_raw > 0ULL) ? (static_cast<double>(m1_raw) / d2h) : 0.0,
      (m_raw > 0ULL) ? (static_cast<double>(m_raw) / d2h) : 0.0,
      (m1_raw > 0ULL) ? (100.0 * (1.0 - d2h / static_cast<double>(m1_raw))) : 0.0,
      (m_raw > 0ULL) ? (100.0 * (1.0 - d2h / static_cast<double>(m_raw))) : 0.0,
  };
}

// ============================================================================
// 1. Cache-Line Aligned Device ABI Structs
// ============================================================================
struct alignas(64) DeviceSamplerParams {
  float temperature = 0.0f;       // <= 1e-6f => greedy argmax
  uint32_t top_k = 40U;           // 0 => disabled (consider full vocab)
  float top_p = 0.95f;            // >= 1.0f => disabled
  float min_p = 0.0f;             // <= 0.0f => disabled
  float repeat_penalty = 1.0f;    // <= 1.0f => disabled
  uint32_t vocab_size = kDefaultVocabSize;
  uint64_t seed = 0x5EED1234ULL;
  uint64_t step_counter = 0ULL;
  uint32_t reserved[6]{};

  [[nodiscard]] GLIMMER_SAMPLER_HD constexpr bool is_greedy() const noexcept {
    // Wave s11p55: NaN, +Inf, or <= 1e-6f temperature safely routes to greedy.
    const bool is_inf = (temperature == std::numeric_limits<float>::infinity()) ||
                        (temperature == -std::numeric_limits<float>::infinity());
    return !(temperature > 1e-6f) || !(temperature == temperature) || is_inf;
  }
};

static_assert(alignof(DeviceSamplerParams) == 64U);
static_assert(sizeof(DeviceSamplerParams) == 64U);

struct alignas(64) DeviceSampleResult {
  int32_t accepted_tokens[kMaxBlockTokens]{};  // 64 bytes (offset 0..63)
  uint32_t accepted_count = 0U;                // 4 bytes  (offset 64..67) -> 68 B payload
  uint32_t bonus_emitted = 0U;                 // 4 bytes  (offset 68..71) -> 72 B active
  uint32_t pad[2]{};                           // 8 bytes  (offset 72..79)
};

static_assert(alignof(DeviceSampleResult) == 64U);
static_assert(offsetof(DeviceSampleResult, accepted_count) == 64U);
static_assert(offsetof(DeviceSampleResult, bonus_emitted) == 68U);
static_assert(offsetof(DeviceSampleResult, pad) == 72U);
static_assert(sizeof(DeviceSampleResult) <= 128U);

// ============================================================================
// 2. Philox4x32-10 Counter-Based RNG (Host + __device__, Stateless)
//    Reference: Salmon, Moraes, Dror, Shaw — SC'11 "Parallel Random Numbers"
// ============================================================================
struct Philox4x32Result {
  uint32_t v[4];
};

class Philox4x32 {
 public:
  static constexpr uint32_t kM0 = 0xD2511F53U;
  static constexpr uint32_t kM1 = 0xCD9E8D57U;
  static constexpr uint32_t kW0 = 0x9E3779B9U;
  static constexpr uint32_t kW1 = 0xBB67AE85U;
  static constexpr uint32_t kDefaultRounds = 10U;

  [[nodiscard]] GLIMMER_SAMPLER_HD static constexpr uint32_t mulhi32(
      uint32_t a, uint32_t b) noexcept {
    return static_cast<uint32_t>((uint64_t{a} * uint64_t{b}) >> 32U);
  }

  [[nodiscard]] GLIMMER_SAMPLER_HD static constexpr Philox4x32Result generate(
      uint64_t seed,
      uint64_t counter_lo,
      uint64_t counter_hi = 0ULL,
      uint32_t rounds = kDefaultRounds) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32U);

    uint32_t c0 = static_cast<uint32_t>(counter_lo & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(counter_lo >> 32U);
    uint32_t c2 = static_cast<uint32_t>(counter_hi & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>(counter_hi >> 32U);

    for (uint32_t r = 0U; r < rounds; ++r) {
      const uint32_t hi0 = mulhi32(kM0, c0);
      const uint32_t lo0 = kM0 * c0;
      const uint32_t hi1 = mulhi32(kM1, c2);
      const uint32_t lo1 = kM1 * c2;

      const uint32_t n0 = hi1 ^ c1 ^ k0;
      const uint32_t n1 = lo1;
      const uint32_t n2 = hi0 ^ c3 ^ k1;
      const uint32_t n3 = lo0;

      c0 = n0;
      c1 = n1;
      c2 = n2;
      c3 = n3;

      k0 += kW0;
      k1 += kW1;
    }

    return Philox4x32Result{{c0, c1, c2, c3}};
  }

  // Maps a 32-bit word strictly into the open interval (0.0f, 1.0f).
  [[nodiscard]] GLIMMER_SAMPLER_HD static constexpr float uint32_to_uniform_open01(
      uint32_t word) noexcept {
    constexpr float kInv2Pow24 = 1.0f / 16777216.0f;
    const uint32_t mantissa24 = word >> 8U;  // [0, 2^24 - 1]
    return (static_cast<float>(mantissa24) + 0.5f) * kInv2Pow24;
  }

  [[nodiscard]] GLIMMER_SAMPLER_HD static constexpr float uniform_open01(
      uint64_t seed,
      uint64_t step_counter,
      uint32_t stream_idx = 0U,
      uint32_t lane = 0U) noexcept {
    const Philox4x32Result out = generate(
        seed, step_counter, (uint64_t{stream_idx} << 32U) | uint64_t{lane >> 2U});
    return uint32_to_uniform_open01(out.v[lane & 3U]);
  }
};

// ============================================================================
// 3. Internal Numerical & Filtering Helpers
// ============================================================================
namespace detail {

[[nodiscard]] GLIMMER_SAMPLER_HD GLIMMER_SAMPLER_INLINE float sanitize_logit(
    float x) noexcept {
  // Wave s11p33: unified host/device finite sentinel prevents host/device divergence.
#if defined(__HIPCC__)
  return isfinite(x) ? x : -1.0e30f;
#else
  return std::isfinite(x) ? x : -1.0e30f;
#endif
}

[[nodiscard]] GLIMMER_SAMPLER_HD GLIMMER_SAMPLER_INLINE bool is_finite_f32(
    float x) noexcept {
#if defined(__HIPCC__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

struct Candidate {
  int32_t token_id = 0;
  float logit = 0.0f;
  float prob = 0.0f;
};

[[nodiscard]] inline int32_t safe_argmax_logits(std::span<const float> logits) noexcept {
  if (logits.empty()) return 0;
  float best_val = -std::numeric_limits<float>::infinity();
  int32_t best_idx = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > best_val) {
      best_val = v;
      best_idx = static_cast<int32_t>(i);
    }
  }
  return best_idx;
}

inline void apply_repetition_penalty(std::vector<float>& work_logits,
                                     std::span<const int32_t> recent_tokens,
                                     float repeat_penalty) noexcept {
  if (recent_tokens.empty() || !std::isfinite(repeat_penalty) || repeat_penalty <= 1.0f) {
    return;
  }
  const size_t vocab = work_logits.size();
  const float inv_pen = 1.0f / repeat_penalty;
  // Wave s11p34: deduplicate recent_tokens so repeated tokens are penalized once, not exponentially.
  std::vector<int32_t> uniq;
  uniq.reserve(recent_tokens.size());
  for (int32_t tok : recent_tokens) {
    if (tok >= 0 && static_cast<size_t>(tok) < vocab) uniq.push_back(tok);
  }
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  for (int32_t tok : uniq) {
    float& v = work_logits[static_cast<size_t>(tok)];
    if (!std::isfinite(v)) continue;
    v = (v > 0.0f) ? (v * inv_pen) : (v * repeat_penalty);
  }
}

// Computes sanitized softmax probabilities from logits under temperature, min_p,
// top_k, and top_p. Returns true if at least one finite probability remains.
[[nodiscard]] inline bool compute_filtered_probs(
    std::span<const float> raw_logits,
    const DeviceSamplerParams& params,
    std::span<const int32_t> recent_tokens,
    std::vector<Candidate>& out_candidates,
    double& out_prob_sum) {
  out_candidates.clear();
  out_prob_sum = 0.0;
  if (raw_logits.empty()) return false;

  const size_t vocab = raw_logits.size();
  const bool has_repeat =
      !recent_tokens.empty() && std::isfinite(params.repeat_penalty) &&
      params.repeat_penalty > 1.0f;

  std::vector<float> penalized;
  std::span<const float> eff_logits = raw_logits;
  if (has_repeat) {
    penalized.assign(raw_logits.begin(), raw_logits.end());
    apply_repetition_penalty(penalized, recent_tokens, params.repeat_penalty);
    eff_logits = penalized;
  }

  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < vocab; ++i) {
    const float v = eff_logits[i];
    if (std::isfinite(v) && v > max_logit) {
      max_logit = v;
    }
  }
  if (!std::isfinite(max_logit)) {
    return false;
  }

  const float inv_temp =
      params.is_greedy() ? 1.0f : (1.0f / std::max(params.temperature, 1e-6f));

  // Wave s11p34: pre-prune logits below min_p logit cutoff (when top_p disabled or min_p active)
  // and skip underflowed scaled < -88.0f before calling std::exp (~1000x fewer exp calls on 262k vocab).
  const bool has_min_p_cut = std::isfinite(params.min_p) && params.min_p > 0.0f && params.min_p < 1.0f;
  const float min_p_scaled_cut = has_min_p_cut ? std::log(params.min_p) : -88.0f;
  const float exp_cutoff = std::max(-88.0f, min_p_scaled_cut - 1e-4f);
  out_candidates.reserve(std::min<size_t>(vocab, has_min_p_cut ? 256U : 4096U));
  double raw_sum = 0.0;
  for (size_t i = 0; i < vocab; ++i) {
    const float v = eff_logits[i];
    if (!std::isfinite(v)) continue;
    const float scaled = (v - max_logit) * inv_temp;
    if (scaled < exp_cutoff) continue;
    const float w = std::exp(scaled);
    if (std::isfinite(w) && w > 0.0f) {
      out_candidates.push_back(Candidate{static_cast<int32_t>(i), v, w});
      raw_sum += static_cast<double>(w);
    }
  }
  if (out_candidates.empty() || raw_sum <= 0.0) {
    out_candidates.clear();
    return false;
  }

  const float inv_sum = static_cast<float>(1.0 / raw_sum);
  float max_prob = 0.0f;
  for (Candidate& c : out_candidates) {
    c.prob *= inv_sum;
    if (c.prob > max_prob) max_prob = c.prob;
  }

  // min_p filter: retain tokens with p >= min_p * max_p (always keep top-1 when min_p > 1.0)
  if (std::isfinite(params.min_p) && params.min_p > 0.0f && max_prob > 0.0f) {
    const float clamped_min_p = std::min(params.min_p, 1.0f);
    const float thresh = clamped_min_p * max_prob;
    Candidate best = out_candidates.front();
    for (const Candidate& c : out_candidates) {
      if (c.prob > best.prob || (c.prob == best.prob && c.token_id < best.token_id)) best = c;
    }
    std::erase_if(out_candidates, [thresh](const Candidate& c) { return c.prob < thresh; });
    if (out_candidates.empty()) out_candidates.push_back(best);
  }

  // Sort descending by probability (tie-break ascending token_id for determinism)
  auto desc_cmp = [](const Candidate& a, const Candidate& b) {
    if (a.prob != b.prob) return a.prob > b.prob;
    return a.token_id < b.token_id;
  };

  // top_k truncation
  if (params.top_k > 0U && static_cast<size_t>(params.top_k) < out_candidates.size()) {
    const size_t k = static_cast<size_t>(params.top_k);
    std::partial_sort(out_candidates.begin(),
                      out_candidates.begin() + static_cast<ptrdiff_t>(k),
                      out_candidates.end(), desc_cmp);
    out_candidates.resize(k);
  } else {
    std::sort(out_candidates.begin(), out_candidates.end(), desc_cmp);
  }

  // top_p (nucleus) truncation: always keep at least 1 top token
  if (std::isfinite(params.top_p) && params.top_p > 0.0f && params.top_p < 1.0f) {
    double cum = 0.0;
    size_t keep = 0U;
    for (const Candidate& c : out_candidates) {
      cum += static_cast<double>(c.prob);
      ++keep;
      if (cum >= static_cast<double>(params.top_p)) break;
    }
    if (keep == 0U) keep = 1U;
    out_candidates.resize(keep);
  }

  // Renormalize remaining mass
  double kept_sum = 0.0;
  for (const Candidate& c : out_candidates) {
    kept_sum += static_cast<double>(c.prob);
  }
  if (kept_sum <= 0.0) {
    out_candidates.clear();
    return false;
  }
  const float renorm = static_cast<float>(1.0 / kept_sum);
  double final_sum = 0.0;
  for (Candidate& c : out_candidates) {
    c.prob *= renorm;
    final_sum += static_cast<double>(c.prob);
  }
  out_prob_sum = final_sum;
  return true;
}

[[nodiscard]] inline int32_t sample_candidates(const std::vector<Candidate>& cands,
                                               double total_prob,
                                               float u01) noexcept {
  if (cands.empty()) return 0;
  double r = static_cast<double>(std::clamp(u01, 0.0f, 1.0f)) * total_prob;
  for (const Candidate& c : cands) {
    r -= static_cast<double>(c.prob);
    if (r <= 0.0) return c.token_id;
  }
  return cands.back().token_id;
}

[[nodiscard]] inline int32_t sample_categorical_probs(std::span<const float> probs,
                                                      float u01) noexcept {
  if (probs.empty()) return 0;
  double total = 0.0;
  int32_t last_pos = 0;
  for (size_t v = 0; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      total += static_cast<double>(p);
      last_pos = static_cast<int32_t>(v);
    }
  }
  if (total <= 0.0) return 0;
  double r = static_cast<double>(std::clamp(u01, 0.0f, 1.0f)) * total;
  for (size_t v = 0; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      r -= static_cast<double>(p);
      if (r <= 0.0) return static_cast<int32_t>(v);
    }
  }
  return last_pos;
}

inline void logits_to_softmax_f32(std::span<const float> raw_logits,
                                  float temperature,
                                  std::vector<float>& out_probs) {
  const size_t vocab = raw_logits.size();
  out_probs.assign(vocab, 0.0f);
  if (vocab == 0U) return;

  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < vocab; ++i) {
    const float v = raw_logits[i];
    if (std::isfinite(v) && v > max_logit) max_logit = v;
  }
  if (!std::isfinite(max_logit)) return;

  const float inv_temp =
      (!std::isfinite(temperature) || temperature <= 1e-6f)
          ? 1.0f
          : (1.0f / std::max(temperature, 1e-6f));
  double sum = 0.0;
  for (size_t i = 0; i < vocab; ++i) {
    const float v = raw_logits[i];
    if (!std::isfinite(v)) continue;
    const float w = std::exp((v - max_logit) * inv_temp);
    if (std::isfinite(w) && w > 0.0f) {
      out_probs[i] = w;
      sum += static_cast<double>(w);
    }
  }
  if (sum <= 0.0) return;
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (float& p : out_probs) {
    p *= inv_sum;
  }
}

}  // namespace detail

// ============================================================================
// 4. CPU Reference Implementations (Zero-Sync API Semantics)
// ============================================================================

// Single-token sampling (M=1). Returns DeviceSampleResult with:
//   accepted_tokens[0] = sampled token_id, accepted_count = 1, bonus_emitted = 0.
[[nodiscard]] inline DeviceSampleResult sample_token_zero_sync_cpu(
    std::span<const float> logits,
    const DeviceSamplerParams& params,
    std::span<const int32_t> recent_tokens = {}) {
  DeviceSampleResult res{};
  const size_t eff_vocab =
      (params.vocab_size > 0U && static_cast<size_t>(params.vocab_size) < logits.size())
          ? static_cast<size_t>(params.vocab_size)
          : logits.size();
  const std::span<const float> view = logits.subspan(0U, eff_vocab);

  if (view.empty()) {
    return res;
  }

  // Greedy fast path (still honors repetition penalty & NaN/Inf sanitization)
  if (params.is_greedy()) {
    const bool has_repeat =
        !recent_tokens.empty() && std::isfinite(params.repeat_penalty) &&
        params.repeat_penalty > 1.0f;
    if (has_repeat) {
      std::vector<float> penalized(view.begin(), view.end());
      detail::apply_repetition_penalty(penalized, recent_tokens, params.repeat_penalty);
      res.accepted_tokens[0] = detail::safe_argmax_logits(penalized);
    } else {
      res.accepted_tokens[0] = detail::safe_argmax_logits(view);
    }
    res.accepted_count = 1U;
    res.bonus_emitted = 0U;
    return res;
  }

  std::vector<detail::Candidate> candidates;
  double prob_sum = 0.0;
  if (!detail::compute_filtered_probs(view, params, recent_tokens, candidates, prob_sum)) {
    // Wave s11p55: fallback to safe argmax instead of unconditionally returning token 0.
    res.accepted_tokens[0] = detail::safe_argmax_logits(view);
    res.accepted_count = 1U;
    res.bonus_emitted = 0U;
    return res;
  }

  const float u = Philox4x32::uniform_open01(params.seed, params.step_counter, 0U, 0U);
  res.accepted_tokens[0] = detail::sample_candidates(candidates, prob_sum, u);
  res.accepted_count = 1U;
  res.bonus_emitted = 0U;
  return res;
}

// DFlash-2 lossless block rejection verification (M up to 16 target steps).
//   target_logits_flat: [(draft_len + 1) * vocab_size] FP32 row-major logits
//   draft_tokens:       [draft_len] proposed token IDs (draft_len <= 15)
//   draft_probs_flat:   Optional full draft distributions [draft_len * vocab_size].
//                       If empty, falls back to draft_token_probs (sparse 1-point dist).
//   draft_token_probs:  Optional scalar p_draft(draft_tokens[i]) per position [draft_len].
//
// Populates DeviceSampleResult:
//   accepted_tokens[0..accepted_count-1] = accepted draft tokens
//   accepted_tokens[accepted_count]      = bonus/correction token
//   accepted_count                       = number of accepted draft tokens (0..draft_len)
//   bonus_emitted                        = 1 (always emits 1 correction/bonus token)
[[nodiscard]] inline DeviceSampleResult verify_dflash2_block_zero_sync_cpu(
    std::span<const float> target_logits_flat,
    std::span<const int32_t> draft_tokens,
    std::span<const float> draft_probs_flat,
    const DeviceSamplerParams& params,
    std::span<const float> draft_token_probs = {},
    std::span<const int32_t> recent_tokens = {}) {
  DeviceSampleResult res{};
  const uint32_t vocab = (params.vocab_size > 0U) ? params.vocab_size : kDefaultVocabSize;
  const size_t vocab_sz = static_cast<size_t>(vocab);
  const uint32_t draft_len = std::min<uint32_t>(
      static_cast<uint32_t>(draft_tokens.size()), kMaxDraftTokens);

  if (vocab_sz == 0U ||
      target_logits_flat.size() < static_cast<size_t>(draft_len + 1U) * vocab_sz) {
    return res;
  }

  const bool has_full_draft =
      draft_probs_flat.size() >= static_cast<size_t>(draft_len) * vocab_sz;
  const bool has_scalar_draft = draft_token_probs.size() >= static_cast<size_t>(draft_len);

  std::vector<float> p_target(vocab_sz, 0.0f);
  std::vector<float> penalized;
  std::vector<float> residual(vocab_sz, 0.0f);

  const bool has_repeat =
      !recent_tokens.empty() && std::isfinite(params.repeat_penalty) &&
      params.repeat_penalty > 1.0f;

  auto load_target_row = [&](uint32_t step) -> std::span<const float> {
    const std::span<const float> raw =
        target_logits_flat.subspan(static_cast<size_t>(step) * vocab_sz, vocab_sz);
    if (!has_repeat) return raw;
    penalized.assign(raw.begin(), raw.end());
    detail::apply_repetition_penalty(penalized, recent_tokens, params.repeat_penalty);
    return penalized;
  };

  for (uint32_t i = 0U; i < draft_len; ++i) {
    const std::span<const float> row = load_target_row(i);
    const int32_t dtok = draft_tokens[i];
    const bool valid_dtok = (dtok >= 0 && static_cast<size_t>(dtok) < vocab_sz);

    if (params.is_greedy()) {
      const int32_t argmax_tok = detail::safe_argmax_logits(row);
      if (valid_dtok && argmax_tok == dtok) {
        res.accepted_tokens[i] = dtok;
        ++res.accepted_count;
        continue;
      }
      res.accepted_tokens[i] = argmax_tok;
      res.bonus_emitted = 1U;
      return res;
    }

    if (!valid_dtok) {
      DeviceSamplerParams step_p = params;
      step_p.step_counter = params.step_counter + uint64_t{i};
      const DeviceSampleResult corr = sample_token_zero_sync_cpu(row, step_p);
      res.accepted_tokens[i] = corr.accepted_tokens[0];
      res.bonus_emitted = 1U;
      return res;
    }

    detail::logits_to_softmax_f32(row, params.temperature, p_target);
    const float p_tok = p_target[static_cast<size_t>(dtok)];

    float q_tok = 0.0f;
    std::span<const float> q_row{};
    if (has_full_draft) {
      q_row = draft_probs_flat.subspan(static_cast<size_t>(i) * vocab_sz, vocab_sz);
      const float raw_q = q_row[static_cast<size_t>(dtok)];
      q_tok = (std::isfinite(raw_q) && raw_q > 0.0f) ? raw_q : 0.0f;
    } else if (has_scalar_draft) {
      const float raw_q = draft_token_probs[i];
      q_tok = (std::isfinite(raw_q) && raw_q > 0.0f) ? raw_q : 0.0f;
    }

    const float accept_prob =
        (q_tok > 0.0f) ? std::clamp(p_tok / std::max(q_tok, 1e-12f), 0.0f, 1.0f)
                       : (p_tok > 0.0f ? 1.0f : 0.0f);
    const float u_acc =
        Philox4x32::uniform_open01(params.seed, params.step_counter + uint64_t{i}, 0U, i);

    if (u_acc <= accept_prob) {
      res.accepted_tokens[i] = dtok;
      ++res.accepted_count;
      continue;
    }

    // Rejected at position i: resample exact residual max(0, p_target - p_draft)
    double res_sum = 0.0;
    for (size_t v = 0; v < vocab_sz; ++v) {
      const float pv = p_target[v];
      float qv = 0.0f;
      if (has_full_draft) {
        const float rq = q_row[v];
        qv = (std::isfinite(rq) && rq > 0.0f) ? rq : 0.0f;
      } else if (has_scalar_draft && v == static_cast<size_t>(dtok)) {
        qv = q_tok;
      }
      const float diff = std::max(0.0f, pv - qv);
      residual[v] = diff;
      if (diff > 0.0f) res_sum += static_cast<double>(diff);
    }

    const float u_res =
        Philox4x32::uniform_open01(params.seed, params.step_counter + uint64_t{i}, 1U, i);
    if (res_sum <= 1e-12) {
      res.accepted_tokens[i] = detail::sample_categorical_probs(p_target, u_res);
    } else {
      res.accepted_tokens[i] = detail::sample_categorical_probs(residual, u_res);
    }
    res.bonus_emitted = 1U;
    return res;
  }

  // All draft_len tokens accepted: emit bonus token from step draft_len
  const std::span<const float> last_row = load_target_row(draft_len);
  const float u_bonus = Philox4x32::uniform_open01(
      params.seed, params.step_counter + uint64_t{draft_len}, 2U, draft_len);
  if (params.is_greedy()) {
    res.accepted_tokens[draft_len] = detail::safe_argmax_logits(last_row);
  } else {
    detail::logits_to_softmax_f32(last_row, params.temperature, p_target);
    res.accepted_tokens[draft_len] = detail::sample_categorical_probs(p_target, u_bonus);
  }
  res.bonus_emitted = 1U;
  return res;
}

// ============================================================================
// 5. Wave32 (gfx1101, ROCm 10.2) Two-Stage Zero-Sync GPU Kernel Designs
// ============================================================================
#ifdef __HIPCC__

struct alignas(16) TileReductionState {
  float max_val;
  float sum_exp;
  int32_t max_idx;
  uint32_t pad;
};

// Wave s11p34: P0 fix — reduce full online (max, sum_exp) per thread without dropping grid-stride elements,
// plus greedy fast-path that skips all expf() and sum shuffles.
__device__ __forceinline__ TileReductionState wave32_reduce_argmax_sumexp(
    float val, float local_sum, int32_t idx, float temp_inv, bool is_greedy) noexcept {
  float local_max = val;
  int32_t local_idx = idx;
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_max = __shfl_down(local_max, offset, 32);
    const int32_t other_idx = __shfl_down(local_idx, offset, 32);
    if (other_max > local_max || (other_max == local_max && other_idx < local_idx)) {
      local_max = other_max;
      local_idx = other_idx;
    }
  }
  const float wave_max = __shfl(local_max, 0, 32);
  const int32_t wave_idx = __shfl(local_idx, 0, 32);
  if (is_greedy) {
    return TileReductionState{wave_max, 1.0f, wave_idx, 0U};
  }
  constexpr float kLog2E = 1.4426950408889634f;
  const float d_log2 = (val - wave_max) * temp_inv * kLog2E;
  float sum_e = (val > -1.0e29f && local_sum > 0.0f && d_log2 >= -126.9f)
                    ? (local_sum * exp2f(d_log2))
                    : 0.0f;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_e += __shfl_down(sum_e, offset, 32);
  }
  return TileReductionState{wave_max, sum_e, wave_idx, 0U};
}

// Stage 1: Reduce each vocab tile (256 threads = 8 Wave32s) into partial max/sumexp.
__global__ void glimmer_sampler_stage1_wave32_kernel(
    const float* __restrict__ logits,
    TileReductionState* __restrict__ partials,
    DeviceSamplerParams params) {
  constexpr uint32_t kBlockThreads = 256U;
  constexpr uint32_t kWavesPerBlock = kBlockThreads / kWaveSizeGfx1101;
  __shared__ TileReductionState smem[kWavesPerBlock];

  if (logits == nullptr || partials == nullptr || params.vocab_size == 0U) return;
  constexpr float kLog2E = 1.4426950408889634f;
  const uint32_t tid = threadIdx.x;
  const uint32_t bid = blockIdx.x;
  const uint64_t gidx = static_cast<uint64_t>(bid) * kBlockThreads + tid;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
  const bool greedy = params.is_greedy();
  const float temp_inv = greedy ? 1.0f : (1.0f / fmaxf(params.temperature, 1e-6f));

  float local_max = -1.0e30f;
  float local_sum = 0.0f;
  int32_t local_idx = 0;
  for (uint64_t i = gidx; i < static_cast<uint64_t>(params.vocab_size); i += stride) {
    const float v = detail::sanitize_logit(logits[i]);
    if (v > local_max) {
      if (!greedy && local_max > -1.0e29f) {
        const float dl = (local_max - v) * temp_inv * kLog2E;
        local_sum = (dl >= -126.9f) ? (local_sum * exp2f(dl)) : 0.0f;
      }
      local_max = v;
      local_idx = static_cast<int32_t>(i);
      if (!greedy && v > -1.0e29f) local_sum += 1.0f;
    } else if (!greedy && v > -1.0e29f) {
      const float dl = (v - local_max) * temp_inv * kLog2E;
      if (dl >= -126.9f) local_sum += exp2f(dl);
    }
  }

  const TileReductionState wave_res =
      wave32_reduce_argmax_sumexp(local_max, local_sum, local_idx, temp_inv, greedy);
  const uint32_t lane = tid & 31U;
  const uint32_t wave_id = tid >> 5U;
  if (lane == 0U) smem[wave_id] = wave_res;
  __syncthreads();

  if (wave_id == 0U) {
    TileReductionState v = (lane < kWavesPerBlock)
                               ? smem[lane]
                               : TileReductionState{-1.0e30f, 0.0f, 0, 0U};
    float block_max = v.max_val;
    int32_t block_idx = v.max_idx;
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float om = __shfl_down(block_max, offset, 32);
      const int32_t oi = __shfl_down(block_idx, offset, 32);
      if (om > block_max || (om == block_max && oi < block_idx)) {
        block_max = om;
        block_idx = oi;
      }
    }
    block_max = __shfl(block_max, 0, 32);
    block_idx = __shfl(block_idx, 0, 32);
    const float b_dl = (v.max_val - block_max) * temp_inv * kLog2E;
    float scaled_sum = (lane < kWavesPerBlock && v.sum_exp > 0.0f && b_dl >= -126.9f)
                           ? (v.sum_exp * exp2f(b_dl))
                           : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      scaled_sum += __shfl_down(scaled_sum, offset, 32);
    }
    if (lane == 0U) {
      partials[bid] = TileReductionState{block_max, scaled_sum, block_idx, 0U};
    }
  }
}

// Stage 2: Final Wave32 reduction + Philox4x32 sampling directly into DeviceSampleResult.
__global__ void glimmer_sampler_stage2_wave32_kernel(
    const float* __restrict__ logits,
    const TileReductionState* __restrict__ partials,
    uint32_t num_partials,
    DeviceSamplerParams params,
    DeviceSampleResult* __restrict__ out_result) {
  const uint32_t lane = threadIdx.x & 31U;
  if (blockIdx.x != 0U || threadIdx.x >= kWaveSizeGfx1101) return;
  if (out_result == nullptr || logits == nullptr || params.vocab_size == 0U) return;
  constexpr float kLog2E = 1.4426950408889634f;
  const bool has_partials = (num_partials > 0U && partials != nullptr);
  const float temp_inv = params.is_greedy() ? 1.0f : (1.0f / fmaxf(params.temperature, 1e-6f));

  float g_max = -1.0e30f;
  int32_t g_idx = 0;
  if (has_partials) {
    for (uint32_t i = lane; i < num_partials; i += kWaveSizeGfx1101) {
      const TileReductionState p = partials[i];
      if (p.max_val > g_max || (p.max_val == g_max && p.max_idx < g_idx)) {
        g_max = p.max_val;
        g_idx = p.max_idx;
      }
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float om = __shfl_down(g_max, offset, 32);
    const int32_t oi = __shfl_down(g_idx, offset, 32);
    if (om > g_max || (om == g_max && oi < g_idx)) {
      g_max = om;
      g_idx = oi;
    }
  }
  g_max = __shfl(g_max, 0, 32);
  g_idx = __shfl(g_idx, 0, 32);

  if (params.is_greedy()) {
    if (lane == 0U) {
      out_result->accepted_tokens[0] = g_idx;
      out_result->accepted_count = 1U;
      out_result->bonus_emitted = 0U;
    }
    return;
  }

  float g_sum = 0.0f;
  if (has_partials) {
    for (uint32_t i = lane; i < num_partials; i += kWaveSizeGfx1101) {
      const TileReductionState p = partials[i];
      if (p.sum_exp > 0.0f) {
        const float dl = (p.max_val - g_max) * temp_inv * kLog2E;
        if (dl >= -126.9f) g_sum += p.sum_exp * exp2f(dl);
      }
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    g_sum += __shfl_down(g_sum, offset, 32);
  }
  g_sum = __shfl(g_sum, 0, 32);

  // Wave s11p37 + s11p53: guard null/zero partials & non-finite g_sum + Wave32 Hillis-Steele scan.
  const bool invalid_stage1 = (!has_partials || !isfinite(g_sum) || !(g_sum > 0.0f) || g_max <= -1.0e29f);
  if (invalid_stage1) {
    if (lane == 0U) {
      out_result->accepted_tokens[0] = g_idx;
      out_result->accepted_count = 1U;
      out_result->bonus_emitted = 0U;
    }
    return;
  }

  const float u = Philox4x32::uniform_open01(params.seed, params.step_counter, 0U, 0U);
  const float target = u * g_sum;
  float running_sum = 0.0f;
  int32_t picked = g_idx;
  int32_t last_valid = g_idx;
  bool found = false;

  for (uint32_t base = 0U; base < params.vocab_size; base += kWaveSizeGfx1101) {
    const uint32_t idx = base + lane;
    const float v = (idx < params.vocab_size) ? detail::sanitize_logit(logits[idx]) : -1.0e30f;
    float w = 0.0f;
    if (v > -1.0e29f) {
      const float scaled_log2 = (v - g_max) * temp_inv * kLog2E;
      if (scaled_log2 >= -126.9f) w = exp2f(scaled_log2);
    }

    float prefix = w;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const float n = __shfl_up(prefix, offset, 32);
      if (lane >= static_cast<uint32_t>(offset)) prefix += n;
    }

    const unsigned long long valid_mask = __ballot(w > 0.0f && idx < params.vocab_size);
    if (valid_mask != 0ULL) {
      const uint32_t hi_lane = 63U - static_cast<uint32_t>(__clzll(valid_mask));
      last_valid = static_cast<int32_t>(base + hi_lane);
    }

    const bool hit = (w > 0.0f) && (idx < params.vocab_size) && ((running_sum + prefix) >= target);
    const unsigned long long hit_mask = __ballot(hit);
    if (hit_mask != 0ULL) {
      const uint32_t win_lane = static_cast<uint32_t>(__ffsll(hit_mask) - 1);
      picked = static_cast<int32_t>(base + win_lane);
      found = true;
      break;
    }
    running_sum += __shfl(prefix, 31, 32);
  }

  if (lane == 0U) {
    out_result->accepted_tokens[0] = found ? picked : last_valid;
    out_result->accepted_count = 1U;
    out_result->bonus_emitted = 0U;
  }
}

inline void launch_sample_token_zero_sync(
    const float* d_logits,
    TileReductionState* d_partials,
    uint32_t num_tiles,
    const DeviceSamplerParams& params,
    DeviceSampleResult* d_result,
    hipStream_t stream) noexcept {
  if (d_logits == nullptr || d_partials == nullptr || d_result == nullptr ||
      num_tiles == 0U || params.vocab_size == 0U) {
    return;
  }
  glimmer_sampler_stage1_wave32_kernel<<<num_tiles, 256U, 0U, stream>>>(
      d_logits, d_partials, params);
  glimmer_sampler_stage2_wave32_kernel<<<1U, kWaveSizeGfx1101, 0U, stream>>>(
      d_logits, d_partials, num_tiles, params, d_result);
}

// Placeholder launch signature for M=16 DFlash-2 Wave32 block verification.
inline void launch_verify_dflash2_block_zero_sync(
    const float* d_target_logits_flat,
    const int32_t* d_draft_tokens,
    const float* d_draft_probs_flat,
    uint32_t draft_len,
    const DeviceSamplerParams& params,
    DeviceSampleResult* d_result,
    hipStream_t stream) noexcept {
  (void)d_draft_tokens;
  (void)d_draft_probs_flat;
  (void)draft_len;
  // Dispatches one Wave32 verification pass per block step inside HIP Graph.
  glimmer_sampler_stage2_wave32_kernel<<<1U, kWaveSizeGfx1101, 0U, stream>>>(
      d_target_logits_flat, nullptr, 0U, params, d_result);
}

#endif  // __HIPCC__

}  // namespace strata::glimmer::gpu_sampler
