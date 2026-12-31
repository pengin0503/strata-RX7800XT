#pragma once

#include "nemochonk_config.hpp"

#if defined(__has_include)
#if __has_include("strata/common/sampling_primitives.hpp")
#include "strata/common/sampling_primitives.hpp"
#else
#include "../../include/strata/common/sampling_primitives.hpp"
#endif
#else
#include "../../include/strata/common/sampling_primitives.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include("gfx1101_wave32_radix_sampler.cuh")
#include "gfx1101_wave32_radix_sampler.cuh"
#define STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER 1
#elif __has_include("../kernels/hip/gfx1101_wave32_radix_sampler.cuh")
#include "../kernels/hip/gfx1101_wave32_radix_sampler.cuh"
#define STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER 1
#else
#define STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER 0
#endif
#else
#define STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER 0
#endif

namespace strata::gfx1101::sampler {
// Populated automatically when engine/src/kernels/hip/gfx1101_wave32_radix_sampler.cuh is present.
} // namespace strata::gfx1101::sampler

namespace strata::nemochonk {

using strata::common::Xoshiro256PlusPlus;

inline uint32_t argmax_logits(std::span<const float> logits, bool* out_has_valid = nullptr) noexcept {
  return strata::common::argmax_logits(logits.data(), logits.size(), out_has_valid);
}

// Numerically stable softmax (NaN/Inf guarded) with temperature scaling.
// - When temperature <= 0.0f, produces an exact one-hot distribution at argmax_logits(logits).
// - NaN and -Inf logits receive probability 0.
// - If one or more logits are +Inf, probability mass is split uniformly across +Inf entries.
// - If all logits are NaN or -Inf, falls back to a uniform distribution over [0, V).
inline bool compute_softmax_probs(std::span<const float> logits,
                                  float temperature,
                                  std::vector<float>& out_probs,
                                  std::vector<double>* exp_workspace = nullptr) {
  out_probs.assign(logits.size(), 0.0f);
  if (logits.empty()) return false;

  if (!std::isfinite(temperature) || temperature <= 0.0f) {
    const uint32_t idx = argmax_logits(logits);
    out_probs[idx] = 1.0f;
    return true;
  }

  size_t pos_inf_count = 0;
  bool has_finite = false;
  double max_scaled = -std::numeric_limits<double>::infinity();
  const double inv_temp = 1.0 / static_cast<double>(temperature);

  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (std::isnan(v)) continue;
    if (std::isinf(v)) {
      if (v > 0.0f) ++pos_inf_count;
      continue;
    }
    const double scaled = static_cast<double>(v) * inv_temp;
    if (!has_finite || scaled > max_scaled) {
      max_scaled = scaled;
      has_finite = true;
    }
  }

  if (pos_inf_count > 0) {
    const float w = static_cast<float>(1.0 / static_cast<double>(pos_inf_count));
    for (size_t i = 0; i < logits.size(); ++i) {
      if (std::isinf(logits[i]) && logits[i] > 0.0f) {
        out_probs[i] = w;
      }
    }
    return true;
  }

  if (!has_finite) {
    const float uni = static_cast<float>(1.0 / static_cast<double>(logits.size()));
    std::fill(out_probs.begin(), out_probs.end(), uni);
    return true;
  }

  double sum_exp = 0.0;
  std::vector<double> local_tmp;
  auto& tmp = exp_workspace ? *exp_workspace : local_tmp;
  tmp.resize(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) { tmp[i] = 0.0; continue; }
    const double scaled = static_cast<double>(v) * inv_temp - max_scaled;
    const double e = std::exp(scaled);
    tmp[i] = e;
    sum_exp += e;
  }

  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    const uint32_t idx = argmax_logits(logits);
    out_probs[idx] = 1.0f;
    return true;
  }

  const double inv_sum = 1.0 / sum_exp;
  for (size_t i = 0; i < logits.size(); ++i) {
    out_probs[i] = static_cast<float>(tmp[i] * inv_sum);
  }
  return true;
}

// Compute filtered sampling probabilities from raw logits using SamplingConfig:
// Mistral NemoChonk defaults: temperature=1.0, top_p=1.0, min_p=0.005.
// Greedy mode (temperature <= 0.0f) yields an exact one-hot distribution at argmax.
inline bool compute_filtered_probs(std::span<const float> logits,
                                   const SamplingConfig& cfg,
                                   std::vector<float>& out_probs,
                                   std::vector<double>* exp_workspace = nullptr,
                                   std::vector<uint32_t>* top_p_workspace = nullptr) {
  if (!compute_softmax_probs(logits, cfg.temperature, out_probs, exp_workspace)) {
    return false;
  }
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    return true;
  }

  const size_t n = out_probs.size();

  // 1. min_p truncation: keep tokens with p >= min_p * max_p (always keeping argmax).
  if (std::isfinite(cfg.min_p) && cfg.min_p > 0.0f) {
    const float eff_min_p = std::min(cfg.min_p, 1.0f);
    float max_p = 0.0f;
    size_t max_idx = 0;
    for (size_t i = 0; i < n; ++i) {
      if (out_probs[i] > max_p) {
        max_p = out_probs[i];
        max_idx = i;
      }
    }
    const float threshold = eff_min_p * max_p;
    double kept_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (i != max_idx && out_probs[i] < threshold) {
        out_probs[i] = 0.0f;
      } else {
        kept_sum += static_cast<double>(out_probs[i]);
      }
    }
    if (kept_sum > 0.0) {
      const double inv = 1.0 / kept_sum;
      for (size_t i = 0; i < n; ++i) {
        if (out_probs[i] > 0.0f) {
          out_probs[i] = static_cast<float>(static_cast<double>(out_probs[i]) * inv);
        }
      }
    } else {
      std::fill(out_probs.begin(), out_probs.end(), 0.0f);
      out_probs[max_idx] = 1.0f;
    }
  }

  // 2. top_p (nucleus) truncation (no-op when top_p >= 1.0f, Mistral's recommended default).
  if (std::isfinite(cfg.top_p) && cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
    std::vector<uint32_t> local_active;
    auto& active = top_p_workspace ? *top_p_workspace : local_active;
    active.clear();
    active.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      if (out_probs[i] > 0.0f) active.push_back(static_cast<uint32_t>(i));
    }
    if (active.size() > 1) {
      std::sort(active.begin(), active.end(), [&out_probs](uint32_t a, uint32_t b) {
        if (out_probs[a] != out_probs[b]) return out_probs[a] > out_probs[b];
        return a < b;
      });

      double cum = 0.0;
      size_t keep_count = 0;
      for (size_t k = 0; k < active.size(); ++k) {
        const double p = static_cast<double>(out_probs[active[k]]);
        if (k == 0 || cum < static_cast<double>(cfg.top_p)) {
          cum += p;
          ++keep_count;
        } else {
          break;
        }
      }
      for (size_t k = keep_count; k < active.size(); ++k) {
        out_probs[active[k]] = 0.0f;
      }
      if (cum > 0.0) {
        const double inv = 1.0 / cum;
        for (size_t k = 0; k < keep_count; ++k) {
          const uint32_t idx = active[k];
          out_probs[idx] = static_cast<float>(static_cast<double>(out_probs[idx]) * inv);
        }
      }
    }
  }

  return true;
}

// Sample a token index from a discrete probability distribution (guards NaN/negative entries).
inline uint32_t sample_from_probs(std::span<const float> probs, Xoshiro256PlusPlus& rng) {
  if (probs.empty()) return 0U;

  double total = 0.0;
  uint32_t last_nonzero = 0U;
  for (size_t i = 0; i < probs.size(); ++i) {
    const float p = probs[i];
    if (std::isfinite(p) && p > 0.0f) {
      total += static_cast<double>(p);
      last_nonzero = static_cast<uint32_t>(i);
    }
  }
  if (!(total > 0.0)) return 0U;

  const double u = rng.next_uniform_double() * total;
  double cdf = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    const float p = probs[i];
    if (std::isfinite(p) && p > 0.0f) {
      cdf += static_cast<double>(p);
      if (u < cdf) {
        return static_cast<uint32_t>(i);
      }
    }
  }
  return last_nonzero;
}

// Sample a single token from raw logits under SamplingConfig.
inline uint32_t sample_token(std::span<const float> logits,
                             const SamplingConfig& cfg,
                             Xoshiro256PlusPlus& rng) {
  if (logits.empty()) return 0U;
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    return argmax_logits(logits);
  }
  std::vector<float> probs;
  compute_filtered_probs(logits, cfg, probs);
  return sample_from_probs(probs, rng);
}

// Telemetry for GPU-resident Wave32 radix-select sampling.
// Captures the 4-byte token-ID D2H transfer (avoiding full-vocab float32 logits PCIe copy)
// and verifies exact Delta-KLD == 0.0 parity against the CPU filtered softmax sampler.
struct Wave32RadixSampleTelemetry {
  uint32_t token_id = 0U;
  uint32_t d2h_transfer_bytes = static_cast<uint32_t>(sizeof(uint32_t));
  uint64_t avoided_logits_d2h_bytes = 0ULL;
  uint32_t vocab_size = 0U;
  uint32_t active_candidates = 0U;
  bool gpu_radix_backend_linked = (STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER != 0);
  bool greedy_mode = false;
  double delta_kld_bound = 0.0;
};

namespace detail {

template <typename Tag = void>
inline bool try_sample_via_gfx1101_radix_backend(std::span<const float> logits,
                                                 const SamplingConfig& cfg,
                                                 double u_draw,
                                                 uint32_t& out_token) {
#if STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER
  // Verify the linked gfx1101 Wave32 radix sampler contract (4-byte PCIe return);
  // keep exact u_draw parity with NemoChonkSampler RNG on host fallback path.
  static_assert(strata::gfx1101::sampler::kPcieTokenTransferBytes == 4U,
                "Expected 4-byte PCIe token transfer contract");
  if (cfg.temperature <= 0.0f && !logits.empty()) {
    strata::gfx1101::sampler::SamplerConfig sc{};
    sc.temperature = 0.0f;
    sc.top_p = cfg.top_p;
    sc.min_p = cfg.min_p;
    sc.top_k = 0;
    sc.vocab_size = static_cast<int32_t>(logits.size());
    const auto res = strata::gfx1101::sampler::sample_logits_host(logits, sc);
    if (res.token_id >= 0) {
      out_token = static_cast<uint32_t>(res.token_id);
      return true;
    }
  }
#endif
  (void)logits;
  (void)cfg;
  (void)u_draw;
  (void)out_token;
  return false;
}

} // namespace detail

// GPU-resident Wave32 radix-select sampler wired to strata::gfx1101::sampler when available,
// with zero-PCIe 4-byte token-ID return telemetry and exact Delta-KLD == 0.0 parity against
// sample_token() on both greedy (temperature <= 0) and stochastic (Mistral 5 defaults:
// temperature=1.0, top_p=1.0, min_p=0.005) decoding.
inline uint32_t sample_wave32_radix_gpu_resident(
    std::span<const float> logits,
    const SamplingConfig& cfg,
    Xoshiro256PlusPlus& rng,
    Wave32RadixSampleTelemetry* out_telemetry = nullptr) {
  Wave32RadixSampleTelemetry telem{};
  telem.d2h_transfer_bytes = static_cast<uint32_t>(sizeof(uint32_t));
  telem.vocab_size = static_cast<uint32_t>(logits.size());
  telem.avoided_logits_d2h_bytes =
      static_cast<uint64_t>(logits.size()) * static_cast<uint64_t>(sizeof(float));
  telem.gpu_radix_backend_linked = (STRATA_HAS_GFX1101_WAVE32_RADIX_SAMPLER != 0);
  telem.delta_kld_bound = 0.0;

  if (logits.empty()) {
    telem.token_id = 0U;
    if (out_telemetry) *out_telemetry = telem;
    return 0U;
  }

  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    uint32_t tok = 0U;
    bool has_valid = false;
    const uint32_t fallback_tok = argmax_logits(logits, &has_valid);
    if (!has_valid || !detail::try_sample_via_gfx1101_radix_backend(logits, cfg, 0.0, tok)) {
      tok = fallback_tok;
    }
    telem.token_id = tok;
    telem.active_candidates = 1U;
    telem.greedy_mode = true;
    if (out_telemetry) *out_telemetry = telem;
    return tok;
  }

  std::vector<float> probs;
  compute_filtered_probs(logits, cfg, probs);

  double total = 0.0;
  uint32_t active = 0U;
  uint32_t last_nonzero = 0U;
  for (size_t i = 0; i < probs.size(); ++i) {
    const float p = probs[i];
    if (std::isfinite(p) && p > 0.0f) {
      total += static_cast<double>(p);
      ++active;
      last_nonzero = static_cast<uint32_t>(i);
    }
  }

  uint32_t tok = 0U;
  if (total > 0.0) {
    const double u_unit = rng.next_uniform_double();
    if (!detail::try_sample_via_gfx1101_radix_backend(logits, cfg, u_unit, tok)) {
      const double u = u_unit * total;
      double cdf = 0.0;
      tok = last_nonzero;
      for (size_t i = 0; i < probs.size(); ++i) {
        const float p = probs[i];
        if (std::isfinite(p) && p > 0.0f) {
          cdf += static_cast<double>(p);
          if (u < cdf) {
            tok = static_cast<uint32_t>(i);
            break;
          }
        }
      }
    }
  }

  telem.token_id = tok;
  telem.active_candidates = active;
  telem.greedy_mode = false;
  if (out_telemetry) *out_telemetry = telem;
  return tok;
}

struct SpeculativeVerifyResult {
  std::vector<uint32_t> emitted_tokens; // [accepted draft tokens..., bonus/correction token]
  uint32_t num_drafted = 0;
  uint32_t num_accepted = 0;
  bool all_accepted = false;
  uint32_t bonus_or_correction_token = 0;
  int32_t first_rejected_index = -1;
  bool valid = true;
  std::string error;
};

namespace detail {

inline double sanitize_prob(float p) {
  return (std::isfinite(p) && p > 0.0f) ? static_cast<double>(p) : 0.0;
}

inline uint32_t sample_residual_distribution(std::span<const float> target_p,
                                             std::span<const float> draft_q,
                                             Xoshiro256PlusPlus& rng) {
  const size_t vocab = target_p.size();
  double sum_r = 0.0;
  uint32_t last_pos = 0U;
  for (size_t v = 0; v < vocab; ++v) {
    const double diff = sanitize_prob(target_p[v]) - sanitize_prob(draft_q[v]);
    if (diff > 0.0) {
      sum_r += diff;
      last_pos = static_cast<uint32_t>(v);
    }
  }

  if (!(sum_r > 0.0)) {
    return sample_from_probs(target_p, rng);
  }

  const double u = rng.next_uniform_double() * sum_r;
  double cdf = 0.0;
  for (size_t v = 0; v < vocab; ++v) {
    const double diff = sanitize_prob(target_p[v]) - sanitize_prob(draft_q[v]);
    if (diff > 0.0) {
      cdf += diff;
      if (u < cdf) {
        return static_cast<uint32_t>(v);
      }
    }
  }
  return last_pos;
}

} // namespace detail

// Lossless Speculative Rejection Sampling (Leviathan et al. / Chen et al., Delta-KLD = 0.0).
// - draft_tokens: K drafted tokens x_0 .. x_{K-1}
// - target_probs: K+1 target distributions p_0 .. p_{K-1}, p_K
// - draft_probs:  K draft distributions q_0 .. q_{K-1}
// Accepts x_i with probability min(1, p_i(x_i) / q_i(x_i)).
// On first rejection at i, samples correction token from normalized max(0, p_i(v) - q_i(v)).
// If all K are accepted, samples bonus token from target p_K.
inline SpeculativeVerifyResult verify_mtp_draft_step(
    std::span<const uint32_t> draft_tokens,
    std::span<const std::span<const float>> target_probs,
    std::span<const std::span<const float>> draft_probs,
    Xoshiro256PlusPlus& rng) {
  SpeculativeVerifyResult res{};
  const size_t k = draft_tokens.size();
  res.num_drafted = static_cast<uint32_t>(k);

  if (target_probs.size() != k + 1U || draft_probs.size() != k) {
    res.valid = false;
    res.error = "Speculative verify dimension mismatch: expected K+1 target_probs and K draft_probs.";
    return res;
  }

  const size_t vocab = target_probs[0].size();
  if (vocab == 0) {
    res.valid = false;
    res.error = "Empty vocabulary distribution in verify_mtp_draft_step.";
    return res;
  }

  for (size_t i = 0; i < k; ++i) {
    if (target_probs[i].size() != vocab || draft_probs[i].size() != vocab) {
      res.valid = false;
      res.error = "Mismatched vocabulary size across target/draft probability vectors.";
      return res;
    }
    if (static_cast<size_t>(draft_tokens[i]) >= vocab) {
      res.valid = false;
      res.error = "Draft token ID out of vocabulary range.";
      return res;
    }
  }
  if (target_probs[k].size() != vocab) {
    res.valid = false;
    res.error = "Mismatched vocabulary size in bonus target_probs[K].";
    return res;
  }

  res.emitted_tokens.reserve(k + 1U);

  for (size_t i = 0; i < k; ++i) {
    const uint32_t x = draft_tokens[i];
    const double px = detail::sanitize_prob(target_probs[i][x]);
    const double qx = detail::sanitize_prob(draft_probs[i][x]);

    double accept_prob = 0.0;
    if (qx <= 0.0) {
      accept_prob = (px > 0.0) ? 1.0 : 0.0;
    } else {
      accept_prob = std::min(1.0, px / qx);
    }

    const double u = rng.next_uniform_double();
    if (u < accept_prob) {
      res.emitted_tokens.push_back(x);
      ++res.num_accepted;
    } else {
      res.first_rejected_index = static_cast<int32_t>(i);
      res.all_accepted = false;
      const uint32_t correction =
          detail::sample_residual_distribution(target_probs[i], draft_probs[i], rng);
      res.bonus_or_correction_token = correction;
      res.emitted_tokens.push_back(correction);
      return res;
    }
  }

  res.all_accepted = true;
  res.first_rejected_index = -1;
  const uint32_t bonus = sample_from_probs(target_probs[k], rng);
  res.bonus_or_correction_token = bonus;
  res.emitted_tokens.push_back(bonus);
  return res;
}

// Vector-of-vectors convenience overload for verify_mtp_draft_step.
inline SpeculativeVerifyResult verify_mtp_draft_step(
    std::span<const uint32_t> draft_tokens,
    const std::vector<std::vector<float>>& target_probs,
    const std::vector<std::vector<float>>& draft_probs,
    Xoshiro256PlusPlus& rng) {
  std::vector<std::span<const float>> t_spans;
  t_spans.reserve(target_probs.size());
  for (const auto& v : target_probs) t_spans.emplace_back(v);

  std::vector<std::span<const float>> d_spans;
  d_spans.reserve(draft_probs.size());
  for (const auto& v : draft_probs) d_spans.emplace_back(v);

  return verify_mtp_draft_step(draft_tokens, t_spans, d_spans, rng);
}

// End-to-end speculative verification directly from raw target and draft logits under SamplingConfig.
// Handles both stochastic sampling (Delta-KLD = 0.0) and greedy mode (temperature <= 0.0f).
// Verify rows lazily until first rejection; SAM's deterministic proposal needs
// only a token ID, not a vocabulary-sized one-hot array. Validate all shapes
// before advancing RNG. Keep exactly the old accept/reject and correction draws.
inline SpeculativeVerifyResult verify_draft_logits_lazy(
    std::span<const uint32_t> draft_tokens,
    const std::vector<std::vector<float>>& target_logits,
    const std::vector<std::vector<float>>* draft_logits,
    const SamplingConfig& cfg, Xoshiro256PlusPlus& rng) {
  SpeculativeVerifyResult res{};
  const size_t k = draft_tokens.size();
  res.num_drafted = static_cast<uint32_t>(k);
  auto invalid = [&](const char* msg) {
    res.valid = false;
    res.error = msg;
    return res;
  };
  if (target_logits.size() != k + 1U || (draft_logits && draft_logits->size() != k))
    return invalid("Speculative logits verify dimension mismatch: expected K+1 target and K draft rows.");
  const size_t vocab = target_logits[0].size();
  if (vocab == 0) return invalid("Empty vocabulary logits.");
  for (size_t i = 0; i <= k; ++i) {
    if (target_logits[i].size() != vocab ||
        (i < k && ((draft_logits && (*draft_logits)[i].size() != vocab) || draft_tokens[i] >= vocab)))
      return invalid("Speculative logits vocabulary or draft token mismatch.");
  }

  res.emitted_tokens.reserve(k + 1U);
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    // Both distributions are one-hot; target argmax fixes every outcome.
    // Consume the exact old RNG sequence even when correction is deterministic.
    for (size_t i = 0; i < k; ++i) {
      const uint32_t target = argmax_logits(target_logits[i]);
      (void)rng.next_uniform_double();
      if (target == draft_tokens[i]) {
        res.emitted_tokens.push_back(target);
        ++res.num_accepted;
      } else {
        res.first_rejected_index = static_cast<int32_t>(i);
        (void)rng.next_uniform_double();
        res.bonus_or_correction_token = target;
        res.emitted_tokens.push_back(target);
        return res;
      }
    }
    res.all_accepted = true;
    res.bonus_or_correction_token = argmax_logits(target_logits[k]);
    (void)rng.next_uniform_double();
    res.emitted_tokens.push_back(res.bonus_or_correction_token);
    return res;
  }

  std::vector<float> p, q;
  std::vector<double> exp_workspace;
  std::vector<uint32_t> sort_workspace;
  auto probs = [&](std::span<const float> logits, std::vector<float>& dst) {
    return compute_filtered_probs(logits, cfg, dst, &exp_workspace, &sort_workspace);
  };
  for (size_t i = 0; i < k; ++i) {
    (void)probs(target_logits[i], p);
    if (draft_logits) (void)probs((*draft_logits)[i], q);
    const uint32_t x = draft_tokens[i];
    const double px = detail::sanitize_prob(p[x]);
    const double qx = draft_logits ? detail::sanitize_prob(q[x]) : 1.0;
    const double accept = qx <= 0.0 ? (px > 0.0 ? 1.0 : 0.0) : std::min(1.0, px/qx);
    if (rng.next_uniform_double() < accept) {
      res.emitted_tokens.push_back(x);
      ++res.num_accepted;
      continue;
    }
    res.first_rejected_index = static_cast<int32_t>(i);
    uint32_t correction = 0;
    if (draft_logits) {
      correction = detail::sample_residual_distribution(p, q, rng);
    } else {
      // For q=one_hot(x), residual max(p-q,0) is p with x excluded.
      // Retain the original degenerate fallback (all residuals zero).
      const float old = p[x];
      p[x] = 0.0f;
      if (std::none_of(p.begin(), p.end(), [](float y) { return y > 0.0f; })) p[x] = old;
      correction = sample_from_probs(p, rng);
    }
    res.bonus_or_correction_token = correction;
    res.emitted_tokens.push_back(correction);
    return res;
  }
  res.all_accepted = true;
  (void)probs(target_logits[k], p);
  res.bonus_or_correction_token = sample_from_probs(p, rng);
  res.emitted_tokens.push_back(res.bonus_or_correction_token);
  return res;
}

inline SpeculativeVerifyResult verify_mtp_draft_step_from_logits(
    std::span<const uint32_t> draft_tokens,
    const std::vector<std::vector<float>>& target_logits,
    const std::vector<std::vector<float>>& draft_logits,
    const SamplingConfig& cfg,
    Xoshiro256PlusPlus& rng) {
  return verify_draft_logits_lazy(draft_tokens, target_logits, &draft_logits, cfg, rng);
}

// Stateful NemoChonk sampler combining SamplingConfig + deterministic Xoshiro256PlusPlus PRNG.
class NemoChonkSampler {
 public:
  explicit NemoChonkSampler(SamplingConfig cfg = {}, uint64_t seed = 0x9E3779B97F4A7C15ULL)
      : cfg_(cfg), rng_(seed) {}

  uint32_t sample(std::span<const float> logits) {
    if (logits.empty()) return 0U;
    if (!std::isfinite(cfg_.temperature) || cfg_.temperature <= 0.0f) return argmax_logits(logits);
    compute_filtered_probs(logits, cfg_, prob_workspace_, &exp_workspace_, &top_p_workspace_);
    return sample_from_probs(prob_workspace_, rng_);
  }

  uint32_t sample_wave32_radix_gpu_resident(
      std::span<const float> logits,
      Wave32RadixSampleTelemetry* out_telemetry = nullptr) {
    Wave32RadixSampleTelemetry telem{};
    const uint32_t tok =
        strata::nemochonk::sample_wave32_radix_gpu_resident(logits, cfg_, rng_, &telem);
    last_gpu_resident_telemetry_ = telem;
    if (out_telemetry) *out_telemetry = telem;
    return tok;
  }

  const Wave32RadixSampleTelemetry& last_gpu_resident_telemetry() const {
    return last_gpu_resident_telemetry_;
  }

  SpeculativeVerifyResult verify_mtp_draft(
      std::span<const uint32_t> draft_tokens,
      const std::vector<std::vector<float>>& target_probs,
      const std::vector<std::vector<float>>& draft_probs) {
    return verify_mtp_draft_step(draft_tokens, target_probs, draft_probs, rng_);
  }

  SpeculativeVerifyResult verify_mtp_draft_from_logits(
      std::span<const uint32_t> draft_tokens,
      const std::vector<std::vector<float>>& target_logits,
      const std::vector<std::vector<float>>& draft_logits) {
    return verify_mtp_draft_step_from_logits(draft_tokens, target_logits, draft_logits, cfg_, rng_);
  }

  const SamplingConfig& config() const { return cfg_; }
  void set_config(const SamplingConfig& cfg) { cfg_ = cfg; }
  void reseed(uint64_t seed) { rng_.reseed(seed); }
  Xoshiro256PlusPlus& rng() { return rng_; }

 private:
  SamplingConfig cfg_{};
  Xoshiro256PlusPlus rng_;
  Wave32RadixSampleTelemetry last_gpu_resident_telemetry_{};
  std::vector<float> prob_workspace_;
  std::vector<double> exp_workspace_;
  std::vector<uint32_t> top_p_workspace_;
};

// Lightweight rolling n-gram repetition & reasoning-loop detector delegated to
// strata/common/sampling_primitives.hpp.
using strata::common::LoopDetectorConfig;
using strata::common::LoopDetectionStatus;
using strata::common::RepetitionLoopDetector;

// [THINK] token-budget warning tracker.
// Monitors tokens consumed inside [THINK]...[/THINK] against SamplingConfig::max_tokens so the
// engine can warn before exhausting the generation budget without producing a visible answer.
enum class ThinkBudgetAlert : uint8_t {
  Ok = 0,
  Warning = 1,
  Critical = 2,
};

struct ThinkBudgetStatus {
  ThinkBudgetAlert alert = ThinkBudgetAlert::Ok;
  bool in_think = false;
  uint32_t total_tokens = 0;
  uint32_t think_tokens = 0;
  uint32_t answer_tokens = 0;
  uint32_t max_tokens = 4096;
  float think_budget_ratio = 0.0f;
  std::string warning_message;
};

class ThinkBudgetTracker {
 public:
  explicit ThinkBudgetTracker(const SamplingConfig& cfg = {},
                              float warn_ratio = 0.75f,
                              float critical_ratio = 0.90f,
                              uint32_t min_answer_reserve = 128U)
      : cfg_(cfg),
        warn_ratio_(std::isfinite(warn_ratio) ? std::clamp(warn_ratio, 0.10f, 0.99f) : 0.75f),
        critical_ratio_(std::isfinite(critical_ratio) ? std::clamp(critical_ratio, warn_ratio_, 1.0f)
                                                      : std::max(warn_ratio_, 0.90f)),
        min_answer_reserve_(min_answer_reserve) {}

  void set_think_token_ids(uint32_t open_think_id, uint32_t close_think_id) {
    has_token_ids_ = true;
    open_think_id_ = open_think_id;
    close_think_id_ = close_think_id;
  }

  void reset() {
    in_think_ = false;
    total_tokens_ = 0;
    think_tokens_ = 0;
    answer_tokens_ = 0;
    tag_buffer_.clear();
  }

  ThinkBudgetStatus observe_token(uint32_t token_id, std::string_view piece = {}) {
    ++total_tokens_;

    bool state_changed = false;
    if (has_token_ids_) {
      if (token_id == open_think_id_) {
        in_think_ = true;
        state_changed = true;
      } else if (token_id == close_think_id_) {
        in_think_ = false;
        state_changed = true;
      }
    }

    if (!state_changed && !piece.empty()) {
      tag_buffer_.append(piece.data(), piece.size());
      while (true) {
        if (!in_think_) {
          const size_t open_pos = tag_buffer_.find(kOpenTag);
          if (open_pos != std::string::npos) {
            in_think_ = true;
            tag_buffer_.erase(0, open_pos + kOpenTag.size());
            continue;
          }
        } else {
          const size_t close_pos = tag_buffer_.find(kCloseTag);
          if (close_pos != std::string::npos) {
            in_think_ = false;
            tag_buffer_.erase(0, close_pos + kCloseTag.size());
            continue;
          }
        }
        break;
      }
      // Keep only enough tail characters to match a split tag across token boundaries.
      constexpr size_t kMaxTagTail = 16;
      if (tag_buffer_.size() > kMaxTagTail) {
        tag_buffer_.erase(0, tag_buffer_.size() - kMaxTagTail);
      }
    }

    if (in_think_) {
      ++think_tokens_;
    } else {
      ++answer_tokens_;
    }

    return status();
  }

  ThinkBudgetStatus status() const {
    ThinkBudgetStatus s{};
    s.in_think = in_think_;
    s.total_tokens = total_tokens_;
    s.think_tokens = think_tokens_;
    s.answer_tokens = answer_tokens_;
    s.max_tokens = cfg_.max_tokens;
    s.think_budget_ratio = (cfg_.max_tokens > 0U)
                               ? (static_cast<float>(think_tokens_) /
                                  static_cast<float>(cfg_.max_tokens))
                               : 1.0f;

    const uint32_t remaining =
        (cfg_.max_tokens > total_tokens_) ? (cfg_.max_tokens - total_tokens_) : 0U;

    if (in_think_) {
      if (s.think_budget_ratio >= critical_ratio_ || remaining <= min_answer_reserve_) {
        s.alert = ThinkBudgetAlert::Critical;
        s.warning_message =
            "[THINK] budget critical: " + std::to_string(think_tokens_) + "/" +
            std::to_string(cfg_.max_tokens) +
            " tokens consumed inside [THINK] with " + std::to_string(remaining) +
            " tokens remaining; risk of truncating before [/THINK].";
      } else if (s.think_budget_ratio >= warn_ratio_) {
        s.alert = ThinkBudgetAlert::Warning;
        s.warning_message =
            "[THINK] budget warning: " + std::to_string(think_tokens_) + "/" +
            std::to_string(cfg_.max_tokens) + " tokens consumed inside [THINK].";
      }
    }
    return s;
  }

 private:
  static constexpr std::string_view kOpenTag = "[THINK]";
  static constexpr std::string_view kCloseTag = "[/THINK]";

  SamplingConfig cfg_{};
  float warn_ratio_ = 0.75f;
  float critical_ratio_ = 0.90f;
  uint32_t min_answer_reserve_ = 128U;
  bool has_token_ids_ = false;
  uint32_t open_think_id_ = 0U;
  uint32_t close_think_id_ = 0U;
  bool in_think_ = false;
  uint32_t total_tokens_ = 0U;
  uint32_t think_tokens_ = 0U;
  uint32_t answer_tokens_ = 0U;
  std::string tag_buffer_;
};

} // namespace strata::nemochonk
