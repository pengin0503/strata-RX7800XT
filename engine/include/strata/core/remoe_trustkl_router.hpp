#pragma once
#ifndef STRATA_CORE_REMOE_TRUSTKL_ROUTER_HPP
#define STRATA_CORE_REMOE_TRUSTKL_ROUTER_HPP

// Wave O Package O2: ReMoE Trust-KL Router Adaptation & Temporal Locality Booster
// Target repo path: engine/include/strata/core/remoe_trustkl_router.hpp
// Target workload:  Qwen4-35B-A3B (40 layers x 128 experts, Top-8)
// Target hardware:  AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Ryzen 7 9700X
//
// Safety invariants:
//   1. Strictly opt-in, default OFF via env var STRATA_REMOE_TRUSTKL_ROUTER (only "1" enables).
//   2. Zero inference VRAM overhead (0 MiB extra VRAM; in-place router logit perturbation).
//   3. Strict Fixed-Baseline Trust-KL Controller:
//        - Gold target : Delta-KLD <= 0.001 (GoldAutoAccept)
//        - Silver cap  : Delta-KLD <= 0.005 (SilverAcceptable)
//        - Hard reject : Delta-KLD >  0.005 (Reject -> automatic backoff to 0.0)

#include "strata/common/moe_hotset_and_trustkl.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strata {
namespace core {

inline constexpr const char* kRemoeTrustKlEnvVar = "STRATA_REMOE_TRUSTKL_ROUTER";
inline constexpr double kRemoeGoldKldCap = 0.001;
inline constexpr double kRemoeSilverKldCap = strata::common::TrustKlDynamicPruner::kDefaultKldCap;
inline constexpr double kRemoeHardRejectKld = strata::common::TrustKlDynamicPruner::kDefaultKldCap;

enum class TrustKlTier : uint8_t {
  Disabled = 0,
  GoldAutoAccept = 1,
  SilverAcceptable = 2,
  Reject = 3
};

inline const char* trust_kl_tier_name(TrustKlTier tier) noexcept {
  switch (tier) {
    case TrustKlTier::Disabled: return "Disabled";
    case TrustKlTier::GoldAutoAccept: return "GoldAutoAccept";
    case TrustKlTier::SilverAcceptable: return "SilverAcceptable";
    case TrustKlTier::Reject: return "Reject";
  }
  return "Unknown";
}

inline TrustKlTier classify_kld_tier(double delta_kld) noexcept {
  if (!std::isfinite(delta_kld)) return TrustKlTier::Reject;
  if (delta_kld <= kRemoeGoldKldCap) return TrustKlTier::GoldAutoAccept;
  if (delta_kld <= kRemoeSilverKldCap) return TrustKlTier::SilverAcceptable;
  return TrustKlTier::Reject;
}

// Strictly opt-in gate: only exact "1" enables (delegated to strata::common).
inline bool is_remoe_trustkl_enabled_from_env() noexcept {
  return strata::common::moe_env_flag_enabled(kRemoeTrustKlEnvVar);
}

struct RemoeTrustKlConfig {
  bool enabled = false;
  TrustKlTier target_tier = TrustKlTier::GoldAutoAccept;
  float raw_alpha_reuse = 0.18f;
  double lambda_kl = 1.0;
  double lambda_adapt_rate = 0.35;
  double kld_cap = kRemoeGoldKldCap;
  double safety_margin = 0.98;
  bool allow_damping = true;
  int max_bisect_iters = 24;

  static constexpr double extra_vram_mib() noexcept { return 0.0; }

  double effective_kld_cap() const noexcept {
    if (target_tier != TrustKlTier::GoldAutoAccept &&
        target_tier != TrustKlTier::SilverAcceptable) {
      return 0.0;
    }
    if (!std::isfinite(kld_cap) || kld_cap <= 0.0) return 0.0;
    const double tier_cap = (target_tier == TrustKlTier::GoldAutoAccept)
                                ? kRemoeGoldKldCap
                                : kRemoeSilverKldCap;
    return std::max(0.0, std::min({kld_cap, tier_cap, kRemoeHardRejectKld}));
  }

  static RemoeTrustKlConfig disabled() noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = false;
    cfg.target_tier = TrustKlTier::Disabled;
    cfg.raw_alpha_reuse = 0.0f;
    cfg.kld_cap = 0.0;
    return cfg;
  }

  static RemoeTrustKlConfig gold_preset(bool enable = true) noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = enable;
    cfg.target_tier = TrustKlTier::GoldAutoAccept;
    cfg.raw_alpha_reuse = 0.16f;
    cfg.kld_cap = kRemoeGoldKldCap;
    return cfg;
  }

  static RemoeTrustKlConfig silver_preset(bool enable = true) noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = enable;
    cfg.target_tier = TrustKlTier::SilverAcceptable;
    cfg.raw_alpha_reuse = 0.38f;
    cfg.kld_cap = kRemoeSilverKldCap;
    return cfg;
  }

  static RemoeTrustKlConfig from_env(TrustKlTier tier = TrustKlTier::GoldAutoAccept) noexcept {
    if (!is_remoe_trustkl_enabled_from_env()) return disabled();
    return (tier == TrustKlTier::SilverAcceptable) ? silver_preset(true) : gold_preset(true);
  }
};

struct RouterStepResult {
  double delta_kld_vs_fixed_baseline = 0.0;
  float applied_alpha = 0.0f;
  double current_lambda_kl = 1.0;
  TrustKlTier observed_tier = TrustKlTier::Disabled;
  bool damped = false;
  bool rejected_and_backed_off = false;
  bool topk_changed = false;
};

inline bool has_non_finite_logits(const float* logits, std::size_t n) noexcept {
  if (logits == nullptr) return n > 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(logits[i])) return true;
  }
  return false;
}

inline void compute_log_softmax(const float* logits, std::size_t n, std::vector<double>& log_probs) {
  log_probs.resize(n);
  if (n == 0 || logits == nullptr) return;
  double max_val = static_cast<double>(logits[0]);
  for (std::size_t i = 1; i < n; ++i) {
    max_val = std::max(max_val, static_cast<double>(logits[i]));
  }
  double sum_exp = 0.0;
  if (std::isfinite(max_val)) {
    for (std::size_t i = 0; i < n; ++i) {
      sum_exp += std::exp(static_cast<double>(logits[i]) - max_val);
    }
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    std::fill(log_probs.begin(), log_probs.end(), -std::log(static_cast<double>(n)));
    return;
  }
  const double log_z = max_val + std::log(sum_exp);
  for (std::size_t i = 0; i < n; ++i) {
    log_probs[i] = static_cast<double>(logits[i]) - log_z;
  }
}

inline double compute_exact_router_kld(const float* baseline_logits,
                                       const float* modified_logits,
                                       std::size_t num_experts) {
  if (num_experts == 0 || baseline_logits == nullptr || modified_logits == nullptr) return 0.0;
  if (has_non_finite_logits(baseline_logits, num_experts) ||
      has_non_finite_logits(modified_logits, num_experts)) {
    return std::numeric_limits<double>::infinity();
  }
  std::vector<double> log_p;
  std::vector<double> log_q;
  compute_log_softmax(baseline_logits, num_experts, log_p);
  compute_log_softmax(modified_logits, num_experts, log_q);
  double kld = 0.0;
  for (std::size_t i = 0; i < num_experts; ++i) {
    kld += std::exp(log_p[i]) * (log_p[i] - log_q[i]);
  }
  return std::isfinite(kld) ? std::max(0.0, kld) : std::numeric_limits<double>::infinity();
}

namespace detail {

inline double kld_from_phot_alpha(double p_hot, double alpha) noexcept {
  if (!std::isfinite(alpha) || !std::isfinite(p_hot)) return std::numeric_limits<double>::infinity();
  if (alpha <= 0.0 || p_hot <= 0.0 || p_hot >= 1.0) return 0.0;
  const double log_term = alpha + std::log(p_hot + (1.0 - p_hot) * std::exp(-alpha));
  return std::max(0.0, log_term - alpha * p_hot);
}

inline double sanitize_lambda_kl(double v) noexcept {
  return (std::isfinite(v) && v >= 0.0) ? v : 1.0;
}

}  // namespace detail

inline double compute_exact_kld_for_alpha(const std::vector<double>& base_probs,
                                          const uint8_t* is_recent_or_vram_hot,
                                          std::size_t num_experts,
                                          double alpha) noexcept {
  if (!std::isfinite(alpha)) return std::numeric_limits<double>::infinity();
  if (alpha <= 0.0 || num_experts == 0 || is_recent_or_vram_hot == nullptr ||
      base_probs.size() < num_experts) {
    return 0.0;
  }
  double p_hot = 0.0;
  for (std::size_t e = 0; e < num_experts; ++e) {
    if (is_recent_or_vram_hot[e] != 0) p_hot += base_probs[e];
  }
  return detail::kld_from_phot_alpha(std::clamp(p_hot, 0.0, 1.0), alpha);
}

inline void select_topk_experts(const float* logits,
                                std::size_t num_experts,
                                std::size_t top_k,
                                std::vector<uint16_t>& out_indices) {
  if (logits == nullptr || num_experts == 0 || top_k == 0) {
    out_indices.clear();
    return;
  }
  const std::size_t capped_n =
      std::min<std::size_t>(num_experts, std::numeric_limits<uint16_t>::max());
  out_indices.resize(capped_n);
  for (std::size_t i = 0; i < capped_n; ++i) {
    out_indices[i] = static_cast<uint16_t>(i);
  }
  const std::size_t k = std::min(top_k, capped_n);
  std::partial_sort(out_indices.begin(),
                    out_indices.begin() + static_cast<std::ptrdiff_t>(k),
                    out_indices.end(),
                    [logits](uint16_t a, uint16_t b) noexcept {
                      const float la = logits[a];
                      const float lb = logits[b];
                      const bool na = std::isnan(la);
                      const bool nb = std::isnan(lb);
                      if (na != nb) return !na;
                      if (na) return a < b;
                      return (la != lb) ? (la > lb) : (a < b);
                    });
  out_indices.resize(k);
}

class RemoeTrustKlRouter {
 public:
  explicit RemoeTrustKlRouter(const RemoeTrustKlConfig& config = RemoeTrustKlConfig::from_env())
      : config_(config), lambda_kl_(detail::sanitize_lambda_kl(config.lambda_kl)) {}

  const RemoeTrustKlConfig& config() const noexcept { return config_; }
  bool is_enabled() const noexcept {
    return config_.enabled && config_.target_tier != TrustKlTier::Disabled &&
           config_.effective_kld_cap() > 0.0;
  }
  static constexpr double extra_vram_mib() noexcept { return 0.0; }

  double cumulative_mean_kld() const noexcept {
    return (total_steps_ == 0) ? 0.0 : (cumulative_kld_sum_ / static_cast<double>(total_steps_));
  }
  double max_observed_kld() const noexcept { return max_observed_kld_; }
  double current_lambda_kl() const noexcept { return lambda_kl_; }
  std::uint64_t total_steps() const noexcept { return total_steps_; }
  std::uint64_t damped_steps() const noexcept { return damped_steps_; }
  std::uint64_t rejected_backoff_steps() const noexcept { return rejected_backoff_steps_; }

  void reset_stats() noexcept {
    lambda_kl_ = detail::sanitize_lambda_kl(config_.lambda_kl);
    cumulative_kld_sum_ = 0.0;
    max_observed_kld_ = 0.0;
    total_steps_ = 0;
    damped_steps_ = 0;
    rejected_backoff_steps_ = 0;
  }

  RouterStepResult apply_in_place(float* logits,
                                  std::size_t num_experts,
                                  const uint8_t* is_recent_or_vram_hot,
                                  std::size_t top_k = 8) {
    RouterStepResult res;
    res.current_lambda_kl = lambda_kl_;

    if (!is_enabled() || logits == nullptr || is_recent_or_vram_hot == nullptr ||
        num_experts == 0 || !std::isfinite(config_.raw_alpha_reuse) ||
        config_.raw_alpha_reuse <= 0.0f) {
      res.observed_tier = TrustKlTier::Disabled;
      ++total_steps_;
      return res;
    }

    if (has_non_finite_logits(logits, num_experts)) {
      res.damped = true;
      res.rejected_and_backed_off = true;
      res.observed_tier = TrustKlTier::GoldAutoAccept;
      ++damped_steps_;
      ++rejected_backoff_steps_;
      ++total_steps_;
      return res;
    }

    lambda_kl_ = detail::sanitize_lambda_kl(lambda_kl_);

    baseline_logits_.assign(logits, logits + num_experts);
    compute_log_softmax(baseline_logits_.data(), num_experts, base_log_probs_);
    base_probs_.resize(num_experts);
    double p_hot = 0.0;
    for (std::size_t e = 0; e < num_experts; ++e) {
      const double p = std::exp(base_log_probs_[e]);
      base_probs_[e] = p;
      if (is_recent_or_vram_hot[e] != 0) p_hot += p;
    }
    p_hot = std::clamp(p_hot, 0.0, 1.0);

    const double hard_cap = (std::min)(config_.effective_kld_cap(), kRemoeHardRejectKld);
    const double margin = std::isfinite(config_.safety_margin) ? std::clamp(config_.safety_margin, 0.5, 1.0) : 0.98;
    const double target_cap = hard_cap * margin;

    double alpha = static_cast<double>(config_.raw_alpha_reuse);
    if (lambda_kl_ > 1.0) {
      alpha /= std::sqrt(lambda_kl_);
    }

    const double est_kld = detail::kld_from_phot_alpha(p_hot, alpha);
    const int bisect_iters = std::clamp(config_.max_bisect_iters, 1, 64);
    const double adapt_rate =
        (std::isfinite(config_.lambda_adapt_rate) && config_.lambda_adapt_rate >= 0.0)
            ? std::min(config_.lambda_adapt_rate, 10.0)
            : 0.35;

    if (config_.allow_damping && est_kld > target_cap) {
      res.damped = true;
      double lo = 0.0;
      double hi = alpha;
      for (int iter = 0; iter < bisect_iters; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (detail::kld_from_phot_alpha(p_hot, mid) <= target_cap) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      alpha = lo;
      const double ratio = (target_cap > 0.0) ? std::min(10.0, est_kld / target_cap) : 10.0;
      lambda_kl_ = std::min(64.0, lambda_kl_ * (1.0 + adapt_rate * (ratio - 1.0)));
    } else {
      const double base_lambda = detail::sanitize_lambda_kl(config_.lambda_kl);
      if (lambda_kl_ > base_lambda) {
        lambda_kl_ = (std::max)(base_lambda, lambda_kl_ * 0.96);
      }
    }

    const float applied_alpha_f = static_cast<float>(alpha);
    for (std::size_t e = 0; e < num_experts; ++e) {
      if (is_recent_or_vram_hot[e] != 0) {
        logits[e] = baseline_logits_[e] + applied_alpha_f;
      }
    }

    double exact_kld = compute_kld_against_cached_baseline(logits, num_experts);
    if (!std::isfinite(exact_kld) || exact_kld > hard_cap || exact_kld > kRemoeHardRejectKld) {
      std::copy(baseline_logits_.begin(), baseline_logits_.end(), logits);
      exact_kld = 0.0;
      res.applied_alpha = 0.0f;
      res.rejected_and_backed_off = true;
      res.damped = true;
      ++rejected_backoff_steps_;
    } else {
      res.applied_alpha = applied_alpha_f;
    }

    if (res.damped) ++damped_steps_;

    if (res.applied_alpha > 0.0f) {
      select_topk_experts(baseline_logits_.data(), num_experts, top_k, baseline_topk_);
      select_topk_experts(logits, num_experts, top_k, modified_topk_);
      std::sort(baseline_topk_.begin(), baseline_topk_.end());
      std::sort(modified_topk_.begin(), modified_topk_.end());
      res.topk_changed = (baseline_topk_ != modified_topk_);
    } else {
      res.topk_changed = false;
    }

    res.delta_kld_vs_fixed_baseline = exact_kld;
    res.current_lambda_kl = lambda_kl_;
    res.observed_tier = classify_kld_tier(exact_kld);

    cumulative_kld_sum_ += exact_kld;
    max_observed_kld_ = std::max(max_observed_kld_, exact_kld);
    ++total_steps_;
    return res;
  }

 private:
  double compute_kld_against_cached_baseline(const float* modified_logits, std::size_t num_experts) {
    if (has_non_finite_logits(modified_logits, num_experts)) {
      return std::numeric_limits<double>::infinity();
    }
    compute_log_softmax(modified_logits, num_experts, mod_log_probs_);
    double kld = 0.0;
    for (std::size_t i = 0; i < num_experts; ++i) {
      kld += base_probs_[i] * (base_log_probs_[i] - mod_log_probs_[i]);
    }
    return std::isfinite(kld) ? std::max(0.0, kld) : std::numeric_limits<double>::infinity();
  }

  RemoeTrustKlConfig config_;
  double lambda_kl_ = 1.0;
  double cumulative_kld_sum_ = 0.0;
  double max_observed_kld_ = 0.0;
  std::uint64_t total_steps_ = 0;
  std::uint64_t damped_steps_ = 0;
  std::uint64_t rejected_backoff_steps_ = 0;

  std::vector<float> baseline_logits_;
  std::vector<double> base_log_probs_;
  std::vector<double> mod_log_probs_;
  std::vector<double> base_probs_;
  std::vector<uint16_t> baseline_topk_;
  std::vector<uint16_t> modified_topk_;
};

// ============================================================================
// Realistic Qwen4-35B-A3B Simulation on RX 7800 XT (14848 MiB Cap) + 9700X
// ============================================================================

struct Qwen4SimParams {
  std::size_t num_layers = 40;
  std::size_t num_experts = 128;
  std::size_t top_k = 8;
  std::size_t num_tokens = 128;
  double safe_hip_cap_mib = static_cast<double>(strata::common::kWin11WddmVramCapMiB);
  std::size_t vram_hotset_per_layer = 72;
  double base_gpu_compute_ms_per_token = 14.5;
  double unhidden_miss_penalty_ms = 0.145;
  std::uint64_t seed = 20261206ULL;
};

struct Qwen4SimMetrics {
  std::string mode_name;
  TrustKlTier observed_tier = TrustKlTier::Disabled;
  double extra_vram_mib = 0.0;
  double step_expert_reuse_rate_pct = 0.0;
  double reuse_uplift_pp = 0.0;
  double reuse_uplift_rel_pct = 0.0;
  double vram_hit_rate_pct = 0.0;
  double vram_hit_uplift_pp = 0.0;
  double mean_delta_kld = 0.0;
  double max_delta_kld = 0.0;
  double projected_tpot_ms = 0.0;
  double projected_decode_tok_s = 0.0;
  double projected_speedup_x = 1.0;
  std::uint64_t total_router_calls = 0;
  std::uint64_t damped_calls = 0;
  std::uint64_t rejected_backoffs = 0;
};

namespace detail {

class RemoeSplitMix64 {
 public:
  explicit RemoeSplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

  std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  double next_uniform01() noexcept {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  double next_normal() noexcept {
    const double u1 = std::max(1e-12, next_uniform01());
    const double u2 = next_uniform01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }

 private:
  std::uint64_t state_;
};

// Delegated to strata::common::MiraHotStageCache (100% HOT, threshold=1 => pure LRU).
class LayerVramLruCache {
 public:
  LayerVramLruCache(std::size_t num_experts, std::size_t capacity)
      : cache_(1u,
               static_cast<std::uint32_t>(num_experts),
               1.0,
               1u,
               static_cast<std::uint32_t>(std::min(capacity, num_experts))) {
    const std::size_t cap = std::min(capacity, num_experts);
    for (std::size_t i = cap; i > 0; --i) {
      cache_.seed_hot(0u, static_cast<std::uint32_t>(i - 1));
    }
  }

  bool is_resident(std::size_t expert_id) const noexcept {
    if (expert_id >= cache_.n_experts()) return false;
    return cache_.is_resident(0u, static_cast<std::uint32_t>(expert_id));
  }

  bool access(std::size_t expert_id) {
    if (expert_id >= cache_.n_experts()) return false;
    const auto out = cache_.access(0u, static_cast<std::uint32_t>(expert_id));
    return out == strata::common::MiraHotStageCache::AccessOutcome::HitHot ||
           out == strata::common::MiraHotStageCache::AccessOutcome::HitStage ||
           out == strata::common::MiraHotStageCache::AccessOutcome::PromotedToHot;
  }

 private:
  strata::common::MiraHotStageCache cache_;
};

}  // namespace detail

inline Qwen4SimMetrics run_qwen4_remoe_simulation_mode(const Qwen4SimParams& params,
                                                       const RemoeTrustKlConfig& config,
                                                       const std::string& mode_name,
                                                       const Qwen4SimMetrics* baseline_ref = nullptr) {
  detail::RemoeSplitMix64 rng(params.seed);

  if (params.num_experts > 0u &&
      params.num_layers > (std::numeric_limits<std::size_t>::max)() / params.num_experts) {
    return Qwen4SimMetrics{};
  }
  const std::size_t total_le = params.num_layers * params.num_experts;
  std::vector<float> base_prior(total_le, 0.0f);
  std::vector<float> topic_state(total_le, 0.0f);
  std::vector<uint8_t> prev_active(total_le, 0);

  for (std::size_t l = 0; l < params.num_layers; ++l) {
    const std::size_t row = l * params.num_experts;
    for (std::size_t e = 0; e < params.num_experts; ++e) {
      const double rank_bias = -0.35 * std::log(1.0 + static_cast<double>(e) / 16.0);
      base_prior[row + e] = static_cast<float>(rank_bias + 0.12 * rng.next_normal());
      topic_state[row + e] = static_cast<float>(0.45 * rng.next_normal());
    }
  }

  std::vector<detail::LayerVramLruCache> vram_caches;
  vram_caches.reserve(params.num_layers);
  for (std::size_t l = 0; l < params.num_layers; ++l) {
    vram_caches.emplace_back(params.num_experts, params.vram_hotset_per_layer);
  }

  RemoeTrustKlRouter router(config);
  std::vector<float> logits(params.num_experts, 0.0f);
  std::vector<uint8_t> hot_mask(params.num_experts, 0);
  std::vector<uint16_t> selected;

  std::uint64_t total_expert_slots = 0;
  std::uint64_t total_vram_hits = 0;
  std::uint64_t total_reuse_slots = 0;
  std::uint64_t total_reused_experts = 0;

  constexpr float kArRho = 0.72f;
  constexpr float kInnovationStd = 0.42f;
  constexpr float kTokenNoiseStd = 0.34f;

  for (std::size_t t = 0; t < params.num_tokens; ++t) {
    for (std::size_t l = 0; l < params.num_layers; ++l) {
      const std::size_t row = l * params.num_experts;
      for (std::size_t e = 0; e < params.num_experts; ++e) {
        topic_state[row + e] =
            kArRho * topic_state[row + e] + kInnovationStd * static_cast<float>(rng.next_normal());
        logits[e] = base_prior[row + e] + topic_state[row + e] +
                    kTokenNoiseStd * static_cast<float>(rng.next_normal());
        hot_mask[e] = (prev_active[row + e] != 0 || vram_caches[l].is_resident(e)) ? 1 : 0;
      }

      (void)router.apply_in_place(logits.data(), params.num_experts, hot_mask.data(), params.top_k);
      select_topk_experts(logits.data(), params.num_experts, params.top_k, selected);

      if (t > 0) {
        total_reuse_slots += params.top_k;
        for (uint16_t eid : selected) {
          if (prev_active[row + eid] != 0) ++total_reused_experts;
        }
      }

      std::fill_n(prev_active.begin() + static_cast<std::ptrdiff_t>(row), params.num_experts, uint8_t{0});
      for (uint16_t eid : selected) {
        prev_active[row + eid] = 1;
        ++total_expert_slots;
        if (vram_caches[l].access(eid)) ++total_vram_hits;
      }
    }
  }

  Qwen4SimMetrics m;
  m.mode_name = mode_name;
  m.extra_vram_mib = RemoeTrustKlRouter::extra_vram_mib();
  m.mean_delta_kld = router.cumulative_mean_kld();
  m.max_delta_kld = router.max_observed_kld();
  m.observed_tier = router.is_enabled() ? classify_kld_tier(m.max_delta_kld) : TrustKlTier::Disabled;
  m.total_router_calls = router.total_steps();
  m.damped_calls = router.damped_steps();
  m.rejected_backoffs = router.rejected_backoff_steps();
  m.step_expert_reuse_rate_pct =
      (total_reuse_slots > 0)
          ? (100.0 * static_cast<double>(total_reused_experts) / static_cast<double>(total_reuse_slots))
          : 0.0;
  m.vram_hit_rate_pct =
      (total_expert_slots > 0)
          ? (100.0 * static_cast<double>(total_vram_hits) / static_cast<double>(total_expert_slots))
          : 0.0;

  const double misses_per_token =
      (params.num_tokens > 0)
          ? (static_cast<double>(total_expert_slots - total_vram_hits) / static_cast<double>(params.num_tokens))
          : 0.0;
  m.projected_tpot_ms =
      params.base_gpu_compute_ms_per_token + misses_per_token * params.unhidden_miss_penalty_ms;
  m.projected_decode_tok_s = (m.projected_tpot_ms > 0.0) ? (1000.0 / m.projected_tpot_ms) : 0.0;

  if (baseline_ref != nullptr && baseline_ref->projected_decode_tok_s > 0.0) {
    m.reuse_uplift_pp = m.step_expert_reuse_rate_pct - baseline_ref->step_expert_reuse_rate_pct;
    m.reuse_uplift_rel_pct =
        (baseline_ref->step_expert_reuse_rate_pct > 0.0)
            ? (100.0 * m.reuse_uplift_pp / baseline_ref->step_expert_reuse_rate_pct)
            : 0.0;
    m.vram_hit_uplift_pp = m.vram_hit_rate_pct - baseline_ref->vram_hit_rate_pct;
    m.projected_speedup_x = m.projected_decode_tok_s / baseline_ref->projected_decode_tok_s;
  }

  return m;
}

struct Qwen4SimComparison {
  Qwen4SimMetrics baseline;
  Qwen4SimMetrics gold;
  Qwen4SimMetrics silver;
};

inline Qwen4SimComparison run_qwen4_remoe_comparison(
    const Qwen4SimParams& params = Qwen4SimParams{}) {
  Qwen4SimComparison cmp;
  cmp.baseline = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::disabled(), "Baseline (Unmodified)", nullptr);
  cmp.gold = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::gold_preset(true), "ReMoE Trust-KL Gold", &cmp.baseline);
  cmp.silver = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::silver_preset(true), "ReMoE Trust-KL Silver", &cmp.baseline);
  return cmp;
}

}  // namespace core
}  // namespace strata

#endif  // STRATA_CORE_REMOE_TRUSTKL_ROUTER_HPP
