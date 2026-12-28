#pragma once
// ============================================================================
// Opt-in Adaptive DFlash-2 Draft Width Controller (B8 <-> B16)
// Gated by STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH=1 (default OFF).
// Pure C++20, zero HIP dependency.
//
// Deadband [3.5, 5.0):
//   - B16 -> B8 when EMA(L) < 3.5 for `hysteresis_steps` consecutive rounds
//   - B8  -> B16 when EMA(L) >= 5.0 for `hysteresis_steps` consecutive rounds
//   - Inside [3.5, 5.0), current width is strictly preserved (zero thrashing).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_DFLASH2_AW_HAS_EXT_WAVE2 1
#else
#define STRATA_DFLASH2_AW_HAS_EXT_WAVE2 0
#endif

namespace strata::glimmer::adaptive_width {

inline constexpr int kWidthSmall = 8;
inline constexpr int kWidthFull = 16;

struct AdaptiveWidthConfig {
  bool enabled = false;
  float ema_alpha = 0.25f;          // Smoothing factor for round accept length L
  float shrink_threshold = 3.5f;    // B16 -> B8 when EMA(L) < shrink_threshold
  float grow_threshold = 5.0f;      // B8  -> B16 when EMA(L) >= grow_threshold
  uint32_t warmup_rounds = 4U;      // Rounds observed before first switch
  uint32_t hysteresis_steps = 2U;   // Consecutive rounds past threshold to switch
  uint32_t min_hold_rounds = 3U;    // Minimum rounds to stay in a width after switch
};

[[nodiscard]] inline bool env_enabled() noexcept {
  static const bool cached = []() noexcept {
    const char* e = std::getenv("STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
  }();
  return cached;
}

[[nodiscard]] constexpr AdaptiveWidthConfig make_default_config(bool enabled = false) noexcept {
  return AdaptiveWidthConfig{.enabled = enabled};
}

class AdaptiveDraftWidthController {
 public:
  explicit AdaptiveDraftWidthController(
      const AdaptiveWidthConfig& cfg = AdaptiveWidthConfig{}) noexcept
      : cfg_(sanitize(cfg)) {}

  [[nodiscard]] bool enabled() const noexcept { return cfg_.enabled; }
  [[nodiscard]] int current_width(int max_block_size = kWidthFull) const noexcept {
    const int safe_max = std::max(0, max_block_size);
    if (!cfg_.enabled || safe_max < kWidthFull) return safe_max;
    return current_width_;
  }
  [[nodiscard]] int current_width_bounded(int max_block_size, uint32_t total_batch_size,
                                          uint32_t chunk_size = 0U, uint32_t kv_page_size = 0U) const noexcept {
    int w = current_width(max_block_size);
#if STRATA_DFLASH2_AW_HAS_EXT_WAVE2
    // Never cap single-request DFlash-2 width (15/16) down to batch schedule (3).
    if (total_batch_size > 1U) {
      w = std::min<int>(w, static_cast<int>(strata::core::ext_wave2::batch_keyed_draft_len(total_batch_size)));
    }
    if (kv_page_size > 0U && chunk_size > 0U) {
      const uint32_t fit = strata::core::ext_wave2::fit_draft_tokens_in_page(chunk_size, kv_page_size);
      if (fit > 0U) w = std::min<int>(w, static_cast<int>(fit));
    }
#else
    (void)total_batch_size; (void)chunk_size; (void)kv_page_size;
#endif
    return w;
  }
  [[nodiscard]] float ema_accept_len() const noexcept { return ema_accept_len_; }
  [[nodiscard]] uint64_t round_count() const noexcept { return rounds_; }
  [[nodiscard]] uint64_t switch_count() const noexcept { return switches_; }

  void reset() noexcept {
    current_width_ = kWidthFull;
    pending_width_ = kWidthFull;
    pending_streak_ = 0U;
    hold_remaining_ = 0U;
    ema_accept_len_ = 0.0f;
    has_sample_ = false;
    rounds_ = 0U;
    switches_ = 0U;
  }

  // Record observed accepted tokens L (including 1 bonus target token) from a verify round.
  // Returns true if the active width switched as a result of this update.
  bool record_round(int accepted_len, int drafted_width) noexcept {
    if (!cfg_.enabled || accepted_len <= 0 || drafted_width <= 0) return false;
    const float sample = std::clamp(static_cast<float>(accepted_len),
                                    1.0f, static_cast<float>(drafted_width));
    if (!has_sample_) {
      ema_accept_len_ = sample;
      has_sample_ = true;
    } else {
      ema_accept_len_ = cfg_.ema_alpha * sample +
                        (1.0f - cfg_.ema_alpha) * ema_accept_len_;
    }
    ++rounds_;

    if (hold_remaining_ > 0U) {
      --hold_remaining_;
      pending_width_ = current_width_;
      pending_streak_ = 0U;
      return false;
    }
    if (rounds_ < cfg_.warmup_rounds) return false;

    int candidate = current_width_;
    if (current_width_ == kWidthFull && ema_accept_len_ < cfg_.shrink_threshold) {
      candidate = kWidthSmall;
    } else if (current_width_ == kWidthSmall && ema_accept_len_ >= cfg_.grow_threshold) {
      candidate = kWidthFull;
    }

    if (candidate == current_width_) {
      pending_width_ = current_width_;
      pending_streak_ = 0U;
      return false;
    }

    if (candidate == pending_width_) {
      ++pending_streak_;
    } else {
      pending_width_ = candidate;
      pending_streak_ = 1U;
    }

    if (pending_streak_ >= cfg_.hysteresis_steps) {
      current_width_ = candidate;
      pending_streak_ = 0U;
      hold_remaining_ = cfg_.min_hold_rounds;
      ++switches_;
      return true;
    }
    return false;
  }

 private:
  [[nodiscard]] static AdaptiveWidthConfig sanitize(AdaptiveWidthConfig c) noexcept {
    if (!std::isfinite(c.ema_alpha)) c.ema_alpha = 0.25f;
    c.ema_alpha = std::clamp(c.ema_alpha, 0.01f, 1.0f);
    if (!std::isfinite(c.shrink_threshold)) c.shrink_threshold = 3.5f;
    c.shrink_threshold = std::clamp(c.shrink_threshold, 1.0f, static_cast<float>(kWidthSmall) - 0.75f);
    if (!std::isfinite(c.grow_threshold)) c.grow_threshold = 5.0f;
    c.grow_threshold = std::clamp(c.grow_threshold, c.shrink_threshold + 0.5f,
                                  static_cast<float>(kWidthSmall) - 0.25f);
    c.hysteresis_steps = std::max<uint32_t>(c.hysteresis_steps, 1U);
    return c;
  }

  AdaptiveWidthConfig cfg_{};
  int current_width_ = kWidthFull;
  int pending_width_ = kWidthFull;
  uint32_t pending_streak_ = 0U;
  uint32_t hold_remaining_ = 0U;
  float ema_accept_len_ = 0.0f;
  bool has_sample_ = false;
  uint64_t rounds_ = 0U;
  uint64_t switches_ = 0U;
};

// ============================================================================
// Citri PR #25 Retuned 8-Row vs 16-Row DFlash-2 Verification Cost Model
// Hardware prior scaled from RX 7900 XTX (960 GB/s) to RX 7800 XT (624 GB/s):
//   bw_ratio = 960.0 / 624.0 = 1.5384615x
// Strictly distribution-preserving (dKLD = 0) when paired with exact rejection
// or tree-follow verification.
// ============================================================================
struct VerifyWidthCostConfig {
  float draft_ms = 5.4615f;
  float rest_ms = 1.5385f;
  float rest_tokens = 4.1f;
  uint32_t swa_window = 2048U;
  float v8_base_ms = 30.4154f;
  float v8_full_ms = 39.0769e-6f;
  float v8_slide_ms = 246.1538e-6f;
  float v16_base_ms = 30.7231f;
  float v16_full_ms = 82.7692e-6f;
  float v16_slide_ms = 453.8462e-6f;
  float trust_scale[2] = {0.475f, 0.343f};
  float trust_power[2] = {0.695f, 0.642f};
  float init_pace_tokens = 3.0f;
  float init_pace_ms = 30.7692f;
};

[[nodiscard]] constexpr float verify_ms(
    uint32_t pos, bool wide, const VerifyWidthCostConfig& c = VerifyWidthCostConfig{}) noexcept {
  const double p = static_cast<double>(pos);
  const double s = static_cast<double>(pos < c.swa_window ? pos : c.swa_window);
  const double ms = wide
      ? (static_cast<double>(c.v16_base_ms) + static_cast<double>(c.v16_full_ms) * p + static_cast<double>(c.v16_slide_ms) * s)
      : (static_cast<double>(c.v8_base_ms)  + static_cast<double>(c.v8_full_ms)  * p + static_cast<double>(c.v8_slide_ms)  * s);
  return static_cast<float>(ms);
}

[[nodiscard]] inline float trusted_prob(
    float p, uint32_t depth, const VerifyWidthCostConfig& c = VerifyWidthCostConfig{}) noexcept {
  if (!std::isfinite(p) || p <= 0.0f) return 0.0f;
  if (p >= 1.0f) return 1.0f;
  constexpr float kEps = 1.0e-6f;
  const float pc = std::clamp(p, kEps, 1.0f - kEps);
  const std::size_t idx = (depth == 0U) ? 0U : 1U;
  const float odds_in = pc / (1.0f - pc);
  const float odds = c.trust_scale[idx] * std::pow(odds_in, c.trust_power[idx]);
  if (!std::isfinite(odds) || odds <= 0.0f) return (odds > 0.0f) ? 1.0f : 0.0f;
  return odds / (1.0f + odds);
}

struct VerifyWidthDecision {
  int width = kWidthSmall;
  bool run_rest_lattice = false;
  float est_ms = 0.0f;
};

[[nodiscard]] inline VerifyWidthDecision select_verify_width(
    uint32_t pos,
    std::span<const float> extra_node_probs,
    bool top7_is_chain,
    float top7_chain_prob,
    float pace_tok_per_ms,
    const VerifyWidthCostConfig& c = VerifyWidthCostConfig{}) noexcept {
  const float v8 = verify_ms(pos, false, c);
  const float v16 = verify_ms(pos, true, c);
  if (std::isfinite(v16) && std::isfinite(v8) && v16 <= v8) {
    return VerifyWidthDecision{kWidthFull, false, c.draft_ms + v16};
  }
  const float extra = (std::isfinite(v16) && std::isfinite(v8)) ? (v16 - v8) : 0.0f;
  const float fallback_pace =
      (std::isfinite(c.init_pace_ms) && c.init_pace_ms > 0.0f &&
       std::isfinite(c.init_pace_tokens) && c.init_pace_tokens > 0.0f)
          ? (c.init_pace_tokens / c.init_pace_ms)
          : 0.1f;
  const float pace = (std::isfinite(pace_tok_per_ms) && pace_tok_per_ms > 0.0f)
                         ? pace_tok_per_ms
                         : fallback_pace;

  float branch_sum = 0.0f;
  for (float prob : extra_node_probs) {
    if (std::isfinite(prob) && prob > 0.0f) {
      branch_sum += (prob > 1.0f ? 1.0f : prob);
    }
  }
  const float chain_p = (std::isfinite(top7_chain_prob) && top7_chain_prob > 0.0f)
                            ? (top7_chain_prob > 1.0f ? 1.0f : top7_chain_prob)
                            : 0.0f;
  const float branches = branch_sum - extra * pace;
  const float deeper = top7_is_chain
                           ? (chain_p * c.rest_tokens - (extra + c.rest_ms) * pace)
                           : 0.0f;

  if (deeper > 0.0f && deeper > branches) {
    return VerifyWidthDecision{kWidthFull, true, c.draft_ms + v16 + c.rest_ms};
  }
  if (branches > 0.0f) {
    return VerifyWidthDecision{kWidthFull, false, c.draft_ms + v16};
  }
  return VerifyWidthDecision{kWidthSmall, false, c.draft_ms + v8};
}

}  // namespace strata::glimmer::adaptive_width
