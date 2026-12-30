#pragma once

// Wave s11p52: Online Cost-Model Specter K* for DFlash-2 speculative depth selection.
// Ported from dai8647/RedStrata@73d11bba7632e1348526af00a77b0f8b2e501cae.
// Opt-in (default OFF): zero VRAM overhead, CPU-only online telemetry model.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#if defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif

namespace strata::glimmer::specter_cost {

inline constexpr bool kDefaultEnableSpecterCostModel = false;
inline constexpr int32_t kMaxDraftDepth = 3;
inline constexpr int32_t kMaxVerifyLen = kMaxDraftDepth + 1;  // 4
inline constexpr float kMinTimeMs = 0.5f;
inline constexpr float kSuffixDraftMs = 0.05f;
inline constexpr float kHysteresisRatio = 1.02f;
inline constexpr int32_t kRequiredWinStreak = 2;
inline constexpr int32_t kProbeIntervalSteps = 12;
inline constexpr float kDynamicFloorMin = 0.08f;
inline constexpr float kDynamicFloorMax = 0.55f;

struct SpecterCostModel {
  std::array<float, kMaxDraftDepth> p_cond{0.60f, 0.55f, 0.50f};
  std::array<float, kMaxVerifyLen + 1> t_verify{0.0f, 16.0f, 18.0f, 20.0f, 23.0f};
  std::array<uint32_t, kMaxVerifyLen + 1> obs{0U, 0U, 0U, 0U, 0U};

  float t_draft_tok = 0.55f;
  float ema_hit = 0.70f;
  int32_t k_star = kMaxDraftDepth;
  int32_t steps_since_probe = 0;
  int32_t probe_rr = 0;
  int32_t pending_k = -1;
  int32_t win_streak = 0;
  bool cold_shock = false;

  [[nodiscard]] float expected_accepted(int32_t k) const noexcept {
    const int32_t clamped = std::clamp(k, 0, kMaxDraftDepth);
    float acc = 0.0f;
    float prod = 1.0f;
    for (int32_t d = 0; d < clamped; ++d) {
      const float p = std::clamp(std::isfinite(p_cond[static_cast<size_t>(d)]) ? p_cond[static_cast<size_t>(d)] : 0.0f,
                                 0.0f, 1.0f);
      prod *= p;
      acc += prod;
    }
    return acc;
  }

  [[nodiscard]] float prob_all_accepted(int32_t k) const noexcept {
    const int32_t clamped = std::clamp(k, 0, kMaxDraftDepth);
    float prod = 1.0f;
    for (int32_t d = 0; d < clamped; ++d) {
      const float p = std::clamp(std::isfinite(p_cond[static_cast<size_t>(d)]) ? p_cond[static_cast<size_t>(d)] : 0.0f,
                                 0.0f, 1.0f);
      prod *= p;
    }
    return prod;
  }

  [[nodiscard]] float objective_j(int32_t k, bool suffix_mode = false) const noexcept {
    const int32_t kc = std::clamp(k, 1, kMaxDraftDepth);
    const float e_acc = expected_accepted(kc);
    const float p_all = prob_all_accepted(kc);
    const float t_dr = suffix_mode
                           ? kSuffixDraftMs
                           : (static_cast<float>(kc) + p_all) * std::max(0.0f, t_draft_tok);
    const float tv = std::max(0.0f, t_verify[static_cast<size_t>(kc + 1)]);
    const float denom = std::max(kMinTimeMs, t_dr + tv);
    return (1.0f + e_acc) / denom;
  }

  [[nodiscard]] float dynamic_floor(int32_t depth, float user_floor) const noexcept {
    const float base = std::isfinite(user_floor) ? std::clamp(user_floor, 0.0f, 1.0f) : 0.0f;
    if (depth < 0 || depth >= kMaxDraftDepth) {
      return base;
    }
    const size_t idx_cur = static_cast<size_t>(depth + 1);
    const size_t idx_nxt = static_cast<size_t>(depth + 2);
    if (obs[idx_cur] == 0U || obs[idx_nxt] == 0U) {
      return base;
    }
    const float n_cur = 1.0f + expected_accepted(depth);
    const float p_all = prob_all_accepted(depth);
    const float t_cur = std::max(
        kMinTimeMs, (static_cast<float>(depth) + p_all) * std::max(0.0f, t_draft_tok) + t_verify[idx_cur]);
    const float dt_v = std::max(0.05f, t_verify[idx_nxt] - t_verify[idx_cur]);
    const float raw_dyn = (n_cur * dt_v) / t_cur;
    const float dyn = std::isfinite(raw_dyn) ? std::clamp(raw_dyn, kDynamicFloorMin, kDynamicFloorMax)
                                             : kDynamicFloorMin;
    return std::max(base, dyn);
  }

  [[nodiscard]] int32_t choose_depth(int32_t max_k = kMaxDraftDepth, bool suffix_mode = false) noexcept {
    const int32_t mk = std::clamp(max_k, 1, kMaxDraftDepth);
    // 1. Cold-start warmup sweep: 1 -> 2 -> mk
    for (int32_t k = 1; k <= mk; ++k) {
      if (obs[static_cast<size_t>(k + 1)] == 0U) {
        return k;
      }
    }

    // 2. Evaluate best depth with 2% hysteresis margin over current k_star
    const int32_t cur_k = std::clamp(k_star, 1, mk);
    const float cur_j = objective_j(cur_k, suffix_mode);
    const float threshold_j = cur_j * kHysteresisRatio;
    int32_t best_k = cur_k;
    float best_j = cur_j;
    for (int32_t k = 1; k <= mk; ++k) {
      if (k == cur_k) continue;
      const float jk = objective_j(k, suffix_mode);
      if (jk > threshold_j && jk > best_j) {
        best_j = jk;
        best_k = k;
      }
    }

    if (best_k != cur_k) {
      if (pending_k == best_k) {
        ++win_streak;
      } else {
        pending_k = best_k;
        win_streak = 1;
      }
      if (win_streak >= kRequiredWinStreak) {
        k_star = best_k;
        pending_k = -1;
        win_streak = 0;
      }
    } else {
      pending_k = -1;
      win_streak = 0;
    }

    // 3. Periodic round-robin probe or cold-shock re-probe
    ++steps_since_probe;
    if (mk > 1 && (steps_since_probe >= kProbeIntervalSteps || cold_shock)) {
      steps_since_probe = 0;
      cold_shock = false;
      for (int32_t attempt = 0; attempt < mk; ++attempt) {
        const int32_t cand = (probe_rr % mk) + 1;
        probe_rr = (probe_rr + 1) % mk;
        if (cand != k_star) {
          return cand;
        }
      }
    }
    return std::clamp(k_star, 1, mk);
  }

  void update(int32_t drafted, int32_t accepted, float draft_ms, float verify_ms,
              float cur_hit_rate, bool used_suffix = false, bool flushed_pending = false) noexcept {
    if (drafted <= 0 || drafted > kMaxDraftDepth) return;
    const int32_t vlen = drafted + 1;
    const float hit = std::isfinite(cur_hit_rate) ? std::clamp(cur_hit_rate, 0.0f, 1.0f) : ema_hit;
    const bool sudden_shift = (std::fabs(hit - ema_hit) > 0.10f);
    const bool shock = sudden_shift || (hit < 0.58f);
    if (sudden_shift && steps_since_probe >= kRequiredWinStreak) {
      cold_shock = true;
    }
    ema_hit = 0.85f * ema_hit + 0.15f * hit;

    const float alpha_t = shock ? 0.35f : 0.15f;
    if (std::isfinite(verify_ms) && verify_ms > 0.0f) {
      const size_t vi = static_cast<size_t>(vlen);
      if (obs[vi] == 0U) {
        t_verify[vi] = verify_ms;
      } else {
        t_verify[vi] = (1.0f - alpha_t) * t_verify[vi] + alpha_t * verify_ms;
      }
      ++obs[vi];
    }

    if (!used_suffix && !flushed_pending && std::isfinite(draft_ms) && draft_ms > 0.0f) {
      const float per_tok = draft_ms / static_cast<float>(drafted);
      t_draft_tok = 0.85f * t_draft_tok + 0.15f * per_tok;
    }

    const float alpha_p = shock ? 0.25f : 0.12f;
    const int32_t acc_clamped = std::clamp(accepted, 0, drafted);
    for (int32_t d = 0; d < acc_clamped; ++d) {
      const size_t di = static_cast<size_t>(d);
      p_cond[di] = (1.0f - alpha_p) * p_cond[di] + alpha_p * 1.0f;
    }
    if (acc_clamped < drafted) {
      const size_t di = static_cast<size_t>(acc_clamped);
      p_cond[di] = (1.0f - alpha_p) * p_cond[di];
    }
  }

  // Wave s11p74: CommitCostModel adapter (ms -> us) for tree commit gating.
  [[nodiscard]] ::strata::gfx1101::ext_wave3::CommitCostModel make_commit_cost_model(int32_t k) const noexcept {
    const int32_t kc = std::clamp(k, 1, kMaxDraftDepth);
    const float per_tok_us = (std::max(t_verify[static_cast<size_t>(kc + 1)], kMinTimeMs) /
                              static_cast<float>(kc + 1)) * 1000.0f;
    const float overhead_us = std::max(t_draft_tok, 0.01f) * static_cast<float>(kc) * 1000.0f;
    return ::strata::gfx1101::ext_wave3::CommitCostModel{
        per_tok_us, overhead_us};
  }

  [[nodiscard]] bool worth_committing_tree(uint32_t expected_acc, uint32_t num_candidates, int32_t k = kMaxDraftDepth) const noexcept {
    return make_commit_cost_model(k).worth_committing(expected_acc, num_candidates);
  }
};

}  // namespace strata::glimmer::specter_cost
