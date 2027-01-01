#pragma once

#include "glimmer_config.hpp"

#if defined(__has_include)
#if __has_include("strata/common/sampling_primitives.hpp")
#include "strata/common/sampling_primitives.hpp"
#include "strata/common/adaptive_spec_controller.hpp"
#include "strata/core/spec_kv_cow_rollback.hpp"
#else
#include "../../include/strata/common/sampling_primitives.hpp"
#include "../../include/strata/common/adaptive_spec_controller.hpp"
#include "../../include/strata/core/spec_kv_cow_rollback.hpp"
#endif
#else
#include "../../include/strata/common/sampling_primitives.hpp"
#include "../../include/strata/common/adaptive_spec_controller.hpp"
#include "../../include/strata/core/spec_kv_cow_rollback.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include "../spec/hybrid_ngram_ctrl.hpp"
#include <random>
#include <limits>
#include <span>
#include <vector>

namespace strata::glimmer::dflash2 {

// ============================================================================
// DFlash-2 Block-Diffusion Speculative Decoding Engine for Muse Glimmer 1.5
// - 5-layer companion drafter (bartowski Q4_0 = 1.48 GiB or official Q4_K = 1.88 GiB)
// - Target hidden-state conditioning at layers {1, 13, 25, 37, 49}
// - Post-LoRA & Post-Control-Vector hook contract + adapter_epoch invalidation
// - Directly bridges Strata's common AdaptiveDraftWidthController & core
//   SpecKvCowRollbackManager without modifying engine/include/strata/
// - Parallel M=16 verification hits exact RDNA3 gfx1101 16x16x16 WMMA tiles
// - Lossless rejection sampling (Delta-KLD = 0.0) + Coder/Chat regime switching
// ============================================================================
struct DraftSamplingParams {
  float temperature = 1.0f;
  float top_p = 0.95f;
  uint32_t top_k = 64;
  [[nodiscard]] bool is_greedy() const noexcept { return !std::isfinite(temperature) || temperature <= 1e-6f; }
};

enum class SpecRegime : uint8_t {
  kCoder = 0,  // High acceptance (~36%): targets full M=16 WMMA tile (draft=15)
  kChat = 1,   // Prose/chat (~8-20%): conservative cap (11), initial 7, quick bypass
};

// Post-LoRA & Post-Control-Vector hook contract for DFlash-2 target layers {1, 13, 25, 37, 49}.
// Ensures drafter hidden states reflect active Fable-5.1 Coder LoRA and refusal-direction CV.
struct HookCaptureState {
  static constexpr std::array<uint32_t, 5> kLayers = DFlash2Config::kTargetLayerIds;
  static constexpr uint64_t kHookRingBytesFp16 =
      uint64_t{5U} * DFlash2Config::kBlockSize * GlimmerConfig::kHiddenSize * sizeof(uint16_t);
  uint64_t adapter_epoch = 0;
  uint64_t captured_epoch = 0;
  bool post_lora_applied = false;
  bool post_cv_applied = false;

  [[nodiscard]] bool needs_drafter_kv_flush() const noexcept {
    return adapter_epoch != captured_epoch;
  }

  void bump_adapter_epoch() noexcept { ++adapter_epoch; }

  void acknowledge_flush() noexcept { captured_epoch = adapter_epoch; }
};

static_assert(HookCaptureState::kHookRingBytesFp16 == 1064960ULL);  // 1.02 MiB

[[nodiscard]] constexpr bool should_capture_post_adapters(
    uint32_t layer_idx,
    const HookCaptureState& st) noexcept {
  if (!st.post_lora_applied || !st.post_cv_applied) return false;
  for (uint32_t id : HookCaptureState::kLayers) {
    if (layer_idx == id) return true;
  }
  return false;
}

struct DraftCandidateDist {
  std::array<uint32_t, DFlash2Config::kSelectorTopK> token_ids{};
  std::array<float, DFlash2Config::kSelectorTopK> probs{};
  uint32_t count = 0;

  [[nodiscard]] float prob_of(uint32_t tok) const noexcept {
    const uint32_t lim = std::min<uint32_t>(count, DFlash2Config::kSelectorTopK);
    for (uint32_t i = 0; i < lim; ++i) {
      if (token_ids[i] == tok) {
        const float p = probs[i];
        return (std::isfinite(p) && p > 0.0f) ? p : 0.0f;
      }
    }
    return 0.0f;
  }
};

struct DraftBlock {
  uint32_t anchor_token = 0;
  uint32_t draft_len = 0;  // <= 15
  std::array<uint32_t, DFlash2Config::kMaxDraftTokens> tokens{};
  std::array<DraftCandidateDist, DFlash2Config::kMaxDraftTokens> proposal_dists{};
};

struct VerifyResult {
  uint32_t accepted_count = 0;
  uint32_t bonus_token = 0;
  uint32_t committed_len = 0;
  bool all_accepted = false;
};

namespace detail {

[[nodiscard]] inline uint32_t safe_argmax_probs(std::span<const float> row) noexcept {
  if (row.empty()) return 0U;
  return strata::common::argmax_logits(row.data(), row.size());
}

[[nodiscard]] inline uint32_t sample_categorical_safe(std::span<const float> probs,
                                                      float u01) noexcept {
  if (probs.empty()) return 0U;
  double total = 0.0;
  uint32_t last_pos = 0U;
  for (uint32_t v = 0; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      total += static_cast<double>(p);
      last_pos = v;
    }
  }
  if (total <= 0.0) return safe_argmax_probs(probs);
  double r = static_cast<double>(std::clamp(u01, 0.0f, 1.0f)) * total;
  for (uint32_t v = 0; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      r -= static_cast<double>(p);
      if (r <= 0.0) return v;
    }
  }
  return last_pos;
}

}  // namespace detail

// Exact lossless rejection sampling (Leviathan et al. 2023, Delta-KLD = 0.0).
// Sparse top-16 fast path avoids allocating dense 202048-element vectors per draft step.
[[nodiscard]] inline VerifyResult verify_block_lossless(
    uint32_t base_pos,
    const DraftBlock& draft,
    std::span<const std::span<const float>> target_probs,
    const DraftSamplingParams& params,
    std::mt19937_64& rng) {
  VerifyResult res{};
  const uint32_t eff_draft_len = std::min<uint32_t>(draft.draft_len, DFlash2Config::kMaxDraftTokens);
  // Reject a partial transaction before consuming random draws or producing a
  // synthetic token 0. All verify rows belong to the same target vocabulary.
  const size_t row_count = static_cast<size_t>(eff_draft_len) + 1U;
  if (draft.draft_len != eff_draft_len || target_probs.size() < row_count ||
      base_pos > std::numeric_limits<uint32_t>::max() - row_count ||
      target_probs[0].empty() || target_probs[0].size() > UINT32_MAX) {
    res.committed_len = base_pos;
    return res;
  }
  for (size_t i = 1; i < row_count; ++i) {
    if (target_probs[i].size() != target_probs[0].size()) {
      res.committed_len = base_pos;
      return res;
    }
  }

  std::uniform_real_distribution<float> uni(0.0f, 1.0f);

  for (uint32_t i = 0; i < eff_draft_len; ++i) {
    const auto& p_row = target_probs[i];
    const uint32_t tok = draft.tokens[i];
    if (params.is_greedy() && tok >= p_row.size()) {
      res.bonus_token = detail::safe_argmax_probs(p_row);
      res.committed_len = base_pos + res.accepted_count + 1U;
      return res;
    }

    if (params.is_greedy()) {
      const uint32_t argmax_tok = detail::safe_argmax_probs(p_row);
      if (argmax_tok == tok) {
        ++res.accepted_count;
        continue;
      }
      res.bonus_token = argmax_tok;
      res.committed_len = base_pos + res.accepted_count + 1U;
      return res;
    }

    // Wave s11p33: exact FP64 lossless rejection sampling (never accept q==0 or p==0; strict `<`).
    const double p_tok = (tok < p_row.size() && std::isfinite(p_row[tok]) && p_row[tok] > 0.0f) ? static_cast<double>(p_row[tok]) : 0.0;
    const double q_raw = static_cast<double>(draft.proposal_dists[i].prob_of(tok));
    const double accept_prob = (p_tok > 0.0 && std::isfinite(q_raw) && q_raw > 0.0)
                                   ? std::min(1.0, p_tok / q_raw)
                                   : 0.0;
    const double u_acc = static_cast<double>(uni(rng));
    if (u_acc < accept_prob) {
      ++res.accepted_count;
      continue;
    }

    // Wave s11p34: O(V) single-cursor residual sampling (sort <=16 proposal entries on stack,
    // eliminating O(V * kSelectorTopK) inner scan per rejection).
    struct QEntry { uint32_t tok; double prob; };
    std::array<QEntry, DFlash2Config::kSelectorTopK> q_sorted{};
    uint32_t q_uniq = 0;
    const auto& qd = draft.proposal_dists[i];
    const uint32_t q_lim = std::min<uint32_t>(qd.count, DFlash2Config::kSelectorTopK);
    for (uint32_t j = 0; j < q_lim; ++j) {
      const uint32_t id = qd.token_ids[j];
      auto last = q_sorted.begin() + q_uniq;
      auto at = std::lower_bound(q_sorted.begin(), last, id,
          [](const QEntry& e, uint32_t token) { return e.tok < token; });
      if (at != last && at->tok == id) continue;
      // Keep the first entry even if invalid, exactly as prob_of does.
      const float qp = qd.probs[j];
      std::move_backward(at, last, last + 1);
      *at = QEntry{id, std::isfinite(qp) && qp > 0.0f ? static_cast<double>(qp) : 0.0};
      ++q_uniq;
    }

    double residual_sum = 0.0;
    uint32_t last_pos = 0U;
    uint32_t qc = 0U;
    for (uint32_t v = 0; v < p_row.size(); ++v) {
      while (qc < q_uniq && q_sorted[qc].tok < v) ++qc;
      const double qv = (qc < q_uniq && q_sorted[qc].tok == v) ? q_sorted[qc].prob : 0.0;
      const double pv = (std::isfinite(p_row[v]) && p_row[v] > 0.0f) ? static_cast<double>(p_row[v]) : 0.0;
      const double w = pv - qv;
      if (w > 0.0) {
        residual_sum += w;
        last_pos = v;
      }
    }

    if (!(residual_sum > 0.0) || !std::isfinite(residual_sum)) {
      res.bonus_token = detail::sample_categorical_safe(p_row, uni(rng));
    } else {
      double r = static_cast<double>(uni(rng)) * residual_sum;
      uint32_t picked = last_pos;
      qc = 0U;
      for (uint32_t v = 0; v < p_row.size(); ++v) {
        while (qc < q_uniq && q_sorted[qc].tok < v) ++qc;
        const double qv = (qc < q_uniq && q_sorted[qc].tok == v) ? q_sorted[qc].prob : 0.0;
        const double pv = (std::isfinite(p_row[v]) && p_row[v] > 0.0f) ? static_cast<double>(p_row[v]) : 0.0;
        const double w = pv - qv;
        if (w > 0.0) {
          r -= w;
          if (r < 0.0) {
            picked = v;
            break;
          }
        }
      }
      res.bonus_token = picked;
    }
    res.committed_len = base_pos + res.accepted_count + 1U;
    return res;
  }

  // All draft tokens accepted: sample bonus token from target_probs[eff_draft_len]
  res.all_accepted = true;
  const auto& p_last = target_probs[eff_draft_len];
  if (!p_last.empty()) {
    if (params.is_greedy()) {
      res.bonus_token = detail::safe_argmax_probs(p_last);
    } else {
      res.bonus_token = detail::sample_categorical_safe(p_last, uni(rng));
    }
  }
  res.committed_len = base_pos + res.accepted_count + 1U;
  return res;
}

// ============================================================================
// Adaptive Speculation Controller (Bridges strata::common::AdaptiveDraftWidthController)
// - Preserves DFlash-2 latency ratio (ema_rho_), bypass-cooldown probing,
//   WMMA-aligned ladder (15/11/7/4/0), and Coder vs Chat regime presets.
// ============================================================================
class AdaptiveSpecController {
 public:
  struct Config {
    float ema_alpha = 0.15f;
    float min_speedup_gain = 1.05f;
    uint32_t cooldown_steps = 16;
    uint32_t probe_draft_len = 4;
    uint32_t max_draft_len = DFlash2Config::kMaxDraftTokens;  // 15 (M=16 WMMA tile)
    SpecRegime regime = SpecRegime::kCoder;
  };

  AdaptiveSpecController() : AdaptiveSpecController(Config{}) {}
  explicit AdaptiveSpecController(Config cfg)
      : requested_(sanitize_cfg(cfg)), cfg_(for_regime(requested_,requested_.regime)),
        width_ctrl_(make_common_cfg(cfg_)) { reset_on_adapter_change(); }

  void set_regime(SpecRegime regime) noexcept {
    cfg_ = for_regime(requested_,regime);
    width_ctrl_ = strata::common::AdaptiveDraftWidthController(make_common_cfg(cfg_));
    reset_on_adapter_change();
  }

  void observe(uint32_t drafted, uint32_t accepted,
               double step_ms, double baseline_ar_ms) noexcept {
    if (baseline_ar_ms > 0.0 && step_ms > 0.0 &&
        std::isfinite(step_ms) && std::isfinite(baseline_ar_ms)) {
      const double ratio = std::clamp(step_ms / baseline_ar_ms, 0.05, 64.0);
      const float inst_rho = static_cast<float>(ratio);
      if (std::isfinite(inst_rho)) {
        ema_rho_ = (1.0f - cfg_.ema_alpha) * ema_rho_ + cfg_.ema_alpha * inst_rho;
      }
    }
    if (drafted > 0) {
      const uint32_t clamped_acc = std::min(accepted, drafted);
      const float inst_acc = static_cast<float>(clamped_acc) / static_cast<float>(drafted);
      const float inst_tau = static_cast<float>(clamped_acc) + 1.0f;
      ema_acc_ = (1.0f - cfg_.ema_alpha) * ema_acc_ + cfg_.ema_alpha * inst_acc;
      ema_tau_ = (1.0f - cfg_.ema_alpha) * ema_tau_ + cfg_.ema_alpha * inst_tau;
      constexpr uint32_t kMaxInt = static_cast<uint32_t>(std::numeric_limits<int>::max());
      width_ctrl_.observe(static_cast<int>(std::min(clamped_acc, kMaxInt)),
                          static_cast<int>(std::min(drafted, kMaxInt)));
    }
    if (cooldown_ > 0) {
      hybrid_ctrl_.observe_neural();
      --cooldown_;
    }
  }

  void reset_on_adapter_change() noexcept {
    ema_acc_ = (cfg_.regime == SpecRegime::kCoder) ? 0.25f : 0.18f;
    ema_tau_ = (cfg_.regime == SpecRegime::kCoder) ? 4.0f : 2.5f;
    ema_rho_ = 1.25f;
    cooldown_ = 0;
    bypassed_ = false;
    width_ctrl_.reset();
    hybrid_ctrl_.reset_request();
  }

  [[nodiscard]] uint32_t next_draft_len() noexcept {
    if (bypassed_) {
      if (cooldown_ == 0) {
        bypassed_ = false;
        return cfg_.probe_draft_len;
      }
      return 0;
    }
    const float est_speedup = ema_tau_ / std::max(ema_rho_, 1e-3f);
    if (est_speedup < 1.0f && ema_acc_ < 0.14f) {
      bypassed_ = true;
      cooldown_ = cfg_.cooldown_steps;
      hybrid_ctrl_.begin_shadow_pause(cooldown_);
      return 0;
    }
    if (ema_acc_ >= 0.30f || est_speedup >= cfg_.min_speedup_gain * 1.4f) {
      return cfg_.max_draft_len;
    }
    if (ema_acc_ >= 0.20f) return std::min<uint32_t>(11U, cfg_.max_draft_len);
    if (ema_acc_ >= 0.14f) return std::min<uint32_t>(7U, cfg_.max_draft_len);
    return cfg_.probe_draft_len;
  }

  [[nodiscard]] float ema_acceptance() const noexcept { return ema_acc_; }
  [[nodiscard]] float ema_tau() const noexcept { return ema_tau_; }
  [[nodiscard]] float ema_rho() const noexcept { return ema_rho_; }
  [[nodiscard]] bool is_bypassed() const noexcept { return bypassed_; }
  [[nodiscard]] SpecRegime regime() const noexcept { return cfg_.regime; }
  [[nodiscard]] const strata::common::AdaptiveDraftWidthController& common_controller() const noexcept {
    return width_ctrl_;
  }
  [[nodiscard]] bool hybrid_enabled() const noexcept {
    return strata::spec::HybridNgramControl::enabled();
  }
  void record_ngram_shadow(const int32_t* cand, int n) noexcept {
    if (hybrid_enabled() && bypassed_) hybrid_ctrl_.record_shadow(cand, n);
  }
  bool check_ngram_shadow_resume(const int32_t* emitted, int n_emitted) noexcept {
    if (!hybrid_enabled() || !bypassed_) return false;
    if (hybrid_ctrl_.check_shadow_resume(emitted, n_emitted)) {
      bypassed_ = false;
      cooldown_ = 0;
      return true;
    }
    return false;
  }
  [[nodiscard]] uint32_t discretize_wmma_draft(int raw_len) const noexcept {
    return static_cast<uint32_t>(strata::spec::HybridNgramControl::discretize_copy_rows(
        raw_len, 4, static_cast<int>(cfg_.max_draft_len), /*wmma_mode=*/true));
  }

 private:
  static Config for_regime(Config cfg, SpecRegime r) noexcept {
    cfg.regime=r;
    if (r!=SpecRegime::kCoder) cfg.max_draft_len=std::min(cfg.max_draft_len,11u);
    cfg.probe_draft_len=std::min(cfg.probe_draft_len,cfg.max_draft_len);
    return cfg;
  }
  static Config sanitize_cfg(Config c) noexcept {
    // Wave s11p38/s11p56: sanitize ema_alpha, max_draft_len, probe_draft_len, and min_speedup_gain.
    if (!std::isfinite(c.ema_alpha) || c.ema_alpha <= 0.0f || c.ema_alpha > 1.0f) {
      c.ema_alpha = 0.15f;
    }
    if (c.max_draft_len > DFlash2Config::kMaxDraftTokens) {
      c.max_draft_len = DFlash2Config::kMaxDraftTokens;
    }
    if (c.probe_draft_len > c.max_draft_len) {
      c.probe_draft_len = c.max_draft_len;
    }
    if (!std::isfinite(c.min_speedup_gain) || c.min_speedup_gain < 0.0f) {
      c.min_speedup_gain = 1.05f;
    }
    return c;
  }

  static strata::common::AdaptiveDraftConfig make_common_cfg(const Config& c) noexcept {
    strata::common::AdaptiveDraftConfig ac{};
    ac.family = strata::common::SpecModelFamily::Custom;
    ac.min_n = (c.regime == SpecRegime::kCoder) ? 1 : 0;
    ac.max_n = static_cast<int>(std::min<uint32_t>(c.max_draft_len, DFlash2Config::kMaxDraftTokens));
    ac.initial_n = (c.regime == SpecRegime::kCoder) ? ac.max_n : std::min(7, ac.max_n);
    ac.spill_max_n = (c.regime == SpecRegime::kCoder) ? 11 : 4;
    ac.severe_spill_max_n = (c.regime == SpecRegime::kCoder) ? 7 : 4;
    ac.short_output_guard_tokens = 16;
    return ac;
  }

  Config requested_, cfg_;
  strata::common::AdaptiveDraftWidthController width_ctrl_;
  float ema_acc_ = 0.25f;
  float ema_tau_ = 4.0f;
  float ema_rho_ = 1.25f;
  uint32_t cooldown_ = 0;
  bool bypassed_ = false;
  strata::spec::HybridNgramControl hybrid_ctrl_;
};

// ============================================================================
// 0-Copy Speculative KV CoW Rollback Bridge (strata::core::SpecKvCowRollbackManager)
// - Linear DFlash-2 draft chain (1..15) with O(popcount) bitmask commit
// - Automatically aborts & flushes sequence on LoRA/Control-Vector epoch bump
// ============================================================================
class DFlash2KvCowBridge {
 public:
  explicit DFlash2KvCowBridge(uint32_t capacity_slots = 4096u)
      : cow_(make_cfg(capacity_slots)) {}

  // Flush speculative tree & drafter sequence whenever adapter/CV epoch changes.
  void handle_adapter_epoch_change(HookCaptureState& hook,
                                   AdaptiveSpecController& ctrl) noexcept {
    if (!hook.needs_drafter_kv_flush()) return;
    (void)cow_.abort_speculative_tree();
    cow_.reset_sequence();
    ctrl.reset_on_adapter_change();
    hook.acknowledge_flush();
  }

  // Stage a linear DFlash-2 draft chain of length draft_len (<= 15) in the CoW manager.
  [[nodiscard]] bool begin_draft_block(uint32_t draft_len) {
    const uint32_t n = std::min<uint32_t>(draft_len, DFlash2Config::kMaxDraftTokens);
    if (n == 0u) return false;
    if (cow_.begin_speculative_tree() != strata::core::SpecKvStatus::Ok) return false;
    for (uint32_t i = 1u; i <= n; ++i) {
      uint32_t slot = 0u;
      if (cow_.attach_draft_node(i - 1u, i, &slot) != strata::core::SpecKvStatus::Ok) {
        (void)cow_.abort_speculative_tree();
        return false;
      }
    }
    return true;
  }

  // Commit the contiguous accepted prefix [0..accepted_count) with 0 KV bytes copied.
  [[nodiscard]] strata::core::SpecKvCommitSummary commit_verified(
      const VerifyResult& res) {
    const uint32_t acc = std::min<uint32_t>(res.accepted_count, DFlash2Config::kMaxDraftTokens);
    // Nodes of this bridge are attached in linear depth order. Commit
    // the low bits directly instead of building and hash-looking-up IDs.
    static_assert(DFlash2Config::kMaxDraftTokens<64u);
    return cow_.commit_accepted_bitmask_detailed((uint64_t{1}<<acc)-1u);
  }

  [[nodiscard]] bool verify_invariants() const noexcept { return cow_.verify_invariants(); }
  [[nodiscard]] const strata::core::SpecKvCowRollbackManager& manager() const noexcept {
    return cow_;
  }

 private:
  static strata::core::SpecKvCowConfig make_cfg(uint32_t cap) noexcept {
    strata::core::SpecKvCowConfig cfg{};
    cfg.total_slots = std::max<uint32_t>(cap, 64u);
    cfg.max_draft_nodes = 32u;
    cfg.max_sequence_slots = cfg.total_slots;
    return cfg;
  }

  strata::core::SpecKvCowRollbackManager cow_;
};

// ============================================================================
// RDNA3 (gfx1101) Roofline Efficiency Helper for M=1 vs M=16 Verification
// ============================================================================
struct RooflineEstimate {
  double m1_arith_intensity_flop_per_byte = 0.0;
  double m16_arith_intensity_flop_per_byte = 0.0;
  double ridge_point_flop_per_byte = 0.0;
  bool m16_exact_wmma_aligned = false;
};

[[nodiscard]] constexpr RooflineEstimate estimate_rx7800xt_wmma_roofline(
    double bytes_per_param = 132.0 / 256.0) noexcept {
  constexpr double kPeakFp16WmmaTflops = 74.6;
  constexpr double kPeakGddr6Gbs = 624.0;
  return RooflineEstimate{
      2.0 / bytes_per_param,
      (2.0 * 16.0) / bytes_per_param,
      (kPeakFp16WmmaTflops * 1000.0) / kPeakGddr6Gbs,
      (GlimmerConfig::kHiddenSize % 16U == 0) &&
          (GlimmerConfig::kIntermediateSize % 16U == 0) &&
          (DFlash2Config::kBlockSize == 16U),
  };
}

// Q4_0 drafter roofline (18 B / 32 elems = 0.5625 B/param -> M=1: 3.56, M=16: 56.89 FLOP/B)
[[nodiscard]] constexpr RooflineEstimate estimate_rx7800xt_wmma_roofline_q4_0() noexcept {
  return estimate_rx7800xt_wmma_roofline(18.0 / 32.0);
}

// ============================================================================
// Inline DFlash-2 Hook Ring Descriptor (Zero Extra Kernel Launch)
// 5 hook layers x 6656 hidden x 2 B (FP16) = 65.00 KiB/tok, 1.0156 MiB for M=16.
// ============================================================================
// Wave s11p34: P0 alignment with DFlash2Config::kTargetLayerIds {1, 13, 25, 37, 49}.
inline constexpr std::array<uint32_t, DFlash2Config::kNumHookLayers> kDefaultHookLayers =
    DFlash2Config::kTargetLayerIds;

[[nodiscard]] constexpr int32_t hook_slot_for_layer(uint32_t layer_idx) noexcept {
  for (uint32_t s = 0; s < DFlash2Config::kNumHookLayers; ++s) {
    if (kDefaultHookLayers[s] == layer_idx) return static_cast<int32_t>(s);
  }
  return -1;
}

inline constexpr uint64_t kHookBytesPerTokenFp16 =
    uint64_t{DFlash2Config::kNumHookLayers} * GlimmerConfig::kHiddenSize * sizeof(uint16_t);
inline constexpr uint64_t kHookRingBytesM16Fp16 =
    kHookBytesPerTokenFp16 * DFlash2Config::kBlockSize;
static_assert(kHookBytesPerTokenFp16 == 66560ULL);
static_assert(kHookRingBytesM16Fp16 == 1064960ULL);

struct alignas(64) DeviceHookRingState {
  uint64_t ring_base_addr = 0ULL;  // [ring_capacity, 5, 6656] FP16
  uint32_t ring_capacity = DFlash2Config::kBlockSize;
  uint32_t write_slot = 0U;
  uint32_t enabled = 0U;
  uint32_t hidden_size = GlimmerConfig::kHiddenSize;
  uint32_t hook_layers[DFlash2Config::kNumHookLayers]{
      DFlash2Config::kTargetLayerIds[0], DFlash2Config::kTargetLayerIds[1],
      DFlash2Config::kTargetLayerIds[2], DFlash2Config::kTargetLayerIds[3],
      DFlash2Config::kTargetLayerIds[4]};
  uint32_t reserved[5]{};
};
static_assert(sizeof(DeviceHookRingState) == 64U);
static_assert(alignof(DeviceHookRingState) == 64U);

}  // namespace strata::glimmer::dflash2
