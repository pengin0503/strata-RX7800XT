#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../spec/hybrid_ngram_ctrl.hpp"
#include "../spec/shared_ngram8_cache.hpp"

namespace strata::mix {

using TokenId = int32_t;

// (a) SuffixV3Drafter: zero-draft-cost prompt + generation history suffix matcher.
class SuffixV3Drafter {
 public:
  static constexpr std::size_t kAbsoluteMinMatchLen = 3;
  static constexpr std::size_t kDefaultMaxMatchLen = 32;
  static constexpr std::size_t kDefaultMaxDraftLen = 3;
  static constexpr std::size_t kDefaultBucketCap = 64;
  static constexpr std::size_t kDefaultMaxHistoryLen = 262144;
  static constexpr std::size_t kDefaultMaxIndexKeys = 131072;

  struct Config {
    std::size_t min_match_len = kAbsoluteMinMatchLen;
    std::size_t max_match_len = kDefaultMaxMatchLen;
    std::size_t max_draft_len = kDefaultMaxDraftLen;
    std::size_t bucket_cap = kDefaultBucketCap;
    std::size_t max_history_len = kDefaultMaxHistoryLen;
    std::size_t max_index_keys = kDefaultMaxIndexKeys;
  };

  struct MatchResult {
    bool matched = false;
    std::size_t match_len = 0;
    std::size_t match_end_pos = 0;
    std::vector<TokenId> draft_tokens{};
  };

  SuffixV3Drafter() : SuffixV3Drafter(Config{}) {}
  explicit SuffixV3Drafter(Config config) : config_(sanitize_config(config)) {}

  void reset() {
    history_.clear();
    ngram_index_.clear();
  }

  void reserve(std::size_t capacity) {
    const std::size_t hist_cap =
        (config_.max_history_len > 0) ? std::min(capacity, config_.max_history_len) : capacity;
    history_.reserve(hist_cap);
    const std::size_t idx_cap =
        (config_.max_index_keys > 0) ? std::min(hist_cap, config_.max_index_keys) : hist_cap;
    if (idx_cap > 0) ngram_index_.reserve(idx_cap);
  }

  void append_token(TokenId token) {
    if (config_.max_history_len > 0 && history_.size() >= config_.max_history_len) {
      compact_history_and_rebuild_index();
    }
    const std::size_t pos = history_.size();
    history_.push_back(token);
    if (history_.size() >= config_.min_match_len) {
      const uint64_t key = hash_suffix_ending_at(pos);
      if (config_.max_index_keys > 0 && ngram_index_.size() >= config_.max_index_keys) {
        if (auto it = ngram_index_.find(key); it != ngram_index_.end()) {
          it->second.push(pos, config_.bucket_cap);
          return;
        }
        compact_history_and_rebuild_index();
        return;
      }
      ngram_index_[key].push(pos, config_.bucket_cap);
    }
  }

  void append_tokens(const TokenId* tokens, std::size_t count) {
    if (tokens == nullptr || count == 0) return;
    const std::size_t reserve_cap =
        (config_.max_history_len > 0)
            ? std::min(config_.max_history_len,
                       history_.size() + std::min(count, config_.max_history_len))
            : (history_.size() + count);
    if (reserve_cap > history_.capacity()) history_.reserve(reserve_cap);
    for (std::size_t i = 0; i < count; ++i) append_token(tokens[i]);
  }

  void append_tokens(const std::vector<TokenId>& tokens) {
    append_tokens(tokens.data(), tokens.size());
  }

  std::size_t history_size() const noexcept { return history_.size(); }
  const std::vector<TokenId>& history() const noexcept { return history_; }
  const Config& config() const noexcept { return config_; }

  bool propose_into(std::size_t max_k,
                    TokenId* out_tokens,
                    std::size_t& out_count,
                    std::size_t* out_match_len = nullptr,
                    std::size_t* out_match_end_pos = nullptr) const noexcept {
    out_count = 0;
    if (out_match_len) *out_match_len = 0;
    if (out_match_end_pos) *out_match_end_pos = 0;
    const std::size_t n = history_.size();
    if (max_k == 0 || out_tokens == nullptr || n <= config_.min_match_len) return false;

    const std::size_t query_end = n - 1;
    const auto it = ngram_index_.find(hash_suffix_ending_at(query_end));
    if (it == ngram_index_.end()) return false;

    const auto& candidates = it->second;
    const TokenId* hist = history_.data();
    const std::size_t min_len = config_.min_match_len;
    const std::size_t max_len = config_.max_match_len;
    std::size_t best_len = 0, best_end = 0;
    bool found = false;
    const std::size_t cand_cnt = candidates.size();
    for (std::size_t step = 0; step < cand_cnt; ++step) {
      const std::size_t cand_end = candidates.newest(step);
      if (cand_end >= query_end || cand_end + 1 < min_len) continue;

      bool min_ok = true;
      for (std::size_t offset = 0; offset < min_len; ++offset) {
        if (hist[cand_end - offset] != hist[query_end - offset]) { min_ok = false; break; }
      }
      if (!min_ok) continue;

      const std::size_t max_possible = std::min(max_len, cand_end + 1);
      std::size_t matched_len = min_len;
      while (matched_len < max_possible &&
             hist[cand_end - matched_len] == hist[query_end - matched_len]) {
        ++matched_len;
      }
      if (!found || matched_len > best_len) {
        found = true;
        best_len = matched_len;
        best_end = cand_end;
        if (best_len == max_len) break;
      }
    }
    if (!found) return false;

    const std::size_t draft_count = std::min(max_k, query_end - best_end);
    if (draft_count == 0) return false;
    for (std::size_t i = 0; i < draft_count; ++i) out_tokens[i] = history_[best_end + 1 + i];
    out_count = draft_count;
    if (out_match_len) *out_match_len = best_len;
    if (out_match_end_pos) *out_match_end_pos = best_end;
    return true;
  }

  bool propose_into(std::size_t max_k, MatchResult& result) const {
    result.matched = false;
    result.match_len = 0;
    result.match_end_pos = 0;
    result.draft_tokens.clear();
    if (max_k == 0) return false;
    std::size_t count = 0;
    bool ok = false;
    if (max_k <= 16u) {
      std::array<TokenId, 16> stack_buf{};
      ok = propose_into(max_k, stack_buf.data(), count, &result.match_len, &result.match_end_pos);
      if (ok && count > 0) {
        result.draft_tokens.assign(stack_buf.data(), stack_buf.data() + count);
      }
    } else {
      if (result.draft_tokens.capacity() < max_k) result.draft_tokens.reserve(max_k);
      result.draft_tokens.resize(max_k);
      ok = propose_into(max_k, result.draft_tokens.data(), count, &result.match_len, &result.match_end_pos);
      result.draft_tokens.resize(count);
    }
    result.matched = ok;
    return ok;
  }

  MatchResult propose(std::size_t max_k) const {
    MatchResult result;
    (void)propose_into(max_k, result);
    return result;
  }

  MatchResult propose() const { return propose(config_.max_draft_len); }

 private:
  static Config sanitize_config(Config cfg) noexcept {
    cfg.min_match_len = std::max(cfg.min_match_len, kAbsoluteMinMatchLen);
    cfg.max_match_len = std::max(cfg.max_match_len, cfg.min_match_len);
    return cfg;
  }

  void compact_history_and_rebuild_index() {
    const std::size_t keep = std::max(
        config_.min_match_len,
        (config_.max_history_len > 0) ? (config_.max_history_len / 2) : (history_.size() / 2));
    if (history_.size() > keep) {
      history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(history_.size() - keep));
    }
    ngram_index_.clear();
    if (history_.size() < config_.min_match_len) return;
    const std::size_t max_keys = config_.max_index_keys;
    const std::size_t target_keys = (max_keys > 0) ? std::max<std::size_t>(1, max_keys / 2) : history_.size();
    const std::size_t start_pos =
        (max_keys > 0 && history_.size() > target_keys)
            ? std::max(config_.min_match_len - 1, history_.size() - target_keys)
            : (config_.min_match_len - 1);
    for (std::size_t p = start_pos; p < history_.size(); ++p) {
      ngram_index_[hash_suffix_ending_at(p)].push(p, config_.bucket_cap);
    }
  }

  uint64_t hash_suffix_ending_at(std::size_t end_pos) const noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = end_pos + 1 - config_.min_match_len; i <= end_pos; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(history_[i]));
      h *= 1099511628211ULL;
    }
    return h;
  }

  struct BucketRing {
    static constexpr std::size_t kInlineCap = 8;
    std::array<std::size_t, kInlineCap> inline_buf_{};
    std::vector<std::size_t> heap_buf_;
    std::size_t count_ = 0;
    std::size_t head_ = 0;
    bool spilled_ = false;

    void push(std::size_t pos, std::size_t cap) {
      if (!spilled_) {
        if (cap > 0 && count_ >= cap) {
          inline_buf_[head_] = pos;
          head_ = (head_ + 1 == cap) ? 0 : (head_ + 1);
          return;
        }
        if (count_ < kInlineCap) {
          inline_buf_[count_++] = pos;
          if (cap > 0 && count_ == cap) head_ = 0;
          return;
        }
        if (cap > 0) heap_buf_.reserve(cap);
        heap_buf_.assign(inline_buf_.begin(), inline_buf_.end());
        spilled_ = true;
        head_ = 0;
      }
      if (cap == 0 || heap_buf_.size() < cap) {
        heap_buf_.push_back(pos);
        count_ = heap_buf_.size();
        if (cap > 0 && count_ == cap) head_ = 0;
      } else {
        heap_buf_[head_] = pos;
        head_ = (head_ + 1 == cap) ? 0 : (head_ + 1);
      }
    }

    std::size_t size() const noexcept { return count_; }

    std::size_t newest(std::size_t step) const noexcept {
      const std::size_t last = (head_ == 0) ? (count_ - 1) : (head_ - 1);
      const std::size_t idx = (last >= step) ? (last - step) : (last + count_ - step);
      return spilled_ ? heap_buf_[idx] : inline_buf_[idx];
    }
  };

  Config config_;
  std::vector<TokenId> history_;
  std::unordered_map<uint64_t, BucketRing> ngram_index_;
};

// (b) CompositeDrafterPolicy: adaptive (drafter, K in 0..3) selector; Tree-Verify disabled.
enum class DrafterKind : uint8_t { None = 0, SuffixV3 = 1, MTP = 2, DFlash2 = 3 };

class CompositeDrafterPolicy {
 public:
  static constexpr bool kAllowTreeVerify = false;
  static constexpr int kGdnLayerCount = 30;
  static constexpr double kGdnRecurrentStateMiB = 61.4;
  static constexpr int kMinDraftLen = 0;
  static constexpr int kMaxDraftLen = 3;
  static constexpr std::size_t kNumActiveDrafters = 3;

  struct Config {
    std::array<double, 4> verify_cost = {1.00, 1.10, 1.22, 1.36};
    std::array<double, 4> suffix_v3_draft_cost = {0.00, 0.00, 0.00, 0.00};
    std::array<double, 4> mtp_draft_cost = {0.00, 0.05, 0.10, 0.15};
    std::array<double, 4> dflash2_draft_cost = {0.00, 0.12, 0.15, 0.18};
    double ema_beta = 0.20;
    double init_alpha_suffix_v3 = 0.80;
    double init_alpha_mtp = 0.65;
    double init_alpha_dflash2 = 0.70;
    double min_speedup_to_speculate = 1.00;
    bool enable_tree_verify = false;
  };

  struct DrafterStats {
    double alpha_hat = 0.0;
    uint64_t updates = 0;
    uint64_t total_proposed = 0;
    uint64_t total_accepted = 0;
  };

  struct StepContext {
    int suffix_available_k = 0;
    bool mtp_available = true;
    bool dflash2_available = true;
    int max_k = kMaxDraftLen;
  };

  struct Decision {
    DrafterKind drafter = DrafterKind::None;
    int k = 0;
    double alpha_hat = 0.0;
    double expected_tokens = 1.0;
    double draft_cost = 0.0;
    double verify_cost = 1.0;
    double net_speedup = 1.0;
    bool tree_verify_allowed = kAllowTreeVerify;
  };

  CompositeDrafterPolicy() : CompositeDrafterPolicy(Config{}) {}

  explicit CompositeDrafterPolicy(Config config) : config_(config) {
    if (config_.enable_tree_verify) {
      throw std::invalid_argument(
          "Tree-Verify is explicitly disallowed (kAllowTreeVerify == false) "
          "due to 30-layer GDN 61.4 MiB recurrent state.");
    }
    if (!std::isfinite(config_.ema_beta) || config_.ema_beta <= 0.0 || config_.ema_beta > 1.0) {
      throw std::invalid_argument("ema_beta must be finite and in (0, 1].");
    }
    if (!std::isfinite(config_.min_speedup_to_speculate) || config_.min_speedup_to_speculate < 0.0) {
      throw std::invalid_argument("min_speedup_to_speculate must be finite and >= 0.");
    }
    reset();
  }

  static constexpr bool allows_tree_verify() noexcept { return kAllowTreeVerify; }

  static double expected_accepted_tokens(int K, double alpha) noexcept {
    if (K <= 0) return 1.0;
    const double a = clamp_alpha(alpha);
    if (K <= 16) {
      double sum = 1.0;
      for (int i = 0; i < K; ++i) sum = 1.0 + a * sum;
      return sum;
    }
    const double one_minus_a = 1.0 - a;
    if (one_minus_a == 0.0) return static_cast<double>(K) + 1.0;
    if (one_minus_a < 1e-7) {
      if (K <= 1024) {
        double sum = 1.0, term = 1.0;
        for (int i = 1; i <= K; ++i) { term *= a; sum += term; }
        return sum;
      }
      return -std::expm1((static_cast<double>(K) + 1.0) * std::log1p(-one_minus_a)) / one_minus_a;
    }
    return (1.0 - std::pow(a, static_cast<double>(K) + 1.0)) / one_minus_a;
  }

  static double net_speedup(int K, double alpha, double c_draft, double c_verify) noexcept {
    if (!std::isfinite(c_draft) || !std::isfinite(c_verify) || c_draft < 0.0 || c_verify < 0.0) return 0.0;
    const double total_cost = c_draft + c_verify;
    return (std::isfinite(total_cost) && total_cost > 0.0)
               ? (expected_accepted_tokens(K, alpha) / total_cost) : 0.0;
  }

  void reset() noexcept {
    stats_[0] = {clamp_alpha(config_.init_alpha_suffix_v3), 0, 0, 0};
    stats_[1] = {clamp_alpha(config_.init_alpha_mtp), 0, 0, 0};
    stats_[2] = {clamp_alpha(config_.init_alpha_dflash2), 0, 0, 0};
  }

  const Config& config() const noexcept { return config_; }

  double alpha_hat(DrafterKind drafter) const noexcept {
    return (drafter == DrafterKind::None) ? 0.0 : stats_[drafter_index(drafter)].alpha_hat;
  }

  const DrafterStats& stats(DrafterKind drafter) const {
    if (drafter == DrafterKind::None) throw std::invalid_argument("DrafterKind::None has no EMA stats.");
    return stats_[drafter_index(drafter)];
  }

  void set_alpha_hat(DrafterKind drafter, double alpha) noexcept {
    if (drafter != DrafterKind::None) stats_[drafter_index(drafter)].alpha_hat = clamp_alpha(alpha);
  }

  void record_alpha(DrafterKind drafter, double observed_alpha) noexcept {
    if (drafter == DrafterKind::None) return;
    auto& st = stats_[drafter_index(drafter)];
    st.alpha_hat = (1.0 - config_.ema_beta) * st.alpha_hat + config_.ema_beta * clamp_alpha(observed_alpha);
    ++st.updates;
  }

  void record_observation(DrafterKind drafter, int proposed_k, int accepted_draft_tokens) noexcept {
    if (drafter == DrafterKind::None || proposed_k <= 0) return;
    const int clamped_acc = std::clamp(accepted_draft_tokens, 0, proposed_k);
    auto& st = stats_[drafter_index(drafter)];
    st.total_proposed += static_cast<uint64_t>(proposed_k);
    st.total_accepted += static_cast<uint64_t>(clamped_acc);
    record_alpha(drafter, static_cast<double>(clamped_acc) / static_cast<double>(proposed_k));
  }

  double draft_cost(DrafterKind drafter, int K) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(std::clamp(K, 0, kMaxDraftLen));
    switch (drafter) {
      case DrafterKind::SuffixV3: return config_.suffix_v3_draft_cost[idx];
      case DrafterKind::MTP:      return config_.mtp_draft_cost[idx];
      case DrafterKind::DFlash2:  return config_.dflash2_draft_cost[idx];
      case DrafterKind::None:     return 0.0;
    }
    return 0.0;
  }

  double verify_cost(int K) const noexcept {
    return config_.verify_cost[static_cast<std::size_t>(std::clamp(K, 0, kMaxDraftLen))];
  }

  double break_even_alpha(DrafterKind drafter, int K) const noexcept {
    if (drafter == DrafterKind::None || K <= 0) return 0.0;
    const double c_d = draft_cost(drafter, K), c_v = verify_cost(K);
    const double target = config_.min_speedup_to_speculate;
    if (net_speedup(K, 1.0, c_d, c_v) < target) return 1.1;
    if (net_speedup(K, 0.0, c_d, c_v) >= target) return 0.0;
    const double total_cost = c_d + c_v;
    const double target_tokens = target * total_cost;
    double lo = 0.0, hi = 1.0;
    for (int iter = 0; iter < 60; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (expected_accepted_tokens(K, mid) >= target_tokens) hi = mid;
      else lo = mid;
    }
    return hi;
  }

  Decision select_best(const StepContext& ctx) const noexcept {
    const int capped_max_k = std::clamp(ctx.max_k, kMinDraftLen, kMaxDraftLen);
    Decision best;
    best.verify_cost = verify_cost(0);
    best.net_speedup = net_speedup(0, 0.0, 0.0, best.verify_cost);
    double best_score = std::max(best.net_speedup, config_.min_speedup_to_speculate);

    auto evaluate_drafter = [&](DrafterKind kind, const std::array<double, 4>& d_costs, int avail_k) {
      if (avail_k <= 0) return;
      const double a = stats_[drafter_index(kind)].alpha_hat;
      const int limit_k = std::min(capped_max_k, avail_k);
      double e_tau = 1.0;
      for (int k = 1; k <= limit_k; ++k) {
        e_tau = 1.0 + a * e_tau;
        const double c_d = d_costs[static_cast<std::size_t>(k)];
        const double c_v = config_.verify_cost[static_cast<std::size_t>(k)];
        double sp = 0.0;
        if (std::isfinite(c_d) && std::isfinite(c_v) && c_d >= 0.0 && c_v >= 0.0) {
          const double total_cost = c_d + c_v;
          if (std::isfinite(total_cost) && total_cost > 0.0) sp = e_tau / total_cost;
        }
        if (sp > best_score) {
          best_score = sp;
          best = Decision{kind, k, a, e_tau, c_d, c_v, sp, kAllowTreeVerify};
        }
      }
    };

    evaluate_drafter(DrafterKind::SuffixV3, config_.suffix_v3_draft_cost,
                     std::clamp(ctx.suffix_available_k, 0, capped_max_k));
    if (ctx.mtp_available) evaluate_drafter(DrafterKind::MTP, config_.mtp_draft_cost, capped_max_k);
    if (ctx.dflash2_available) evaluate_drafter(DrafterKind::DFlash2, config_.dflash2_draft_cost, capped_max_k);
    return best;
  }

  Decision select_best(int suffix_available_k = 0,
                       bool mtp_available = true,
                       bool dflash2_available = true) const noexcept {
    return select_best(StepContext{suffix_available_k, mtp_available, dflash2_available, kMaxDraftLen});
  }

  // Opt-in Track 3 hybrid arbitration wrapper (zero-cost no-op when ctrl == nullptr
  // or STRATA_NGRAM_HYBRID_CTRL != "1").
  Decision select_best_hybrid(const StepContext& ctx,
                              const strata::spec::HybridNgramControl* ctrl,
                              int suffix_match_len,
                              bool suffix_contiguous,
                              bool is_greedy) const noexcept {
    if (ctrl == nullptr || !strata::spec::HybridNgramControl::enabled()) {
      return select_best(ctx);
    }
    StepContext gated = ctx;
    if (!ctrl->should_probe_copy(suffix_match_len, suffix_contiguous)) {
      gated.suffix_available_k = 0;
    } else if (ctrl->should_preempt_neural(ctx.suffix_available_k, suffix_match_len,
                                           suffix_contiguous, is_greedy)) {
      const int k = strata::spec::HybridNgramControl::discretize_copy_rows(
          ctx.suffix_available_k, 2, std::min(ctx.max_k, kMaxDraftLen), /*wmma_mode=*/false);
      if (k > 0) {
        const double a = stats_[drafter_index(DrafterKind::SuffixV3)].alpha_hat;
        const double e_tau = expected_accepted_tokens(k, a);
        const double c_d = config_.suffix_v3_draft_cost[static_cast<std::size_t>(k)];
        const double c_v = config_.verify_cost[static_cast<std::size_t>(k)];
        const double sp = (c_d + c_v > 0.0) ? (e_tau / (c_d + c_v)) : 0.0;
        return Decision{DrafterKind::SuffixV3, k, a, e_tau, c_d, c_v, sp, kAllowTreeVerify};
      }
    }
    return select_best(gated);
  }

 private:
  static double clamp_alpha(double a) noexcept {
    return (std::isnan(a) || a < 0.0) ? 0.0 : (a > 1.0 ? 1.0 : a);
  }

  static constexpr std::size_t drafter_index(DrafterKind kind) noexcept {
    switch (kind) {
      case DrafterKind::SuffixV3: return 0;
      case DrafterKind::MTP:      return 1;
      case DrafterKind::DFlash2:  return 2;
      case DrafterKind::None:     return 0;
    }
    return 0;
  }

  Config config_;
  std::array<DrafterStats, kNumActiveDrafters> stats_{};
};

}  // namespace strata::mix
