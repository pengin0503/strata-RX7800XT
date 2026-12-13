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

namespace strata::mix {

using TokenId = int32_t;

// -----------------------------------------------------------------------------
// (a) SuffixV3Drafter
// Zero-draft-cost prompt + generation history suffix matcher.
// Finds the longest matching suffix (min_match_len >= 3) in the token history
// and proposes up to K continuation tokens in O(1) amortized / O(N) worst-case
// host time.
// -----------------------------------------------------------------------------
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
    std::size_t match_end_pos = 0;  // Inclusive end index of matched suffix in history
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
    if (idx_cap > 0) {
      ngram_index_.reserve(idx_cap);
    }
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
        auto it = ngram_index_.find(key);
        if (it != ngram_index_.end()) {
          it->second.push(pos, config_.bucket_cap);
          return;
        }
        // compact_history_and_rebuild_index() already re-indexes history_.size() - 1.
        compact_history_and_rebuild_index();
        return;
      }
      ngram_index_[key].push(pos, config_.bucket_cap);
    }
  }

  void append_tokens(const TokenId* tokens, std::size_t count) {
    if (tokens == nullptr || count == 0) {
      return;
    }
    const std::size_t reserve_cap =
        (config_.max_history_len > 0)
            ? std::min(config_.max_history_len,
                       history_.size() + std::min(count, config_.max_history_len))
            : (history_.size() + count);
    if (reserve_cap > history_.capacity()) {
      history_.reserve(reserve_cap);
    }
    for (std::size_t i = 0; i < count; ++i) {
      append_token(tokens[i]);
    }
  }

  void append_tokens(const std::vector<TokenId>& tokens) {
    append_tokens(tokens.data(), tokens.size());
  }

  std::size_t history_size() const noexcept { return history_.size(); }

  const std::vector<TokenId>& history() const noexcept { return history_; }

  const Config& config() const noexcept { return config_; }

  // Zero-allocation hot-path suffix match into caller-owned buffer.
  // Returns true if at least one continuation token is proposed.
  bool propose_into(std::size_t max_k,
                    TokenId* out_tokens,
                    std::size_t& out_count,
                    std::size_t* out_match_len = nullptr,
                    std::size_t* out_match_end_pos = nullptr) const noexcept {
    out_count = 0;
    if (out_match_len != nullptr) {
      *out_match_len = 0;
    }
    if (out_match_end_pos != nullptr) {
      *out_match_end_pos = 0;
    }
    const std::size_t n = history_.size();
    if (max_k == 0 || out_tokens == nullptr || n <= config_.min_match_len) {
      return false;
    }

    const std::size_t query_end = n - 1;
    const uint64_t key = hash_suffix_ending_at(query_end);
    const auto it = ngram_index_.find(key);
    if (it == ngram_index_.end()) {
      return false;
    }

    const auto& candidates = it->second;
    std::size_t best_len = 0;
    std::size_t best_end = 0;
    bool found = false;

    // Iterate newest -> oldest in O(1) per element so ties favor the most recent match.
    const std::size_t cand_cnt = candidates.size();
    for (std::size_t step = 0; step < cand_cnt; ++step) {
      const std::size_t cand_end = candidates.newest(step);
      if (cand_end >= query_end) {
        continue;  // Must have at least 1 continuation token after cand_end.
      }
      if (cand_end + 1 < config_.min_match_len) {
        continue;
      }

      // Verify exact min_match_len tail first (guards against hash collisions).
      bool min_ok = true;
      for (std::size_t offset = 0; offset < config_.min_match_len; ++offset) {
        if (history_[cand_end - offset] != history_[query_end - offset]) {
          min_ok = false;
          break;
        }
      }
      if (!min_ok) {
        continue;
      }

      // Extend backward up to max_match_len.
      const std::size_t max_possible = std::min(
          config_.max_match_len, std::min(cand_end + 1, query_end + 1));
      std::size_t matched_len = config_.min_match_len;
      while (matched_len < max_possible &&
             history_[cand_end - matched_len] ==
                 history_[query_end - matched_len]) {
        ++matched_len;
      }

      if (!found || matched_len > best_len) {
        found = true;
        best_len = matched_len;
        best_end = cand_end;
        if (best_len == config_.max_match_len) {
          break;  // Longest possible match and most recent candidate.
        }
      }
    }

    if (!found) {
      return false;
    }

    const std::size_t avail_after = query_end - best_end;
    const std::size_t draft_count = std::min(max_k, avail_after);
    if (draft_count == 0) {
      return false;
    }

    for (std::size_t i = 0; i < draft_count; ++i) {
      out_tokens[i] = history_[best_end + 1 + i];
    }
    out_count = draft_count;
    if (out_match_len != nullptr) {
      *out_match_len = best_len;
    }
    if (out_match_end_pos != nullptr) {
      *out_match_end_pos = best_end;
    }
    return true;
  }

  // Reuses result.draft_tokens capacity across steps to avoid per-token heap allocations.
  bool propose_into(std::size_t max_k, MatchResult& result) const {
    result.matched = false;
    result.match_len = 0;
    result.match_end_pos = 0;
    result.draft_tokens.clear();
    if (max_k == 0) {
      return false;
    }
    if (result.draft_tokens.capacity() < max_k) {
      result.draft_tokens.reserve(max_k);
    }
    result.draft_tokens.resize(max_k);
    std::size_t count = 0;
    const bool ok = propose_into(
        max_k, result.draft_tokens.data(), count, &result.match_len, &result.match_end_pos);
    result.draft_tokens.resize(count);
    result.matched = ok;
    return ok;
  }

  // Proposes up to max_k continuation tokens from the longest matching
  // historical suffix. Ties in match length break in favor of the most recent
  // occurrence in history.
  MatchResult propose(std::size_t max_k) const {
    MatchResult result;
    (void)propose_into(max_k, result);
    return result;
  }

  MatchResult propose() const { return propose(config_.max_draft_len); }

 private:
  static Config sanitize_config(Config cfg) noexcept {
    if (cfg.min_match_len < kAbsoluteMinMatchLen) {
      cfg.min_match_len = kAbsoluteMinMatchLen;
    }
    if (cfg.max_match_len < cfg.min_match_len) {
      cfg.max_match_len = cfg.min_match_len;
    }
    return cfg;
  }

  void compact_history_and_rebuild_index() {
    const std::size_t keep = std::max(
        config_.min_match_len,
        (config_.max_history_len > 0) ? (config_.max_history_len / 2) : (history_.size() / 2));
    if (history_.size() > keep) {
      const std::size_t drop = history_.size() - keep;
      history_.erase(history_.begin(),
                     history_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    ngram_index_.clear();
    if (history_.size() < config_.min_match_len) {
      return;
    }
    const std::size_t max_keys = config_.max_index_keys;
    const std::size_t target_keys =
        (max_keys > 0) ? std::max<std::size_t>(1, max_keys / 2) : history_.size();
    const std::size_t start_pos =
        (max_keys > 0 && history_.size() > target_keys)
            ? std::max(config_.min_match_len - 1, history_.size() - target_keys)
            : (config_.min_match_len - 1);
    for (std::size_t p = start_pos; p < history_.size(); ++p) {
      const uint64_t k = hash_suffix_ending_at(p);
      ngram_index_[k].push(p, config_.bucket_cap);
    }
  }

  uint64_t hash_suffix_ending_at(std::size_t end_pos) const noexcept {
    // 64-bit FNV-1a over the min_match_len tokens ending at end_pos.
    uint64_t h = 14695981039346656037ULL;
    const std::size_t start = end_pos + 1 - config_.min_match_len;
    for (std::size_t i = start; i <= end_pos; ++i) {
      uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(history_[i]));
      h ^= v;
      h *= 1099511628211ULL;
    }
    return h;
  }

  struct BucketRing {
    static constexpr std::size_t kInlineCap = 8;

    std::array<std::size_t, kInlineCap> inline_buf_{};
    std::vector<std::size_t> heap_buf_;
    std::size_t count_ = 0;
    std::size_t head_ = 0;  // Next write position when full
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
          if (cap > 0 && count_ == cap) {
            head_ = 0;
          }
          return;
        }
        // Spill to heap once when exceeding kInlineCap.
        if (cap > 0) {
          heap_buf_.reserve(cap);
        }
        heap_buf_.assign(inline_buf_.begin(), inline_buf_.end());
        spilled_ = true;
        head_ = 0;
      }
      if (cap == 0 || heap_buf_.size() < cap) {
        heap_buf_.push_back(pos);
        count_ = heap_buf_.size();
        if (cap > 0 && count_ == cap) {
          head_ = 0;
        }
      } else {
        heap_buf_[head_] = pos;
        head_ = (head_ + 1 == cap) ? 0 : (head_ + 1);
      }
    }

    std::size_t size() const noexcept { return count_; }

    // step == 0 returns most recently pushed element; step == size()-1 returns oldest.
    std::size_t newest(std::size_t step) const noexcept {
      const std::size_t n = count_;
      const std::size_t last = (head_ == 0) ? (n - 1) : (head_ - 1);
      const std::size_t idx = (last >= step) ? (last - step) : (last + n - step);
      return spilled_ ? heap_buf_[idx] : inline_buf_[idx];
    }
  };

  Config config_;
  std::vector<TokenId> history_;
  std::unordered_map<uint64_t, BucketRing> ngram_index_;
};

// -----------------------------------------------------------------------------
// (b) CompositeDrafterPolicy
// Implements TRACK6_COMPOSITE_DRAFTER_MATH.md and
// EXACT_PROFILE_AND_COMPOSITE_DRAFTER_EXT.md:
//   - E[tau(K, alpha)] = (1 - alpha^(K+1)) / (1 - alpha)  (clean alpha -> 1)
//   - net_speedup(K, alpha, c_draft, c_verify) = E[tau(K, alpha)] / (c_draft + c_verify)
//   - Per-drafter EMA alpha_hat for {SuffixV3, MTP, DFlash2}
//   - Explicitly rejects Tree-Verify (kAllowTreeVerify = false) due to
//     30-layer GDN 61.4 MiB recurrent state.
//   - Dynamically selects best (drafter, K in 0..3) per step, degrading K
//     automatically when high-entropy (e.g., JA) text lowers alpha_hat below
//     break-even.
// -----------------------------------------------------------------------------
enum class DrafterKind : uint8_t {
  None = 0,      // K = 0 standard autoregressive decode (no speculation)
  SuffixV3 = 1,  // Zero-draft-cost prompt + generation history suffix matcher
  MTP = 2,       // Multi-Token Prediction head
  DFlash2 = 3,   // DFlash2 lightweight block drafter
};

class CompositeDrafterPolicy {
 public:
  // Tree-Verify is explicitly disabled because cloning/rolling back the
  // 30-layer GDN recurrent state (61.4 MiB) across tree branches destroys
  // decode bandwidth headroom.
  static constexpr bool kAllowTreeVerify = false;
  static constexpr int kGdnLayerCount = 30;
  static constexpr double kGdnRecurrentStateMiB = 61.4;

  static constexpr int kMinDraftLen = 0;
  static constexpr int kMaxDraftLen = 3;
  static constexpr std::size_t kNumActiveDrafters = 3;  // SuffixV3, MTP, DFlash2

  struct Config {
    // Normalized target-model verify cost for K = 0, 1, 2, 3 draft tokens
    // (K = 0 is 1.00 = single-token autoregressive decode baseline).
    std::array<double, 4> verify_cost = {1.00, 1.10, 1.22, 1.36};

    // Normalized draft cost for K = 0, 1, 2, 3 per drafter.
    // SuffixV3 is host-side O(1)/O(N) lookup -> zero GPU draft cost.
    std::array<double, 4> suffix_v3_draft_cost = {0.00, 0.00, 0.00, 0.00};
    std::array<double, 4> mtp_draft_cost = {0.00, 0.05, 0.10, 0.15};
    std::array<double, 4> dflash2_draft_cost = {0.00, 0.12, 0.15, 0.18};

    // Per-drafter EMA smoothing factor beta in (0, 1].
    double ema_beta = 0.20;

    // Initial alpha_hat priors for {SuffixV3, MTP, DFlash2}.
    double init_alpha_suffix_v3 = 0.80;
    double init_alpha_mtp = 0.65;
    double init_alpha_dflash2 = 0.70;

    // Minimum net_speedup required to speculate instead of K=0 baseline (1.0).
    double min_speedup_to_speculate = 1.00;

    // Runtime guard: must remain false; enabling throws std::invalid_argument.
    bool enable_tree_verify = false;
  };

  struct DrafterStats {
    double alpha_hat = 0.0;
    uint64_t updates = 0;
    uint64_t total_proposed = 0;
    uint64_t total_accepted = 0;
  };

  struct StepContext {
    int suffix_available_k = 0;  // Number of continuation tokens proposed by SuffixV3 (0..3)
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
    if (!std::isfinite(config_.ema_beta) || config_.ema_beta <= 0.0 ||
        config_.ema_beta > 1.0) {
      throw std::invalid_argument("ema_beta must be finite and in (0, 1].");
    }
    if (!std::isfinite(config_.min_speedup_to_speculate) ||
        config_.min_speedup_to_speculate < 0.0) {
      throw std::invalid_argument("min_speedup_to_speculate must be finite and >= 0.");
    }
    reset();
  }

  static constexpr bool allows_tree_verify() noexcept {
    return kAllowTreeVerify;
  }

  // Exact geometric expectation of accepted tokens per step:
  //   E[tau(K, alpha)] = (1 - alpha^(K+1)) / (1 - alpha)
  // Handles alpha -> 1 cleanly without 0/0 cancellation.
  static double expected_accepted_tokens(int K, double alpha) noexcept {
    if (K <= 0) {
      return 1.0;
    }
    const double a = clamp_alpha(alpha);
    if (K <= 16) {
      // Exact Horner evaluation of sum_{i=0}^{K} a^i: faster than std::pow
      // and cancellation-free as a -> 1.
      double sum = 1.0;
      for (int i = 0; i < K; ++i) {
        sum = 1.0 + a * sum;
      }
      return sum;
    }
    const double one_minus_a = 1.0 - a;
    if (one_minus_a == 0.0) {
      return static_cast<double>(K) + 1.0;
    }
    if (one_minus_a < 1e-7) {
      if (K <= 1024) {
        double sum = 1.0;
        double term = 1.0;
        for (int i = 1; i <= K; ++i) {
          term *= a;
          sum += term;
        }
        return sum;
      }
      // O(1) cancellation-free form for huge K as alpha -> 1.
      const double kp1 = static_cast<double>(K) + 1.0;
      return -std::expm1(kp1 * std::log1p(-one_minus_a)) / one_minus_a;
    }
    return (1.0 - std::pow(a, static_cast<double>(K) + 1.0)) / one_minus_a;
  }

  // Net speedup relative to single-token autoregressive decode:
  //   net_speedup(K, alpha, c_draft, c_verify) = E[tau(K, alpha)] / (c_draft + c_verify)
  static double net_speedup(int K,
                            double alpha,
                            double c_draft,
                            double c_verify) noexcept {
    if (!std::isfinite(c_draft) || !std::isfinite(c_verify) ||
        c_draft < 0.0 || c_verify < 0.0) {
      return 0.0;
    }
    const double total_cost = c_draft + c_verify;
    if (!std::isfinite(total_cost) || total_cost <= 0.0) {
      return 0.0;
    }
    return expected_accepted_tokens(K, alpha) / total_cost;
  }

  void reset() noexcept {
    stats_[drafter_index(DrafterKind::SuffixV3)] = {
        clamp_alpha(config_.init_alpha_suffix_v3), 0, 0, 0};
    stats_[drafter_index(DrafterKind::MTP)] = {
        clamp_alpha(config_.init_alpha_mtp), 0, 0, 0};
    stats_[drafter_index(DrafterKind::DFlash2)] = {
        clamp_alpha(config_.init_alpha_dflash2), 0, 0, 0};
  }

  const Config& config() const noexcept { return config_; }

  double alpha_hat(DrafterKind drafter) const noexcept {
    if (drafter == DrafterKind::None) {
      return 0.0;
    }
    return stats_[drafter_index(drafter)].alpha_hat;
  }

  const DrafterStats& stats(DrafterKind drafter) const {
    if (drafter == DrafterKind::None) {
      throw std::invalid_argument("DrafterKind::None has no EMA stats.");
    }
    return stats_[drafter_index(drafter)];
  }

  void set_alpha_hat(DrafterKind drafter, double alpha) noexcept {
    if (drafter == DrafterKind::None) {
      return;
    }
    stats_[drafter_index(drafter)].alpha_hat = clamp_alpha(alpha);
  }

  // Updates EMA alpha_hat from an observed step acceptance rate in [0, 1].
  void record_alpha(DrafterKind drafter, double observed_alpha) noexcept {
    if (drafter == DrafterKind::None) {
      return;
    }
    auto& st = stats_[drafter_index(drafter)];
    const double obs = clamp_alpha(observed_alpha);
    st.alpha_hat =
        (1.0 - config_.ema_beta) * st.alpha_hat + config_.ema_beta * obs;
    ++st.updates;
  }

  // Updates EMA alpha_hat from (proposed_k, accepted_draft_tokens).
  // accepted_draft_tokens is the number of draft tokens accepted in [0, proposed_k].
  void record_observation(DrafterKind drafter,
                          int proposed_k,
                          int accepted_draft_tokens) noexcept {
    if (drafter == DrafterKind::None || proposed_k <= 0) {
      return;
    }
    const int clamped_acc = std::clamp(accepted_draft_tokens, 0, proposed_k);
    const double obs_alpha =
        static_cast<double>(clamped_acc) / static_cast<double>(proposed_k);
    auto& st = stats_[drafter_index(drafter)];
    st.total_proposed += static_cast<uint64_t>(proposed_k);
    st.total_accepted += static_cast<uint64_t>(clamped_acc);
    record_alpha(drafter, obs_alpha);
  }

  double draft_cost(DrafterKind drafter, int K) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(std::clamp(K, 0, kMaxDraftLen));
    switch (drafter) {
      case DrafterKind::None:
        return 0.0;
      case DrafterKind::SuffixV3:
        return config_.suffix_v3_draft_cost[idx];
      case DrafterKind::MTP:
        return config_.mtp_draft_cost[idx];
      case DrafterKind::DFlash2:
        return config_.dflash2_draft_cost[idx];
    }
    return 0.0;
  }

  double verify_cost(int K) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(std::clamp(K, 0, kMaxDraftLen));
    return config_.verify_cost[idx];
  }

  // Computes the minimum acceptance rate alpha* in [0, 1] required for
  // (drafter, K) to reach break-even (net_speedup >= min_speedup_to_speculate).
  // Returns > 1.0 if break-even is unreachable even at alpha = 1.0.
  double break_even_alpha(DrafterKind drafter, int K) const noexcept {
    if (drafter == DrafterKind::None || K <= 0) {
      return 0.0;
    }
    const double c_d = draft_cost(drafter, K);
    const double c_v = verify_cost(K);
    const double target_speedup = config_.min_speedup_to_speculate;
    if (net_speedup(K, 1.0, c_d, c_v) < target_speedup) {
      return 1.1;  // Unreachable
    }
    if (net_speedup(K, 0.0, c_d, c_v) >= target_speedup) {
      return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int iter = 0; iter < 60; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (net_speedup(K, mid, c_d, c_v) >= target_speedup) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return hi;
  }

  // Dynamically selects the optimal (drafter, K in 0..3) maximizing net_speedup.
  // Automatically degrades K (including down to K=0 / DrafterKind::None) when
  // acceptance rates drop below break-even.
  Decision select_best(const StepContext& ctx) const noexcept {
    const int capped_max_k = std::clamp(ctx.max_k, kMinDraftLen, kMaxDraftLen);

    // Baseline: K = 0 (standard autoregressive decode, no speculation).
    Decision best;
    best.drafter = DrafterKind::None;
    best.k = 0;
    best.alpha_hat = 0.0;
    best.expected_tokens = 1.0;
    best.draft_cost = 0.0;
    best.verify_cost = verify_cost(0);
    best.net_speedup = net_speedup(0, 0.0, 0.0, best.verify_cost);
    best.tree_verify_allowed = kAllowTreeVerify;

    double best_score = std::max(best.net_speedup, config_.min_speedup_to_speculate);

    auto evaluate_drafter = [&](DrafterKind kind, int avail_k) {
      if (avail_k <= 0) {
        return;
      }
      const double a = alpha_hat(kind);
      const int limit_k = std::min(capped_max_k, avail_k);
      double e_tau = 1.0;
      for (int k = 1; k <= limit_k; ++k) {
        e_tau = 1.0 + a * e_tau;  // Bit-identical Horner step to expected_accepted_tokens(k, a)
        const double c_d = draft_cost(kind, k);
        const double c_v = verify_cost(k);
        double sp = 0.0;
        if (std::isfinite(c_d) && std::isfinite(c_v) && c_d >= 0.0 && c_v >= 0.0) {
          const double total_cost = c_d + c_v;
          if (std::isfinite(total_cost) && total_cost > 0.0) {
            sp = e_tau / total_cost;
          }
        }
        if (sp > best_score) {
          best_score = sp;
          best.drafter = kind;
          best.k = k;
          best.alpha_hat = a;
          best.expected_tokens = e_tau;
          best.draft_cost = c_d;
          best.verify_cost = c_v;
          best.net_speedup = sp;
          best.tree_verify_allowed = kAllowTreeVerify;
        }
      }
    };

    evaluate_drafter(DrafterKind::SuffixV3,
                     std::clamp(ctx.suffix_available_k, 0, capped_max_k));
    if (ctx.mtp_available) {
      evaluate_drafter(DrafterKind::MTP, capped_max_k);
    }
    if (ctx.dflash2_available) {
      evaluate_drafter(DrafterKind::DFlash2, capped_max_k);
    }

    return best;
  }

  Decision select_best(int suffix_available_k = 0,
                       bool mtp_available = true,
                       bool dflash2_available = true) const noexcept {
    StepContext ctx;
    ctx.suffix_available_k = suffix_available_k;
    ctx.mtp_available = mtp_available;
    ctx.dflash2_available = dflash2_available;
    ctx.max_k = kMaxDraftLen;
    return select_best(ctx);
  }

 private:
  static double clamp_alpha(double a) noexcept {
    if (std::isnan(a) || a < 0.0) {
      return 0.0;
    }
    if (a > 1.0) {
      return 1.0;
    }
    return a;
  }

  static constexpr std::size_t drafter_index(DrafterKind kind) noexcept {
    switch (kind) {
      case DrafterKind::SuffixV3:
        return 0;
      case DrafterKind::MTP:
        return 1;
      case DrafterKind::DFlash2:
        return 2;
      case DrafterKind::None:
        return 0;
    }
    return 0;
  }

  Config config_;
  std::array<DrafterStats, kNumActiveDrafters> stats_{};
};

}  // namespace strata::mix
