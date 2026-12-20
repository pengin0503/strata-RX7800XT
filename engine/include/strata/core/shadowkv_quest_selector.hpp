// SPDX-License-Identifier: MIT
// engine/include/strata/core/shadowkv_quest_selector.hpp
// ShadowKV + QUEST long-context sparse KV page selector & CPU-RAM -> GPU V-page gather planner (0-SSD PASS).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "sota_common_primitives.hpp"

namespace strata::core {

inline constexpr const char* kShadowKvQuestEnvVar = "STRATA_SHADOWKV_QUEST";

namespace shadowkv_quest_detail {

inline bool is_finite_vec(const float* data, std::size_t n) noexcept {
  if (data == nullptr) return false;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

}  // namespace shadowkv_quest_detail

inline bool shadowkv_quest_enabled() noexcept {
  return !sota_common::runtime_invariants_violated() &&
         sota_common::env_flag_enabled(kShadowKvQuestEnvVar);
}

inline bool shadowkv_dynamic_demotion_enabled() noexcept {
  return !sota_common::runtime_invariants_violated() &&
         sota_common::env_flag_enabled("STRATA_KV_DYNAMIC_DEMOTION");
}

// Incremental per-page Key min/max bounding-box index for exact QUEST upper-bound scoring.
class QuestPageIndex {
 public:
  explicit QuestPageIndex(uint32_t head_dim = 128, uint32_t page_size = 16) noexcept
      : head_dim_(head_dim), page_size_(page_size) {}

  void reset() noexcept {
    k_min_.clear();
    k_max_.clear();
    page_token_counts_.clear();
    total_tokens_ = 0;
  }

  void reserve_pages(uint32_t expected_pages) {
    if (head_dim_ == 0 || expected_pages == 0) return;
    // Cap speculative pre-reservation at 1M pages / 256 MiB per index vector to prevent OOM/ASan abort.
    constexpr std::size_t kMaxReservePages = 1u << 20;
    constexpr std::size_t kMaxReserveBytes = 256u * 1024u * 1024u;
    const std::size_t pages_sz = static_cast<std::size_t>(expected_pages);
    const std::size_t dim_sz = static_cast<std::size_t>(head_dim_);
    if (pages_sz > kMaxReservePages) return;
    const std::size_t max_elems = (std::min)(k_min_.max_size(), k_max_.max_size());
    if (pages_sz > max_elems / dim_sz || pages_sz > page_token_counts_.max_size()) return;
    const std::size_t elems = pages_sz * dim_sz;
    if (elems > kMaxReserveBytes / sizeof(float)) return;
    k_min_.reserve(elems);
    k_max_.reserve(elems);
    page_token_counts_.reserve(pages_sz);
  }

  bool append_key(const float* key, std::size_t dim) {
    if (head_dim_ == 0 || page_size_ == 0 || key == nullptr ||
        dim != static_cast<std::size_t>(head_dim_) ||
        !shadowkv_quest_detail::is_finite_vec(key, dim)) {
      return false;
    }

    if (page_token_counts_.empty() || page_token_counts_.back() >= page_size_) {
      if (page_token_counts_.size() >= static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
      }
      const std::size_t offset = k_min_.size();
      const std::size_t max_elems = (std::min)(k_min_.max_size(), k_max_.max_size());
      if (dim > max_elems - offset) return false;
      const std::size_t new_elems = offset + dim;
      k_min_.reserve(new_elems);
      k_max_.reserve(new_elems);
      page_token_counts_.reserve(page_token_counts_.size() + 1);
      k_min_.resize(new_elems);
      k_max_.resize(new_elems);
      std::memcpy(k_min_.data() + offset, key, dim * sizeof(float));
      std::memcpy(k_max_.data() + offset, key, dim * sizeof(float));
      page_token_counts_.push_back(1);
    } else {
      const std::size_t offset = (page_token_counts_.size() - 1) * dim;
      float* pmin = k_min_.data() + offset;
      float* pmax = k_max_.data() + offset;
      for (std::size_t d = 0; d < dim; ++d) {
        const float v = key[d];
        if (v < pmin[d]) pmin[d] = v;
        if (v > pmax[d]) pmax[d] = v;
      }
      ++page_token_counts_.back();
    }

    ++total_tokens_;
    return true;
  }

  bool append_key(std::span<const float> key) { return append_key(key.data(), key.size()); }

  std::size_t append_keys_batch(const float* keys, std::size_t num_tokens, std::size_t dim) {
    if (keys == nullptr || dim != static_cast<std::size_t>(head_dim_) || head_dim_ == 0 || page_size_ == 0) {
      return 0;
    }
    std::size_t appended = 0;
    for (std::size_t i = 0; i < num_tokens; ++i) {
      if (append_key(keys + i * dim, dim)) ++appended;
    }
    return appended;
  }

  float score_page(const float* query, std::size_t dim, uint32_t page_id) const noexcept {
    if (head_dim_ == 0 || query == nullptr || dim != static_cast<std::size_t>(head_dim_) ||
        page_id >= page_token_counts_.size() || page_token_counts_[page_id] == 0 ||
        !shadowkv_quest_detail::is_finite_vec(query, dim)) {
      return -std::numeric_limits<float>::infinity();
    }
    return score_page_unchecked_finite(query, page_id);
  }

  float score_page(std::span<const float> query, uint32_t page_id) const noexcept {
    return score_page(query.data(), query.size(), page_id);
  }

  bool score_all_pages(const float* query, std::size_t dim, std::vector<float>& out_scores) const {
    out_scores.clear();
    if (head_dim_ == 0 || page_token_counts_.empty() || query == nullptr ||
        dim != static_cast<std::size_t>(head_dim_) ||
        !shadowkv_quest_detail::is_finite_vec(query, dim)) {
      return false;
    }
    const uint32_t pages = num_pages();
    out_scores.resize(pages);
    for (uint32_t p = 0; p < pages; ++p) out_scores[p] = score_page_unchecked_finite(query, p);
    return true;
  }

  bool score_all_pages(std::span<const float> query, std::vector<float>& out_scores) const {
    return score_all_pages(query.data(), query.size(), out_scores);
  }

  uint32_t head_dim() const noexcept { return head_dim_; }
  uint32_t page_size() const noexcept { return page_size_; }
  uint32_t num_pages() const noexcept { return static_cast<uint32_t>(page_token_counts_.size()); }
  uint64_t total_tokens() const noexcept { return total_tokens_; }
  bool empty() const noexcept { return page_token_counts_.empty(); }

  uint32_t page_token_count(uint32_t page_id) const noexcept {
    return (page_id < page_token_counts_.size()) ? page_token_counts_[page_id] : 0;
  }

  std::span<const float> page_k_min(uint32_t page_id) const noexcept {
    if (page_id >= page_token_counts_.size() || head_dim_ == 0) return {};
    return {k_min_.data() + static_cast<std::size_t>(page_id) * head_dim_, head_dim_};
  }

  std::span<const float> page_k_max(uint32_t page_id) const noexcept {
    if (page_id >= page_token_counts_.size() || head_dim_ == 0) return {};
    return {k_max_.data() + static_cast<std::size_t>(page_id) * head_dim_, head_dim_};
  }

 private:
  float score_page_unchecked_finite(const float* query, uint32_t page_id) const noexcept {
    const std::size_t dim = static_cast<std::size_t>(head_dim_);
    const std::size_t offset = static_cast<std::size_t>(page_id) * dim;
    const float* pmin = k_min_.data() + offset;
    const float* pmax = k_max_.data() + offset;

    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double qd = static_cast<double>(query[d]);
      const double prod_min = qd * static_cast<double>(pmin[d]);
      const double prod_max = qd * static_cast<double>(pmax[d]);
      acc += (prod_min >= prod_max) ? prod_min : prod_max;
    }

    constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(acc)) return (acc > 0.0) ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    if (acc > kFltMax) return std::numeric_limits<float>::max();
    if (acc < -kFltMax) return -std::numeric_limits<float>::max();
    return static_cast<float>(acc);
  }

  uint32_t head_dim_ = 0;
  uint32_t page_size_ = 0;
  uint64_t total_tokens_ = 0;
  std::vector<float> k_min_;
  std::vector<float> k_max_;
  std::vector<uint32_t> page_token_counts_;
};

struct ShadowKvSelectorConfig {
  uint32_t top_k_pages = 64;
  uint32_t sink_pages = 2;
  uint32_t recent_pages = 4;
  uint32_t num_kv_heads = 8;
  uint32_t v_head_dim = 0;          // 0 => infer from QuestPageIndex::head_dim()
  uint32_t v_element_bytes = 2;     // Default 2 = FP16/BF16
  uint64_t max_transfer_bytes = 0;  // 0 = uncapped
};

struct ShadowKvSelectionResult {
  std::vector<uint32_t> selected_page_ids;
  std::vector<float> selected_scores;
  uint32_t total_pages = 0;
  uint32_t pinned_sink_pages = 0;
  uint32_t pinned_recent_pages = 0;
  uint32_t dynamic_selected_pages = 0;
  uint64_t bytes_per_v_page = 0;
  uint64_t v_transfer_bytes = 0;
  uint64_t dense_v_bytes = 0;
  uint64_t saved_v_bytes = 0;
  double sparsity_ratio = 0.0;
  bool query_valid = true;
  bool zero_ssd_pass = true;
};

class ShadowKvSparseSelector {
 public:
  explicit ShadowKvSparseSelector(ShadowKvSelectorConfig cfg = {}) noexcept : cfg_(cfg) {}

  const ShadowKvSelectorConfig& config() const noexcept { return cfg_; }
  void set_config(ShadowKvSelectorConfig cfg) noexcept { cfg_ = cfg; }

  uint64_t compute_bytes_per_v_page(const QuestPageIndex& index) const noexcept {
    const uint64_t v_dim = (cfg_.v_head_dim > 0) ? static_cast<uint64_t>(cfg_.v_head_dim)
                                                 : static_cast<uint64_t>(index.head_dim());
    uint64_t bytes = sota_common::saturating_mul_u64(
        static_cast<uint64_t>(index.page_size()), static_cast<uint64_t>(cfg_.num_kv_heads));
    bytes = sota_common::saturating_mul_u64(bytes, v_dim);
    return sota_common::saturating_mul_u64(bytes, static_cast<uint64_t>(cfg_.v_element_bytes));
  }

  ShadowKvSelectionResult select_pages(const QuestPageIndex& index,
                                       const float* query,
                                       std::size_t dim) const {
    ShadowKvSelectionResult result;
    const uint32_t total_pages = index.num_pages();
    result.total_pages = total_pages;
    result.bytes_per_v_page = compute_bytes_per_v_page(index);
    result.dense_v_bytes = sota_common::saturating_mul_u64(
        static_cast<uint64_t>(total_pages), result.bytes_per_v_page);
    result.zero_ssd_pass = true;

    const bool query_ok = (index.head_dim() > 0 && query != nullptr &&
                           dim == static_cast<std::size_t>(index.head_dim()) &&
                           shadowkv_quest_detail::is_finite_vec(query, dim));
    result.query_valid = query_ok;

    if (total_pages == 0) {
      result.sparsity_ratio = 0.0;
      return result;
    }

    uint32_t effective_budget = (std::min)(cfg_.top_k_pages, total_pages);
    if (cfg_.max_transfer_bytes > 0 && result.bytes_per_v_page > 0) {
      const uint64_t byte_capped = cfg_.max_transfer_bytes / result.bytes_per_v_page;
      if (byte_capped < static_cast<uint64_t>(effective_budget)) {
        effective_budget = static_cast<uint32_t>(byte_capped);
      }
    }

    if (effective_budget == 0) {
      result.v_transfer_bytes = 0;
      result.saved_v_bytes = result.dense_v_bytes;
      result.sparsity_ratio = 1.0;
      return result;
    }

    const uint32_t sink_end = (std::min)(cfg_.sink_pages, total_pages);
    const uint32_t recent_begin = (cfg_.recent_pages >= total_pages) ? 0u : (total_pages - cfg_.recent_pages);

    std::vector<uint8_t> is_pinned(total_pages, 0);
    std::vector<uint32_t> chosen_ids;
    chosen_ids.reserve(effective_budget);

    for (uint32_t p = 0; p < sink_end && chosen_ids.size() < effective_budget; ++p) {
      is_pinned[p] = 1;
      chosen_ids.push_back(p);
      ++result.pinned_sink_pages;
    }

    if (chosen_ids.size() < effective_budget && recent_begin < total_pages) {
      const uint32_t remaining = effective_budget - static_cast<uint32_t>(chosen_ids.size());
      uint32_t added_recent = 0;
      for (uint32_t p = total_pages; p > recent_begin && added_recent < remaining; --p) {
        const uint32_t pid = p - 1;
        if (!is_pinned[pid]) {
          is_pinned[pid] = 1;
          chosen_ids.push_back(pid);
          ++result.pinned_recent_pages;
          ++added_recent;
        }
      }
    }

    std::vector<float> all_scores;
    const bool scored = query_ok && index.score_all_pages(query, dim, all_scores) &&
                        all_scores.size() == total_pages;

    if (scored && chosen_ids.size() < effective_budget) {
      const uint32_t dynamic_slots = effective_budget - static_cast<uint32_t>(chosen_ids.size());
      struct ScoredPage {
        float score;
        uint32_t page_id;
      };
      std::vector<ScoredPage> candidates;
      candidates.reserve(total_pages - chosen_ids.size());
      for (uint32_t p = 0; p < total_pages; ++p) {
        if (!is_pinned[p]) candidates.push_back(ScoredPage{all_scores[p], p});
      }
      const std::size_t take = (std::min<std::size_t>)(dynamic_slots, candidates.size());
      if (take > 0) {
        auto cmp = [](const ScoredPage& a, const ScoredPage& b) noexcept {
          return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
        };
        if (take < candidates.size()) {
          std::nth_element(candidates.begin(),
                           candidates.begin() + static_cast<std::ptrdiff_t>(take),
                           candidates.end(), cmp);
        }
        for (std::size_t i = 0; i < take; ++i) chosen_ids.push_back(candidates[i].page_id);
        result.dynamic_selected_pages = static_cast<uint32_t>(take);
      }
    }

    std::sort(chosen_ids.begin(), chosen_ids.end());
    result.selected_page_ids = std::move(chosen_ids);
    result.selected_scores.resize(result.selected_page_ids.size());
    for (std::size_t i = 0; i < result.selected_page_ids.size(); ++i) {
      const uint32_t pid = result.selected_page_ids[i];
      result.selected_scores[i] = (query_ok && pid < all_scores.size()) ? all_scores[pid] : 0.0f;
    }

    finalize_budget_metrics(result);
    return result;
  }

  ShadowKvSelectionResult select_pages(const QuestPageIndex& index,
                                       std::span<const float> query) const {
    return select_pages(index, query.data(), query.size());
  }

  ShadowKvSelectionResult select_pages_if_enabled(const QuestPageIndex& index,
                                                  const float* query,
                                                  std::size_t dim) const {
    if (shadowkv_quest_enabled()) return select_pages(index, query, dim);

    ShadowKvSelectionResult dense;
    const uint32_t total_pages = index.num_pages();
    dense.total_pages = total_pages;
    dense.bytes_per_v_page = compute_bytes_per_v_page(index);
    dense.dense_v_bytes = sota_common::saturating_mul_u64(
        static_cast<uint64_t>(total_pages), dense.bytes_per_v_page);
    dense.zero_ssd_pass = true;

    const bool query_ok = (index.head_dim() > 0 && query != nullptr &&
                           dim == static_cast<std::size_t>(index.head_dim()) &&
                           shadowkv_quest_detail::is_finite_vec(query, dim));
    dense.query_valid = query_ok;

    dense.selected_page_ids.resize(total_pages);
    for (uint32_t p = 0; p < total_pages; ++p) dense.selected_page_ids[p] = p;
    if (!query_ok || total_pages == 0 ||
        !index.score_all_pages(query, dim, dense.selected_scores) ||
        dense.selected_scores.size() != total_pages) {
      dense.selected_scores.assign(total_pages, 0.0f);
    }
    finalize_budget_metrics(dense);
    return dense;
  }

  ShadowKvSelectionResult select_pages_if_enabled(const QuestPageIndex& index,
                                                  std::span<const float> query) const {
    return select_pages_if_enabled(index, query.data(), query.size());
  }

 private:
  static void finalize_budget_metrics(ShadowKvSelectionResult& result) noexcept {
    const uint64_t selected_count = static_cast<uint64_t>(result.selected_page_ids.size());
    result.v_transfer_bytes = sota_common::saturating_mul_u64(selected_count, result.bytes_per_v_page);
    result.saved_v_bytes = (result.dense_v_bytes >= result.v_transfer_bytes)
                               ? (result.dense_v_bytes - result.v_transfer_bytes)
                               : 0ULL;
    result.sparsity_ratio = (result.total_pages > 0)
                                ? (1.0 - static_cast<double>(selected_count) / static_cast<double>(result.total_pages))
                                : 0.0;
  }

  ShadowKvSelectorConfig cfg_;
};


struct ShadowKvHotColdTransition {
  std::vector<uint32_t> promote_to_hot;
  std::vector<uint32_t> demote_to_cold;
  std::vector<uint32_t> pinned_needle_pages;
  uint32_t hot_count_after = 0;
  uint32_t cold_count_after = 0;
  bool zero_leak_verified = true;
};

/// Attention-score-driven dynamic hot/cold promotion & demotion planner using QUEST upper-bound
/// scores, protecting sink, recent local-window, and high-score needle pages from demotion.
inline ShadowKvHotColdTransition plan_shadowkv_hot_cold_transitions(
    const ShadowKvSparseSelector& selector,
    const QuestPageIndex& index,
    const float* query,
    std::size_t dim,
    const std::vector<uint8_t>& current_hot_mask,
    uint32_t hot_page_budget,
    float needle_score_threshold = 4.0f) {
  ShadowKvHotColdTransition out;
  const uint32_t total_pages = index.num_pages();
  if (total_pages == 0 || current_hot_mask.size() != total_pages) {
    out.zero_leak_verified = (total_pages == 0);
    return out;
  }

  const auto& cfg = selector.config();
  const uint32_t budget = (std::min)(hot_page_budget, total_pages);
  const uint32_t sink_end = (std::min)(cfg.sink_pages, total_pages);
  const uint32_t recent_begin = (cfg.recent_pages >= total_pages) ? 0u : (total_pages - cfg.recent_pages);

  std::vector<float> scores;
  const bool scored = index.score_all_pages(query, dim, scores);

  std::vector<uint8_t> target_hot(total_pages, 0);
  uint32_t hot_used = 0;

  // 1. Pin sink pages.
  for (uint32_t p = 0; p < sink_end && hot_used < budget; ++p) {
    target_hot[p] = 1;
    ++hot_used;
  }
  // 2. Pin recent local-window pages.
  for (uint32_t p = total_pages; p > recent_begin && hot_used < budget; --p) {
    const uint32_t pid = p - 1;
    if (!target_hot[pid]) {
      target_hot[pid] = 1;
      ++hot_used;
    }
  }
  // 3. Pin high-score needle pages and rank remaining pages by QUEST score.
  if (scored && hot_used < budget) {
    struct Cand { float score; uint32_t pid; bool is_needle; };
    std::vector<Cand> cands;
    cands.reserve(total_pages - hot_used);
    for (uint32_t p = 0; p < total_pages; ++p) {
      if (target_hot[p]) continue;
      const float sc = std::isfinite(scores[p]) ? scores[p] : -std::numeric_limits<float>::infinity();
      const bool needle = std::isfinite(needle_score_threshold) && sc >= needle_score_threshold;
      cands.push_back(Cand{sc, p, needle});
    }
    auto cand_better = [](const Cand& a, const Cand& b) noexcept {
      if (a.is_needle != b.is_needle) return a.is_needle > b.is_needle;
      if (a.score != b.score) return a.score > b.score;
      return a.pid < b.pid;
    };
    const std::size_t need = (std::min<std::size_t>)(budget - hot_used, cands.size());
    if (need < cands.size()) {
      std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(need), cands.end(), cand_better);
      cands.resize(need);
    }
    std::sort(cands.begin(), cands.end(), cand_better);
    for (const auto& c : cands) {
      if (hot_used >= budget) break;
      target_hot[c.pid] = 1;
      ++hot_used;
      if (c.is_needle) out.pinned_needle_pages.push_back(c.pid);
    }
  }

  for (uint32_t p = 0; p < total_pages; ++p) {
    const bool was_hot = (current_hot_mask[p] != 0);
    const bool now_hot = (target_hot[p] != 0);
    if (!was_hot && now_hot) out.promote_to_hot.push_back(p);
    if (was_hot && !now_hot) out.demote_to_cold.push_back(p);
    if (now_hot) ++out.hot_count_after;
    else ++out.cold_count_after;
  }
  out.zero_leak_verified = (out.hot_count_after + out.cold_count_after == total_pages) &&
                           (out.hot_count_after <= budget);
  return out;
}

}  // namespace strata::core
