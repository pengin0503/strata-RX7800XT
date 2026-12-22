#pragma once

// Wave s11p52: Quest Non-Eviction Page-Pruned KV Selector (arXiv:2406.10774).
// Ported from dai8647/RedStrata@abb1653fd411bfa829a788a91be4acaf5e718606.
// Opt-in (default OFF): 100% rollback-safe (non-eviction), pins sink + recent pages,
// computes exact per-page upper bounds from elementwise Min/Max vectors, and uses
// order-preserving IEEE-754 float -> uint32 keys for deterministic top-K page selection.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::glimmer::quest_prune {

inline constexpr bool kDefaultEnableQuestPagePrune = false;
inline constexpr uint32_t kQuestPageTokens = 64U;
inline constexpr uint32_t kQuestDefaultKeepPages = 128U;   // 8,192 candidate tokens
inline constexpr uint32_t kQuestDefaultSinkPages = 4U;     // 256 sink tokens pinned
inline constexpr uint32_t kQuestDefaultRecentPages = 16U;  // 1,024 recent tokens pinned

// Order-preserving IEEE-754 float -> uint32 mapping for radix thresholding.
[[nodiscard]] inline uint32_t float_to_sortable_u32(float v) noexcept {
  if (!std::isfinite(v)) {
    return (v > 0.0f) ? 0xFFFFFFFFU : 0x00000000U;
  }
  if (v == 0.0f) {
    v = 0.0f;  // canonicalize -0.0f -> +0.0f
  }
  uint32_t u = 0U;
  std::memcpy(&u, &v, sizeof(u));
  return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

struct QuestPageBounds {
  std::vector<float> min_vec;  // [dim]
  std::vector<float> max_vec;  // [dim]
  uint32_t valid_tokens = 0U;
};

struct QuestPagePruner {
  uint32_t dim = 0U;
  uint32_t sink_pages = kQuestDefaultSinkPages;
  uint32_t recent_pages = kQuestDefaultRecentPages;
  uint32_t keep_pages = kQuestDefaultKeepPages;
  std::vector<QuestPageBounds> pages;

  explicit QuestPagePruner(uint32_t head_dim,
                           uint32_t keep_p = kQuestDefaultKeepPages,
                           uint32_t sink_p = kQuestDefaultSinkPages,
                           uint32_t recent_p = kQuestDefaultRecentPages)
      : dim(head_dim), sink_pages(sink_p), recent_pages(recent_p), keep_pages(keep_p) {}

  // Rollback-safe exact recomputation of page `page_idx` over [t0, min(t0+64, valid_end)).
  void update_page(uint32_t page_idx, const float* k_tokens, uint32_t valid_end) {
    if (dim == 0U || k_tokens == nullptr) return;
    if (page_idx >= pages.size()) {
      pages.resize(static_cast<size_t>(page_idx) + 1U);
    }
    const uint64_t t0_64 = static_cast<uint64_t>(page_idx) * static_cast<uint64_t>(kQuestPageTokens);
    const uint64_t t1_64 = std::min<uint64_t>(t0_64 + static_cast<uint64_t>(kQuestPageTokens),
                                              static_cast<uint64_t>(valid_end));
    auto& pg = pages[page_idx];
    pg.min_vec.assign(dim, std::numeric_limits<float>::infinity());
    pg.max_vec.assign(dim, -std::numeric_limits<float>::infinity());
    if (t1_64 <= t0_64) {
      pg.valid_tokens = 0U;
      pg.min_vec.assign(dim, 0.0f);
      pg.max_vec.assign(dim, 0.0f);
      return;
    }
    pg.valid_tokens = static_cast<uint32_t>(t1_64 - t0_64);
    for (uint64_t t = t0_64; t < t1_64; ++t) {
      const float* row = k_tokens + static_cast<size_t>(t) * dim;
      for (uint32_t d = 0; d < dim; ++d) {
        const float v = std::isfinite(row[d]) ? row[d] : 0.0f;
        pg.min_vec[d] = std::min(pg.min_vec[d], v);
        pg.max_vec[d] = std::max(pg.max_vec[d], v);
      }
    }
  }

  // Exact per-page upper bound: sum_d max(q[d] * mn[d], q[d] * mx[d]) * inv_scale.
  [[nodiscard]] float page_upper_bound(uint32_t page_idx, const float* q, float inv_scale) const noexcept {
    if (page_idx >= pages.size() || q == nullptr || dim == 0U || !std::isfinite(inv_scale) || inv_scale <= 0.0f) {
      return -std::numeric_limits<float>::infinity();
    }
    const auto& pg = pages[page_idx];
    if (pg.valid_tokens == 0U || pg.min_vec.size() != dim || pg.max_vec.size() != dim) {
      return -std::numeric_limits<float>::infinity();
    }
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
      const float qd = std::isfinite(q[d]) ? q[d] : 0.0f;
      const float p0 = qd * pg.min_vec[d];
      const float p1 = qd * pg.max_vec[d];
      acc += std::max(p0, p1);
    }
    const float ub = acc * inv_scale;
    return std::isfinite(ub) ? ub : -std::numeric_limits<float>::infinity();
  }

  // Select up to `keep_pages` page indices in ascending order.
  // Always pins [0, sink_pages) and [total_pages - recent_pages, total_pages).
  [[nodiscard]] std::vector<uint32_t> select_pages(uint32_t total_tokens,
                                                   const float* q,
                                                   float inv_scale) const {
    std::vector<uint32_t> selected;
    if (total_tokens == 0U) return selected;
    const uint32_t total_pages = ((total_tokens - 1U) / kQuestPageTokens) + 1U;
    const uint32_t bounded_pages = std::min<uint32_t>(total_pages, static_cast<uint32_t>(pages.size()));
    if (bounded_pages <= keep_pages) {
      selected.reserve(bounded_pages);
      for (uint32_t p = 0; p < bounded_pages; ++p) selected.push_back(p);
      return selected;
    }

    const uint32_t n_sink = std::min(sink_pages, bounded_pages);
    const uint32_t recent_start =
        (bounded_pages > recent_pages) ? std::max(n_sink, bounded_pages - recent_pages) : n_sink;
    const uint32_t pinned = n_sink + (bounded_pages - recent_start);
    const uint32_t need_mid = (keep_pages > pinned) ? (keep_pages - pinned) : 0U;

    for (uint32_t p = 0; p < n_sink; ++p) selected.push_back(p);

    if (need_mid > 0U && recent_start > n_sink) {
      struct ScoredPage {
        uint32_t key;
        uint32_t page_idx;
      };
      std::vector<ScoredPage> mid;
      mid.reserve(recent_start - n_sink);
      for (uint32_t p = n_sink; p < recent_start; ++p) {
        mid.push_back({float_to_sortable_u32(page_upper_bound(p, q, inv_scale)), p});
      }
      const size_t take = std::min<size_t>(need_mid, mid.size());
      std::partial_sort(
          mid.begin(), mid.begin() + static_cast<std::ptrdiff_t>(take), mid.end(),
          [](const ScoredPage& a, const ScoredPage& b) {
            return (a.key != b.key) ? (a.key > b.key) : (a.page_idx < b.page_idx);
          });
      for (size_t i = 0; i < take; ++i) {
        selected.push_back(mid[i].page_idx);
      }
    }

    for (uint32_t p = recent_start; p < bounded_pages; ++p) selected.push_back(p);
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    return selected;
  }
};

}  // namespace strata::glimmer::quest_prune
