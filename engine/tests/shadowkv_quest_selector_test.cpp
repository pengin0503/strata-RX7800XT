// SPDX-License-Identifier: MIT
// engine/tests/shadowkv_quest_selector_test.cpp
//
// Standalone C++20 unit test for Pack 20 Lane 3 (Track B: SOTA Harvest Wave 2):
// ShadowKV (ICML 2025) + QUEST Query-Aware Sparse KV Page Selector.

#include "strata/core/shadowkv_quest_selector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& name) {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << name << "\n";
  } else {
    ++g_failed;
    std::cerr << "[FAIL] " << name << "\n";
  }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

double exact_dot_f64(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return s;
}

bool is_strictly_sorted_unique(const std::vector<uint32_t>& ids) {
  for (std::size_t i = 1; i < ids.size(); ++i) {
    if (ids[i] <= ids[i - 1]) {
      return false;
    }
  }
  return true;
}

bool contains_id(const std::vector<uint32_t>& ids, uint32_t target) {
  return std::binary_search(ids.begin(), ids.end(), target);
}

// ---------------------------------------------------------------------------
// 1. Dynamic environment toggle tests (never static-const cached)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
  set_env_var(kShadowKvQuestEnvVar, nullptr);
  check(!shadowkv_quest_enabled(), "env_default_off_when_unset");

  set_env_var(kShadowKvQuestEnvVar, "1");
  check(shadowkv_quest_enabled(), "env_on_with_1");

  set_env_var(kShadowKvQuestEnvVar, "0");
  check(!shadowkv_quest_enabled(), "env_off_with_0_dynamic_flip");

  set_env_var(kShadowKvQuestEnvVar, "true");
  check(shadowkv_quest_enabled(), "env_on_with_true");

  set_env_var(kShadowKvQuestEnvVar, "ON");
  check(shadowkv_quest_enabled(), "env_on_with_ON_case_insensitive");

  set_env_var(kShadowKvQuestEnvVar, "Yes");
  check(shadowkv_quest_enabled(), "env_on_with_Yes_case_insensitive");

  set_env_var(kShadowKvQuestEnvVar, "false");
  check(!shadowkv_quest_enabled(), "env_off_with_false");

  set_env_var(kShadowKvQuestEnvVar, "");
  check(!shadowkv_quest_enabled(), "env_off_with_empty");

  // Verify select_pages_if_enabled gates behavior dynamically.
  QuestPageIndex idx(8, 4);
  std::vector<float> k(8, 1.0f);
  for (int i = 0; i < 40; ++i) {
    idx.append_key(k);
  }
  std::vector<float> q(8, 1.0f);
  ShadowKvSelectorConfig cfg;
  cfg.top_k_pages = 3;
  cfg.sink_pages = 1;
  cfg.recent_pages = 1;
  ShadowKvSparseSelector selector(cfg);

  set_env_var(kShadowKvQuestEnvVar, nullptr);
  auto dense_res = selector.select_pages_if_enabled(idx, q);
  check(dense_res.selected_page_ids.size() == 10 && dense_res.sparsity_ratio == 0.0,
        "env_gated_dense_fallback_when_off");

  set_env_var(kShadowKvQuestEnvVar, "1");
  auto sparse_res = selector.select_pages_if_enabled(idx, q);
  check(sparse_res.selected_page_ids.size() == 3 &&
            std::fabs(sparse_res.sparsity_ratio - 0.7) < 1e-9,
        "env_gated_sparse_selection_when_on");

  set_env_var(kShadowKvQuestEnvVar, nullptr);
}

// ---------------------------------------------------------------------------
// 2. Incremental QuestPageIndex bounding boxes & partial pages
// ---------------------------------------------------------------------------
void test_incremental_page_index() {
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kPageSize = 4;
  QuestPageIndex idx(kDim, kPageSize);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

  // Append 10 tokens => 3 pages (4, 4, 2 tokens).
  std::vector<std::vector<float>> tokens(10, std::vector<float>(kDim));
  for (auto& t : tokens) {
    for (float& v : t) v = dist(rng);
    idx.append_key(t);
  }

  check(idx.total_tokens() == 10 && idx.num_pages() == 3, "index_page_count_with_partial_tail");
  check(idx.page_token_count(0) == 4 && idx.page_token_count(1) == 4 &&
            idx.page_token_count(2) == 2 && idx.page_token_count(3) == 0,
        "index_per_page_token_counts");

  bool bounds_exact = true;
  for (uint32_t p = 0; p < 3; ++p) {
    auto pmin = idx.page_k_min(p);
    auto pmax = idx.page_k_max(p);
    if (pmin.size() != kDim || pmax.size() != kDim) {
      bounds_exact = false;
      break;
    }
    const std::size_t start = p * kPageSize;
    const std::size_t end = std::min<std::size_t>(start + kPageSize, tokens.size());
    for (uint32_t d = 0; d < kDim; ++d) {
      float expected_min = tokens[start][d];
      float expected_max = tokens[start][d];
      for (std::size_t t = start + 1; t < end; ++t) {
        expected_min = std::min(expected_min, tokens[t][d]);
        expected_max = std::max(expected_max, tokens[t][d]);
      }
      if (pmin[d] != expected_min || pmax[d] != expected_max) {
        bounds_exact = false;
      }
    }
  }
  check(bounds_exact, "index_exact_elementwise_k_min_k_max");

  idx.reset();
  check(idx.empty() && idx.num_pages() == 0 && idx.total_tokens() == 0, "index_reset_clears_state");
}

// ---------------------------------------------------------------------------
// 3. Mathematical QUEST upper-bound guarantee: quest_score >= true_max_dot
// ---------------------------------------------------------------------------
void test_quest_upper_bound_property() {
  std::mt19937 rng(20250501);
  std::normal_distribution<float> norm(0.0f, 1.5f);

  // Test both page_size=16 (dim=128) and page_size=32 (dim=64).
  const uint32_t configs[2][3] = {
      {128, 16, 120},  // dim, page_size, num_pages
      {64, 32, 60},
  };

  for (int c = 0; c < 2; ++c) {
    const uint32_t dim = configs[c][0];
    const uint32_t page_size = configs[c][1];
    const uint32_t num_pages = configs[c][2];

    QuestPageIndex idx(dim, page_size);
    idx.reserve_pages(num_pages);

    std::vector<std::vector<float>> all_keys(
        static_cast<std::size_t>(num_pages) * page_size, std::vector<float>(dim));
    for (auto& k : all_keys) {
      for (float& v : k) v = norm(rng);
      idx.append_key(k);
    }

    uint64_t checked_pairs = 0;
    uint64_t violations = 0;

    for (int qi = 0; qi < 25; ++qi) {
      std::vector<float> q(dim);
      for (float& v : q) v = norm(rng);

      std::vector<float> scores;
      const bool ok = idx.score_all_pages(q, scores);
      if (!ok || scores.size() != num_pages) {
        ++violations;
        continue;
      }

      for (uint32_t p = 0; p < num_pages; ++p) {
        double true_max = -std::numeric_limits<double>::infinity();
        const std::size_t base = static_cast<std::size_t>(p) * page_size;
        for (uint32_t t = 0; t < page_size; ++t) {
          const double d = exact_dot_f64(q, all_keys[base + t]);
          if (d > true_max) true_max = d;
        }
        // Account only for final double->float conversion of true_max:
        // static_cast<float>(true_max) must never exceed scores[p].
        if (static_cast<double>(scores[p]) < static_cast<double>(static_cast<float>(true_max))) {
          ++violations;
        }
        ++checked_pairs;
      }
    }

    check(violations == 0 && checked_pairs == static_cast<uint64_t>(25) * num_pages,
          "quest_upper_bound_zero_violations_ps" + std::to_string(page_size));
  }

  // Single-token page must match exact dot product.
  QuestPageIndex single_idx(32, 16);
  std::vector<float> k0(32), q0(32);
  for (uint32_t d = 0; d < 32; ++d) {
    k0[d] = norm(rng);
    q0[d] = norm(rng);
  }
  single_idx.append_key(k0);
  const float single_score = single_idx.score_page(q0, 0);
  const float exact_single = static_cast<float>(exact_dot_f64(q0, k0));
  check(std::fabs(single_score - exact_single) <= 1e-5f,
        "quest_single_token_page_matches_exact_dot");
}

// ---------------------------------------------------------------------------
// 4. Needle-in-a-Haystack page recall = 100% under 90% sparsity
// ---------------------------------------------------------------------------
void test_needle_recall_90pct_sparsity() {
  constexpr uint32_t kDim = 128;
  constexpr uint32_t kPageSize = 16;
  constexpr uint32_t kTotalPages = 1000;  // 16,000 tokens
  constexpr uint32_t kTopK = 100;         // 90% sparsity
  constexpr uint32_t kSinkPages = 4;
  constexpr uint32_t kRecentPages = 8;
  constexpr int kTrials = 50;

  std::mt19937 rng(7800);
  std::normal_distribution<float> page_center_dist(0.0f, 0.25f);
  std::normal_distribution<float> intra_page_noise(0.0f, 0.05f);
  std::normal_distribution<float> q_dist(0.0f, 1.0f);
  std::uniform_int_distribution<uint32_t> needle_page_dist(
      kSinkPages, kTotalPages - kRecentPages - 1);

  ShadowKvSelectorConfig cfg;
  cfg.top_k_pages = kTopK;
  cfg.sink_pages = kSinkPages;
  cfg.recent_pages = kRecentPages;
  cfg.num_kv_heads = 8;
  cfg.v_head_dim = kDim;
  cfg.v_element_bytes = 2;  // FP16/BF16 (never FP8)
  ShadowKvSparseSelector selector(cfg);

  int hits = 0;
  bool all_sorted_and_budget_exact = true;

  for (int trial = 0; trial < kTrials; ++trial) {
    const uint32_t needle_page = needle_page_dist(rng);
    const uint32_t needle_slot = static_cast<uint32_t>(trial) % kPageSize;

    // Generate unit-norm query.
    std::vector<float> q(kDim);
    double q_norm_sq = 0.0;
    for (float& v : q) {
      v = q_dist(rng);
      q_norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(q_norm_sq));
    for (float& v : q) v *= inv_norm;

    QuestPageIndex idx(kDim, kPageSize);
    idx.reserve_pages(kTotalPages);

    // Realistic KV cache: tokens within a page share a local semantic center
    // plus small intra-page variance; a single needle token strongly matches q.
    std::vector<float> page_center(kDim);
    std::vector<float> key(kDim);
    for (uint32_t p = 0; p < kTotalPages; ++p) {
      for (uint32_t d = 0; d < kDim; ++d) {
        page_center[d] = page_center_dist(rng);
      }
      for (uint32_t t = 0; t < kPageSize; ++t) {
        if (p == needle_page && t == needle_slot) {
          for (uint32_t d = 0; d < kDim; ++d) {
            key[d] = 4.0f * q[d] + intra_page_noise(rng);
          }
        } else {
          for (uint32_t d = 0; d < kDim; ++d) {
            key[d] = page_center[d] + intra_page_noise(rng);
          }
        }
        idx.append_key(key);
      }
    }

    auto res = selector.select_pages(idx, q);
    if (contains_id(res.selected_page_ids, needle_page)) {
      ++hits;
    }

    const uint64_t expected_bytes_per_page =
        static_cast<uint64_t>(kPageSize) * cfg.num_kv_heads * kDim * cfg.v_element_bytes;
    const uint64_t expected_dense_bytes = expected_bytes_per_page * kTotalPages;
    const uint64_t expected_sparse_bytes = expected_bytes_per_page * kTopK;

    if (!res.query_valid || !res.zero_ssd_pass ||
        res.selected_page_ids.size() != kTopK ||
        !is_strictly_sorted_unique(res.selected_page_ids) ||
        res.bytes_per_v_page != expected_bytes_per_page ||
        res.dense_v_bytes != expected_dense_bytes ||
        res.v_transfer_bytes != expected_sparse_bytes ||
        res.saved_v_bytes != (expected_dense_bytes - expected_sparse_bytes) ||
        std::fabs(res.sparsity_ratio - 0.90) > 1e-9) {
      all_sorted_and_budget_exact = false;
    }
  }

  check(hits == kTrials, "needle_page_recall_100pct_under_90pct_sparsity");
  check(all_sorted_and_budget_exact, "shadowkv_v_transfer_budget_and_90pct_sparsity_exact");
}

// ---------------------------------------------------------------------------
// 5. Sink + Recent pinning under adversarial negative scores
// ---------------------------------------------------------------------------
void test_sink_and_recent_pinning() {
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kPageSize = 4;
  constexpr uint32_t kTotalPages = 50;
  constexpr uint32_t kSink = 3;
  constexpr uint32_t kRecent = 5;
  constexpr uint32_t kTopK = 12;

  QuestPageIndex idx(kDim, kPageSize);
  std::vector<float> q(kDim, 1.0f);

  for (uint32_t p = 0; p < kTotalPages; ++p) {
    float val = 0.0f;
    if (p < kSink || p >= kTotalPages - kRecent) {
      // Strongly adversarial negative keys on sink and recent pages.
      val = -100.0f;
    } else if (p == 10 || p == 20 || p == 30 || p == 40) {
      // 4 high-scoring middle pages.
      val = 50.0f + static_cast<float>(p);
    } else {
      val = 1.0f;
    }
    std::vector<float> k(kDim, val);
    for (uint32_t t = 0; t < kPageSize; ++t) {
      idx.append_key(k);
    }
  }

  ShadowKvSelectorConfig cfg;
  cfg.top_k_pages = kTopK;
  cfg.sink_pages = kSink;
  cfg.recent_pages = kRecent;
  ShadowKvSparseSelector selector(cfg);

  auto res = selector.select_pages(idx, q);
  check(res.selected_page_ids.size() == kTopK && is_strictly_sorted_unique(res.selected_page_ids),
        "pinning_exact_count_and_sorted");
  check(res.pinned_sink_pages == kSink && res.pinned_recent_pages == kRecent &&
            res.dynamic_selected_pages == (kTopK - kSink - kRecent),
        "pinning_breakdown_counts");

  bool sinks_ok = true;
  for (uint32_t p = 0; p < kSink; ++p) {
    if (!contains_id(res.selected_page_ids, p)) sinks_ok = false;
  }
  bool recents_ok = true;
  for (uint32_t p = kTotalPages - kRecent; p < kTotalPages; ++p) {
    if (!contains_id(res.selected_page_ids, p)) recents_ok = false;
  }
  bool middle_ok = contains_id(res.selected_page_ids, 10) &&
                   contains_id(res.selected_page_ids, 20) &&
                   contains_id(res.selected_page_ids, 30) &&
                   contains_id(res.selected_page_ids, 40);

  check(sinks_ok, "pinning_all_sink_pages_retained_despite_adversarial_score");
  check(recents_ok, "pinning_all_recent_pages_retained_despite_adversarial_score");
  check(middle_ok, "pinning_remaining_slots_pick_top_middle_pages");

  // Overlapping sink + recent when total_pages < sink + recent must produce no duplicates.
  QuestPageIndex small_idx(kDim, kPageSize);
  std::vector<float> k1(kDim, 1.0f);
  for (uint32_t t = 0; t < 3 * kPageSize; ++t) small_idx.append_key(k1);
  auto overlap_res = selector.select_pages(small_idx, q);
  check(overlap_res.selected_page_ids.size() == 3 &&
            is_strictly_sorted_unique(overlap_res.selected_page_ids),
        "pinning_overlap_no_duplicates");
}

// ---------------------------------------------------------------------------
// 6. NaN / Inf / empty / bounds / zero-budget / byte-cap safety
// ---------------------------------------------------------------------------
void test_safety_guards() {
  constexpr uint32_t kDim = 8;
  constexpr uint32_t kPageSize = 4;
  QuestPageIndex idx(kDim, kPageSize);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float pos_inf = std::numeric_limits<float>::infinity();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  // Reject NaN/Inf/null/wrong-dim keys without mutating index.
  std::vector<float> k_nan(kDim, 1.0f);
  k_nan[3] = nan_v;
  std::vector<float> k_pinf(kDim, 1.0f);
  k_pinf[0] = pos_inf;
  std::vector<float> k_ninf(kDim, 1.0f);
  k_ninf[7] = neg_inf;
  std::vector<float> k_wrong_dim(kDim + 2, 1.0f);

  check(!idx.append_key(k_nan) && !idx.append_key(k_pinf) && !idx.append_key(k_ninf) &&
            !idx.append_key(nullptr, kDim) && !idx.append_key(k_wrong_dim) &&
            idx.empty() && idx.total_tokens() == 0,
        "guard_reject_nan_inf_null_wrongdim_keys");

  // Empty index selection safety.
  ShadowKvSelectorConfig cfg;
  cfg.top_k_pages = 8;
  cfg.sink_pages = 2;
  cfg.recent_pages = 2;
  cfg.num_kv_heads = 4;
  cfg.v_head_dim = kDim;
  cfg.v_element_bytes = 2;
  ShadowKvSparseSelector selector(cfg);

  std::vector<float> valid_q(kDim, 1.0f);
  auto empty_res = selector.select_pages(idx, valid_q);
  check(empty_res.selected_page_ids.empty() && empty_res.v_transfer_bytes == 0 &&
            empty_res.sparsity_ratio == 0.0,
        "guard_empty_index_safe");

  // Populate 10 valid pages.
  std::vector<float> k_ok(kDim, 0.5f);
  for (int i = 0; i < 40; ++i) idx.append_key(k_ok);

  // NaN / Inf / null / wrong-dim query guards.
  std::vector<float> q_nan = valid_q;
  q_nan[2] = nan_v;
  std::vector<float> q_inf = valid_q;
  q_inf[5] = pos_inf;
  std::vector<float> q_ninf = valid_q;
  q_ninf[1] = neg_inf;

  check(std::isinf(idx.score_page(q_nan, 0)) && idx.score_page(q_nan, 0) < 0.0f &&
            std::isinf(idx.score_page(q_inf, 0)) && idx.score_page(q_inf, 0) < 0.0f &&
            std::isinf(idx.score_page(valid_q, 999)) && idx.score_page(valid_q, 999) < 0.0f,
        "guard_score_page_nan_inf_oob");

  auto nan_sel = selector.select_pages(idx, q_nan);
  auto inf_sel = selector.select_pages(idx, q_inf);
  auto ninf_sel = selector.select_pages(idx, q_ninf);
  auto null_sel = selector.select_pages(idx, nullptr, kDim);
  check(!nan_sel.query_valid && !inf_sel.query_valid && !ninf_sel.query_valid &&
            !null_sel.query_valid,
        "guard_select_pages_flags_invalid_queries");
  // Graceful fallback pins sink + recent without NaN scores.
  bool scores_finite = true;
  for (float s : nan_sel.selected_scores) {
    if (!std::isfinite(s)) scores_finite = false;
  }
  check(nan_sel.selected_page_ids.size() == 4 && scores_finite &&
            is_strictly_sorted_unique(nan_sel.selected_page_ids),
        "guard_nan_query_graceful_sink_recent_fallback");

  // Zero-budget safety (top_k_pages == 0).
  ShadowKvSelectorConfig zero_cfg = cfg;
  zero_cfg.top_k_pages = 0;
  ShadowKvSparseSelector zero_sel(zero_cfg);
  auto zres = zero_sel.select_pages(idx, valid_q);
  check(zres.selected_page_ids.empty() && zres.v_transfer_bytes == 0 &&
            zres.saved_v_bytes == zres.dense_v_bytes && zres.sparsity_ratio == 1.0,
        "guard_zero_budget_top_k_0");

  // Hard max_transfer_bytes cap safety.
  const uint64_t bytes_per_page = selector.compute_bytes_per_v_page(idx);
  ShadowKvSelectorConfig cap_cfg = cfg;
  cap_cfg.max_transfer_bytes = bytes_per_page * 3 + (bytes_per_page / 2);
  ShadowKvSparseSelector cap_sel(cap_cfg);
  auto cap_res = cap_sel.select_pages(idx, valid_q);
  check(cap_res.selected_page_ids.size() == 3 &&
            cap_res.v_transfer_bytes == bytes_per_page * 3 &&
            cap_res.v_transfer_bytes <= cap_cfg.max_transfer_bytes,
        "guard_max_transfer_bytes_cap");

  // Zero head_dim / zero page_size index safety.
  QuestPageIndex degenerate(0, 0);
  check(!degenerate.append_key(k_ok) &&
            std::isinf(degenerate.score_page(valid_q, 0)) &&
            selector.select_pages(degenerate, valid_q).selected_page_ids.empty(),
        "guard_degenerate_zero_dim_page_size");

  // Regression: reserve_pages overflow / max_size guard must be a safe no-op.
  QuestPageIndex rsv_idx(128, 16);
  rsv_idx.reserve_pages(std::numeric_limits<uint32_t>::max());
  check(rsv_idx.empty(), "guard_reserve_pages_huge_no_overflow");

  // Regression: append_keys_batch mixed valid + NaN/Inf + null/wrong-dim.
  QuestPageIndex batch_idx(4, 2);
  std::vector<float> batch_keys = {
      1.0f, 2.0f, 3.0f, 4.0f,
      nan_v, 1.0f, 1.0f, 1.0f,
      5.0f, 6.0f, 7.0f, 8.0f,
      1.0f, pos_inf, 1.0f, 1.0f,
  };
  check(batch_idx.append_keys_batch(nullptr, 4, 4) == 0 &&
            batch_idx.append_keys_batch(batch_keys.data(), 4, 3) == 0 &&
            batch_idx.append_keys_batch(batch_keys.data(), 0, 4) == 0,
        "guard_append_keys_batch_invalid_args");
  const std::size_t appended = batch_idx.append_keys_batch(batch_keys.data(), 4, 4);
  check(appended == 2 && batch_idx.total_tokens() == 2 && batch_idx.num_pages() == 1,
        "guard_append_keys_batch_skips_non_finite");

  // Regression: max_transfer_bytes < bytes_per_v_page yields 0-page budget cleanly.
  ShadowKvSelectorConfig tiny_cap_cfg = cfg;
  tiny_cap_cfg.max_transfer_bytes = bytes_per_page - 1;
  ShadowKvSparseSelector tiny_cap_sel(tiny_cap_cfg);
  auto tiny_cap_res = tiny_cap_sel.select_pages(idx, valid_q);
  check(tiny_cap_res.selected_page_ids.empty() && tiny_cap_res.v_transfer_bytes == 0 &&
            tiny_cap_res.sparsity_ratio == 1.0,
        "guard_max_transfer_bytes_sub_page_zero_budget");

  // Regression: tight budget smaller than sink + recent never exceeds top_k_pages.
  ShadowKvSelectorConfig tight_cfg = cfg;
  tight_cfg.top_k_pages = 3;
  tight_cfg.sink_pages = 2;
  tight_cfg.recent_pages = 4;
  ShadowKvSparseSelector tight_sel(tight_cfg);
  auto tight_res = tight_sel.select_pages(idx, valid_q);
  check(tight_res.selected_page_ids.size() == 3 &&
            tight_res.pinned_sink_pages == 2 &&
            tight_res.pinned_recent_pages == 1 &&
            contains_id(tight_res.selected_page_ids, 0) &&
            contains_id(tight_res.selected_page_ids, 1) &&
            contains_id(tight_res.selected_page_ids, 9),
        "guard_tight_budget_prioritizes_sink_and_most_recent");

  // Regression: extreme finite float magnitude clamps cleanly without +Inf/NaN.
  QuestPageIndex ext_idx(2, 2);
  std::vector<float> ext_k = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
  std::vector<float> ext_q = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
  check(ext_idx.append_key(ext_k), "guard_extreme_finite_key_accepted");
  const float ext_score = ext_idx.score_page(ext_q, 0);
  check(std::isfinite(ext_score) && ext_score == std::numeric_limits<float>::max(),
        "guard_extreme_finite_score_clamped_no_inf");
}

}  // namespace

int main() {
  test_dynamic_env_toggle();
  test_incremental_page_index();
  test_quest_upper_bound_property();
  test_needle_recall_90pct_sparsity();
  test_sink_and_recent_pinning();
  test_safety_guards();

  std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
  return (g_failed == 0) ? 0 : 1;
}
