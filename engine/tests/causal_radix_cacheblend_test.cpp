// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/causal_radix_cacheblend_test.cpp
//
// Standalone C++20 verification suite for Pack 22 Lane 7:
// Causal-Radix-CacheBlend (Two-Stage Prefix-Tree + Non-Contiguous RAG Hybrid KV Index).

#include "strata/core/causal_radix_cacheblend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

void set_env_var(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

std::vector<std::int32_t> make_token_block(std::size_t len,
                                           std::int32_t seed_base) {
    std::vector<std::int32_t> out(len);
    for (std::size_t i = 0U; i < len; ++i) {
        out[i] = seed_base + static_cast<std::int32_t>(i * 3U + 7U);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: Dynamic Env Toggle (NEVER static-const cached) & 0-SSD PASS
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle_and_zero_ssd() {
    static_assert(kCausalRadixCacheBlendZeroSsdPass,
                  "Causal-Radix-CacheBlend must be strictly 0-SSD PASS");

    set_env_var(kEnvCausalRadixCacheBlend, nullptr);
    CHECK(!causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "1");
    CHECK(causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "0");
    CHECK(!causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "true");
    CHECK(causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "FALSE");
    CHECK(!causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "  On ");
    CHECK(causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "yes");
    CHECK(causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, "");
    CHECK(!causal_radix_cacheblend_enabled());

    set_env_var(kEnvCausalRadixCacheBlend, nullptr);
    CHECK(!causal_radix_cacheblend_enabled());

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 2: Agentic Prompt (4K Prefix + 3 Reordered 2K RAG + 512 User Query)
// ---------------------------------------------------------------------------
void test_agentic_prompt_hybrid_speedup_and_rope_deltas() {
    CausalRadixCacheBlendConfig cfg;
    cfg.hkvd_recompute_ratio = 0.15;
    cfg.boundary_tokens_per_chunk = 2U;

    CausalRadixCacheBlendPlanner planner(cfg);

    // 4K shared system prompt + tool schemas.
    const auto sys_prefix = make_token_block(4096U, 10000);
    // 3 repo files of 2K tokens each, cached at different prior offsets.
    const auto file_a = make_token_block(2048U, 100000);
    const auto file_b = make_token_block(2048U, 200000);
    const auto file_c = make_token_block(2048U, 300000);
    // Fresh 512-token user turn.
    const auto user_query = make_token_block(512U, 900000);

    CHECK(planner.register_prefix(sys_prefix, /*kv_handle=*/101ULL));
    // Original cached positions:
    //   file_a cached at 0
    //   file_b cached at 8192
    //   file_c cached at 6144
    CHECK(planner.register_rag_chunk(file_a, /*cached_start_pos=*/0U, 201ULL,
                                     1ULL) != 0ULL);
    CHECK(planner.register_rag_chunk(file_b, /*cached_start_pos=*/8192U, 202ULL,
                                     2ULL) != 0ULL);
    CHECK(planner.register_rag_chunk(file_c, /*cached_start_pos=*/6144U, 203ULL,
                                     3ULL) != 0ULL);

    // New agentic prompt reorders the 3 repo files:
    //   [0, 4096)      : sys_prefix (Stage 1 exact contiguous prefix)
    //   [4096, 6144)   : file_c (new_start=4096, cached=6144 -> delta=-2048)
    //   [6144, 8192)   : file_a (new_start=6144, cached=0    -> delta=+6144)
    //   [8192, 10240)  : file_b (new_start=8192, cached=8192 -> delta=0)
    //   [10240, 10752) : user_query (Stage 2 full prefill: 512 tokens)
    const std::vector<CausalRadixCacheBlendSegmentInput> segments = {
        {sys_prefix, 10ULL},
        {file_c, 30ULL},
        {file_a, 11ULL},
        {file_b, 20ULL},
        {user_query, 99ULL},
    };

    const CausalRadixCacheBlendPlan plan = planner.plan_segments(segments);

    CHECK(plan.total_tokens == 10752U);
    CHECK(plan.spans.size() == 5U);
    CHECK(!plan.all_prefix_hit);
    CHECK(!plan.all_miss);

    // Stage 1: Exact contiguous prefix -> 0% recompute, rope_pos_delta == 0.
    const auto& s0 = plan.spans[0];
    CHECK(s0.kind == CausalRadixCacheBlendSpanKind::Stage1RadixPrefix);
    CHECK(s0.prompt_start == 0U);
    CHECK(s0.token_count == 4096U);
    CHECK(s0.cached_start == 0U);
    CHECK(s0.rope_pos_delta == 0);
    CHECK(s0.total_recompute_tokens == 0U);
    CHECK(s0.kv_handle == 101ULL);

    // Stage 2: Reordered RAG chunks with exact rope_pos_delta = new - cached.
    // Expected recompute per 2048-token chunk: ceil(2048 * 0.15) + 2 = 308 + 2 = 310.
    const auto& s1 = plan.spans[1];
    CHECK(s1.kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);
    CHECK(s1.prompt_start == 4096U);
    CHECK(s1.cached_start == 6144U);
    CHECK(s1.rope_pos_delta == -2048);
    CHECK(s1.total_recompute_tokens == 310U);
    CHECK(s1.boundary_recompute_tokens == 2U);
    CHECK(s1.hkvd_recompute_tokens == 308U);
    CHECK(s1.chunk_id == 3ULL);

    const auto& s2 = plan.spans[2];
    CHECK(s2.kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);
    CHECK(s2.prompt_start == 6144U);
    CHECK(s2.cached_start == 0U);
    CHECK(s2.rope_pos_delta == 6144);
    CHECK(s2.total_recompute_tokens == 310U);
    CHECK(s2.chunk_id == 1ULL);

    const auto& s3 = plan.spans[3];
    CHECK(s3.kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);
    CHECK(s3.prompt_start == 8192U);
    CHECK(s3.cached_start == 8192U);
    CHECK(s3.rope_pos_delta == 0);
    CHECK(s3.total_recompute_tokens == 310U);
    CHECK(s3.chunk_id == 2ULL);

    // Stage 2: Fresh user query -> 100% full prefill.
    const auto& s4 = plan.spans[4];
    CHECK(s4.kind == CausalRadixCacheBlendSpanKind::Stage2FullPrefill);
    CHECK(s4.prompt_start == 10240U);
    CHECK(s4.token_count == 512U);
    CHECK(s4.rope_pos_delta == 0);
    CHECK(s4.total_recompute_tokens == 512U);

    // Aggregate accounting & Unified TTFT Speedup.
    CHECK(plan.stage1_prefix_tokens == 4096U);
    CHECK(plan.stage2_cached_rag_tokens == 6144U);
    CHECK(plan.stage2_rag_recompute_tokens == 930U);
    CHECK(plan.stage2_rag_reused_tokens == 6144U - 930U);
    CHECK(plan.stage2_full_prefill_tokens == 512U);
    CHECK(plan.effective_compute_tokens == 1442U);
    CHECK(plan.radix_only_compute_tokens == 6656U);
    CHECK(plan.stage2_hit_chunks == 3U);
    CHECK(plan.stage2_miss_chunks == 1U);

    // Must achieve > 4x TTFT speedup over full prefill (~7.46x) AND strictly
    // beat both Radix-only (~1.62x) and CacheBlend-only (~5.22x).
    CHECK(std::isfinite(plan.ttft_speedup_vs_full));
    CHECK(plan.ttft_speedup_vs_full > 4.0);
    CHECK(std::abs(plan.ttft_speedup_vs_full - (10752.0 / 1442.0)) < 1e-9);
    CHECK(plan.ttft_speedup_vs_full > plan.radix_only_ttft_speedup);
    CHECK(plan.speedup_vs_radix_only > 4.0);
    CHECK(plan.ttft_speedup_vs_full > plan.cacheblend_only_ttft_speedup);
    CHECK(plan.speedup_vs_cacheblend_only > 1.2);

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 3: Flat Token Stream Auto-Chunking (Stage 1 + Stage 2)
// ---------------------------------------------------------------------------
void test_flat_stream_auto_chunking() {
    CausalRadixCacheBlendConfig cfg;
    cfg.default_chunk_size = 512U;
    CausalRadixCacheBlendPlanner planner(cfg);

    const auto prefix = make_token_block(1024U, 100);
    const auto rag_chunk = make_token_block(512U, 5000);
    const auto fresh_tail = make_token_block(256U, 9000);

    CHECK(planner.register_prefix(prefix, 77ULL));
    CHECK(planner.register_rag_chunk(rag_chunk, 2048U, 88ULL, 9ULL) != 0ULL);

    std::vector<std::int32_t> prompt;
    prompt.insert(prompt.end(), prefix.begin(), prefix.end());
    prompt.insert(prompt.end(), rag_chunk.begin(), rag_chunk.end());
    prompt.insert(prompt.end(), fresh_tail.begin(), fresh_tail.end());

    const auto plan = planner.plan_flat(prompt);
    CHECK(plan.total_tokens == 1792U);
    CHECK(plan.spans.size() == 3U);
    CHECK(plan.spans[0].kind == CausalRadixCacheBlendSpanKind::Stage1RadixPrefix);
    CHECK(plan.spans[0].token_count == 1024U);
    CHECK(plan.spans[0].total_recompute_tokens == 0U);
    CHECK(plan.spans[1].kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);
    CHECK(plan.spans[1].prompt_start == 1024U);
    CHECK(plan.spans[1].rope_pos_delta == -1024);
    CHECK(plan.spans[2].kind == CausalRadixCacheBlendSpanKind::Stage2FullPrefill);
    CHECK(plan.spans[2].token_count == 256U);
    CHECK(plan.ttft_speedup_vs_full > plan.radix_only_ttft_speedup);

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 4: Radix Tree Edge Splitting & Partial Prefix Match
// ---------------------------------------------------------------------------
void test_radix_tree_branching_and_partial_prefix() {
    CausalRadixCacheBlendPlanner planner;

    auto p1 = make_token_block(1000U, 1);
    auto p2 = p1;
    // Diverge at index 600.
    for (std::size_t i = 600U; i < p2.size(); ++i) {
        p2[i] += 50000;
    }

    CHECK(planner.register_prefix(p1, 11ULL));
    CHECK(planner.register_prefix(p2, 22ULL));
    CHECK(planner.prefix_node_count() >= 3U);

    // Query matches p2 up to token 800, then diverges with fresh tokens.
    auto query = p2;
    for (std::size_t i = 800U; i < query.size(); ++i) {
        query[i] += 99999;
    }

    const auto match = planner.match_stage1_prefix(query);
    CHECK(match.matched_tokens == 800U);
    CHECK(match.kv_handle == 22ULL);

    // Segment straddling the Stage 1 prefix boundary should split cleanly.
    const std::vector<CausalRadixCacheBlendSegmentInput> segs = {
        {query, 1ULL},
    };
    const auto plan = planner.plan_segments(segs);
    CHECK(plan.stage1_prefix_tokens == 800U);
    CHECK(plan.stage2_full_prefill_tokens == 200U);
    CHECK(plan.effective_compute_tokens == 200U);
    CHECK(plan.spans.size() == 2U);
    CHECK(plan.spans[0].total_recompute_tokens == 0U);
    CHECK(plan.spans[1].prompt_start == 800U);
    CHECK(plan.spans[1].token_count == 200U);

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 5: Edge Cases — Empty, All-Miss, and All-Prefix-Hit
// ---------------------------------------------------------------------------
void test_empty_all_miss_and_all_prefix_hit() {
    CausalRadixCacheBlendPlanner planner;

    // 1. Empty prompt (flat & segmented).
    const auto empty_flat = planner.plan_flat({});
    CHECK(empty_flat.total_tokens == 0U);
    CHECK(empty_flat.spans.empty());
    CHECK(empty_flat.effective_compute_tokens == 0U);
    CHECK(empty_flat.ttft_speedup_vs_full == 1.0);
    CHECK(std::isfinite(empty_flat.ttft_speedup_vs_full));

    const std::vector<CausalRadixCacheBlendSegmentInput> empty_segs = {
        {{}, 0ULL},
    };
    const auto empty_seg_plan = planner.plan_segments(empty_segs);
    CHECK(empty_seg_plan.total_tokens == 0U);
    CHECK(empty_seg_plan.spans.empty());

    // 2. All-miss prompt.
    const auto fresh_prompt = make_token_block(2048U, 424242);
    const auto miss_plan = planner.plan_flat(fresh_prompt);
    CHECK(miss_plan.total_tokens == 2048U);
    CHECK(miss_plan.all_miss);
    CHECK(!miss_plan.all_prefix_hit);
    CHECK(miss_plan.stage1_prefix_tokens == 0U);
    CHECK(miss_plan.stage2_cached_rag_tokens == 0U);
    CHECK(miss_plan.stage2_full_prefill_tokens == 2048U);
    CHECK(miss_plan.effective_compute_tokens == 2048U);
    CHECK(miss_plan.ttft_speedup_vs_full == 1.0);
    CHECK(miss_plan.radix_only_ttft_speedup == 1.0);
    CHECK(miss_plan.speedup_vs_radix_only == 1.0);

    // 3. All-prefix-hit prompt (0% recompute, no div-by-zero / Inf / NaN).
    CHECK(planner.register_prefix(fresh_prompt, 555ULL));
    const auto hit_plan = planner.plan_flat(fresh_prompt);
    CHECK(hit_plan.total_tokens == 2048U);
    CHECK(hit_plan.all_prefix_hit);
    CHECK(!hit_plan.all_miss);
    CHECK(hit_plan.stage1_prefix_tokens == 2048U);
    CHECK(hit_plan.effective_compute_tokens == 0U);
    CHECK(hit_plan.spans.size() == 1U);
    CHECK(hit_plan.spans[0].rope_pos_delta == 0);
    CHECK(hit_plan.spans[0].total_recompute_tokens == 0U);
    CHECK(std::isfinite(hit_plan.ttft_speedup_vs_full));
    CHECK(hit_plan.ttft_speedup_vs_full == 2048.0);
    CHECK(hit_plan.speedup_vs_radix_only == 1.0);

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 6: NaN / Inf / Overflow Safety & Selective HKVD Index Selection
// ---------------------------------------------------------------------------
void test_nan_inf_overflow_safety_and_hkvd_selector() {
    // Sanitize NaN / +/-Inf / out-of-range ratios.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    CHECK(causal_radix_cacheblend_sanitize_ratio(qnan) ==
          kCausalRadixCacheBlendDefaultHkvdRatio);
    CHECK(causal_radix_cacheblend_sanitize_ratio(pinf) ==
          kCausalRadixCacheBlendDefaultHkvdRatio);
    CHECK(causal_radix_cacheblend_sanitize_ratio(ninf) ==
          kCausalRadixCacheBlendDefaultHkvdRatio);
    CHECK(causal_radix_cacheblend_sanitize_ratio(-0.5) == 0.0);
    CHECK(causal_radix_cacheblend_sanitize_ratio(2.5) == 1.0);

    // Overflow-safe saturating addition.
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    CHECK(causal_radix_cacheblend_sat_add(kMaxSz, 1U) == kMaxSz);
    CHECK(causal_radix_cacheblend_sat_add(kMaxSz - 5U, 100U) == kMaxSz);

    // Overflow-safe rope_pos_delta.
    CHECK(causal_radix_cacheblend_safe_pos_delta(100U, 250U) == -150);
    CHECK(causal_radix_cacheblend_safe_pos_delta(250U, 100U) == 150);
    CHECK(causal_radix_cacheblend_safe_pos_delta(kMaxSz, 0U) ==
          std::numeric_limits<std::int64_t>::max());
    CHECK(causal_radix_cacheblend_safe_pos_delta(0U, kMaxSz) ==
          std::numeric_limits<std::int64_t>::min());

    // Config with NaN ratio & 0 chunk size gets sanitized cleanly.
    CausalRadixCacheBlendConfig bad_cfg;
    bad_cfg.hkvd_recompute_ratio = qnan;
    bad_cfg.default_chunk_size = 0U;
    CausalRadixCacheBlendPlanner planner(bad_cfg);
    CHECK(planner.config().hkvd_recompute_ratio ==
          kCausalRadixCacheBlendDefaultHkvdRatio);
    CHECK(planner.config().default_chunk_size == 1U);

    // NaN/Inf-safe HKVD token selector.
    std::vector<float> devs(20U, 0.1f);
    devs[5] = 9.5f;
    devs[12] = 7.2f;
    devs[15] = 5.1f;
    devs[3] = std::numeric_limits<float>::quiet_NaN();
    devs[8] = std::numeric_limits<float>::infinity();
    devs[9] = -std::numeric_limits<float>::infinity();

    // N=20, ratio=0.15 -> ceil(3.0)=3 HKVD + 2 boundary (0 and 19) = 5 indices.
    const auto selected =
        causal_radix_cacheblend_select_hkvd_indices(devs, qnan, 2U);
    CHECK(selected.size() == 5U);
    // Expected sorted indices: 0 (front boundary), 5, 12, 15 (top-3 HKVD), 19 (back boundary).
    CHECK(selected[0] == 0U);
    CHECK(selected[1] == 5U);
    CHECK(selected[2] == 12U);
    CHECK(selected[3] == 15U);
    CHECK(selected[4] == 19U);

    // Empty deviations -> empty selection.
    CHECK(causal_radix_cacheblend_select_hkvd_indices({}).empty());

    ++g_tests_passed;
}

// ---------------------------------------------------------------------------
// Test 7: Stage 2 LRU Eviction Cap & Hash Stability
// ---------------------------------------------------------------------------
void test_stage2_lru_cap_and_hashing() {
    CausalRadixCacheBlendConfig cfg;
    cfg.max_rag_chunk_entries = 2U;
    CausalRadixCacheBlendPlanner planner(cfg);

    const auto c1 = make_token_block(128U, 100);
    const auto c2 = make_token_block(128U, 200);
    const auto c3 = make_token_block(128U, 300);

    CHECK(causal_radix_cacheblend_hash_tokens({}) == 0ULL);
    CHECK(causal_radix_cacheblend_hash_tokens(c1) !=
          causal_radix_cacheblend_hash_tokens(c2));

    CHECK(planner.register_rag_chunk(c1, 0U, 1ULL, 1ULL) != 0ULL);
    CHECK(planner.register_rag_chunk(c2, 128U, 2ULL, 2ULL) != 0ULL);
    CHECK(planner.rag_chunk_count() == 2U);

    // Touch c1 via planning so c2 becomes LRU victim.
    const std::vector<CausalRadixCacheBlendSegmentInput> touch_c1 = {{c1, 1ULL}};
    const auto p_touch = planner.plan_segments(touch_c1);
    CHECK(p_touch.stage2_hit_chunks == 1U);

    // Register c3 -> evicts c2, retains c1 and c3.
    CHECK(planner.register_rag_chunk(c3, 256U, 3ULL, 3ULL) != 0ULL);
    CHECK(planner.rag_chunk_count() == 2U);

    const std::vector<CausalRadixCacheBlendSegmentInput> probe = {
        {c1, 1ULL},
        {c2, 2ULL},
        {c3, 3ULL},
    };
    const auto p_probe = planner.plan_segments(probe);
    CHECK(p_probe.stage2_hit_chunks == 2U);
    CHECK(p_probe.stage2_miss_chunks == 1U);
    CHECK(p_probe.spans[0].kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);
    CHECK(p_probe.spans[1].kind == CausalRadixCacheBlendSpanKind::Stage2FullPrefill);
    CHECK(p_probe.spans[2].kind == CausalRadixCacheBlendSpanKind::Stage2RagCached);

    const auto st = planner.stats();
    CHECK(st.plans_built == 2U);
    CHECK(st.active_rag_chunks == 2U);
    CHECK(st.cumulative_tokens_saved > 0ULL);

    ++g_tests_passed;
}


// ---------------------------------------------------------------------------
// Test 8: Adversarial Regression — Prefix Eviction, Split Pruning & set_config
// ---------------------------------------------------------------------------
void test_prefix_eviction_split_pruning_and_config_cap() {
    CausalRadixCacheBlendConfig cfg;
    cfg.max_prefix_entries = 2U;
    CausalRadixCacheBlendPlanner planner(cfg);

    // Two prefixes that share a 4-token root edge and split into 2 leaves.
    const std::vector<std::int32_t> p1 = {10, 20, 30, 40, 100, 101};
    const std::vector<std::int32_t> p2 = {10, 20, 30, 40, 200, 201};
    const std::vector<std::int32_t> p3 = {50, 60, 70, 80};
    const std::vector<std::int32_t> p4 = {90, 91, 92, 93};

    CHECK(planner.register_prefix(p1, 11ULL));
    CHECK(planner.register_prefix(p2, 22ULL));
    CHECK(planner.prefix_entry_count() == 2U);

    // Updating an already-registered prefix MUST NOT evict the other prefix.
    CHECK(planner.register_prefix(p2, 222ULL));
    CHECK(planner.prefix_entry_count() == 2U);
    CHECK(planner.match_stage1_prefix(p1).matched_tokens == p1.size());
    CHECK(planner.match_stage1_prefix(p2).kv_handle == 222ULL);

    // Register p3 -> evicts oldest leaf (p2 or p1 depending on last touch; p1 was
    // touched by match_stage1_prefix(p1), then p2 was touched by match_stage1_prefix(p2),
    // so p1 is older). Remaining single-child split node must compress cleanly!
    CHECK(planner.register_prefix(p3, 33ULL));
    CHECK(planner.prefix_entry_count() == 2U);
    CHECK(planner.prefix_node_count() == 2U);
    CHECK(planner.match_stage1_prefix(p2).matched_tokens == p2.size());
    CHECK(planner.match_stage1_prefix(p2).kv_handle == 222ULL);

    // Touch p3, then register p4 -> evicts p2; no orphaned [10,20,30,40] split node!
    CHECK(planner.match_stage1_prefix(p3).matched_tokens == p3.size());
    CHECK(planner.register_prefix(p4, 44ULL));
    CHECK(planner.prefix_entry_count() == 2U);
    CHECK(planner.prefix_node_count() == 2U);
    // Old shared prefix [10,20,30,40] must NOT produce a phantom hit.
    const std::vector<std::int32_t> probe_old = {10, 20, 30, 40, 999};
    CHECK(planner.match_stage1_prefix(probe_old).matched_tokens == 0U);

    // Lowering max_prefix_entries via set_config() must immediately evict excess.
    cfg.max_prefix_entries = 1U;
    planner.set_config(cfg);
    CHECK(planner.prefix_entry_count() == 1U);
    CHECK(planner.prefix_node_count() == 1U);

    cfg.max_prefix_entries = 0U;
    planner.set_config(cfg);
    CHECK(planner.prefix_entry_count() == 0U);
    CHECK(planner.prefix_node_count() == 0U);

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle_and_zero_ssd();
    test_agentic_prompt_hybrid_speedup_and_rope_deltas();
    test_flat_stream_auto_chunking();
    test_radix_tree_branching_and_partial_prefix();
    test_empty_all_miss_and_all_prefix_hit();
    test_nan_inf_overflow_safety_and_hkvd_selector();
    test_stage2_lru_cap_and_hashing();
    test_prefix_eviction_split_pruning_and_config_cap();

    std::cout << "causal_radix_cacheblend_test: ALL " << g_tests_passed
              << " TESTS PASSED\n";
    return 0;
}
