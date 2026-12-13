// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/cacheblend_rag_fuser_test.cpp
//
// Standalone C++20 unit tests for strata::core::cacheblend_rag_fuser.hpp.

#include "strata/core/cacheblend_rag_fuser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_tests_failed;                                                      \
            return;                                                                \
        }                                                                          \
    } while (0)

void run_test(const char* name, void (*fn)()) {
    const int before_fail = g_tests_failed;
    fn();
    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

std::vector<int32_t> make_token_span(int32_t start, size_t count) {
    std::vector<int32_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = start + static_cast<int32_t>(i);
    }
    return out;
}

void test_dynamic_env_toggle() {
    set_env_var("STRATA_CACHEBLEND_RAG", nullptr);
    CHECK(!cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "1");
    CHECK(cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "0");
    CHECK(!cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "  TrUe  ");
    CHECK(cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "false");
    CHECK(!cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "ON");
    CHECK(cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "yes");
    CHECK(cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "off");
    CHECK(!cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", "");
    CHECK(!cacheblend_rag_enabled());

    set_env_var("STRATA_CACHEBLEND_RAG", nullptr);
    CHECK(!cacheblend_rag_enabled());
}

void test_chunk_store_content_hashing_and_lru() {
    const auto t1 = make_token_span(100, 64);
    const auto t2 = make_token_span(200, 64);
    const auto t3 = make_token_span(300, 64);
    const auto t4 = make_token_span(400, 64);

    CHECK(hash_cacheblend_tokens(std::span<const int32_t>{}) == 0ULL);
    CHECK(hash_cacheblend_tokens(nullptr, 10U) == 0ULL);

    const uint64_t h1 = hash_cacheblend_tokens(t1);
    const uint64_t h2 = hash_cacheblend_tokens(t2);
    CHECK(h1 != 0ULL);
    CHECK(h2 != 0ULL);
    CHECK(h1 != h2);
    CHECK(h1 == hash_cacheblend_tokens(t1.data(), t1.size()));

    // LRU store with capacity = 3 entries and 0-SSD in-memory operation.
    CacheBlendChunkStore store(3U);
    CHECK(store.capacity() == 3U);
    CHECK(store.size() == 0U);

    // Reject empty span.
    CacheBlendChunkMeta empty_meta{};
    CHECK(!store.put(std::span<const int32_t>{}, empty_meta));

    auto make_meta = [](uint64_t handle, uint32_t pos, uint64_t bytes) {
        CacheBlendChunkMeta m{};
        m.kv_block_handle  = handle;
        m.cached_start_pos = pos;
        m.num_layers       = 32U;
        m.num_kv_heads     = 8U;
        m.head_dim         = 128U;
        m.kv_bytes         = bytes;
        return m;
    };

    CHECK(store.put(t1, make_meta(11ULL, 0U, 1024ULL)));
    CHECK(store.put(t2, make_meta(22ULL, 64U, 1024ULL)));
    CHECK(store.put(t3, make_meta(33ULL, 128U, 1024ULL)));
    CHECK(store.size() == 3U);
    CHECK(store.total_kv_bytes() == 3072ULL);

    // Access t1 so t2 becomes the LRU victim.
    auto hit1 = store.lookup(t1);
    CHECK(hit1.has_value());
    CHECK(hit1->kv_block_handle == 11ULL);
    CHECK(hit1->hit_count == 1ULL);
    CHECK(store.hit_count() == 1ULL);

    // Insert t4 -> must evict t2.
    CHECK(store.put(t4, make_meta(44ULL, 192U, 1024ULL)));
    CHECK(store.size() == 3U);
    CHECK(store.eviction_count() == 1ULL);
    CHECK(!store.contains(h2));
    CHECK(store.contains(h1));

    auto miss2 = store.lookup(t2);
    CHECK(!miss2.has_value());
    CHECK(store.miss_count() == 1ULL);

    // Byte-cap LRU eviction test.
    CacheBlendChunkStore byte_store(10U, 2048ULL);
    CHECK(byte_store.put(t1, make_meta(1ULL, 0U, 1024ULL)));
    CHECK(byte_store.put(t2, make_meta(2ULL, 64U, 1024ULL)));
    CHECK(byte_store.total_kv_bytes() == 2048ULL);
    CHECK(byte_store.put(t3, make_meta(3ULL, 128U, 1024ULL)));
    CHECK(byte_store.total_kv_bytes() == 2048ULL);
    CHECK(byte_store.size() == 2U);
    CHECK(byte_store.eviction_count() == 1ULL);
    // Reject single entry larger than byte cap.
    CHECK(!byte_store.put(t4, make_meta(4ULL, 192U, 4096ULL)));
}

void test_reordered_rag_chunk_hit_and_rope_pos_delta() {
    CacheBlendChunkStore store(16U);

    // Precompute 3 RAG document chunks at original positions:
    //   Chunk A: pos [0, 127],   len 128
    //   Chunk B: pos [128, 383], len 256
    //   Chunk C: pos [384, 575], len 192
    const auto tok_a = make_token_span(1000, 128);
    const auto tok_b = make_token_span(2000, 256);
    const auto tok_c = make_token_span(3000, 192);

    CacheBlendChunkMeta meta_a{};
    meta_a.kv_block_handle  = 0xA001ULL;
    meta_a.cached_start_pos = 0U;
    meta_a.kv_bytes         = 128ULL * 4096ULL;

    CacheBlendChunkMeta meta_b{};
    meta_b.kv_block_handle  = 0xB002ULL;
    meta_b.cached_start_pos = 128U;
    meta_b.kv_bytes         = 256ULL * 4096ULL;

    CacheBlendChunkMeta meta_c{};
    meta_c.kv_block_handle  = 0xC003ULL;
    meta_c.cached_start_pos = 384U;
    meta_c.kv_bytes         = 192ULL * 4096ULL;

    CHECK(store.put(tok_a, meta_a));
    CHECK(store.put(tok_b, meta_b));
    CHECK(store.put(tok_c, meta_c));

    // Reorder into [C, A, B] after a 32-token system prompt (base_start_pos = 32):
    //   C: new_start_pos = 32,  cached = 384 -> delta = -352
    //   A: new_start_pos = 224, cached = 0   -> delta = +224
    //   B: new_start_pos = 352, cached = 128 -> delta = +224
    std::vector<CacheBlendRagChunk> prompt_chunks = {
        CacheBlendRagChunk{3U, tok_c, true, 1U, 1U},
        CacheBlendRagChunk{1U, tok_a, true, 1U, 1U},
        CacheBlendRagChunk{2U, tok_b, true, 1U, 1U},
    };

    const CacheBlendFusionPlan plan = plan_rag_fusion(store, prompt_chunks, 32U);
    CHECK(plan.valid);
    CHECK(plan.base_start_pos == 32U);
    CHECK(plan.total_tokens == 192U + 128U + 256U);
    CHECK(plan.cached_tokens == plan.total_tokens);
    CHECK(plan.uncached_tokens == 0U);
    CHECK(plan.cached_chunk_count == 3U);
    CHECK(plan.uncached_chunk_count == 0U);
    CHECK(std::fabs(plan.cache_hit_token_ratio - 1.0) < 1e-12);
    CHECK(plan.chunks.size() == 3U);

    // Chunk 0 (C)
    CHECK(plan.chunks[0].cached);
    CHECK(plan.chunks[0].chunk_id == 3U);
    CHECK(plan.chunks[0].kv_block_handle == 0xC003ULL);
    CHECK(plan.chunks[0].cached_start_pos == 384U);
    CHECK(plan.chunks[0].new_start_pos == 32U);
    CHECK(plan.chunks[0].rope_pos_delta == -352LL);
    CHECK(plan.chunks[0].needs_rope_shift);

    // Chunk 1 (A)
    CHECK(plan.chunks[1].cached);
    CHECK(plan.chunks[1].chunk_id == 1U);
    CHECK(plan.chunks[1].kv_block_handle == 0xA001ULL);
    CHECK(plan.chunks[1].cached_start_pos == 0U);
    CHECK(plan.chunks[1].new_start_pos == 224U);
    CHECK(plan.chunks[1].rope_pos_delta == 224LL);
    CHECK(plan.chunks[1].needs_rope_shift);

    // Chunk 2 (B)
    CHECK(plan.chunks[2].cached);
    CHECK(plan.chunks[2].chunk_id == 2U);
    CHECK(plan.chunks[2].kv_block_handle == 0xB002ULL);
    CHECK(plan.chunks[2].cached_start_pos == 128U);
    CHECK(plan.chunks[2].new_start_pos == 352U);
    CHECK(plan.chunks[2].rope_pos_delta == 224LL);
    CHECK(plan.chunks[2].needs_rope_shift);

    // Prompt-relative boundary indices: {0, 191, 192, 319, 320, 575}
    const std::vector<uint32_t> expected_bounds = {0U, 191U, 192U, 319U, 320U, 575U};
    CHECK(plan.boundary_token_indices == expected_bounds);
    CHECK(plan.uncached_token_indices.empty());
}

void test_mixed_cached_and_uncached_prompt_planning() {
    CacheBlendChunkStore store(16U);

    const auto sys_tok  = make_token_span(10, 16);   // uncached
    const auto doc1_tok = make_token_span(500, 64);  // cached @ pos 100
    const auto doc2_tok = make_token_span(900, 32);  // cached @ pos 200, but reuse disabled
    const auto qry_tok  = make_token_span(1500, 20); // uncached user query

    CacheBlendChunkMeta m1{};
    m1.kv_block_handle  = 0x101ULL;
    m1.cached_start_pos = 100U;
    CHECK(store.put(doc1_tok, m1));

    CacheBlendChunkMeta m2{};
    m2.kv_block_handle  = 0x202ULL;
    m2.cached_start_pos = 200U;
    CHECK(store.put(doc2_tok, m2));

    std::vector<CacheBlendRagChunk> chunks = {
        CacheBlendRagChunk{10U, sys_tok, true, 1U, 1U},
        CacheBlendRagChunk{11U, {}, true, 1U, 1U},        // zero-length chunk
        CacheBlendRagChunk{12U, doc1_tok, true, 1U, 1U},  // cached hit
        CacheBlendRagChunk{13U, doc2_tok, false, 1U, 1U}, // cache reuse opted out
        CacheBlendRagChunk{14U, qry_tok, true, 1U, 1U},   // uncached miss
    };

    const CacheBlendFusionPlan plan = store.plan_rag_fusion(chunks, 0U);
    CHECK(plan.valid);
    CHECK(plan.total_tokens == 16U + 64U + 32U + 20U);
    CHECK(plan.cached_tokens == 64U);
    CHECK(plan.uncached_tokens == 16U + 32U + 20U);
    CHECK(plan.cached_chunk_count == 1U);
    CHECK(plan.uncached_chunk_count == 3U);
    CHECK(plan.chunks.size() == 5U);

    CHECK(!plan.chunks[0].cached);
    CHECK(plan.chunks[0].rope_pos_delta == 0LL);

    // Empty chunk safely emits 0 tokens and no OOB.
    CHECK(plan.chunks[1].token_count == 0U);
    CHECK(!plan.chunks[1].cached);

    // Cached chunk moved from pos 100 -> pos 16 (delta = -84).
    CHECK(plan.chunks[2].cached);
    CHECK(plan.chunks[2].new_start_pos == 16U);
    CHECK(plan.chunks[2].rope_pos_delta == -84LL);

    // Opt-out chunk forced uncached.
    CHECK(!plan.chunks[3].cached);
    CHECK(plan.chunks[3].rope_pos_delta == 0LL);

    // Query chunk uncached.
    CHECK(!plan.chunks[4].cached);
    CHECK(plan.uncached_token_indices.size() == 68U);
    CHECK(std::fabs(plan.cache_hit_token_ratio - (64.0 / 132.0)) < 1e-12);
}

void test_hkvd_top15_selection_captures_cross_chunk_drift() {
    constexpr uint32_t kNumTokens = 200U;
    constexpr uint32_t kKvDim     = 16U;

    std::vector<float> cached_flat(kNumTokens * kKvDim, 0.0f);
    std::vector<float> recomp_flat(kNumTokens * kKvDim, 0.0f);
    std::vector<std::vector<float>> cached_2d(kNumTokens, std::vector<float>(kKvDim, 0.0f));
    std::vector<std::vector<float>> recomp_2d(kNumTokens, std::vector<float>(kKvDim, 0.0f));

    // Baseline low-drift background across all tokens.
    for (uint32_t t = 0; t < kNumTokens; ++t) {
        for (uint32_t d = 0; d < kKvDim; ++d) {
            const float base = 0.05f * static_cast<float>((t + d) % 7U);
            const float tiny_noise = 0.01f * static_cast<float>((t % 5U) + 1U);
            cached_flat[t * kKvDim + d] = base;
            recomp_flat[t * kKvDim + d] = base + tiny_noise;
            cached_2d[t][d] = base;
            recomp_2d[t][d] = base + tiny_noise;
        }
    }

    // Inject 20 strong cross-chunk drift tokens scattered across the sequence.
    const std::vector<uint32_t> injected_drift = {
        7U, 15U, 23U, 34U, 48U, 55U, 63U, 72U, 81U, 94U,
        103U, 117U, 128U, 139U, 146U, 158U, 167U, 174U, 185U, 192U
    };
    for (size_t i = 0; i < injected_drift.size(); ++i) {
        const uint32_t t = injected_drift[i];
        const float spike = 2.0f + 0.1f * static_cast<float>(i);
        for (uint32_t d = 0; d < kKvDim; ++d) {
            recomp_flat[t * kKvDim + d] += spike;
            recomp_2d[t][d] += spike;
        }
    }

    const std::vector<uint32_t> boundaries = {0U, 99U, 100U, 199U};

    const auto sel_flat = select_hkvd_tokens(
        cached_flat, recomp_flat, kKvDim, 0.15, true, boundaries);
    const auto sel_2d = select_hkvd_tokens(
        cached_2d, recomp_2d, 0.15, true, boundaries);

    CHECK(sel_flat.valid);
    CHECK(sel_2d.valid);
    CHECK(sel_flat.topk_budget == 30U);  // 15% of 200
    CHECK(sel_flat.selected_indices == sel_2d.selected_indices);
    CHECK(sel_flat.reused_indices == sel_2d.reused_indices);
    CHECK(sel_flat.non_finite_count == 0U);
    CHECK(sel_flat.selected_indices.size() + sel_flat.reused_indices.size() == kNumTokens);

    // Every injected cross-chunk drift token MUST be captured.
    for (uint32_t drift_idx : injected_drift) {
        CHECK(sel_flat.is_selected[drift_idx] == 1U);
    }
    // Every chunk boundary token MUST be included when always_include_chunk_boundaries == true.
    for (uint32_t b_idx : boundaries) {
        CHECK(sel_flat.is_selected[b_idx] == 1U);
    }

    // With always_include_chunk_boundaries == false, exactly top_k = 30 tokens are selected.
    const auto sel_no_bounds = select_hkvd_tokens(
        cached_2d, recomp_2d, 0.15, false, boundaries);
    CHECK(sel_no_bounds.valid);
    CHECK(sel_no_bounds.selected_indices.size() == 30U);
    for (uint32_t drift_idx : injected_drift) {
        CHECK(sel_no_bounds.is_selected[drift_idx] == 1U);
    }
}

void test_ttft_compute_savings_ratio_gt_70_percent() {
    // 32-layer LLM, 4 reordered cached RAG chunks x 512 tokens = 2048 total tokens.
    CacheBlendChunkStore store(32U);
    constexpr uint32_t kChunkLen = 512U;
    constexpr uint32_t kNumChunks = 4U;
    constexpr uint32_t kTotalTokens = kChunkLen * kNumChunks;
    constexpr uint32_t kNumLayers = 32U;

    std::vector<std::vector<int32_t>> raw_chunks;
    for (uint32_t c = 0; c < kNumChunks; ++c) {
        raw_chunks.push_back(make_token_span(static_cast<int32_t>(c * 10000U + 1U), kChunkLen));
        CacheBlendChunkMeta m{};
        m.kv_block_handle  = 100ULL + c;
        m.cached_start_pos = c * kChunkLen;
        m.num_layers       = kNumLayers;
        CHECK(store.put(raw_chunks.back(), m));
    }

    // Reverse chunk order to force non-contiguous RoPE shifts.
    std::vector<CacheBlendRagChunk> rag_prompt;
    for (uint32_t c = kNumChunks; c-- > 0U;) {
        rag_prompt.push_back(CacheBlendRagChunk{c, raw_chunks[c], true, 1U, 1U});
    }

    const CacheBlendFusionPlan plan = plan_rag_fusion(store, rag_prompt, 0U);
    CHECK(plan.valid);
    CHECK(plan.cached_tokens == kTotalTokens);

    // Run layer-1 HKVD selection at 15% ratio + 8 boundary tokens.
    constexpr uint32_t kKvDim = 8U;
    std::vector<float> cached_l1(kTotalTokens * kKvDim, 0.25f);
    std::vector<float> recomp_l1(kTotalTokens * kKvDim, 0.26f);
    for (uint32_t t = 0; t < 250U; ++t) {
        recomp_l1[t * kKvDim] += 3.5f;
    }

    const auto hkvd = select_hkvd_tokens(
        cached_l1, recomp_l1, kKvDim, 0.15, true,
        plan.boundary_token_indices, plan.uncached_token_indices);
    CHECK(hkvd.valid);

    const CacheBlendTtftEstimate est = estimate_cacheblend_ttft_savings(
        kNumLayers, kTotalTokens, static_cast<uint32_t>(hkvd.selected_indices.size()));
    CHECK(est.valid);
    // Expected: layer 1 = 2048, layers 2..32 = 31 * ~314 => ~82% FLOPs saved (>70%).
    CHECK(est.compute_savings_ratio > 0.70);
    CHECK(est.compute_savings_ratio < 1.0);
    CHECK(est.prefill_speedup_factor > 4.0);
}

void test_rope_pos_delta_phase_rotation_accuracy() {
    constexpr size_t kHeadDim = 64U;
    std::vector<float> orig(kHeadDim);
    for (size_t i = 0; i < kHeadDim; ++i) {
        orig[i] = std::sin(0.37f * static_cast<float>(i + 1U));
    }

    // Direct RoPE at pos 500 vs RoPE at pos 120 + delta (+380).
    std::vector<float> direct_500 = orig;
    CHECK(apply_rope_pos_delta_inplace(direct_500, 500LL, 10000.0));

    std::vector<float> shifted = orig;
    CHECK(apply_rope_pos_delta_inplace(shifted, 120LL, 10000.0));
    CHECK(apply_rope_pos_delta_inplace(shifted, 380LL, 10000.0));

    for (size_t i = 0; i < kHeadDim; ++i) {
        CHECK(std::fabs(direct_500[i] - shifted[i]) < 1e-4f);
    }

    // Round-trip inverse: shift by -500 returns to orig.
    CHECK(apply_rope_pos_delta_inplace(shifted, -500LL, 10000.0));
    for (size_t i = 0; i < kHeadDim; ++i) {
        CHECK(std::fabs(orig[i] - shifted[i]) < 1e-4f);
    }

    // Invalid inputs rejected.
    std::vector<float> odd_dim(3U, 1.0f);
    CHECK(!apply_rope_pos_delta_inplace(odd_dim, 10LL));
    CHECK(!apply_rope_pos_delta_inplace(shifted, 10LL, 0.0));
    CHECK(!apply_rope_pos_delta_inplace(shifted, 10LL, std::numeric_limits<double>::quiet_NaN()));
    shifted[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!apply_rope_pos_delta_inplace(shifted, 10LL));
    CHECK(!apply_rope_pos_delta_inplace(shifted, 0LL));
}

void test_nan_inf_zero_len_and_bounds_safety() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 1. Zero-length / mismatched / kv_dim==0 guards.
    CHECK(!select_hkvd_tokens(std::span<const float>{}, std::span<const float>{}, 8U).valid);
    std::vector<float> a(16U, 1.0f);
    std::vector<float> b(12U, 1.0f);
    CHECK(!select_hkvd_tokens(a, b, 4U).valid);
    CHECK(!select_hkvd_tokens(a, a, 0U).valid);
    CHECK(!select_hkvd_tokens(a, a, 3U).valid);  // 16 % 3 != 0

    std::vector<std::vector<float>> empty_2d;
    CHECK(!select_hkvd_tokens(empty_2d, empty_2d, 0.15, true).valid);

    // 2. NaN and Inf inside KV states: must never crash, never emit NaN deviations,
    //    and must force-select corrupted tokens for recomputation.
    std::vector<std::vector<float>> c_kv(20U, std::vector<float>(4U, 1.0f));
    std::vector<std::vector<float>> r_kv(20U, std::vector<float>(4U, 1.0f));
    c_kv[3][2]  = kNan;
    r_kv[11][0] = kInf;
    r_kv[17][1] = -kInf;
    r_kv[5][0]  = 5.0f;  // genuine finite drift

    // Out-of-bounds boundary/uncached indices must be safely ignored.
    const std::vector<uint32_t> oob_bounds = {0U, 19U, 20U, 999999U};
    const std::vector<uint32_t> oob_uncached = {100U, 500U};

    // NaN recompute_ratio falls back cleanly to default 0.15.
    const auto sel = select_hkvd_tokens(
        c_kv, r_kv, std::numeric_limits<double>::quiet_NaN(), true,
        oob_bounds, oob_uncached);
    CHECK(sel.valid);
    CHECK(std::fabs(sel.applied_recompute_ratio - kCacheBlendDefaultRecomputeRatio) < 1e-12);
    CHECK(sel.non_finite_count == 3U);
    CHECK(sel.is_selected[3] == 1U);
    CHECK(sel.is_selected[11] == 1U);
    CHECK(sel.is_selected[17] == 1U);
    CHECK(sel.is_selected[5] == 1U);
    CHECK(sel.is_selected[0] == 1U);
    CHECK(sel.is_selected[19] == 1U);
    for (double dev : sel.l2_deviations) {
        CHECK(std::isfinite(dev));
    }
    for (uint32_t idx : sel.selected_indices) {
        CHECK(idx < 20U);
    }

    // 3. Ratio clamping: negative -> 0.0, >1.0 -> 1.0.
    const auto sel_zero = select_hkvd_tokens(c_kv, c_kv, -0.5, false);
    CHECK(sel_zero.valid);
    CHECK(sel_zero.applied_recompute_ratio == 0.0);
    CHECK(sel_zero.topk_budget == 0U);
    // Token 3 still has NaN in c_kv so it is force-recomputed, all finite tokens reused.
    CHECK(sel_zero.selected_indices.size() == 1U);
    CHECK(sel_zero.selected_indices[0] == 3U);

    const auto sel_all = select_hkvd_tokens(c_kv, r_kv, 2.5, false);
    CHECK(sel_all.valid);
    CHECK(sel_all.applied_recompute_ratio == 1.0);
    CHECK(sel_all.selected_indices.size() == 20U);

    // 4. TTFT estimator zero-layer / zero-token guards.
    CHECK(!estimate_cacheblend_ttft_savings(0U, 1024U, 128U).valid);
    CHECK(!estimate_cacheblend_ttft_savings(32U, 0U, 0U).valid);

    // 5. Regression: CacheBlendChunkStore::put rejects mismatched token_count, and
    //    lookup() on length-mismatched hash collision does not corrupt hit/miss counters.
    CacheBlendChunkStore mismatch_store(8U);
    const auto tok_len8 = make_token_span(7000, 8);
    CacheBlendChunkMeta bad_meta{};
    bad_meta.token_count = 16U;  // disagrees with tok_len8.size() == 8
    bad_meta.kv_bytes    = 256ULL;
    CHECK(!mismatch_store.put(tok_len8, bad_meta));
    CHECK(mismatch_store.size() == 0U);

    // Simulate a hash collision with mismatched token_count via put_by_hash.
    const uint64_t h8 = hash_cacheblend_tokens(tok_len8);
    CHECK(mismatch_store.put_by_hash(h8, bad_meta));
    const uint64_t hits_before   = mismatch_store.hit_count();
    const uint64_t misses_before = mismatch_store.miss_count();
    CHECK(!mismatch_store.lookup(tok_len8).has_value());
    CHECK(mismatch_store.hit_count() == hits_before);
    CHECK(mismatch_store.miss_count() == misses_before + 1ULL);

    // 6. Regression: put_by_hash uint64_t total_kv_bytes overflow protection.
    const uint64_t huge_cap = std::numeric_limits<uint64_t>::max() - 100ULL;
    CacheBlendChunkStore huge_store(4U, huge_cap);
    CacheBlendChunkMeta hm1{};
    hm1.token_count = 4U;
    hm1.kv_bytes    = std::numeric_limits<uint64_t>::max() - 500ULL;
    CacheBlendChunkMeta hm2{};
    hm2.token_count = 4U;
    hm2.kv_bytes    = 1000ULL;
    CHECK(huge_store.put_by_hash(1001ULL, hm1));
    CHECK(huge_store.put_by_hash(1002ULL, hm2));
    // Must have evicted entry 1001 rather than wrapping total_kv_bytes_!
    CHECK(huge_store.size() == 1U);
    CHECK(!huge_store.contains(1001ULL));
    CHECK(huge_store.contains(1002ULL));
    CHECK(huge_store.total_kv_bytes() == 1000ULL);
    CHECK(huge_store.eviction_count() == 1ULL);

    // Uncapped byte store also rejects overflow of total_kv_bytes_.
    CacheBlendChunkStore uncapped_store(4U, 0ULL);
    CHECK(uncapped_store.put_by_hash(2001ULL, hm1));
    CHECK(!uncapped_store.put_by_hash(2002ULL, hm2));
    CHECK(uncapped_store.size() == 1U);
    CHECK(uncapped_store.total_kv_bytes() == hm1.kv_bytes);

    // 7. Regression: apply_rope_pos_delta_inplace is atomic on mid-vector NaN,
    //    tiny rope_theta overflow, and float-overflowing extreme magnitudes.
    std::vector<float> atomic_k = {1.0f, 2.0f, kNan, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const std::vector<float> atomic_k_orig = atomic_k;
    CHECK(!apply_rope_pos_delta_inplace(atomic_k, 123LL, 10000.0));
    CHECK(atomic_k[0] == atomic_k_orig[0] && atomic_k[4] == atomic_k_orig[4]);
    CHECK(atomic_k[1] == atomic_k_orig[1] && atomic_k[5] == atomic_k_orig[5]);

    std::vector<float> theta_k(32U, 1.5f);
    const std::vector<float> theta_k_orig = theta_k;
    CHECK(!apply_rope_pos_delta_inplace(
        theta_k, std::numeric_limits<int64_t>::max(), std::numeric_limits<double>::denorm_min()));
    CHECK(theta_k == theta_k_orig);

    const float big_f = std::numeric_limits<float>::max() * 0.9f;
    std::vector<float> big_k = {big_f, big_f, big_f, big_f};
    const std::vector<float> big_k_orig = big_k;
    CHECK(!apply_rope_pos_delta_inplace(big_k, 1LL, 10000.0));
    CHECK(big_k == big_k_orig);
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("chunk_store_content_hashing_and_lru", test_chunk_store_content_hashing_and_lru);
    run_test("reordered_rag_chunk_hit_and_rope_pos_delta", test_reordered_rag_chunk_hit_and_rope_pos_delta);
    run_test("mixed_cached_and_uncached_prompt_planning", test_mixed_cached_and_uncached_prompt_planning);
    run_test("hkvd_top15_selection_captures_cross_chunk_drift", test_hkvd_top15_selection_captures_cross_chunk_drift);
    run_test("ttft_compute_savings_ratio_gt_70_percent", test_ttft_compute_savings_ratio_gt_70_percent);
    run_test("rope_pos_delta_phase_rotation_accuracy", test_rope_pos_delta_phase_rotation_accuracy);
    run_test("nan_inf_zero_len_and_bounds_safety", test_nan_inf_zero_len_and_bounds_safety);

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
