// engine/tests/lookahead_ngram_pool_test.cpp
//
// Pack 20 Lane 10 (Track B: SOTA Harvest Wave 2):
// Standalone C++20 verification suite for Lookahead Decoding Draft-Model-Free
// Jacobi N-Gram Pool & Lossless Greedy Multi-Branch Verification.

#include "strata/core/lookahead_ngram_pool.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using strata::core::kEnvLookaheadDecoding;
using strata::core::LookaheadBranch;
using strata::core::LookaheadJacobiWindow;
using strata::core::LookaheadNgramPool;
using strata::core::LookaheadPoolConfig;
using strata::core::LookaheadTokenId;
using strata::core::LookaheadVerifyResult;
using strata::core::lookahead_decoding_enabled;
using strata::core::verify_lookahead_branches_greedy;

int g_tests_passed = 0;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "FAIL at line " << __LINE__ << ": " << #cond << "\n";  \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// 1. Dynamic env toggle: STRATA_LOOKAHEAD_DECODING (default OFF, never cached).
void test_dynamic_env_toggle() {
    unset_env_var(kEnvLookaheadDecoding);
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "0");
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "true");
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "2");
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "");
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "1");
    CHECK(lookahead_decoding_enabled());

    // Dynamically toggled off again in the same process (proves no static caching).
    set_env_var(kEnvLookaheadDecoding, "0");
    CHECK(!lookahead_decoding_enabled());

    set_env_var(kEnvLookaheadDecoding, "1");
    CHECK(lookahead_decoding_enabled());

    unset_env_var(kEnvLookaheadDecoding);
    CHECK(!lookahead_decoding_enabled());

    ++g_tests_passed;
}

// 2. Jacobi window N-gram harvesting (vertical trajectories + sliding window helper).
void test_jacobi_window_harvesting() {
    LookaheadPoolConfig cfg;
    cfg.ngram_size = 4u;
    cfg.window_size = 5u;
    cfg.max_branches = 4u;
    cfg.max_ngrams_per_token = 6u;
    cfg.max_keys = 128u;

    LookaheadNgramPool pool(cfg);
    CHECK(pool.is_valid());

    // Fewer than N rows -> 0 harvested, no crash.
    const std::vector<std::vector<LookaheadTokenId>> short_window = {
        {10, 20, 30},
        {11, 21, 31},
        {12, 22, 32},
    };
    CHECK(pool.harvest_jacobi_window(short_window) == 0u);
    CHECK(pool.total_ngrams() == 0u);

    // 4 rows (N=4), width 4: extracts 4 column N-grams:
    // col 0: [10, 11, 12, 13]
    // col 1: [20, 21, 22, 23]
    // col 2: [30, 31, 32, 33]
    // col 3: [10, 41, 42, 43] (shares leading token 10 with col 0)
    const std::vector<std::vector<LookaheadTokenId>> jacobi_window = {
        {10, 20, 30, 10},
        {11, 21, 31, 41},
        {12, 22, 32, 42},
        {13, 23, 33, 43},
    };
    CHECK(pool.harvest_jacobi_window(jacobi_window) == 4u);
    CHECK(pool.num_keys() == 3u);
    CHECK(pool.total_ngrams() == 4u);
    CHECK(pool.num_ngrams_for_token(10) == 2u);

    // Most recently inserted continuation for key 10 is [41, 42, 43], then [11, 12, 13].
    const auto branches10 = pool.propose_verification_branches(10, 4u);
    CHECK(branches10.size() == 2u);
    CHECK((branches10[0] == LookaheadBranch{41, 42, 43}));
    CHECK((branches10[1] == LookaheadBranch{11, 12, 13}));

    // Ragged window: min column across 4 rows is 2, so only 2 columns harvested.
    const std::vector<std::vector<LookaheadTokenId>> ragged_window = {
        {100, 200, 300, 400},
        {101, 201},
        {102, 202, 302},
        {103, 203, 303, 403},
    };
    CHECK(pool.harvest_jacobi_window(ragged_window) == 2u);
    CHECK(pool.contains_key(100));
    CHECK(pool.contains_key(200));
    CHECK(!pool.contains_key(300));

    // LookaheadJacobiWindow sliding helper clips rows to W=3 and harvests on row N=4.
    LookaheadPoolConfig win_cfg = cfg;
    win_cfg.window_size = 3u;
    LookaheadNgramPool win_pool(win_cfg);
    LookaheadJacobiWindow jwin(4u, 3u);
    CHECK(jwin.is_valid());
    CHECK(jwin.push_row({5, 6, 7, 8, 9}, win_pool) == 0u);
    CHECK(jwin.push_row({15, 16, 17, 18, 19}, win_pool) == 0u);
    CHECK(jwin.push_row({25, 26, 27, 28, 29}, win_pool) == 0u);
    // 4th row triggers harvest of 3 columns (clipped to W=3).
    CHECK(jwin.push_row({35, 36, 37, 38, 39}, win_pool) == 3u);
    CHECK(win_pool.contains_key(5));
    CHECK(win_pool.contains_key(6));
    CHECK(win_pool.contains_key(7));
    CHECK(!win_pool.contains_key(8));
    // 5th row slides window forward and harvests [15,25,35,45], [16,26,36,46], [17,27,37,47].
    CHECK(jwin.push_row({45, 46, 47, 48}, win_pool) == 3u);
    CHECK(win_pool.contains_key(15));
    CHECK(win_pool.total_ngrams() == 6u);

    ++g_tests_passed;
}

// 3. Bounded per-key LRU eviction, duplicate promotion, and global key LRU eviction.
void test_bounded_lru_eviction_and_dedup() {
    LookaheadPoolConfig cfg;
    cfg.ngram_size = 3u;           // 2-token continuations
    cfg.window_size = 4u;
    cfg.max_branches = 4u;
    cfg.max_ngrams_per_token = 3u; // Bounded per-key LRU cap = 3
    cfg.max_keys = 3u;             // Bounded global key cap = 3

    LookaheadNgramPool pool(cfg);
    CHECK(pool.is_valid());
    CHECK(pool.max_total_ngrams_bound() == 9u);
    CHECK(pool.estimated_token_slots_bound() == 18u);

    // Insert 3 unique continuations under key 1.
    CHECK(pool.insert_ngram({1, 10, 11}));
    CHECK(pool.insert_ngram({1, 20, 21}));
    CHECK(pool.insert_ngram({1, 30, 31}));
    CHECK(pool.num_ngrams_for_token(1) == 3u);

    // Re-insert oldest continuation {1, 10, 11}: deduplicates and promotes to MRU.
    CHECK(!pool.insert_ngram({1, 10, 11}));
    CHECK(pool.num_ngrams_for_token(1) == 3u);
    CHECK(pool.stats().ngrams_dedup_promoted == 1u);

    // Insert 4th continuation {1, 40, 41}: evicts LRU ({20, 21}), keeps {40,41}, {10,11}, {30,31}.
    CHECK(pool.insert_ngram({1, 40, 41}));
    CHECK(pool.num_ngrams_for_token(1) == 3u);
    CHECK(pool.stats().per_key_evictions == 1u);

    const auto b1 = pool.propose_verification_branches(1, 4u);
    CHECK(b1.size() == 3u);
    CHECK((b1[0] == LookaheadBranch{40, 41}));
    CHECK((b1[1] == LookaheadBranch{10, 11}));
    CHECK((b1[2] == LookaheadBranch{30, 31}));

    // Global key LRU cap = 3: add keys 2 and 3.
    CHECK(pool.insert_ngram({2, 200, 201}));
    CHECK(pool.insert_ngram({3, 300, 301}));
    CHECK(pool.num_keys() == 3u);
    CHECK(pool.total_ngrams() == 5u);  // 3 + 1 + 1

    // Touch key 1 via propose_verification_branches -> LRU order becomes [1, 3, 2].
    const auto touch1 = pool.propose_verification_branches(1, 1u);
    CHECK(touch1.size() == 1u);

    // Insert key 4 -> evicts LRU key 2.
    CHECK(pool.insert_ngram({4, 400, 401}));
    CHECK(pool.num_keys() == 3u);
    CHECK(pool.stats().key_evictions == 1u);
    CHECK(!pool.contains_key(2));
    CHECK(pool.contains_key(1));
    CHECK(pool.contains_key(3));
    CHECK(pool.contains_key(4));
    CHECK(pool.total_ngrams() == 5u);  // key 2 had 1 ngram, key 4 added 1 ngram

    ++g_tests_passed;
}

// 4. Multi-branch proposal & longest-match lossless greedy verification.
void test_multi_branch_proposal_and_greedy_verification() {
    LookaheadPoolConfig cfg;
    cfg.ngram_size = 5u;  // 4-token continuations
    cfg.max_branches = 4u;
    LookaheadNgramPool pool(cfg);

    // Three candidate branches of length 4 after last_token = 7.
    const std::vector<LookaheadBranch> branches = {
        {10, 20, 30, 40},  // Matches 1 token (10), bonus = 99
        {10, 99, 88, 77},  // Matches 3 tokens (10, 99, 88), bonus = 66
        {10, 99, 88, 55},  // Also matches 3 tokens (10, 99, 88), tie -> branch 1 wins
    };
    const std::vector<std::vector<LookaheadTokenId>> target_argmax = {
        {10, 99, 100, 101, 102},
        {10, 99, 88, 66, 67},
        {10, 99, 88, 66, 68},
    };

    const LookaheadVerifyResult res = pool.verify_branches_greedy(branches, target_argmax);
    CHECK(res.matched_branch_index == 1);
    CHECK(res.matched_draft_tokens == 3u);
    CHECK(res.has_bonus_token);
    CHECK(res.bonus_token == 66);
    CHECK((res.accepted_tokens == std::vector<LookaheadTokenId>{10, 99, 88, 66}));
    CHECK(res.total_accepted() == 4u);

    // Full branch match (all 4 draft tokens match) -> 4 + 1 bonus = 5 tokens in 1 step!
    const std::vector<LookaheadBranch> full_branches = {
        {10, 99, 88, 66},
    };
    const std::vector<std::vector<LookaheadTokenId>> full_argmax = {
        {10, 99, 88, 66, 55},
    };
    const LookaheadVerifyResult full_res =
        pool.verify_branches_greedy(full_branches, full_argmax);
    CHECK(full_res.matched_branch_index == 0);
    CHECK(full_res.matched_draft_tokens == 4u);
    CHECK(full_res.has_bonus_token);
    CHECK(full_res.bonus_token == 55);
    CHECK((full_res.accepted_tokens == std::vector<LookaheadTokenId>{10, 99, 88, 66, 55}));

    // Zero draft matches -> still emits 1 exact greedy bonus token (lossless fallback).
    const std::vector<LookaheadBranch> miss_branches = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
    };
    const std::vector<std::vector<LookaheadTokenId>> miss_argmax = {
        {42, 43, 44, 45, 46},
        {42, 47, 48, 49, 50},
    };
    const LookaheadVerifyResult miss_res =
        pool.verify_branches_greedy(miss_branches, miss_argmax);
    CHECK(miss_res.matched_branch_index == 0);
    CHECK(miss_res.matched_draft_tokens == 0u);
    CHECK(miss_res.has_bonus_token);
    CHECK(miss_res.bonus_token == 42);
    CHECK((miss_res.accepted_tokens == std::vector<LookaheadTokenId>{42}));

    // Telemetry check: 3 verify steps, accepted 4 + 5 + 1 = 10 tokens -> 3.333 tokens/step.
    CHECK(pool.stats().verify_steps == 3u);
    CHECK(pool.stats().total_accepted_tokens == 10u);
    CHECK(pool.stats().total_draft_hits == 7u);
    CHECK(pool.stats().total_bonus_tokens == 3u);
    CHECK(pool.stats().mean_tokens_per_step() > 3.0);

    ++g_tests_passed;
}

// Helper: deterministic target oracle over a ground-truth token stream.
// Given a generated prefix matching ground_truth[0..pos], returns the exact
// greedy next token ground_truth[pos+1], or a deterministic hash if diverged.
LookaheadTokenId oracle_next_token(const std::vector<LookaheadTokenId>& ground_truth,
                                   const std::vector<LookaheadTokenId>& prefix) {
    const std::size_t len = prefix.size();
    bool matches = (len < ground_truth.size());
    if (matches) {
        for (std::size_t i = 0u; i < len; ++i) {
            if (prefix[i] != ground_truth[i]) {
                matches = false;
                break;
            }
        }
    }
    if (matches) {
        return ground_truth[len];
    }
    // Diverged speculative branch: deterministic off-path prediction.
    std::uint32_t h = 2166136261u;
    for (LookaheadTokenId tok : prefix) {
        h ^= static_cast<std::uint32_t>(tok);
        h *= 16777619u;
    }
    return static_cast<LookaheadTokenId>(900000 + (h % 1000u));
}

// End-to-end Lookahead Decoding simulation verifying bit-identical output (Delta-KLD = 0.000)
// and speedup > 1.0 tokens/step.
double run_lookahead_simulation(const std::vector<LookaheadTokenId>& prompt,
                                const std::vector<LookaheadTokenId>& target_continuation,
                                std::size_t ngram_size,
                                std::size_t max_branches) {
    std::vector<LookaheadTokenId> ground_truth = prompt;
    ground_truth.insert(ground_truth.end(), target_continuation.begin(), target_continuation.end());

    // Reference: standard autoregressive greedy decoding.
    std::vector<LookaheadTokenId> ar_seq = prompt;
    while (ar_seq.size() < ground_truth.size()) {
        ar_seq.push_back(oracle_next_token(ground_truth, ar_seq));
    }
    CHECK(ar_seq == ground_truth);

    // Lookahead Decoding with Jacobi window + prompt/output history pooling.
    LookaheadPoolConfig cfg;
    cfg.ngram_size = ngram_size;
    cfg.window_size = 7u;
    cfg.max_branches = max_branches;
    cfg.max_ngrams_per_token = 8u;
    cfg.max_keys = 2048u;

    LookaheadNgramPool pool(cfg);
    CHECK(pool.is_valid());

    // Warm-start pool from prompt history.
    pool.harvest_sequence(prompt);

    LookaheadJacobiWindow jacobi_window(ngram_size, cfg.window_size);
    std::vector<LookaheadTokenId> la_seq = prompt;

    while (la_seq.size() < ground_truth.size()) {
        const LookaheadTokenId last_tok = la_seq.back();
        const auto branches = pool.propose_verification_branches(last_tok, max_branches);

        LookaheadVerifyResult vres;
        if (branches.empty()) {
            const LookaheadTokenId exact_next = oracle_next_token(ground_truth, la_seq);
            vres = pool.verify_branches_greedy({}, {}, exact_next);
        } else {
            std::vector<std::vector<LookaheadTokenId>> argmax_per_branch;
            argmax_per_branch.reserve(branches.size());
            for (const auto& br : branches) {
                std::vector<LookaheadTokenId> probe = la_seq;
                std::vector<LookaheadTokenId> row_argmax;
                row_argmax.reserve(br.size() + 1u);
                row_argmax.push_back(oracle_next_token(ground_truth, probe));
                for (LookaheadTokenId draft_tok : br) {
                    probe.push_back(draft_tok);
                    row_argmax.push_back(oracle_next_token(ground_truth, probe));
                }
                argmax_per_branch.push_back(std::move(row_argmax));
            }
            vres = pool.verify_branches_greedy(branches, argmax_per_branch);
        }

        CHECK(!vres.accepted_tokens.empty());
        const std::size_t remaining = ground_truth.size() - la_seq.size();
        const std::size_t emit = std::min(remaining, vres.accepted_tokens.size());
        for (std::size_t i = 0u; i < emit; ++i) {
            la_seq.push_back(vres.accepted_tokens[i]);
        }

        // Feed newly accepted tail back into history pool & simulated Jacobi lookahead row.
        const std::size_t tail_start =
            (la_seq.size() > ngram_size + 4u) ? (la_seq.size() - (ngram_size + 4u)) : 0u;
        std::vector<LookaheadTokenId> tail(la_seq.begin() + static_cast<std::ptrdiff_t>(tail_start),
                                           la_seq.end());
        pool.harvest_sequence(tail);

        // Simulate a parallel Jacobi lookahead row of width W starting near current pos.
        std::vector<LookaheadTokenId> jacobi_row;
        jacobi_row.reserve(cfg.window_size);
        for (std::size_t w = 0u; w < cfg.window_size; ++w) {
            const std::size_t idx = la_seq.size() + w;
            if (idx < ground_truth.size()) {
                jacobi_row.push_back(ground_truth[idx]);
            }
        }
        if (!jacobi_row.empty()) {
            jacobi_window.push_row(jacobi_row, pool);
        }
    }

    // Strict bit-identical equivalence to standard autoregressive greedy decoding (Delta-KLD = 0.000).
    CHECK(la_seq == ar_seq);
    return pool.stats().mean_tokens_per_step();
}

// 5. Speedup > 1.0 tokens/step on repetitive Code, JSON, and Japanese (JA) patterns.
void test_speedup_repetitive_code_json_ja_patterns() {
    // Pattern A: Repetitive C++/Python-style code tokens (struct fields / loop boilerplate).
    const std::vector<LookaheadTokenId> code_prompt = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
    };
    std::vector<LookaheadTokenId> code_target;
    for (int rep = 0; rep < 8; ++rep) {
        const std::vector<LookaheadTokenId> block = {
            101, 102, 103, 104, 105, 106, 107, 108, 109, 110 + rep};
        code_target.insert(code_target.end(), block.begin(), block.end());
    }
    const double code_tps = run_lookahead_simulation(code_prompt, code_target, 5u, 4u);
    CHECK(code_tps > 1.5);

    // Pattern B: Repetitive JSON array records {"id": X, "status": "ok", "score": Y}.
    const std::vector<LookaheadTokenId> json_prompt = {
        200, 201, 202, 203, 1, 204, 205, 206, 207, 208, 209, 10, 210,
        200, 201, 202, 203, 2, 204, 205, 206, 207, 208, 209, 20, 210,
    };
    std::vector<LookaheadTokenId> json_target;
    for (int rec = 3; rec <= 10; ++rec) {
        const std::vector<LookaheadTokenId> record = {
            200, 201, 202, 203, rec, 204, 205, 206, 207, 208, 209, rec * 10, 210};
        json_target.insert(json_target.end(), record.begin(), record.end());
    }
    const double json_tps = run_lookahead_simulation(json_prompt, json_target, 5u, 4u);
    CHECK(json_tps > 1.5);

    // Pattern C: Repetitive Japanese (JA) structured report phrases
    // (e.g., repeated "項目N: 検証結果は正常です。詳細を確認しました。").
    const std::vector<LookaheadTokenId> ja_prompt = {
        3001, 3002, 1, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010,
        3001, 3002, 2, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010,
    };
    std::vector<LookaheadTokenId> ja_target;
    for (int item = 3; item <= 10; ++item) {
        const std::vector<LookaheadTokenId> sentence = {
            3001, 3002, item, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010};
        ja_target.insert(ja_target.end(), sentence.begin(), sentence.end());
    }
    const double ja_tps = run_lookahead_simulation(ja_prompt, ja_target, 5u, 4u);
    CHECK(ja_tps > 1.5);

    std::cout << "[INFO] Lookahead speedup tokens/step -> Code: " << code_tps
              << ", JSON: " << json_tps << ", JA: " << ja_tps << "\n";

    ++g_tests_passed;
}

// 6. Edge-case safety: N < 2 rejection, empty branches, malformed inputs, overflow guards.
void test_edge_cases_and_overflow_guards() {
    // N < 2 rejected (N = 0, N = 1).
    for (std::size_t bad_n : {std::size_t{0u}, std::size_t{1u}}) {
        LookaheadPoolConfig bad_cfg;
        bad_cfg.ngram_size = bad_n;
        CHECK(!LookaheadNgramPool::is_valid_config(bad_cfg));
        LookaheadNgramPool bad_pool(bad_cfg);
        CHECK(!bad_pool.is_valid());
        CHECK(!bad_pool.insert_ngram({1, 2}));
        CHECK(bad_pool.harvest_sequence({1, 2, 3, 4}) == 0u);
        CHECK(bad_pool.harvest_jacobi_window({{1, 2}, {3, 4}}) == 0u);
        CHECK(bad_pool.propose_verification_branches(1, 4u).empty());
        CHECK(bad_pool.stats().rejected_invalid_ops == 4u);
    }

    // Zero caps and oversized N rejected.
    {
        LookaheadPoolConfig cfg;
        cfg.ngram_size = strata::core::kLookaheadMaxNgramSize + 1u;
        CHECK(!cfg.is_valid());
    }
    {
        LookaheadPoolConfig cfg;
        cfg.max_ngrams_per_token = 0u;
        CHECK(!cfg.is_valid());
    }
    {
        LookaheadPoolConfig cfg;
        cfg.max_keys = 0u;
        CHECK(!cfg.is_valid());
    }
    {
        LookaheadPoolConfig cfg;
        cfg.window_size = 0u;
        CHECK(!cfg.is_valid());
    }
    {
        LookaheadPoolConfig cfg;
        cfg.max_branches = 0u;
        CHECK(!cfg.is_valid());
    }

    // Overflow guard on max_keys * max_ngrams_per_token * (N - 1).
    {
        LookaheadPoolConfig overflow_cfg;
        overflow_cfg.ngram_size = 5u;
        overflow_cfg.max_keys = std::numeric_limits<std::size_t>::max() / 2u;
        overflow_cfg.max_ngrams_per_token = 8u;
        CHECK(!overflow_cfg.is_valid());
        LookaheadNgramPool overflow_pool(overflow_cfg);
        CHECK(!overflow_pool.is_valid());
        CHECK(overflow_pool.max_total_ngrams_bound() == 0u);
        CHECK(overflow_pool.estimated_token_slots_bound() == 0u);
    }

    // Wrong-length insert_ngram rejected on a valid pool.
    LookaheadPoolConfig valid_cfg;
    valid_cfg.ngram_size = 4u;
    LookaheadNgramPool pool(valid_cfg);
    CHECK(!pool.insert_ngram({1, 2, 3}));        // Too short
    CHECK(!pool.insert_ngram({1, 2, 3, 4, 5}));  // Too long
    CHECK(pool.stats().rejected_invalid_ops == 2u);

    // Empty branches & mismatched target_argmax_per_branch safety.
    {
        const auto empty_res = verify_lookahead_branches_greedy({}, {});
        CHECK(empty_res.matched_branch_index == -1);
        CHECK(empty_res.accepted_tokens.empty());
        CHECK(!empty_res.has_bonus_token);

        // Fallback overload guarantees 1 exact autoregressive token even with no branches.
        const auto fb_res = pool.verify_branches_greedy({}, {}, 777);
        CHECK(fb_res.matched_branch_index == -1);
        CHECK(fb_res.has_bonus_token);
        CHECK(fb_res.bonus_token == 777);
        CHECK((fb_res.accepted_tokens == std::vector<LookaheadTokenId>{777}));

        // Branch matches all tokens with no trailing bonus slot in target_argmax.
        const std::vector<LookaheadBranch> exact_no_bonus_br = {{11, 22, 33}};
        const std::vector<std::vector<LookaheadTokenId>> exact_no_bonus_am = {{11, 22, 33}};
        const auto nb_res = verify_lookahead_branches_greedy(exact_no_bonus_br, exact_no_bonus_am);
        CHECK(nb_res.matched_branch_index == 0);
        CHECK(nb_res.matched_draft_tokens == 3u);
        CHECK(!nb_res.has_bonus_token);
        CHECK((nb_res.accepted_tokens == std::vector<LookaheadTokenId>{11, 22, 33}));

        // Mismatched sizes & empty argmax rows skipped safely.
        const std::vector<LookaheadBranch> mixed_br = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
        const std::vector<std::vector<LookaheadTokenId>> mixed_am = {{}, {4, 5, 99, 100}};
        const auto m_res = verify_lookahead_branches_greedy(mixed_br, mixed_am);
        CHECK(m_res.matched_branch_index == 1);
        CHECK(m_res.matched_draft_tokens == 2u);
        CHECK(m_res.has_bonus_token);
        CHECK(m_res.bonus_token == 99);
        CHECK((m_res.accepted_tokens == std::vector<LookaheadTokenId>{4, 5, 99}));
    }

    // Regression: direct harvest_jacobi_window must cap column width to config_.window_size.
    {
        LookaheadPoolConfig narrow_cfg;
        narrow_cfg.ngram_size = 3u;
        narrow_cfg.window_size = 2u;
        LookaheadNgramPool narrow_pool(narrow_cfg);
        const std::vector<std::vector<LookaheadTokenId>> wide_rows = {
            {10, 20, 30, 40, 50},
            {11, 21, 31, 41, 51},
            {12, 22, 32, 42, 52},
        };
        CHECK(narrow_pool.harvest_jacobi_window(wide_rows) == 2u);
        CHECK(narrow_pool.contains_key(10));
        CHECK(narrow_pool.contains_key(20));
        CHECK(!narrow_pool.contains_key(30));
        CHECK(!narrow_pool.contains_key(40));
        CHECK(!narrow_pool.contains_key(50));

        // Invalid LookaheadJacobiWindow and mismatched ngram_size safely return 0.
        LookaheadJacobiWindow bad_win(1u, 4u);
        CHECK(!bad_win.is_valid());
        CHECK(bad_win.push_row({1, 2, 3}, narrow_pool) == 0u);

        LookaheadJacobiWindow mismatch_win(4u, 2u);
        CHECK(mismatch_win.is_valid());
        CHECK(mismatch_win.push_row({1, 2}, narrow_pool) == 0u);
    }

    // Clear resets pool contents cleanly.
    CHECK(pool.insert_ngram({10, 20, 30, 40}));
    CHECK(pool.total_ngrams() == 1u);
    pool.clear();
    CHECK(pool.num_keys() == 0u);
    CHECK(pool.total_ngrams() == 0u);
    CHECK(pool.propose_verification_branches(10, 4u).empty());

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_jacobi_window_harvesting();
    test_bounded_lru_eviction_and_dedup();
    test_multi_branch_proposal_and_greedy_verification();
    test_speedup_repetitive_code_json_ja_patterns();
    test_edge_cases_and_overflow_guards();

    std::cout << "ALL LOOKAHEAD NGRAM POOL TESTS PASSED: " << g_tests_passed << "\n";
    return 0;
}
