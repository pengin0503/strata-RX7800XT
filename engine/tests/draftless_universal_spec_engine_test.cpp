// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/draftless_universal_spec_engine_test.cpp
//
// Standalone C++20 unit tests for Pack 26 Lane 7 (Original Novel Hybrid #18):
// Draftless-Universal-SpecEngine
// (Zero-Draft-Model Self-Speculative Coordinator: Grammar/JSON Forced-Token
//  Fast-Forward + Longest-Match Suffix Retrieval + Online N-gram Lookahead).

// Include sibling strata::core headers alongside draftless_universal_spec_engine.hpp
// to verify zero ODR or symbol collisions at compile time.
#include "strata/core/entropy_adaptive_spec_depth.hpp"
#include "strata/core/grammar_guided_spec_tree.hpp"
#include "strata/core/lookahead_ngram_pool.hpp"
#include "strata/core/retrieval_suffix_draft_pool.hpp"
#include "strata/core/zerocopy_tree_shadow_verify.hpp"
#include "strata/core/draftless_universal_spec_engine.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_tests_passed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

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

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void clear_test_envs() {
    using namespace strata::core;
    set_env_var(kDraftlessSpecEnvVar, nullptr);
    set_env_var(kDraftlessSpecKvFp8EnvVar, nullptr);
    set_env_var(kDraftlessSpecHcQ8EnvVar, nullptr);
    set_env_var(kDraftlessSpecAllowSsdSpillEnvVar, nullptr);
    set_env_var(kDraftlessSpecZeroSsdPassEnvVar, nullptr);
}

void verify_tree_structural_invariants(const strata::core::DraftlessSpecVerificationTree& tree) {
    using namespace strata::core;
    CHECK(tree.nodes.size() <= kDraftlessSpecMaxTreeNodes);
    if (tree.nodes.empty()) {
        CHECK(tree.wave32_padded_lanes == 0u);
        CHECK(approx_eq(tree.lane_utilization, 0.0));
        return;
    }

    CHECK(tree.wave32_padded_lanes == kDraftlessSpecWaveWidth);
    CHECK(approx_eq(tree.lane_utilization,
                    static_cast<double>(tree.nodes.size()) /
                        static_cast<double>(kDraftlessSpecWaveWidth)));

    std::uint32_t expected_roots = 0u;
    std::uint32_t max_d = 0u;

    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        CHECK(n.node_id == static_cast<std::uint32_t>(i));
        CHECK(n.token_id >= 0);
        CHECK(n.confidence >= 0.0 && n.confidence <= 1.0);
        CHECK(n.rope_offset == n.depth);
        CHECK((n.ancestor_mask & (1u << n.node_id)) != 0u);
        CHECK(static_cast<std::uint32_t>(std::popcount(n.ancestor_mask)) == n.depth + 1u);

        if (n.depth > max_d) {
            max_d = n.depth;
        }

        if (n.parent_id == kDraftlessSpecInvalidParent) {
            CHECK(n.depth == 0u);
            CHECK(n.ancestor_mask == (1u << n.node_id));
            expected_roots |= (1u << n.node_id);
        } else {
            CHECK(n.parent_id >= 0);
            CHECK(static_cast<std::size_t>(n.parent_id) < i);
            const auto& p = tree.nodes[static_cast<std::size_t>(n.parent_id)];
            CHECK(n.depth == p.depth + 1u);
            CHECK(n.ancestor_mask == (p.ancestor_mask | (1u << n.node_id)));
            CHECK((p.children_mask & (1u << n.node_id)) != 0u);
        }

        // Verify no duplicate (parent_id, token_id) siblings exist (deduplication invariant).
        for (std::size_t j = i + 1u; j < tree.nodes.size(); ++j) {
            CHECK(!(tree.nodes[j].parent_id == n.parent_id &&
                    tree.nodes[j].token_id == n.token_id));
        }
    }

    CHECK(tree.root_mask == expected_roots);
    CHECK(tree.max_depth == max_d);
    CHECK(tree.zero_ssd_pass_verified == true);
}

void test_dynamic_env_toggle_and_safety_invariants() {
    using namespace strata::core;
    clear_test_envs();

    // Compile-time & static constants check.
    static_assert(STRATA_KV_FP8 == 0);
    static_assert(STRATA_HC_Q8 == 0);
    static_assert(kDraftlessSpecZeroSsdPass == true);
    static_assert(kDraftlessSpecMaxTreeNodes == 32u);
    static_assert(kDraftlessSpecWaveWidth == 32u);

    // Default OFF when unset.
    CHECK(!draftless_universal_spec_enabled());
    CHECK(draftless_spec_policy_guards_ok());

    DraftlessSpecEngine engine;
    engine.ingest_prompt({10, 20, 30, 40, 10, 20});
    auto t0 = engine.propose_tree();
    CHECK(t0.status == DraftlessSpecStatus::FeatureDisabled);
    CHECK(t0.empty());

    // Exact "1" enables dynamically.
    set_env_var(kDraftlessSpecEnvVar, "1");
    CHECK(draftless_universal_spec_enabled());

    auto t1 = engine.propose_tree();
    CHECK(t1.status == DraftlessSpecStatus::Ok);
    CHECK(!t1.empty());
    verify_tree_structural_invariants(t1);

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kDraftlessSpecEnvVar, "0");
    CHECK(!draftless_universal_spec_enabled());
    set_env_var(kDraftlessSpecEnvVar, "true");
    CHECK(!draftless_universal_spec_enabled());
    set_env_var(kDraftlessSpecEnvVar, "yes");
    CHECK(!draftless_universal_spec_enabled());
    set_env_var(kDraftlessSpecEnvVar, "");
    CHECK(!draftless_universal_spec_enabled());

    // Re-enable dynamically.
    set_env_var(kDraftlessSpecEnvVar, "1");
    CHECK(draftless_universal_spec_enabled());

    // Runtime STRATA_KV_FP8=1 must be strictly rejected.
    set_env_var(kDraftlessSpecKvFp8EnvVar, "1");
    CHECK(!draftless_spec_kv_fp8_forbidden_ok());
    CHECK(!draftless_spec_policy_guards_ok());
    auto t_fp8 = engine.propose_tree();
    CHECK(t_fp8.status == DraftlessSpecStatus::ForbiddenKvFp8);
    CHECK(t_fp8.empty());
    set_env_var(kDraftlessSpecKvFp8EnvVar, "0");
    CHECK(draftless_spec_kv_fp8_forbidden_ok());

    // Runtime STRATA_HC_Q8=1 must be strictly rejected.
    set_env_var(kDraftlessSpecHcQ8EnvVar, "1");
    CHECK(!draftless_spec_hc_q8_forbidden_ok());
    CHECK(!draftless_spec_policy_guards_ok());
    auto t_hcq8 = engine.propose_tree();
    CHECK(t_hcq8.status == DraftlessSpecStatus::ForbiddenHcQ8);
    CHECK(t_hcq8.empty());
    set_env_var(kDraftlessSpecHcQ8EnvVar, "0");
    CHECK(draftless_spec_hc_q8_forbidden_ok());

    // 0-SSD PASS invariant: allow_ssd_spill = true must be strictly rejected.
    DraftlessSpecConfig bad_ssd_cfg;
    bad_ssd_cfg.allow_ssd_spill = true;
    DraftlessSpecEngine bad_ssd_engine(bad_ssd_cfg);
    auto t_ssd = bad_ssd_engine.propose_tree();
    CHECK(t_ssd.status == DraftlessSpecStatus::ForbiddenSsdSpill);
    CHECK(t_ssd.empty());
    CHECK(bad_ssd_engine.stats().zero_ssd_bytes_read == 0u);
    CHECK(bad_ssd_engine.stats().zero_ssd_bytes_written == 0u);

    // Invalid config (> 32 nodes) must be rejected.
    DraftlessSpecConfig bad_tree_cfg;
    bad_tree_cfg.max_tree_nodes = 33u;
    CHECK(!bad_tree_cfg.is_valid());
    DraftlessSpecEngine bad_tree_engine(bad_tree_cfg);
    auto t_cfg = bad_tree_engine.propose_tree();
    CHECK(t_cfg.status == DraftlessSpecStatus::InvalidConfig);

    clear_test_envs();
    ++g_tests_passed;
}

void test_grammar_forced_fast_forward_priority() {
    using namespace strata::core;
    clear_test_envs();
    set_env_var(kDraftlessSpecEnvVar, "1");

    DraftlessSpecEngine engine;
    // Prompt has JSON pattern: {"status": "ok", "code": 200}
    // Represented as token IDs: 100={" , 101=status , 102=": " , 103=ok , 104=", " , 105=code , 106=": , 107=200 , 108=}
    engine.ingest_prompt({100, 101, 102, 103, 104, 105, 106, 107, 108, 100});

    // Grammar/JSON FSM forces deterministic key sequence: [101, 102] (confidence 1.0).
    // After [100, 101, 102], Suffix Retrieval & N-gram should seamlessly continue with [103, 104, 105, ...]!
    DraftlessSpecGrammarForcedChain forced;
    forced.tokens = {101, 102};
    forced.deterministic = true;

    auto tree = engine.propose_tree(forced);
    CHECK(tree.status == DraftlessSpecStatus::Ok);
    verify_tree_structural_invariants(tree);

    // First 2 nodes must be the deterministic grammar trunk with confidence == 1.0.
    CHECK(tree.nodes.size() >= 4u);
    CHECK(tree.nodes[0].token_id == 101);
    CHECK(tree.nodes[0].primary_source == DraftlessSpecSource::GrammarForced);
    CHECK(approx_eq(tree.nodes[0].confidence, 1.0));
    CHECK(tree.nodes[0].parent_id == kDraftlessSpecInvalidParent);

    CHECK(tree.nodes[1].token_id == 102);
    CHECK(tree.nodes[1].primary_source == DraftlessSpecSource::GrammarForced);
    CHECK(approx_eq(tree.nodes[1].confidence, 1.0));
    CHECK(tree.nodes[1].parent_id == 0);

    // Continuation attached under node 1 must predict 103 -> 104 -> 105 from suffix/ngram!
    bool found_103_under_1 = false;
    for (const auto& n : tree.nodes) {
        if (n.parent_id == 1 && n.token_id == 103) {
            found_103_under_1 = true;
            CHECK(n.confidence < 1.0);
            CHECK((n.source_mask & kDraftlessSpecSourceBitSuffix) != 0u);
        }
    }
    CHECK(found_103_under_1);

    // Non-deterministic forced chain should be ignored.
    DraftlessSpecGrammarForcedChain non_det;
    non_det.tokens = {999, 998};
    non_det.deterministic = false;
    auto tree2 = engine.propose_tree(non_det);
    for (const auto& n : tree2.nodes) {
        CHECK(n.token_id != 999);
        CHECK(n.primary_source != DraftlessSpecSource::GrammarForced);
    }

    clear_test_envs();
    ++g_tests_passed;
}

void test_longest_match_suffix_retrieval_and_pruning() {
    using namespace strata::core;

    // Small history cap to exercise ring pruning and stale seed cleanup under ASan.
    DraftlessSpecSuffixIndex idx(/*history_cap=*/32u, /*min_match_len=*/2u, /*max_positions=*/8u);

    // Earlier shorter match: [1, 2] -> [50, 51, 52]
    // Later longer match:    [9, 1, 2] -> [60, 61, 62]
    // Current tail:          [9, 1, 2]
    idx.append_tokens({1, 2, 50, 51, 52, 7, 8, 9, 1, 2, 60, 61, 62, 3, 4, 9, 1, 2});

    auto chains = idx.retrieve({}, /*max_continuation_len=*/3u, /*max_chains=*/2u);
    CHECK(chains.size() == 2u);
    // Longest match (len 3: [9, 1, 2]) must rank first -> continuation [60, 61, 62].
    CHECK(chains[0].match_length == 3u);
    CHECK(chains[0].tokens == (std::vector<std::int32_t>{60, 61, 62}));
    CHECK(chains[0].confidences[0] > chains[1].confidences[0]);
    // Shorter match (len 2: [1, 2]) ranks second -> continuation [50, 51, 52].
    CHECK(chains[1].match_length == 2u);
    CHECK(chains[1].tokens == (std::vector<std::int32_t>{50, 51, 52}));

    // Push > history_cap tokens to trigger pruning and verify no stale/OOB access.
    for (std::int32_t t = 100; t < 160; ++t) {
        idx.append_token(t);
    }
    CHECK(idx.history_size() == 32u);
    // Old pattern [9, 1, 2] should have been pruned out.
    auto pruned_chains = idx.retrieve({9, 1, 2}, 3u, 2u);
    CHECK(pruned_chains.empty());

    ++g_tests_passed;
}

void test_online_ngram_lookahead_and_backoff() {
    using namespace strata::core;

    DraftlessSpecNgramPool pool(/*max_order=*/4u, /*max_contexts=*/64u, /*max_branches=*/3u);

    // Repeat a structured code motif: [10, 20, 30, 40, 50] twice, plus branch [10, 20, 30, 41, 51] once.
    pool.observe_tokens({10, 20, 30, 40, 50});
    pool.observe_tokens({10, 20, 30, 40, 50});
    pool.observe_tokens({10, 20, 30, 41, 51});

    // Context ends in [10, 20, 30] via extra_suffix -> 3-gram match should propose 2 branches:
    // branch 0: [40, 50] (count 2), branch 1: [41, 51] (count 1).
    auto chains = pool.propose({10, 20, 30}, /*max_len=*/4u, /*max_chains=*/3u);
    CHECK(chains.size() == 2u);
    CHECK(chains[0].match_length == 3u);
    CHECK(chains[0].tokens.size() >= 2u);
    CHECK(chains[0].tokens[0] == 40);
    CHECK(chains[0].tokens[1] == 50);
    CHECK(chains[1].tokens[0] == 41);
    CHECK(chains[1].tokens[1] == 51);
    CHECK(chains[0].confidences[0] > chains[1].confidences[0]);

    // Backoff test: unseen 3-gram [777, 888, 30] should back off to 1-gram [30] -> [40, 50].
    auto backoff = pool.propose({777, 888, 30}, /*max_len=*/3u, /*max_chains=*/2u);
    CHECK(!backoff.empty());
    CHECK(backoff[0].match_length == 1u);
    CHECK(backoff[0].tokens[0] == 40);

    ++g_tests_passed;
}

void test_three_source_fusion_dedup_and_wave32_cap() {
    using namespace strata::core;
    clear_test_envs();
    set_env_var(kDraftlessSpecEnvVar, "1");

    DraftlessSpecConfig cfg;
    cfg.max_tree_nodes = 32u;
    cfg.initial_draft_len = 10u;
    cfg.max_draft_len = 12u;
    cfg.suffix_max_chains = 4u;
    cfg.ngram_max_chains = 4u;

    DraftlessSpecEngine engine(cfg);
    // Ingest rich repetitive branches that both Suffix Retrieval and N-gram Lookahead will propose,
    // guaranteeing overlapping prefixes (dedup merges) AND >32 total raw candidate tokens (cap test).
    const std::vector<std::int32_t> motif_a = {1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    const std::vector<std::int32_t> motif_b = {1, 2, 3, 10, 11, 22, 23, 24, 25, 26, 27, 28, 29};
    const std::vector<std::int32_t> motif_c = {1, 2, 3, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    const std::vector<std::int32_t> motif_d = {1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49};
    engine.ingest_prompt(motif_a);
    engine.ingest_prompt(motif_a);
    engine.ingest_prompt(motif_b);
    engine.ingest_prompt(motif_c);
    engine.ingest_prompt(motif_d);
    engine.ingest_tokens({1, 2});

    // Add 1 forced token [3] -> virtual context ends in [1, 2, 3].
    DraftlessSpecGrammarForcedChain forced;
    forced.tokens = {3};
    forced.deterministic = true;

    auto tree = engine.propose_tree(forced);
    CHECK(tree.status == DraftlessSpecStatus::Ok);
    verify_tree_structural_invariants(tree);

    // Strictly <= 32 nodes and Wave32 aligned.
    CHECK(tree.nodes.size() <= 32u);
    CHECK(tree.nodes.size() == 32u);  // Should fill the full 32-lane Wave32 budget.
    CHECK(tree.wave32_padded_lanes == 32u);
    CHECK(approx_eq(tree.lane_utilization, 1.0));

    // Must have deduplicated merges between Suffix Retrieval and N-gram Lookahead.
    CHECK(tree.deduplicated_merges > 0u);
    bool found_merged_node = false;
    for (const auto& n : tree.nodes) {
        const std::uint8_t both =
            static_cast<std::uint8_t>(kDraftlessSpecSourceBitSuffix | kDraftlessSpecSourceBitNgram);
        if ((n.source_mask & both) == both) {
            found_merged_node = true;
            // Suffix has higher priority than N-gram when both agree.
            CHECK(n.primary_source == DraftlessSpecSource::RetrievalSuffix);
        }
    }
    CHECK(found_merged_node);

    clear_test_envs();
    ++g_tests_passed;
}

void test_adaptive_controller_scale_up_bypass_and_recovery_probe() {
    using namespace strata::core;
    clear_test_envs();
    set_env_var(kDraftlessSpecEnvVar, "1");

    DraftlessSpecConfig cfg;
    cfg.initial_draft_len = 4u;
    cfg.min_draft_len = 0u;
    cfg.max_draft_len = 12u;
    cfg.ema_alpha = 0.4;
    cfg.scale_up_threshold = 0.65;
    cfg.scale_down_threshold = 0.25;
    cfg.scale_up_step = 2u;
    cfg.scale_down_step = 2u;
    cfg.bypass_low_streak = 2u;
    cfg.probe_interval = 4u;
    cfg.probe_draft_len = 3u;
    cfg.probe_recover_threshold = 0.40;
    cfg.allow_forced_tokens_during_bypass = true;

    DraftlessSpecEngine engine(cfg);
    engine.ingest_prompt({10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10, 11});

    // Phase 1: Repetitive code/JSON -> high acceptance (100%) scales draft_len up to max (12).
    for (int step = 0; step < 6; ++step) {
        auto tree = engine.propose_tree();
        CHECK(tree.status == DraftlessSpecStatus::Ok);
        CHECK(tree.controller_mode == DraftlessSpecControllerMode::Active);
        DraftlessSpecVerifyFeedback fb;
        fb.drafted_tokens = std::max<std::size_t>(tree.target_draft_len, 1u);
        fb.accepted_tokens = fb.drafted_tokens;
        engine.record_verification(fb);
    }
    CHECK(engine.adaptive_state().mode == DraftlessSpecControllerMode::Active);
    CHECK(engine.adaptive_state().current_draft_len == cfg.max_draft_len);

    // Phase 2: High-entropy prose -> 0% acceptance scales draft_len down and enters 0-overhead bypass.
    bool entered_bypass = false;
    for (int step = 0; step < 12; ++step) {
        auto tree = engine.propose_tree();
        if (tree.status == DraftlessSpecStatus::BypassedZeroOverhead) {
            entered_bypass = true;
            CHECK(tree.empty());
            CHECK(tree.wave32_padded_lanes == 0u);
            CHECK(approx_eq(tree.lane_utilization, 0.0));
            break;
        }
        DraftlessSpecVerifyFeedback fb;
        fb.drafted_tokens = std::max<std::size_t>(tree.target_draft_len, 1u);
        fb.accepted_tokens = 0u;
        engine.record_verification(fb);
    }
    CHECK(entered_bypass);
    CHECK(engine.adaptive_state().mode == DraftlessSpecControllerMode::BypassZeroOverhead);
    CHECK(engine.adaptive_state().current_draft_len == 0u);

    // During bypass, deterministic grammar forced tokens STILL fast-forward if present!
    DraftlessSpecGrammarForcedChain forced;
    forced.tokens = {500, 501};
    forced.deterministic = true;
    auto forced_during_bypass = engine.propose_tree(forced);
    CHECK(forced_during_bypass.status == DraftlessSpecStatus::Ok);
    CHECK(forced_during_bypass.controller_mode == DraftlessSpecControllerMode::BypassZeroOverhead);
    CHECK(forced_during_bypass.nodes.size() == 2u);
    CHECK(forced_during_bypass.grammar_node_count == 2u);
    CHECK(forced_during_bypass.suffix_node_count == 0u);
    CHECK(forced_during_bypass.ngram_node_count == 0u);

    // Grammar-only bypass feedback should not exit bypass prematurely.
    auto fb_grammar = DraftlessSpecEngine::verify_tree_greedy(forced_during_bypass, {500, 501});
    CHECK(fb_grammar.was_grammar_only_bypass);
    engine.record_verification(fb_grammar);
    CHECK(engine.adaptive_state().mode == DraftlessSpecControllerMode::BypassZeroOverhead);

    // Phase 3: Advance until periodic recovery probe fires.
    // First probe fails (0% accepted) -> stays in BypassZeroOverhead.
    bool saw_first_probe = false;
    for (int step = 0; step < 8; ++step) {
        auto tree = engine.propose_tree();
        if (tree.is_probe_step) {
            saw_first_probe = true;
            CHECK(tree.controller_mode == DraftlessSpecControllerMode::RecoveryProbe);
            DraftlessSpecVerifyFeedback fb;
            fb.drafted_tokens = 3u;
            fb.accepted_tokens = 0u;
            fb.was_probe = true;
            engine.record_verification(fb);
            break;
        }
        CHECK(tree.status == DraftlessSpecStatus::BypassedZeroOverhead);
    }
    CHECK(saw_first_probe);
    CHECK(engine.adaptive_state().mode == DraftlessSpecControllerMode::BypassZeroOverhead);

    // Next probe succeeds (100% accepted) -> recovers to Active mode!
    bool recovered = false;
    for (int step = 0; step < 8; ++step) {
        auto tree = engine.propose_tree();
        if (tree.is_probe_step) {
            CHECK(tree.controller_mode == DraftlessSpecControllerMode::RecoveryProbe);
            DraftlessSpecVerifyFeedback fb;
            fb.drafted_tokens = 3u;
            fb.accepted_tokens = 3u;
            fb.was_probe = true;
            engine.record_verification(fb);
            recovered = (engine.adaptive_state().mode == DraftlessSpecControllerMode::Active);
            break;
        }
    }
    CHECK(recovered);
    CHECK(engine.adaptive_state().total_probe_recoveries == 1u);
    CHECK(engine.adaptive_state().current_draft_len >= 2u);

    clear_test_envs();
    ++g_tests_passed;
}

void test_end_to_end_greedy_verify_and_online_learning() {
    using namespace strata::core;
    clear_test_envs();
    set_env_var(kDraftlessSpecEnvVar, "1");

    DraftlessSpecConfig cfg;
    cfg.backend = DraftlessSpecBackend::Rtx3060Sm86Warp32;
    cfg.initial_draft_len = 6u;
    cfg.max_draft_len = 10u;

    DraftlessSpecEngine engine(cfg);
    // Start with a prompt containing a repeated template block.
    engine.ingest_prompt({1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2});

    // Propose tree with NO draft model, NO MTP head, NO EAGLE head.
    auto tree = engine.propose_tree();
    CHECK(tree.status == DraftlessSpecStatus::Ok);
    CHECK(tree.backend == DraftlessSpecBackend::Rtx3060Sm86Warp32);
    verify_tree_structural_invariants(tree);

    // Target model agrees on [3, 4, 5, 6] then diverges to bonus token 99.
    auto fb = DraftlessSpecEngine::verify_tree_greedy(tree, {3, 4, 5, 6, 99});
    CHECK(fb.accepted_tokens == 4u);
    CHECK(fb.accepted_token_ids == (std::vector<std::int32_t>{3, 4, 5, 6}));
    CHECK(fb.bonus_token_id == 99);

    const std::size_t prev_hist = engine.suffix_history_size();
    engine.record_verification(fb);
    // Accepted tokens (4) + bonus token (1) = 5 tokens learned online.
    CHECK(engine.suffix_history_size() == prev_hist + 5u);
    CHECK(engine.stats().total_accepted_tokens == 4u);
    CHECK(engine.stats().zero_ssd_bytes_read == 0u);
    CHECK(engine.stats().zero_ssd_bytes_written == 0u);

    clear_test_envs();
    ++g_tests_passed;
}

void test_name_helpers() {
    using namespace strata::core;
    CHECK(draftless_spec_status_name(DraftlessSpecStatus::Ok)[0] == 'O');
    CHECK(draftless_spec_status_name(DraftlessSpecStatus::BypassedZeroOverhead)[0] == 'B');
    CHECK(draftless_spec_source_name(DraftlessSpecSource::GrammarForced)[0] == 'G');
    CHECK(draftless_spec_source_name(DraftlessSpecSource::RetrievalSuffix)[0] == 'R');
    CHECK(draftless_spec_source_name(DraftlessSpecSource::NgramLookahead)[0] == 'N');
    CHECK(draftless_spec_backend_name(DraftlessSpecBackend::Rx7800XtGfx1101Wave32)[0] == 'R');
    CHECK(draftless_spec_backend_name(DraftlessSpecBackend::Rtx3060Sm86Warp32)[0] == 'R');
    CHECK(draftless_spec_controller_mode_name(DraftlessSpecControllerMode::RecoveryProbe)[0] == 'R');
    ++g_tests_passed;
}

void test_adversarial_ub_overflow_enum_and_zero_ssd_env_regressions() {
    using namespace strata::core;
    clear_test_envs();
    set_env_var(kDraftlessSpecEnvVar, "1");

    // 1. Invalid min_draft_len > max_draft_len or max_draft_len == 0 must not trigger std::clamp UB.
    DraftlessSpecConfig bad_clamp_cfg;
    bad_clamp_cfg.min_draft_len = 8u;
    bad_clamp_cfg.max_draft_len = 4u;
    CHECK(!bad_clamp_cfg.is_valid());
    DraftlessSpecEngine bad_clamp_engine(bad_clamp_cfg);
    CHECK(bad_clamp_engine.propose_tree().status == DraftlessSpecStatus::InvalidConfig);

    DraftlessSpecConfig zero_max_cfg;
    zero_max_cfg.max_draft_len = 0u;
    CHECK(!zero_max_cfg.is_valid());
    DraftlessSpecEngine zero_max_engine(zero_max_cfg);
    CHECK(zero_max_engine.propose_tree().status == DraftlessSpecStatus::InvalidConfig);

    // 2. Unvalidated backend enum must be rejected by is_valid().
    DraftlessSpecConfig bad_backend_cfg;
    bad_backend_cfg.backend = static_cast<DraftlessSpecBackend>(99u);
    CHECK(!bad_backend_cfg.is_valid());
    DraftlessSpecEngine bad_backend_engine(bad_backend_cfg);
    CHECK(bad_backend_engine.propose_tree().status == DraftlessSpecStatus::InvalidConfig);

    // 3. scale_up_step = SIZE_MAX must not wrap around; scale_down_step must respect min_draft_len.
    DraftlessSpecConfig step_cfg;
    step_cfg.min_draft_len = 3u;
    step_cfg.initial_draft_len = 4u;
    step_cfg.max_draft_len = 10u;
    step_cfg.ema_alpha = 1.0;
    step_cfg.scale_up_step = std::numeric_limits<std::size_t>::max();
    step_cfg.scale_down_step = 2u;
    step_cfg.bypass_low_streak = 5u;
    DraftlessSpecAdaptiveController ctrl(step_cfg);

    DraftlessSpecVerifyFeedback hi_fb;
    hi_fb.drafted_tokens = 4u;
    hi_fb.accepted_tokens = 4u;
    ctrl.update(hi_fb);
    CHECK(ctrl.state().current_draft_len == 10u);

    // Drop down from 4 with step 2 -> must floor at min_draft_len (3), not 2.
    DraftlessSpecConfig floor_cfg = step_cfg;
    floor_cfg.scale_up_step = 1u;
    DraftlessSpecAdaptiveController floor_ctrl(floor_cfg);
    DraftlessSpecVerifyFeedback lo_fb;
    lo_fb.drafted_tokens = 4u;
    lo_fb.accepted_tokens = 0u;
    floor_ctrl.update(lo_fb);
    CHECK(floor_ctrl.state().current_draft_len == 3u);

    // 4. Runtime STRATA_ALLOW_SSD_KV_SPILL=1 and STRATA_ZERO_SSD_PASS=0 must fail closed.
    DraftlessSpecEngine ok_engine;
    ok_engine.ingest_prompt({1, 2, 3, 4, 1, 2});

    set_env_var(kDraftlessSpecAllowSsdSpillEnvVar, "1");
    CHECK(!draftless_spec_zero_ssd_policy_ok());
    CHECK(!draftless_spec_policy_guards_ok());
    auto t_spill = ok_engine.propose_tree();
    CHECK(t_spill.status == DraftlessSpecStatus::ForbiddenSsdSpill);
    CHECK(!t_spill.zero_ssd_pass_verified);
    set_env_var(kDraftlessSpecAllowSsdSpillEnvVar, "0");

    set_env_var(kDraftlessSpecZeroSsdPassEnvVar, "0");
    CHECK(!draftless_spec_zero_ssd_policy_ok());
    auto t_zssd = ok_engine.propose_tree();
    CHECK(t_zssd.status == DraftlessSpecStatus::ForbiddenSsdSpill);
    CHECK(!t_zssd.zero_ssd_pass_verified);
    set_env_var(kDraftlessSpecZeroSsdPassEnvVar, "1");
    CHECK(draftless_spec_zero_ssd_policy_ok());

    clear_test_envs();
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle_and_safety_invariants();
    test_grammar_forced_fast_forward_priority();
    test_longest_match_suffix_retrieval_and_pruning();
    test_online_ngram_lookahead_and_backoff();
    test_three_source_fusion_dedup_and_wave32_cap();
    test_adaptive_controller_scale_up_bypass_and_recovery_probe();
    test_end_to_end_greedy_verify_and_online_learning();
    test_name_helpers();
    test_adversarial_ub_overflow_enum_and_zero_ssd_env_regressions();

    std::cout << "draftless_universal_spec_engine_test: ALL " << g_tests_passed
              << " TEST SUITES PASSED (0-SSD PASS, STRATA_KV_FP8=0, STRATA_HC_Q8=0)\n";
    return 0;
}
