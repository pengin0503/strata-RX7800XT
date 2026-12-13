// engine/tests/grammar_guided_spec_tree_test.cpp
//
// Standalone C++20 test suite for Grammar-Guided Speculative Tree Pruner
// (XGrammar x SGLang Jump-Forward x EAGLE-3 Dynamic Tree x Lookahead N-Gram Pool).

#include "strata/core/grammar_guided_spec_tree.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> " #cond << "\n"; \
            ++g_tests_failed;                                                              \
            return;                                                                        \
        }                                                                                  \
    } while (0)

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

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Helper: verify that EVERY node and EVERY Jump-Forward macro-edge token in `tree`
// is 100% grammar-legal starting from `root_state`. Returns count of invalid transitions.
std::size_t count_grammar_invalid_nodes(const strata::core::GrammarSpecTree& tree,
                                        const strata::core::GrammarFSM& fsm,
                                        strata::core::GrammarStateId root_state) {
    std::size_t invalid = 0u;
    if (tree.empty()) {
        return 0u;
    }
    for (std::size_t i = 1u; i < tree.num_nodes(); ++i) {
        const auto& nd = tree.nodes[i];
        const auto parent_idx = static_cast<std::size_t>(nd.parent_idx);
        const strata::core::GrammarStateId parent_state = tree.nodes[parent_idx].grammar_state;

        if (!fsm.is_token_allowed(parent_state, nd.token_id)) {
            ++invalid;
            continue;
        }
        strata::core::GrammarStateId cur = fsm.transition(parent_state, nd.token_id);
        if (cur == strata::core::kInvalidGrammarState || cur != nd.entry_grammar_state) {
            ++invalid;
            continue;
        }
        for (const std::int32_t jt : nd.jump_tokens) {
            if (!fsm.is_token_allowed(cur, jt)) {
                ++invalid;
                break;
            }
            cur = fsm.transition(cur, jt);
            if (cur == strata::core::kInvalidGrammarState) {
                ++invalid;
                break;
            }
        }
        if (cur != nd.grammar_state) {
            ++invalid;
        }
    }
    if (tree.nodes[0].grammar_state != root_state) {
        ++invalid;
    }
    return invalid;
}

// -----------------------------------------------------------------------------
// Test 1: Dynamic env toggle STRATA_GRAMMAR_SPEC_TREE (never static-cached)
// -----------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    using namespace strata::core;

    unset_env_var(kEnvGrammarSpecTree);
    CHECK(!grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "1");
    CHECK(grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "0");
    CHECK(!grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "true");
    CHECK(!grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "10");
    CHECK(!grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "");
    CHECK(!grammar_spec_tree_enabled());

    set_env_var(kEnvGrammarSpecTree, "1");
    CHECK(grammar_spec_tree_enabled());

    unset_env_var(kEnvGrammarSpecTree);
    CHECK(!grammar_spec_tree_enabled());

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 2: Pre-Expansion Grammar Masking yields 0 grammar-invalid nodes
// -----------------------------------------------------------------------------
void test_pre_expansion_masking_zero_invalid_nodes() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 64u;
    GrammarFSM fsm(kVocab);
    const auto s0 = fsm.add_state(false);
    const auto s1 = fsm.add_state(false);
    const auto s2 = fsm.add_state(true);

    // Only tokens {2, 5, 9} legal at s0; {12, 15} legal at s1.
    fsm.add_transition(s0, 2, s1);
    fsm.add_transition(s0, 5, s1);
    fsm.add_transition(s0, 9, s1);
    fsm.add_transition(s1, 12, s2);
    fsm.add_transition(s1, 15, s2);

    // Adversarial draft model assigns massive logits (+50) to grammar-INVALID tokens
    // and modest logits (+1..+3) to legal tokens.
    auto draft_fn = [](const std::vector<std::int32_t>&) {
        std::vector<float> logits(kVocab, 50.0f);  // All invalid tokens look huge!
        logits[2] = 3.0f;
        logits[5] = 2.0f;
        logits[9] = 1.0f;
        logits[12] = 4.0f;
        logits[15] = 2.5f;
        return logits;
    };

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 3u;
    cfg.min_cum_prob = 0.001f;

    GrammarGuidedSpecTreeBuilder builder(cfg);
    const GrammarSpecTree tree = builder.build(/*root_token=*/0, s0, fsm, {0}, draft_fn);

    CHECK(tree.num_nodes() > 1u);
    CHECK(count_grammar_invalid_nodes(tree, fsm, s0) == 0u);
    CHECK(tree.stats.draft_candidates_masked_by_grammar > 0u);

    // Verify causal ancestor masks on all nodes.
    for (std::size_t i = 0u; i < tree.num_nodes(); ++i) {
        CHECK(tree.can_attend(i, i));
        CHECK(tree.can_attend(i, 0u));
        if (tree.nodes[i].parent_idx >= 0) {
            CHECK(tree.can_attend(i, static_cast<std::size_t>(tree.nodes[i].parent_idx)));
        }
    }

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 3: Jump-Forward Macro-Edge Compression yields >6 accepted tokens in 1 verify step
//         on a realistic JSON tool-call pattern
// -----------------------------------------------------------------------------
void test_jump_forward_json_tool_call_single_verify() {
    using namespace strata::core;

    // Token vocabulary for JSON tool call:
    //   {"name": "<tool>", "arguments": {"city": "<city>"}}
    // Tokens:
    //   0: BOS / `{`
    //   1: `"name"`  2: `:`  3: ` "`  (3-token forced header after `{`)
    //   4: `get_weather`  5: `search_web`  (branching tool choice)
    //   6: `"`  7: `,`  8: ` "`  9: `arguments`  10: `"`  11: `:`  12: ` {`  13: `"`  14: `city`  15: `"`  16: `:`  17: ` "`
    //      (12-token deterministic Jump-Forward chain!)
    //   18: `Tokyo`  19: `Osaka`  (branching city choice)
    //   20: `"`  21: `}`  22: `}`  (3-token deterministic closing chain!)
    constexpr std::size_t kVocab = 32u;
    GrammarFSM fsm(kVocab);

    // Build states:
    // s_start --(1: `"name"`)--> s_h1 --(2: `:`)--> s_h2 --(3: ` "`)--> s_tool
    const auto s_start = fsm.add_state(false);
    const auto s_h1 = fsm.add_state(false);
    const auto s_h2 = fsm.add_state(false);
    const auto s_tool = fsm.add_state(false);

    fsm.add_transition(s_start, 1, s_h1);
    fsm.add_transition(s_h1, 2, s_h2);
    fsm.add_transition(s_h2, 3, s_tool);

    // s_tool --(4 or 5)--> s_arg0
    const auto s_arg0 = fsm.add_state(false);
    fsm.add_transition(s_tool, 4, s_arg0);
    fsm.add_transition(s_tool, 5, s_arg0);

    // 12-token forced chain: tokens 6..17 from s_arg0 -> s_city
    GrammarStateId prev = s_arg0;
    for (std::int32_t tok = 6; tok <= 17; ++tok) {
        const auto next = fsm.add_state(false);
        fsm.add_transition(prev, tok, next);
        prev = next;
    }
    const GrammarStateId s_city = prev;

    // s_city --(18 or 19)--> s_close0
    const auto s_close0 = fsm.add_state(false);
    fsm.add_transition(s_city, 18, s_close0);
    fsm.add_transition(s_city, 19, s_close0);

    // 3-token forced closing chain: 20 -> 21 -> 22 (accepting)
    const auto s_close1 = fsm.add_state(false);
    const auto s_close2 = fsm.add_state(false);
    const auto s_done = fsm.add_state(true);
    fsm.add_transition(s_close0, 20, s_close1);
    fsm.add_transition(s_close1, 21, s_close2);
    fsm.add_transition(s_close2, 22, s_done);

    // Draft & target both prefer tool=4 (`get_weather`) and city=18 (`Tokyo`).
    auto model_logits = [](const std::vector<std::int32_t>&) {
        std::vector<float> logits(kVocab, 0.0f);
        logits[4] = 5.0f;
        logits[5] = 2.0f;
        logits[18] = 6.0f;
        logits[19] = 1.0f;
        logits[22] = 3.0f;
        return logits;
    };

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 2u;
    cfg.max_jump_len = 16u;
    cfg.enable_jump_forward = true;

    GrammarGuidedSpecTreeBuilder builder(cfg);
    const std::vector<std::int32_t> base_prefix = {0};
    const GrammarSpecTree tree = builder.build(/*root_token=*/0, s_start, fsm, base_prefix, model_logits);

    CHECK(count_grammar_invalid_nodes(tree, fsm, s_start) == 0u);
    CHECK(tree.stats.jump_forward_edges_created >= 2u);
    CHECK(tree.stats.jump_forward_tokens_compressed >= 14u);
    CHECK(tree.stats.max_reached_depth <= 3u);  // Jump-Forward consumed ZERO extra draft depth!

    const ConstrainedTreeVerifyResult vres =
        verify_constrained_tree_greedy(tree, fsm, s_start, base_prefix, model_logits);

    // Total JSON sequence: [1, 2, 3, 4, 6..17 (12 tokens), 18, 20, 21, 22] = 20 tokens!
    // Plus 1 bonus token at s_done (or exact match on all 20 grammar tokens).
    CHECK(vres.accepted_tokens.size() > 6u);
    CHECK(vres.accepted_tokens.size() >= 20u);
    CHECK(vres.jump_forward_tokens_accepted >= 14u);

    // Verify bit-exact equivalence with autoregressive constrained greedy decoding!
    const auto ar_tokens = autoregressive_constrained_greedy_decode(
        fsm, s_start, base_prefix, vres.accepted_tokens.size(), model_logits);
    CHECK(vres.accepted_tokens == ar_tokens);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 4: Grammar-Filtered Lookahead Injection (valid injected, invalid rejected)
// -----------------------------------------------------------------------------
void test_lookahead_grammar_filtered_injection() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 32u;
    GrammarFSM fsm(kVocab);
    const auto s0 = fsm.add_state(false);
    const auto s1 = fsm.add_state(false);
    const auto s2 = fsm.add_state(false);
    const auto s3 = fsm.add_state(true);

    // Legal paths from s0:
    //   Branch A (draft prefers): 1 -> 10 -> 20
    //   Branch B (lookahead has): 2 -> 11 -> 21
    fsm.add_transition(s0, 1, s1);
    fsm.add_transition(s0, 2, s1);
    fsm.add_transition(s1, 10, s2);
    fsm.add_transition(s1, 11, s2);
    fsm.add_transition(s2, 20, s3);
    fsm.add_transition(s2, 21, s3);

    // Draft model only puts top-1 beam on Branch A (top_b_per_level = 1).
    auto draft_fn = [](const std::vector<std::int32_t>&) {
        std::vector<float> logits(kVocab, -5.0f);
        logits[1] = 10.0f;
        logits[10] = 10.0f;
        logits[20] = 10.0f;
        return logits;
    };

    // Target model actually prefers Branch B!
    auto target_fn = [](const std::vector<std::int32_t>&) {
        std::vector<float> logits(kVocab, -5.0f);
        logits[2] = 10.0f;
        logits[11] = 10.0f;
        logits[21] = 10.0f;
        return logits;
    };

    GrammarLookaheadPool pool(8u, 64u);
    // Insert 2 grammar-INVALID continuations and 1 grammar-VALID continuation for root token 0:
    pool.insert_ngram({0, 9, 11, 21});   // Invalid at token 9 (not allowed in s0)
    pool.insert_ngram({0, 2, 11, 29});   // Invalid at last token 29 (not allowed in s2)
    pool.insert_ngram({0, 2, 11, 21});   // 100% grammar-valid!

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 1u;  // Narrow draft beam leaves plenty of free slots for Lookahead
    cfg.enable_jump_forward = false;
    cfg.enable_lookahead_injection = true;

    GrammarGuidedSpecTreeBuilder builder(cfg);
    const std::vector<std::int32_t> base_prefix = {0};
    const GrammarSpecTree tree =
        builder.build(/*root_token=*/0, s0, fsm, base_prefix, draft_fn, &pool);

    CHECK(count_grammar_invalid_nodes(tree, fsm, s0) == 0u);
    CHECK(tree.stats.lookahead_candidates_tested == 3u);
    CHECK(tree.stats.lookahead_candidates_rejected_grammar == 2u);
    CHECK(tree.stats.lookahead_candidates_injected == 1u);
    CHECK(tree.stats.lookahead_nodes_added == 3u);

    // Verify at least one node is marked LookaheadInjected.
    std::size_t lookahead_count = 0u;
    for (const auto& nd : tree.nodes) {
        if (nd.source == GrammarSpecNodeSource::LookaheadInjected) {
            ++lookahead_count;
        }
    }
    CHECK(lookahead_count == 3u);

    // Target verification accepts all 3 tokens of Branch B via the Lookahead-injected path!
    const auto vres = verify_constrained_tree_greedy(tree, fsm, s0, base_prefix, target_fn);
    CHECK(vres.draft_tokens_accepted == 3u);
    CHECK(vres.accepted_tokens.size() >= 3u);
    CHECK(vres.accepted_tokens[0] == 2);
    CHECK(vres.accepted_tokens[1] == 11);
    CHECK(vres.accepted_tokens[2] == 21);

    const auto ar = autoregressive_constrained_greedy_decode(
        fsm, s0, base_prefix, vres.accepted_tokens.size(), target_fn);
    CHECK(vres.accepted_tokens == ar);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 5: Multi-step randomized bit-exact equivalence (Delta-KLD = 0.000)
// -----------------------------------------------------------------------------
void test_bit_exact_equivalence_randomized_multistep() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 24u;
    GrammarFSM fsm(kVocab);
    // Build a 10-state cyclic structured grammar with both branching and forced states.
    std::vector<GrammarStateId> st;
    for (int i = 0; i < 10; ++i) {
        st.push_back(fsm.add_state(false));
    }
    // s0: branch {1, 2, 3} -> s1
    fsm.add_transition(st[0], 1, st[1]);
    fsm.add_transition(st[0], 2, st[1]);
    fsm.add_transition(st[0], 3, st[1]);
    // s1 -> s2 -> s3 -> s4: 3-token forced Jump-Forward chain (tokens 4, 5, 6)
    fsm.add_transition(st[1], 4, st[2]);
    fsm.add_transition(st[2], 5, st[3]);
    fsm.add_transition(st[3], 6, st[4]);
    // s4: branch {7, 8} -> s5, {9} -> s7
    fsm.add_transition(st[4], 7, st[5]);
    fsm.add_transition(st[4], 8, st[5]);
    fsm.add_transition(st[4], 9, st[7]);
    // s5 -> s6 -> s0: 2-token forced chain (tokens 10, 11) looping back to s0
    fsm.add_transition(st[5], 10, st[6]);
    fsm.add_transition(st[6], 11, st[0]);
    // s7 -> s8 -> s9 -> s0: 3-token forced chain (tokens 12, 13, 14)
    fsm.add_transition(st[7], 12, st[8]);
    fsm.add_transition(st[8], 13, st[9]);
    fsm.add_transition(st[9], 14, st[0]);

    // Deterministic hash-based pseudo-random logits depending on seed and prefix.
    auto make_logits_fn = [](std::uint64_t seed) {
        return [seed](const std::vector<std::int32_t>& prefix) {
            std::uint64_t h = seed ^ 0x9E3779B97F4A7C15ULL;
            for (const std::int32_t tok : prefix) {
                h ^= static_cast<std::uint64_t>(tok + 17) + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
            }
            std::vector<float> logits(kVocab, 0.0f);
            for (std::size_t i = 0u; i < kVocab; ++i) {
                h = h * 6364136223846793005ULL + 1442695040888963407ULL;
                const auto bits = static_cast<std::int32_t>((h >> 33u) & 0x7FFFu) - 16384;
                logits[i] = static_cast<float>(bits) * 0.001f;
            }
            return logits;
        };
    };

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 2u;
    cfg.max_jump_len = 8u;
    cfg.min_cum_prob = 0.01f;
    GrammarGuidedSpecTreeBuilder builder(cfg);

    for (std::uint64_t trial = 0u; trial < 25u; ++trial) {
        auto draft_fn = make_logits_fn(1000u + trial);
        auto target_fn = make_logits_fn(5000u + trial);  // Intentionally different from draft!

        const std::vector<std::int32_t> init_prefix = {0};
        constexpr std::size_t kTargetTokens = 24u;

        // Autoregressive constrained greedy ground truth.
        const auto ar_seq = autoregressive_constrained_greedy_decode(
            fsm, st[0], init_prefix, kTargetTokens, target_fn);
        CHECK(ar_seq.size() == kTargetTokens);

        // Iterative Grammar-Guided SpecTree decode.
        std::vector<std::int32_t> spec_seq;
        std::vector<std::int32_t> cur_prefix = init_prefix;
        GrammarStateId cur_state = st[0];

        while (spec_seq.size() < kTargetTokens) {
            const std::int32_t root_tok = cur_prefix.back();
            const GrammarSpecTree tree =
                builder.build(root_tok, cur_state, fsm, cur_prefix, draft_fn);
            CHECK(count_grammar_invalid_nodes(tree, fsm, cur_state) == 0u);

            const auto vres =
                verify_constrained_tree_greedy(tree, fsm, cur_state, cur_prefix, target_fn);
            CHECK(!vres.accepted_tokens.empty());

            for (const std::int32_t tok : vres.accepted_tokens) {
                if (spec_seq.size() >= kTargetTokens) {
                    break;
                }
                spec_seq.push_back(tok);
                cur_prefix.push_back(tok);
                cur_state = fsm.transition(cur_state, tok);
                CHECK(cur_state != kInvalidGrammarState);
            }
        }

        CHECK(spec_seq == ar_seq);
    }

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 6: Cycle Detection in Jump-Forward (mutual cycle & self-loop)
// -----------------------------------------------------------------------------
void test_jump_forward_cycle_detection() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 16u;
    GrammarFSM fsm(kVocab);
    const auto s0 = fsm.add_state(false);
    const auto s1 = fsm.add_state(false);
    const auto s2 = fsm.add_state(false);
    const auto s3 = fsm.add_state(false);

    // Deterministic 3-cycle: s0 --(1)--> s1 --(2)--> s2 --(3)--> s0
    fsm.add_transition(s0, 1, s1);
    fsm.add_transition(s1, 2, s2);
    fsm.add_transition(s2, 3, s0);

    // Self-loop: s3 --(4)--> s3
    fsm.add_transition(s3, 4, s3);

    const JumpForwardChain chain_3 = fsm.extract_jump_forward_chain(s0, 32u);
    CHECK(chain_3.hit_cycle);
    CHECK(chain_3.tokens.size() == 2u);  // s0->s1 (1), s1->s2 (2), then s2->s0 hits cycle!
    CHECK(chain_3.tokens[0] == 1);
    CHECK(chain_3.tokens[1] == 2);
    CHECK(chain_3.end_state == s2);

    const JumpForwardChain chain_self = fsm.extract_jump_forward_chain(s3, 32u);
    CHECK(chain_self.hit_cycle);
    CHECK(chain_self.empty());
    CHECK(chain_self.end_state == s3);

    // Also test inside GrammarGuidedSpecTreeBuilder::build.
    auto draft_fn = [](const std::vector<std::int32_t>&) {
        return std::vector<float>(kVocab, 1.0f);
    };
    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 2u;
    cfg.max_nodes = 8u;
    cfg.max_jump_len = 32u;
    GrammarGuidedSpecTreeBuilder builder(cfg);
    const GrammarSpecTree tree = builder.build(0, s0, fsm, {0}, draft_fn);

    CHECK(tree.stats.jump_forward_cycles_detected >= 1u);
    CHECK(count_grammar_invalid_nodes(tree, fsm, s0) == 0u);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 7: Empty / All-Masked Grammar Fallback Safety
// -----------------------------------------------------------------------------
void test_empty_and_all_masked_fallback() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 16u;
    GrammarFSM fsm(kVocab);
    const auto s_dead = fsm.add_state(false);  // 0 allowed tokens!

    // Direct bitmask apply_to_logits must NOT turn all logits into -inf.
    std::vector<float> logits = {0.1f, 2.5f, -1.0f, 0.3f};
    const std::vector<float> original = logits;
    const GrammarBitmask* mask = fsm.bitmask_for_state(s_dead);
    CHECK(mask != nullptr);

    const GrammarMaskApplyResult ares = mask->apply_to_logits(logits.data(), logits.size());
    CHECK(!ares.applied);
    CHECK(ares.fallback_all_zero);
    CHECK(logits == original);

    // masked_greedy_argmax must fall back safely to unmasked argmax (token 1).
    const MaskedGreedyResult gres = masked_greedy_argmax(logits, mask);
    CHECK(gres.fallback_all_zero);
    CHECK(gres.token_id == 1);

    // Builder handles all-masked root gracefully without crashing or adding invalid nodes.
    auto draft_fn = [](const std::vector<std::int32_t>&) {
        return std::vector<float>(kVocab, 1.0f);
    };
    GrammarGuidedSpecTreeBuilder builder{};
    const GrammarSpecTree tree = builder.build(0, s_dead, fsm, {0}, draft_fn);
    CHECK(tree.num_nodes() == 1u);  // Only root node
    CHECK(tree.stats.all_masked_fallbacks == 1u);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 8: Tree Node Cap (<= 64 for 64-bit ancestor mask)
// -----------------------------------------------------------------------------
void test_tree_node_cap_64() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 16u;
    GrammarFSM fsm(kVocab);
    const auto s0 = fsm.add_state(false);
    // Every token 0..7 loops to s0 so tree can branch arbitrarily wide and deep.
    for (std::int32_t t = 0; t < 8; ++t) {
        fsm.add_transition(s0, t, s0);
    }

    auto draft_fn = [](const std::vector<std::int32_t>&) {
        return std::vector<float>(kVocab, 1.0f);
    };

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 20u;
    cfg.max_nodes = 256u;  // Deliberately exceeds 64!
    cfg.top_b_per_level = 8u;
    cfg.min_cum_prob = 0.0f;

    GrammarGuidedSpecTreeBuilder builder(cfg);
    CHECK(builder.config().max_nodes == kGrammarSpecMaxTreeNodes);

    const GrammarSpecTree tree = builder.build(0, s0, fsm, {0}, draft_fn);
    CHECK(tree.num_nodes() == kGrammarSpecMaxTreeNodes);
    CHECK(tree.num_nodes() <= 64u);
    CHECK(count_grammar_invalid_nodes(tree, fsm, s0) == 0u);

    const auto dense = tree.build_dense_mask();
    CHECK(dense.size() == tree.num_nodes() * tree.num_nodes());
    for (std::size_t i = 0u; i < tree.num_nodes(); ++i) {
        CHECK(dense[i * tree.num_nodes() + i] == 1u);
        CHECK(dense[i * tree.num_nodes() + 0u] == 1u);
    }

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// Test 9: NaN / Inf Logits Guard
// -----------------------------------------------------------------------------
void test_nan_inf_logits_guard() {
    using namespace strata::core;

    constexpr std::size_t kVocab = 16u;
    GrammarFSM fsm(kVocab);
    const auto s0 = fsm.add_state(false);
    const auto s1 = fsm.add_state(true);

    fsm.add_transition(s0, 2, s1);
    fsm.add_transition(s0, 4, s1);
    fsm.add_transition(s0, 6, s1);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    auto noisy_logits = [=](const std::vector<std::int32_t>&) {
        std::vector<float> logits(kVocab, qnan);
        logits[2] = qnan;
        logits[4] = pinf;
        logits[6] = ninf;
        return logits;
    };

    GrammarSpecTreeConfig cfg{};
    cfg.max_depth = 2u;
    cfg.max_nodes = 8u;
    cfg.top_b_per_level = 3u;
    cfg.min_cum_prob = 0.0f;

    GrammarGuidedSpecTreeBuilder builder(cfg);
    const GrammarSpecTree tree = builder.build(0, s0, fsm, {0}, noisy_logits);

    CHECK(tree.num_nodes() > 1u);
    CHECK(tree.stats.non_finite_logits_sanitized > 0u);
    CHECK(count_grammar_invalid_nodes(tree, fsm, s0) == 0u);
    for (const auto& nd : tree.nodes) {
        CHECK(!std::isnan(nd.cum_prob));
        CHECK(nd.cum_prob >= 0.0f && nd.cum_prob <= 1.0001f);
    }

    // Verification must pick token 4 (+Inf) deterministically and match autoregressive.
    const auto vres = verify_constrained_tree_greedy(tree, fsm, s0, {0}, noisy_logits);
    CHECK(!vres.accepted_tokens.empty());
    CHECK(vres.accepted_tokens[0] == 4);

    const auto ar = autoregressive_constrained_greedy_decode(
        fsm, s0, {0}, vres.accepted_tokens.size(), noisy_logits);
    CHECK(vres.accepted_tokens == ar);

    // All-NaN legal logits -> deterministic smallest allowed token (2).
    std::vector<float> all_nan(kVocab, qnan);
    const MaskedGreedyResult nan_res =
        masked_greedy_argmax(all_nan, fsm.bitmask_for_state(s0));
    CHECK(nan_res.token_id == 2);
    CHECK(nan_res.non_finite_sanitized == 3u);

    ++g_tests_passed;
}


// -----------------------------------------------------------------------------
// Test 10: Adversarial regressions (overflow, -Inf/NaN log-prob, malformed tree)
// -----------------------------------------------------------------------------
void test_adversarial_regressions() {
    using namespace strata::core;

    // Regression 8: words_for_vocab must not wrap on SIZE_MAX.
    {
        const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        const std::size_t words = GrammarBitmask::words_for_vocab(max_sz);
        CHECK(words == (max_sz / 32u) + 1u);
        CHECK(words > 0u);
    }

    // Regression 9: -Inf / NaN legal tokens must get 0 probability (pruned) when
    // another legal token has a finite logit (must NOT get uniform fallback prob).
    {
        constexpr std::size_t kVocab = 16u;
        GrammarFSM fsm(kVocab);
        const auto s0 = fsm.add_state(false);
        const auto s1 = fsm.add_state(true);
        fsm.add_transition(s0, 1, s1);
        fsm.add_transition(s0, 2, s1);
        fsm.add_transition(s0, 3, s1);

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        auto mixed_logits = [=](const std::vector<std::int32_t>&) {
            std::vector<float> logits(kVocab, 0.0f);
            logits[1] = 5.0f;  // finite
            logits[2] = ninf;  // -Inf -> must have prob 0
            logits[3] = qnan;  // NaN  -> sanitized to -Inf -> must have prob 0
            return logits;
        };

        GrammarSpecTreeConfig cfg{};
        cfg.max_depth = 1u;
        cfg.max_nodes = 8u;
        cfg.top_b_per_level = 3u;
        cfg.min_cum_prob = 0.05f;
        GrammarGuidedSpecTreeBuilder builder(cfg);
        const GrammarSpecTree tree = builder.build(0, s0, fsm, {0}, mixed_logits);

        // Only root + token 1 should survive; tokens 2 and 3 must be pruned!
        CHECK(tree.num_nodes() == 2u);
        CHECK(tree.nodes[1].token_id == 1);
        CHECK(tree.nodes[1].cum_prob > 0.99f);
        CHECK(tree.stats.pruned_low_confidence == 2u);
    }

    // Regression 10: Malformed tree cycle/OOB guards & consistent final_grammar_state.
    {
        GrammarFSM fsm(8u);
        const auto s0 = fsm.add_state(false);
        const auto s1 = fsm.add_state(true);
        fsm.add_transition(s0, 1, s1);

        // Callback overload on empty tree preserves root_state.
        GrammarSpecTree empty_tree{};
        const auto vres_empty = verify_constrained_tree_greedy(
            empty_tree, fsm, s0, {0},
            [](const std::vector<std::int32_t>&) { return std::vector<float>(8u, 0.0f); });
        CHECK(vres_empty.final_grammar_state == s0);
        CHECK(vres_empty.accepted_tokens.empty());

        // Cyclic parent_idx terminates cleanly in path_tokens.
        GrammarSpecTree cyclic{};
        GrammarSpecTreeNode r{};
        r.token_id = 0;
        r.parent_idx = -1;
        GrammarSpecTreeNode a{};
        a.token_id = 1;
        a.parent_idx = 2;
        GrammarSpecTreeNode b{};
        b.token_id = 2;
        b.parent_idx = 1;
        cyclic.nodes = {r, a, b};
        const auto path = cyclic.path_tokens(1u);
        CHECK(path.size() <= cyclic.nodes.size());

        // Malformed children vector (empty children, or OOB child index) does not crash.
        const std::vector<std::vector<float>> dummy_logits(3u, std::vector<float>(8u, 1.0f));
        const auto vres_bad_children =
            verify_constrained_tree_greedy(cyclic, fsm, s0, dummy_logits);
        CHECK(vres_bad_children.accepted_tokens.empty());

        cyclic.children = {{99, -5}, {}, {}};
        const auto vres_oob_child =
            verify_constrained_tree_greedy(cyclic, fsm, s0, dummy_logits);
        CHECK(vres_oob_child.accepted_tokens.size() == 1u);
        CHECK(vres_oob_child.has_bonus_token);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_pre_expansion_masking_zero_invalid_nodes();
    test_jump_forward_json_tool_call_single_verify();
    test_lookahead_grammar_filtered_injection();
    test_bit_exact_equivalence_randomized_multistep();
    test_jump_forward_cycle_detection();
    test_empty_and_all_masked_fallback();
    test_tree_node_cap_64();
    test_nan_inf_logits_guard();
    test_adversarial_regressions();

    std::cout << "grammar_guided_spec_tree_test: passed=" << g_tests_passed
              << " failed=" << g_tests_failed << "\n";
    return (g_tests_failed == 0) ? 0 : 1;
}
