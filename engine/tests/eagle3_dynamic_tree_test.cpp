// engine/tests/eagle3_dynamic_tree_test.cpp
//
// Standalone C++20 unit test suite for Pack 19 Lane 5:
//   EAGLE-2 / EAGLE-3 Dynamic Confidence-Pruned Draft Tree,
//   Compact 64-bit Tree-Attention Topology, and Lossless Tree Verification.

#include "strata/core/eagle3_dynamic_tree.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

double compute_kld(const std::vector<double>& p_true, const std::vector<double>& p_emp) {
    double kld = 0.0;
    for (std::size_t i = 0; i < p_true.size(); ++i) {
        if (p_true[i] > 0.0 && p_emp[i] > 0.0) {
            kld += p_true[i] * std::log(p_true[i] / p_emp[i]);
        }
    }
    return kld;
}

// ---------------------------------------------------------------------------
// Test 1: Dynamic env toggle STRATA_EAGLE3_DYNAMIC_TREE (default OFF, uncached)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    set_env_var(kEnvEagle3DynamicTree, nullptr);
    CHECK(!eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, "1");
    CHECK(eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, "0");
    CHECK(!eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, "");
    CHECK(!eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, "true");
    CHECK(!eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, "1");
    CHECK(eagle3_dynamic_tree_enabled());

    set_env_var(kEnvEagle3DynamicTree, nullptr);
    CHECK(!eagle3_dynamic_tree_enabled());
}

// ---------------------------------------------------------------------------
// Test 2: Dynamic confidence pruning, top-B beam, and max_nodes <= 64 budget
// ---------------------------------------------------------------------------
void test_dynamic_confidence_pruning_and_budget() {
    // Default config invariants (RX 7800 XT Wave32 tuned)
    const DynamicDraftTreeBuilder default_builder;
    CHECK(default_builder.config().max_depth == 5u);
    CHECK(default_builder.config().max_nodes == 16u);
    CHECK(default_builder.config().top_b_per_level == 4u);
    CHECK(default_builder.config().min_cum_prob > 0.0f);

    // Confidence pruning: high-prob branch expands deep, low-prob branch gets pruned
    Eagle3TreeConfig cfg{};
    cfg.max_depth = 4u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 3u;
    cfg.min_cum_prob = 0.20f;

    const DynamicDraftTreeBuilder builder(cfg);
    const DraftTree tree = builder.build(
        /*root_token_id=*/100,
        [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
            if (next_depth == 1u) {
                return {
                    DraftCandidate{10, std::log(0.80f)},  // cum_prob = 0.80 (kept)
                    DraftCandidate{11, std::log(0.25f)},  // cum_prob = 0.25 (kept)
                    DraftCandidate{12, std::log(0.10f)},  // cum_prob = 0.10 (pruned < 0.20)
                };
            }
            if (parent.token_id == 10) {
                return {
                    DraftCandidate{20, std::log(0.75f)},  // cum_prob = 0.60 (kept)
                    DraftCandidate{21, std::log(0.20f)},  // cum_prob = 0.16 (pruned < 0.20)
                };
            }
            if (parent.token_id == 11) {
                return {
                    DraftCandidate{22, std::log(0.50f)},  // cum_prob = 0.125 (pruned < 0.20)
                };
            }
            if (parent.token_id == 20) {
                return {
                    DraftCandidate{30, std::log(0.60f)},  // cum_prob = 0.36 (kept)
                };
            }
            return {};
        });

    // Expected nodes: root(100), d1: 10, 11, d2: 20, d3: 30 -> 5 nodes total
    CHECK(tree.num_nodes() == 5u);
    CHECK(tree.stats.pruned_low_confidence == 3u);
    CHECK(tree.stats.max_reached_depth == 3u);
    CHECK(tree.nodes[0].token_id == 100);
    CHECK(tree.nodes[1].token_id == 10);
    CHECK(tree.nodes[2].token_id == 11);
    CHECK(tree.nodes[3].token_id == 20);
    CHECK(tree.nodes[4].token_id == 30);

    // Budget cap + parent-closure invariant when max_nodes > 64 is requested
    Eagle3TreeConfig huge_cfg{};
    huge_cfg.max_depth = 6u;
    huge_cfg.max_nodes = 128u;  // Must clamp to 64
    huge_cfg.top_b_per_level = 20u;
    huge_cfg.min_cum_prob = 0.0f;

    const DynamicDraftTreeBuilder clamped_builder(huge_cfg);
    CHECK(clamped_builder.config().max_nodes == kEagle3MaxTreeNodes);

    const DraftTree tree64 = clamped_builder.build(
        /*root_token_id=*/0,
        [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
            std::vector<DraftCandidate> out;
            for (int k = 0; k < 4; ++k) {
                const std::int32_t tok = static_cast<std::int32_t>(next_depth * 100 + parent.token_id * 5 + k + 1);
                out.push_back(DraftCandidate{tok, std::log(0.24f - 0.02f * static_cast<float>(k))});
            }
            return out;
        });

    CHECK(tree64.num_nodes() == 64u);
    CHECK(tree64.stats.pruned_node_budget > 0u);
    const TreeAttentionTopology topo64 = TreeAttentionTopology::build(tree64);
    CHECK(topo64.is_valid());
    CHECK(topo64.num_nodes() == 64u);
    // Bit 63 must be set for node 63 and bit 0 (root) must also be set
    CHECK((topo64.ancestor_mask[63] & (1ULL << 63u)) != 0ULL);
    CHECK((topo64.ancestor_mask[63] & 1ULL) != 0ULL);
}

// ---------------------------------------------------------------------------
// Test 3: TreeAttentionTopology & 64-bit ancestor_mask correctness
// ---------------------------------------------------------------------------
void test_tree_attention_topology_masks() {
    Eagle3TreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 4u;
    cfg.min_cum_prob = 0.0f;

    const DynamicDraftTreeBuilder builder(cfg);
    const DraftTree tree = builder.build(
        /*root_token_id=*/1,
        [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
            if (next_depth == 1u) {
                return {
                    DraftCandidate{2, std::log(0.60f)},
                    DraftCandidate{3, std::log(0.40f)},
                };
            }
            if (next_depth == 2u && parent.token_id == 2) {
                return {
                    DraftCandidate{4, std::log(0.50f)},
                    DraftCandidate{5, std::log(0.30f)},
                };
            }
            if (next_depth == 2u && parent.token_id == 3) {
                return {
                    DraftCandidate{6, std::log(0.50f)},
                };
            }
            if (next_depth == 3u && parent.token_id == 4) {
                return {
                    DraftCandidate{7, std::log(0.90f)},
                };
            }
            return {};
        });

    // Topological order:
    // 0: tok=1 (root, d=0)
    // 1: tok=2 (p=0, d=1)
    // 2: tok=3 (p=0, d=1)
    // 3: tok=4 (p=1, d=2, cum=0.30)
    // 4: tok=6 (p=2, d=2, cum=0.20)
    // 5: tok=5 (p=1, d=2, cum=0.18)
    // 6: tok=7 (p=3, d=3, cum=0.27)
    CHECK(tree.num_nodes() == 7u);

    const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
    CHECK(topo.is_valid());
    CHECK(topo.num_nodes() == 7u);

    // Verify exact bitmasks
    CHECK(topo.ancestor_mask[0] == (1ULL << 0u));
    CHECK(topo.ancestor_mask[1] == ((1ULL << 0u) | (1ULL << 1u)));
    CHECK(topo.ancestor_mask[2] == ((1ULL << 0u) | (1ULL << 2u)));
    CHECK(topo.ancestor_mask[3] == ((1ULL << 0u) | (1ULL << 1u) | (1ULL << 3u)));
    CHECK(topo.ancestor_mask[4] == ((1ULL << 0u) | (1ULL << 2u) | (1ULL << 4u)));
    CHECK(topo.ancestor_mask[5] == ((1ULL << 0u) | (1ULL << 1u) | (1ULL << 5u)));
    CHECK(topo.ancestor_mask[6] == ((1ULL << 0u) | (1ULL << 1u) | (1ULL << 3u) | (1ULL << 6u)));

    // Verify sibling & cross-branch isolation
    CHECK(!topo.can_attend(1, 2));
    CHECK(!topo.can_attend(2, 1));
    CHECK(!topo.can_attend(3, 4));
    CHECK(!topo.can_attend(4, 3));
    CHECK(!topo.can_attend(6, 5));
    CHECK(!topo.can_attend(6, 2));
    CHECK(topo.can_attend(6, 3));
    CHECK(topo.can_attend(6, 1));
    CHECK(topo.can_attend(6, 0));

    // Verify position offsets equal depth
    for (std::size_t i = 0; i < topo.num_nodes(); ++i) {
        CHECK(topo.position_offset[i] == static_cast<std::int32_t>(topo.depth[i]));
    }

    // Verify path_to_root for deepest leaf (node 6)
    const std::vector<std::int32_t> path = topo.path_to_root(6);
    CHECK(path.size() == 4u);
    CHECK(path[0] == 0 && path[1] == 1 && path[2] == 3 && path[3] == 6);

    // Verify dense mask matches ancestor_mask bit-for-bit
    const std::vector<std::uint8_t> dense = topo.build_dense_mask();
    CHECK(dense.size() == 49u);
    for (std::size_t i = 0; i < 7u; ++i) {
        for (std::size_t j = 0; j < 7u; ++j) {
            const bool expected = topo.can_attend(i, j);
            CHECK((dense[i * 7u + j] != 0u) == expected);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: Greedy tree verification picks the longest valid branch + KV indices
// ---------------------------------------------------------------------------
void test_verify_tree_greedy() {
    Eagle3TreeConfig cfg{};
    cfg.max_depth = 3u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 4u;
    cfg.min_cum_prob = 0.0f;

    const DynamicDraftTreeBuilder builder(cfg);
    const DraftTree tree = builder.build(
        /*root_token_id=*/0,
        [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
            if (next_depth == 1u) {
                return {DraftCandidate{1, std::log(0.6f)}, DraftCandidate{2, std::log(0.4f)}};
            }
            if (next_depth == 2u && parent.token_id == 1) {
                return {DraftCandidate{3, std::log(0.8f)}};
            }
            if (next_depth == 2u && parent.token_id == 2) {
                return {DraftCandidate{4, std::log(0.7f)}};
            }
            if (next_depth == 3u && parent.token_id == 4) {
                return {DraftCandidate{5, std::log(0.9f)}};
            }
            return {};
        });

    // Nodes:
    // 0: tok=0 (root)
    // 1: tok=1 (p=0)
    // 2: tok=2 (p=0)
    // 3: tok=3 (p=1, cum=0.48)
    // 4: tok=4 (p=2, cum=0.28)
    // 5: tok=5 (p=4, cum=0.252)
    const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
    CHECK(tree.num_nodes() == 6u);

    // Case A: Target follows branch 0 -> 2 (tok 2) -> 4 (tok 4) -> 5 (tok 5), then bonus 9
    const std::vector<std::int32_t> argmax_long = {2, 3, 4, 8, 5, 9};
    const TreeVerifyResult res_long = verify_tree_greedy(tree, topo, argmax_long);
    CHECK(res_long.accepted_tokens.size() == 3u);
    CHECK(res_long.accepted_tokens[0] == 2);
    CHECK(res_long.accepted_tokens[1] == 4);
    CHECK(res_long.accepted_tokens[2] == 5);
    CHECK(res_long.accepted_node_indices.size() == 4u);
    CHECK(res_long.accepted_node_indices[0] == 0);
    CHECK(res_long.accepted_node_indices[1] == 2);
    CHECK(res_long.accepted_node_indices[2] == 4);
    CHECK(res_long.accepted_node_indices[3] == 5);
    CHECK(res_long.has_bonus_token);
    CHECK(res_long.bonus_token == 9);
    CHECK(res_long.total_emitted_tokens() == 4u);

    // Case B: Target diverges immediately at root (predicts token 7, not in children {1, 2})
    const std::vector<std::int32_t> argmax_reject = {7, 3, 4, 8, 5, 9};
    const TreeVerifyResult res_reject = verify_tree_greedy(tree, topo, argmax_reject);
    CHECK(res_reject.accepted_tokens.empty());
    CHECK(res_reject.accepted_node_indices.size() == 1u);
    CHECK(res_reject.accepted_node_indices[0] == 0);
    CHECK(res_reject.has_bonus_token);
    CHECK(res_reject.bonus_token == 7);
    CHECK(res_reject.total_emitted_tokens() == 1u);

    // Case C: Score-based greedy overload with NaN/Inf resilience
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    std::vector<std::vector<float>> scores(6, std::vector<float>(10, -1.0f));
    scores[0][0] = nan_v;
    scores[0][1] = 5.0f;  // selects child 1 (tok 1)
    scores[0][2] = inf_v; // non-finite ignored
    scores[1][3] = 4.0f;  // selects child 3 (tok 3)
    scores[3][6] = 2.0f;  // bonus token 6
    const TreeVerifyResult res_scores = verify_tree_greedy_from_scores(tree, topo, scores);
    CHECK(res_scores.accepted_tokens.size() == 2u);
    CHECK(res_scores.accepted_tokens[0] == 1);
    CHECK(res_scores.accepted_tokens[1] == 3);
    CHECK(res_scores.has_bonus_token && res_scores.bonus_token == 6);
}

// ---------------------------------------------------------------------------
// Test 5: Lossless rejection sampling distribution invariance (Delta-KLD = 0.000)
// ---------------------------------------------------------------------------
void test_verify_tree_lossless_distribution_invariance() {
    // Vocabulary size V = 5: {0, 1, 2, 3, 4}
    // Root proposes 3 children with draft probs deliberately mismatched from target:
    //   tok 0: q = 0.50 (over-estimated vs p = 0.25)
    //   tok 1: q = 0.15 (under-estimated vs p = 0.35)
    //   tok 2: q = 0.20 (matched vs p = 0.20)
    //   tok 3, 4: not drafted (p = 0.12, 0.08)
    // Child tok=0 further proposes tok=3 (q=0.40) and tok=4 (q=0.30).
    Eagle3TreeConfig cfg{};
    cfg.max_depth = 2u;
    cfg.max_nodes = 16u;
    cfg.top_b_per_level = 4u;
    cfg.min_cum_prob = 0.0f;

    const DynamicDraftTreeBuilder builder(cfg);
    const DraftTree tree = builder.build(
        /*root_token_id=*/0,
        [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
            if (next_depth == 1u) {
                return {
                    DraftCandidate{0, std::log(0.50f)},
                    DraftCandidate{1, std::log(0.15f)},
                    DraftCandidate{2, std::log(0.20f)},
                };
            }
            if (next_depth == 2u && parent.token_id == 0) {
                return {
                    DraftCandidate{3, std::log(0.40f)},
                    DraftCandidate{4, std::log(0.30f)},
                };
            }
            return {};
        });

    const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
    CHECK(topo.is_valid());
    CHECK(tree.num_nodes() == 6u);

    const std::vector<float> p_root = {0.25f, 0.35f, 0.20f, 0.12f, 0.08f};
    const std::vector<float> p_after_tok0 = {0.10f, 0.15f, 0.20f, 0.30f, 0.25f};
    const std::vector<float> p_other = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f};

    std::vector<std::vector<float>> target_probs(tree.num_nodes(), p_other);
    target_probs[0] = p_root;
    // Node 1 is tok=0 (highest cum_log_prob at depth 1)
    CHECK(tree.nodes[1].token_id == 0);
    target_probs[1] = p_after_tok0;

    // Determinism check: identical seeds produce identical results
    const TreeVerifyResult r_det1 = verify_tree_lossless(tree, topo, target_probs, 0x123456789ABCDEF0ULL);
    const TreeVerifyResult r_det2 = verify_tree_lossless(tree, topo, target_probs, 0x123456789ABCDEF0ULL);
    CHECK(r_det1.accepted_tokens == r_det2.accepted_tokens);
    CHECK(r_det1.accepted_node_indices == r_det2.accepted_node_indices);
    CHECK(r_det1.bonus_token == r_det2.bonus_token);
    CHECK(r_det1.has_bonus_token == r_det2.has_bonus_token);

    // Monte Carlo verification of exact distribution invariance (Delta-KLD = 0.000)
    constexpr int kTrials = 120000;
    std::vector<double> first_tok_counts(5, 0.0);
    std::vector<double> second_tok_after0_counts(5, 0.0);
    double second_tok_after0_total = 0.0;

    Eagle3TreeRng rng(0xCAFEBABE1337ULL);
    for (int t = 0; t < kTrials; ++t) {
        const TreeVerifyResult res = verify_tree_lossless(tree, topo, target_probs, rng);
        CHECK(res.has_bonus_token);
        const std::int32_t first_tok = res.accepted_tokens.empty()
            ? res.bonus_token
            : res.accepted_tokens[0];
        if (first_tok >= 0 && first_tok < 5) {
            first_tok_counts[static_cast<std::size_t>(first_tok)] += 1.0;
        }
        // Whenever tok=0 was accepted at depth 1, observe the second emitted token
        if (!res.accepted_tokens.empty() && res.accepted_tokens[0] == 0) {
            const std::int32_t second_tok = (res.accepted_tokens.size() >= 2u)
                ? res.accepted_tokens[1]
                : res.bonus_token;
            if (second_tok >= 0 && second_tok < 5) {
                second_tok_after0_counts[static_cast<std::size_t>(second_tok)] += 1.0;
                second_tok_after0_total += 1.0;
            }
        }
    }

    std::vector<double> p_root_d(p_root.begin(), p_root.end());
    std::vector<double> p_emp_first(5, 0.0);
    for (std::size_t i = 0; i < 5; ++i) {
        p_emp_first[i] = first_tok_counts[i] / static_cast<double>(kTrials);
        CHECK(std::fabs(p_emp_first[i] - p_root_d[i]) < 0.006);
    }
    const double kld_first = compute_kld(p_root_d, p_emp_first);
    CHECK(kld_first < 0.0005);

    // Conditional second-token distribution after accepting tok=0
    CHECK(second_tok_after0_total > 20000.0);
    std::vector<double> p_after0_d(p_after_tok0.begin(), p_after_tok0.end());
    std::vector<double> p_emp_second(5, 0.0);
    for (std::size_t i = 0; i < 5; ++i) {
        p_emp_second[i] = second_tok_after0_counts[i] / second_tok_after0_total;
        CHECK(std::fabs(p_emp_second[i] - p_after0_d[i]) < 0.01);
    }
    const double kld_second = compute_kld(p_after0_d, p_emp_second);
    CHECK(kld_second < 0.001);
}

// ---------------------------------------------------------------------------
// Test 6: Edge-case safety (NaN/Inf, empty lists, max_nodes==0, root-only)
// ---------------------------------------------------------------------------
void test_edge_cases() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // 6a. max_nodes == 0
    {
        Eagle3TreeConfig cfg{};
        cfg.max_nodes = 0u;
        const DynamicDraftTreeBuilder builder(cfg);
        const DraftTree tree = builder.build(
            42,
            [](const DraftTreeNode&, std::uint32_t) {
                return std::vector<DraftCandidate>{{1, -0.1f}};
            });
        CHECK(tree.empty());
        const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
        CHECK(topo.empty());
        CHECK(topo.is_valid());
        const TreeVerifyResult gr = verify_tree_greedy(tree, topo, {1});
        CHECK(!gr.has_bonus_token && gr.accepted_tokens.empty() && gr.accepted_node_indices.empty());
        const TreeVerifyResult lr = verify_tree_lossless(tree, topo, {{1.0f}}, 7ULL);
        CHECK(!lr.has_bonus_token && lr.accepted_tokens.empty() && lr.accepted_node_indices.empty());
    }

    // 6b. Root-only tree (max_nodes == 1 and empty proposer)
    {
        Eagle3TreeConfig cfg{};
        cfg.max_nodes = 1u;
        const DynamicDraftTreeBuilder builder(cfg);
        const DraftTree tree = builder.build(
            77,
            [](const DraftTreeNode&, std::uint32_t) {
                return std::vector<DraftCandidate>{{1, -0.1f}};
            });
        CHECK(tree.num_nodes() == 1u);
        const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
        CHECK(topo.is_valid());
        CHECK(topo.ancestor_mask[0] == 1ULL);

        const TreeVerifyResult gr = verify_tree_greedy(tree, topo, {5});
        CHECK(gr.accepted_tokens.empty());
        CHECK(gr.accepted_node_indices.size() == 1u && gr.accepted_node_indices[0] == 0);
        CHECK(gr.has_bonus_token && gr.bonus_token == 5);

        const TreeVerifyResult lr = verify_tree_lossless(tree, topo, {{0.0f, 0.0f, 1.0f}}, 99ULL);
        CHECK(lr.accepted_tokens.empty());
        CHECK(lr.accepted_node_indices.size() == 1u && lr.accepted_node_indices[0] == 0);
        CHECK(lr.has_bonus_token && lr.bonus_token == 2);
    }

    // 6c. Empty candidate list from proposer -> root-only tree
    {
        const DynamicDraftTreeBuilder builder;
        const DraftTree tree = builder.build(
            5,
            [](const DraftTreeNode&, std::uint32_t) { return std::vector<DraftCandidate>{}; });
        CHECK(tree.num_nodes() == 1u);
        CHECK(tree.stats.max_reached_depth == 0u);
    }

    // 6d. NaN / +Inf / -Inf log-probs, positive log-prob clamping, and duplicate token_ids
    {
        Eagle3TreeConfig cfg{};
        cfg.max_depth = 2u;
        cfg.max_nodes = 16u;
        cfg.top_b_per_level = 4u;
        cfg.min_cum_prob = 0.01f;
        const DynamicDraftTreeBuilder builder(cfg);
        const DraftTree tree = builder.build(
            0,
            [&](const DraftTreeNode&, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
                if (next_depth == 1u) {
                    return {
                        DraftCandidate{1, nan_v},
                        DraftCandidate{2, pos_inf},
                        DraftCandidate{3, neg_inf},
                        DraftCandidate{4, 0.25f},   // clamped to 0.0f
                        DraftCandidate{5, -0.50f},
                        DraftCandidate{5, -0.10f},  // duplicate tok 5; keeps -0.10f
                    };
                }
                return {};
            });

        CHECK(tree.stats.pruned_invalid_logprob == 3u);
        CHECK(tree.num_nodes() == 3u);  // root + tok 4 + tok 5
        CHECK(tree.nodes[1].token_id == 4);
        CHECK(tree.nodes[1].token_log_prob == 0.0f);
        CHECK(tree.nodes[1].cum_prob <= 1.0f + 1e-6f);
        CHECK(tree.nodes[2].token_id == 5);
        CHECK(std::fabs(tree.nodes[2].token_log_prob - (-0.10f)) < 1e-6f);

        // Lossless verify with NaN/Inf/negative target probs + out-of-range child token_id
        const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
        const std::vector<std::vector<float>> bad_probs = {
            {nan_v, pos_inf, -1.0f, 0.0f},  // all invalid -> safe uniform fallback over V=4
            {0.5f, 0.5f, 0.0f, 0.0f},
            {0.5f, 0.5f, 0.0f, 0.0f},
        };
        const TreeVerifyResult lr = verify_tree_lossless(tree, topo, bad_probs, 42ULL);
        CHECK(lr.has_bonus_token);
        CHECK(lr.bonus_token >= 0 && lr.bonus_token < 4);
    }
}

// ---------------------------------------------------------------------------
// Test 7: Adversarial Regressions (max_depth/top_b overflow, topology guards)
// ---------------------------------------------------------------------------
void test_adversarial_regressions() {
    // 7a. Huge max_depth (SIZE_MAX) and top_b_per_level (SIZE_MAX) must not loop or OOM.
    {
        Eagle3TreeConfig extreme_cfg{};
        extreme_cfg.max_depth = std::numeric_limits<std::size_t>::max();
        extreme_cfg.max_nodes = 8u;
        extreme_cfg.top_b_per_level = std::numeric_limits<std::size_t>::max();
        extreme_cfg.min_cum_prob = 0.0f;

        const DynamicDraftTreeBuilder builder(extreme_cfg);
        const DraftTree tree = builder.build(
            0,
            [](const DraftTreeNode&, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
                return {DraftCandidate{static_cast<std::int32_t>(next_depth), -0.05f}};
            });
        CHECK(tree.num_nodes() == 8u);
        CHECK(tree.stats.max_reached_depth == 7u);
        const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
        CHECK(topo.is_valid());
    }

    // 7b. Corrupted topology.children must fail is_valid() and never OOB in verify functions.
    {
        Eagle3TreeConfig cfg{};
        cfg.max_depth = 1u;
        cfg.max_nodes = 4u;
        cfg.top_b_per_level = 2u;
        cfg.min_cum_prob = 0.0f;
        const DynamicDraftTreeBuilder builder(cfg);
        const DraftTree tree = builder.build(
            0,
            [](const DraftTreeNode&, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
                if (next_depth == 1u) {
                    return {DraftCandidate{1, std::log(0.9f)}};
                }
                return {};
            });
        TreeAttentionTopology bad_topo = TreeAttentionTopology::build(tree);
        CHECK(bad_topo.is_valid());
        // Corrupt children (missing child 1) -> must fail is_valid()
        bad_topo.children[0].clear();
        CHECK(!bad_topo.is_valid());
        // Truncate children vector -> verify functions must return safely without OOB
        bad_topo.children.clear();
        CHECK(!bad_topo.is_valid());
        const TreeVerifyResult gr = verify_tree_greedy(tree, bad_topo, {1, 2});
        CHECK(!gr.has_bonus_token && gr.accepted_tokens.empty());
        const TreeVerifyResult lr = verify_tree_lossless(tree, bad_topo, {{0.1f, 0.9f}, {0.5f, 0.5f}}, 1ULL);
        CHECK(!lr.has_bonus_token && lr.accepted_tokens.empty());

        // Oversized manual ancestor_mask (>64) must not trigger shift UB in can_attend / build_dense_mask
        TreeAttentionTopology oversized;
        oversized.parent_idx.resize(70u, 0);
        oversized.ancestor_mask.resize(70u, 1ULL);
        CHECK(!oversized.can_attend(0u, 64u));
        CHECK(!oversized.can_attend(0u, 69u));
        CHECK(oversized.build_dense_mask().empty());

        // Lossless verify must not accept into a child whose target_probs row is empty
        const TreeAttentionTopology good_topo = TreeAttentionTopology::build(tree);
        const std::vector<std::vector<float>> partial_probs = {
            {0.0f, 1.0f},  // root strongly prefers tok=1
            {},            // child 1 was NOT evaluated (empty)
        };
        const TreeVerifyResult lr_empty_child = verify_tree_lossless(tree, good_topo, partial_probs, 7ULL);
        CHECK(lr_empty_child.accepted_tokens.empty());
        CHECK(lr_empty_child.has_bonus_token && lr_empty_child.bonus_token == 1);
    }
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_dynamic_confidence_pruning_and_budget();
    test_tree_attention_topology_masks();
    test_verify_tree_greedy();
    test_verify_tree_lossless_distribution_invariance();
    test_edge_cases();
    test_adversarial_regressions();

    if (g_failures == 0) {
        std::printf("ALL PASSED (%d checks)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
