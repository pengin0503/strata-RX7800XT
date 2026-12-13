// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/parallel_tree_verify_planner_test.cpp
//
// Standalone C++20 unit test suite for strata::core::ParallelTreeVerifyPlanner
// (Pack 24 Lane 5 — SOTA Inference Import Wave 6-3).

#include "strata/core/parallel_tree_verify_planner.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;

#define RUN_TEST(fn)                                                \
    do {                                                            \
        fn();                                                       \
        ++g_tests_passed;                                           \
        std::cout << "[PASS] " << #fn << "\n";                      \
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

struct ScopedEnvGuard {
    const char* name;
    explicit ScopedEnvGuard(const char* n) : name(n) {}
    ~ScopedEnvGuard() { set_env_var(name, nullptr); }
};

// 1. Dynamic runtime env toggle STRATA_PARALLEL_TREE_VERIFY (never cached, default OFF).
void test_dynamic_env_toggle() {
    ScopedEnvGuard g(kEnvParallelTreeVerify);

    set_env_var(kEnvParallelTreeVerify, nullptr);
    assert(!parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "1");
    assert(parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "0");
    assert(!parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "1");
    assert(parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "");
    assert(!parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "true");
    assert(!parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, "2");
    assert(!parallel_tree_verify_enabled());

    set_env_var(kEnvParallelTreeVerify, nullptr);
    assert(!parallel_tree_verify_enabled());
}

// 2. Hard invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS.
void test_runtime_and_config_invariants() {
    static_assert(kParallelTreeZeroSsdPass, "0-SSD PASS invariant must hold");
    ScopedEnvGuard g_hc(kEnvParallelTreeHcQ8Guard);
    ScopedEnvGuard g_kv(kEnvParallelTreeKvFp8Guard);

    // Unset -> compliant.
    set_env_var(kEnvParallelTreeHcQ8Guard, nullptr);
    set_env_var(kEnvParallelTreeKvFp8Guard, nullptr);
    assert(parallel_tree_invariants_ok());

    // Explicit "0" -> compliant.
    set_env_var(kEnvParallelTreeHcQ8Guard, "0");
    set_env_var(kEnvParallelTreeKvFp8Guard, "0");
    assert(parallel_tree_invariants_ok());

    const std::vector<ParallelTreeNodeInput> simple_tree = {
        {10, -1, 0.0f},
        {20, 0, -0.2f},
    };

    // STRATA_HC_Q8=1 -> InvariantViolation.
    set_env_var(kEnvParallelTreeHcQ8Guard, "1");
    {
        const auto inv = check_parallel_tree_invariants();
        assert(!inv.hc_q8_zero);
        assert(inv.kv_fp8_zero);
        assert(inv.zero_ssd_pass);
        assert(!inv.ok());

        ParallelTreeVerifyPlanner planner;
        const auto m = planner.compile_mask(simple_tree);
        assert(m.status == ParallelTreeStatus::InvariantViolation);
        assert(planner.stats().invariant_violations == 1u);
    }
    set_env_var(kEnvParallelTreeHcQ8Guard, "0");

    // STRATA_KV_FP8=1 -> InvariantViolation.
    set_env_var(kEnvParallelTreeKvFp8Guard, "1");
    {
        const auto inv = check_parallel_tree_invariants();
        assert(inv.hc_q8_zero);
        assert(!inv.kv_fp8_zero);
        assert(!inv.ok());

        ParallelTreeVerifyPlanner planner;
        const auto plan = planner.pack_batches({});
        assert(plan.status == ParallelTreeStatus::InvariantViolation);
        assert(planner.stats().invariant_violations == 1u);
    }
    set_env_var(kEnvParallelTreeKvFp8Guard, "0");
    assert(parallel_tree_invariants_ok());

    // Config-level violations (hc_q8_enabled / kv_fp8_enabled / ssd_paging_enabled).
    {
        ParallelTreeVerifyConfig bad_hc{};
        bad_hc.hc_q8_enabled = true;
        ParallelTreeVerifyPlanner p1(bad_hc);
        assert(p1.compile_mask(simple_tree).status == ParallelTreeStatus::InvariantViolation);

        ParallelTreeVerifyConfig bad_kv{};
        bad_kv.kv_fp8_enabled = true;
        ParallelTreeVerifyPlanner p2(bad_kv);
        assert(p2.compile_mask(simple_tree).status == ParallelTreeStatus::InvariantViolation);

        ParallelTreeVerifyConfig bad_ssd{};
        bad_ssd.ssd_paging_enabled = true;
        ParallelTreeVerifyPlanner p3(bad_ssd);
        assert(p3.compile_mask(simple_tree).status == ParallelTreeStatus::InvariantViolation);
    }
}

// 3. Bitmask causal-tree attention mask compiler on a multi-branch tree.
void test_bitmask_compiler_multi_branch() {
    // Tree:
    //       0 (root, tok=100)
    //      / \ .
    //     1   2
    //    / \   \ .
    //   3   4   5
    //        \ .
    //         6
    const std::vector<ParallelTreeNodeInput> nodes = {
        {100, -1, 0.0f},
        {101, 0, -0.1f},
        {102, 0, -0.3f},
        {103, 1, -0.2f},
        {104, 1, -0.15f},
        {105, 2, -0.4f},
        {106, 4, -0.1f},
    };

    const auto mask = compile_tree_attention_mask(nodes);
    assert(mask.ok());
    assert(mask.num_nodes == 7u);
    assert(mask.root_idx == 0);
    assert(mask.max_depth == 3u);

    // Exact ancestor bitmasks.
    assert(mask.ancestor_mask[0] == (1ULL << 0));
    assert(mask.ancestor_mask[1] == ((1ULL << 0) | (1ULL << 1)));
    assert(mask.ancestor_mask[2] == ((1ULL << 0) | (1ULL << 2)));
    assert(mask.ancestor_mask[3] == ((1ULL << 0) | (1ULL << 1) | (1ULL << 3)));
    assert(mask.ancestor_mask[4] == ((1ULL << 0) | (1ULL << 1) | (1ULL << 4)));
    assert(mask.ancestor_mask[5] == ((1ULL << 0) | (1ULL << 2) | (1ULL << 5)));
    assert(mask.ancestor_mask[6] == ((1ULL << 0) | (1ULL << 1) | (1ULL << 4) | (1ULL << 6)));

    // Descendant bitmasks.
    assert(mask.descendant_mask[0] == ((1ULL << 7) - 1ULL));
    assert(mask.descendant_mask[1] == ((1ULL << 1) | (1ULL << 3) | (1ULL << 4) | (1ULL << 6)));
    assert(mask.descendant_mask[2] == ((1ULL << 2) | (1ULL << 5)));
    assert(mask.descendant_mask[6] == (1ULL << 6));

    // Siblings cannot attend to each other.
    assert(mask.can_attend(6, 0));
    assert(mask.can_attend(6, 1));
    assert(mask.can_attend(6, 4));
    assert(mask.can_attend(6, 6));
    assert(!mask.can_attend(6, 2));
    assert(!mask.can_attend(6, 3));
    assert(!mask.can_attend(6, 5));
    assert(!mask.can_attend(3, 4));
    assert(!mask.can_attend(5, 1));

    // Popcount equals depth + 1.
    for (std::size_t i = 0; i < mask.num_nodes; ++i) {
        assert(mask.popcount_ancestors(i) == mask.depth[i] + 1u);
        assert(mask.position_offset[i] == static_cast<std::int32_t>(mask.depth[i]));
    }

    // Path from root.
    const auto p6 = mask.path_from_root(6);
    assert((p6 == std::vector<std::int32_t>{0, 1, 4, 6}));

    // Dense mask and additive attention bias consistency.
    const auto dense = mask.to_dense_mask();
    const auto bias = mask.to_additive_attention_bias(-1e9f);
    assert(dense.size() == 49u);
    assert(bias.size() == 49u);
    for (std::size_t i = 0; i < 7u; ++i) {
        for (std::size_t j = 0; j < 7u; ++j) {
            const bool att = mask.can_attend(i, j);
            assert(dense[i * 7u + j] == (att ? 1u : 0u));
            assert(bias[i * 7u + j] == (att ? 0.0f : -1e9f));
        }
    }
}

// 4. Arbitrary node ordering (non-zero root, child index < parent index) + 64-node max boundary.
void test_arbitrary_order_and_64_node_boundary() {
    // Root is index 2; node 0 is child of 1; node 1 is child of 2; node 3 is child of 2.
    const std::vector<ParallelTreeNodeInput> unordered = {
        {30, 1, 0.0f},
        {20, 2, 0.0f},
        {10, -1, 0.0f},
        {40, 2, 0.0f},
    };
    const auto mask = compile_tree_attention_mask(unordered);
    assert(mask.ok());
    assert(mask.root_idx == 2);
    assert(mask.depth[2] == 0u);
    assert(mask.depth[1] == 1u);
    assert(mask.depth[3] == 1u);
    assert(mask.depth[0] == 2u);
    assert(mask.ancestor_mask[0] == ((1ULL << 2) | (1ULL << 1) | (1ULL << 0)));
    assert((mask.path_from_root(0) == std::vector<std::int32_t>{2, 1, 0}));

    // Exact 64-node chain (tests bit 63 without shift UB).
    std::vector<ParallelTreeNodeInput> chain64;
    chain64.reserve(64u);
    for (std::size_t i = 0; i < 64u; ++i) {
        chain64.push_back({static_cast<std::int32_t>(1000 + i),
                           i == 0 ? -1 : static_cast<std::int32_t>(i - 1u),
                           0.0f});
    }
    const auto m64 = compile_tree_attention_mask(chain64);
    assert(m64.ok());
    assert(m64.num_nodes == 64u);
    assert(m64.max_depth == 63u);
    assert(m64.ancestor_mask[63] == ~0ULL);
    assert(m64.descendant_mask[0] == ~0ULL);
    assert(m64.popcount_ancestors(63) == 64u);

    // 65 nodes -> ExceedsMaxNodes.
    chain64.push_back({1064, 63, 0.0f});
    const auto m65 = compile_tree_attention_mask(chain64);
    assert(m65.status == ParallelTreeStatus::ExceedsMaxNodes);
}

// 5. Validation errors: empty, out-of-bounds parent, self-loop, cycles, multiple roots.
void test_compiler_validation_errors() {
    // Empty tree.
    assert(compile_tree_attention_mask({}).status == ParallelTreeStatus::EmptyTree);

    // Out-of-bounds parent (< -1 and >= N).
    assert(compile_tree_attention_mask({{1, -1, 0.0f}, {2, -2, 0.0f}}).status ==
           ParallelTreeStatus::InvalidParent);
    assert(compile_tree_attention_mask({{1, -1, 0.0f}, {2, 2, 0.0f}}).status ==
           ParallelTreeStatus::InvalidParent);

    // Self-loop.
    assert(compile_tree_attention_mask({{1, 0, 0.0f}}).status ==
           ParallelTreeStatus::CycleDetected);
    assert(compile_tree_attention_mask({{1, -1, 0.0f}, {2, 1, 0.0f}}).status ==
           ParallelTreeStatus::CycleDetected);

    // Disconnected 2-node cycle with valid root.
    assert(compile_tree_attention_mask({{1, -1, 0.0f}, {2, 2, 0.0f}, {3, 1, 0.0f}}).status ==
           ParallelTreeStatus::CycleDetected);

    // Pure 3-node cycle with no root.
    assert(compile_tree_attention_mask({{1, 2, 0.0f}, {2, 0, 0.0f}, {3, 1, 0.0f}}).status ==
           ParallelTreeStatus::CycleDetected);

    // Multiple roots.
    assert(compile_tree_attention_mask({{1, -1, 0.0f}, {2, -1, 0.0f}}).status ==
           ParallelTreeStatus::InvalidRoot);
}

// 6. Greedy longest-accepted-path solver & deterministic tie-breaking.
void test_greedy_longest_path_and_tie_breaking() {
    // Tree with duplicate token branches to test longest path + deterministic tie-breaking:
    //        0 (root, tok=0)
    //      /   |   \ .
    //     1(A) 2(A) 3(A)
    //     |    |     |
    //     4(B) 5(B)  6(C)
    //          |
    //          7(D)
    // Target argmax: at 0 -> A(10), at 1 -> B(20), at 2 -> B(20), at 3 -> X(99),
    // at 4 -> Z(90), at 5 -> D(40), at 6 -> Z(90), at 7 -> E(50).
    // Branch 0->2->5->7 has length 3 (longest), beating 0->1->4 (length 2) and 0->3 (length 1).
    const std::vector<ParallelTreeNodeInput> nodes = {
        {0, -1, 0.0f},
        {10, 0, 0.9f},   // higher draft score, but shorter accepted depth
        {10, 0, 0.5f},   // deeper accepted path
        {10, 0, 0.95f},  // shortest accepted depth
        {20, 1, 0.9f},
        {20, 2, 0.5f},
        {30, 3, 0.5f},
        {40, 5, 0.5f},
    };
    const auto mask = compile_tree_attention_mask(nodes);
    assert(mask.ok());

    const std::vector<std::int32_t> target_argmax = {10, 20, 20, 99, 90, 40, 90, 50};
    const auto res = solve_greedy_longest_path(mask, target_argmax);
    assert(res.ok());
    assert(res.mode == ParallelTreeVerifyMode::Greedy);
    assert((res.accepted_node_indices == std::vector<std::int32_t>{0, 2, 5, 7}));
    assert((res.accepted_draft_tokens == std::vector<std::int32_t>{10, 20, 40}));
    assert(res.bonus_token == 50);
    assert((res.committed_tokens == std::vector<std::int32_t>{10, 20, 40, 50}));
    assert(res.accepted_draft_count == 3u);
    assert(res.total_emitted_tokens == 4u);
    assert(res.accepted_node_mask == ((1ULL << 0) | (1ULL << 2) | (1ULL << 5) | (1ULL << 7)));
    assert((res.accepted_node_mask & res.rejected_node_mask) == 0ULL);
    assert((res.accepted_node_mask | res.rejected_node_mask) == ((1ULL << 8) - 1ULL));

    // Equal-length tie-breaking: first by higher draft_score, then by lowest node index.
    const std::vector<ParallelTreeNodeInput> tie_nodes = {
        {0, -1, 0.0f},
        {10, 0, 0.4f},
        {10, 0, 0.8f},  // wins on draft_score
        {10, 0, 0.8f},  // tied score with node 2, loses on index (3 > 2)
    };
    const auto tie_mask = compile_tree_attention_mask(tie_nodes);
    assert(tie_mask.ok());
    const auto tie_res = solve_greedy_longest_path(tie_mask, {10, 77, 88, 99});
    assert(tie_res.ok());
    assert((tie_res.accepted_node_indices == std::vector<std::int32_t>{0, 2}));
    assert(tie_res.bonus_token == 88);

    // Zero accepted draft tokens -> only root + bonus token.
    const auto zero_res = solve_greedy_longest_path(tie_mask, {999, 1, 2, 3});
    assert(zero_res.ok());
    assert((zero_res.accepted_node_indices == std::vector<std::int32_t>{0}));
    assert(zero_res.accepted_draft_tokens.empty());
    assert(zero_res.bonus_token == 999);
    assert((zero_res.committed_tokens == std::vector<std::int32_t>{999}));
    assert(zero_res.accepted_node_mask == 1ULL);
    assert(zero_res.rejected_node_mask == ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)));
}

// 7. Branch-parallel stochastic rejection-sampling longest-accepted-path solver.
void test_stochastic_scalar_longest_path() {
    // Tree:
    //       0 (root)
    //      / \ .
    //     1   2
    //     |   |
    //     3   4
    //         |
    //         5
    const std::vector<ParallelTreeNodeInput> nodes = {
        {0, -1, 0.0f},
        {11, 0, 0.0f},
        {12, 0, 0.0f},
        {13, 1, 0.0f},
        {14, 2, 0.0f},
        {15, 4, 0.0f},
    };
    const auto mask = compile_tree_attention_mask(nodes);
    assert(mask.ok());

    StochasticBranchScalarInput in{};
    in.target_prob  = {1.0f, 0.8f, 0.6f, 0.9f, 0.5f, 0.4f};
    in.draft_prob   = {1.0f, 0.8f, 0.8f, 0.9f, 0.5f, 0.8f};
    // Acceptance probs: node1=1.0, node2=0.75, node3=1.0, node4=1.0, node5=0.5.
    // Draws: node1 passes (0.2<1.0), node2 passes (0.5<0.75), node3 passes (0.3<1.0),
    // node4 passes (0.1<1.0), node5 passes (0.49<0.5).
    // Branch 0->2->4->5 (len 3) beats 0->1->3 (len 2).
    in.uniform_draw = {0.0f, 0.2f, 0.5f, 0.3f, 0.1f, 0.49f};
    in.bonus_token  = {100, 101, 102, 103, 104, 105};

    const auto r1 = solve_stochastic_longest_path(mask, in);
    assert(r1.ok());
    assert((r1.accepted_node_indices == std::vector<std::int32_t>{0, 2, 4, 5}));
    assert((r1.accepted_draft_tokens == std::vector<std::int32_t>{12, 14, 15}));
    assert(r1.bonus_token == 105);

    // Now reject node 5 (u=0.5 >= alpha=0.5): both 0->1->3 and 0->2->4 have length 2.
    // Cumulative target_prob: 0->1->3 = 0.8 + 0.9 = 1.7 > 0->2->4 = 0.6 + 0.5 = 1.1.
    in.uniform_draw[5] = 0.50f;
    const auto r2 = solve_stochastic_longest_path(mask, in);
    assert(r2.ok());
    assert((r2.accepted_node_indices == std::vector<std::int32_t>{0, 1, 3}));
    assert(r2.bonus_token == 103);

    // Invalid inputs -> InvalidDistribution.
    StochasticBranchScalarInput bad = in;
    bad.draft_prob[1] = 0.0f;
    assert(solve_stochastic_longest_path(mask, bad).status ==
           ParallelTreeStatus::InvalidDistribution);

    bad = in;
    bad.uniform_draw[2] = 1.0f;  // must be strictly < 1.0
    assert(solve_stochastic_longest_path(mask, bad).status ==
           ParallelTreeStatus::InvalidDistribution);

    bad = in;
    bad.target_prob[3] = std::numeric_limits<float>::quiet_NaN();
    assert(solve_stochastic_longest_path(mask, bad).status ==
           ParallelTreeStatus::InvalidDistribution);
}

// 8. Lossless SpecInfer / EAGLE-3 sequential-sibling rejection + residual distribution check.
void test_specinfer_lossless_rejection_and_exactness() {
    // Tree: root(0) -> children 1(tok=0), 2(tok=1); child 2 -> child 3(tok=2).
    const std::vector<ParallelTreeNodeInput> nodes = {
        {0, -1, 0.0f},
        {0, 0, 0.0f},
        {1, 0, 0.0f},
        {2, 2, 0.0f},
    };
    const auto mask = compile_tree_attention_mask(nodes);
    assert(mask.ok());

    // Vocab size = 3.
    SpecInferTreeVerifyInput in{};
    in.target_probs = {
        {0.2f, 0.5f, 0.3f},  // at root 0
        {0.1f, 0.1f, 0.8f},  // at node 1
        {0.1f, 0.2f, 0.7f},  // at node 2
        {0.6f, 0.2f, 0.2f},  // at node 3
    };
    in.child_draft_prob = {1.0f, 0.5f, 0.4f, 0.5f};
    // At root 0: sibling 1 (q=0.5, alpha=0.2/0.5=0.4) tested first -> u=0.6 rejects.
    // Residual p_res becomes {max(0, 0.2-0.5)=0.0, 0.5, 0.3}.
    // Sibling 2 (q=0.4, alpha=min(1, 0.5/0.4)=1.0) tested next -> u=0.5 accepts!
    // At node 2: child 3 (tok=2, p=0.7, q=0.5, alpha=1.0) -> u=0.2 accepts!
    // At node 3 (leaf): fallback samples from {0.6, 0.2, 0.2} with u=0.7 -> tok 1 (0.6 <= 0.7 < 0.8).
    in.child_uniform_draw    = {0.0f, 0.6f, 0.5f, 0.2f};
    in.fallback_uniform_draw = {0.5f, 0.5f, 0.5f, 0.7f};

    const auto res = solve_specinfer_tree_rejection(mask, in);
    assert(res.ok());
    assert((res.accepted_node_indices == std::vector<std::int32_t>{0, 2, 3}));
    assert((res.accepted_draft_tokens == std::vector<std::int32_t>{1, 2}));
    assert(res.bonus_token == 1);
    assert((res.committed_tokens == std::vector<std::int32_t>{1, 2, 1}));

    // Verify mathematical exactness (Delta-KLD = 0.000) of Leviathan/SpecInfer
    // rejection + full residual fallback: draft x ~ q={0.6, 0.2, 0.2}, target p={0.3, 0.5, 0.2}.
    const float q_dist[3] = {0.6f, 0.2f, 0.2f};
    const int kGrid = 100;
    double probs_out[3] = {0.0, 0.0, 0.0};
    for (std::int32_t draft_tok = 0; draft_tok < 3; ++draft_tok) {
        const std::vector<ParallelTreeNodeInput> single_child = {
            {0, -1, 0.0f},
            {draft_tok, 0, 0.0f},
        };
        const auto m1 = compile_tree_attention_mask(single_child);
        assert(m1.ok());

        const double weight = static_cast<double>(q_dist[draft_tok]) /
                              static_cast<double>(kGrid * kGrid);
        for (int iu = 0; iu < kGrid; ++iu) {
            const float u1 = (static_cast<float>(iu) + 0.5f) / static_cast<float>(kGrid);
            for (int jf = 0; jf < kGrid; ++jf) {
                const float uf = (static_cast<float>(jf) + 0.5f) / static_cast<float>(kGrid);
                SpecInferTreeVerifyInput g_in{};
                g_in.target_probs = {{0.3f, 0.5f, 0.2f}, {1.0f, 0.0f, 0.0f}};
                g_in.draft_probs  = {{0.6f, 0.2f, 0.2f}, {1.0f, 0.0f, 0.0f}};
                g_in.child_draft_prob = {1.0f, q_dist[draft_tok]};
                g_in.child_uniform_draw = {0.0f, u1};
                g_in.fallback_uniform_draw = {uf, 0.0f};
                const auto gr = solve_specinfer_tree_rejection(m1, g_in);
                assert(gr.ok());
                const std::int32_t first_tok = gr.committed_tokens[0];
                assert(first_tok >= 0 && first_tok < 3);
                probs_out[first_tok] += weight;
            }
        }
    }
    assert(std::fabs(probs_out[0] - 0.3) < 1e-3);
    assert(std::fabs(probs_out[1] - 0.5) < 1e-3);
    assert(std::fabs(probs_out[2] - 0.2) < 1e-3);
}

// 9. Wave32 (gfx1101) & Warp32 (sm_86) verification batch packing & block-diagonal u64 masks.
void test_wave32_and_warp32_batch_packing() {
    auto make_chain = [](std::size_t len, std::int32_t base_tok) {
        std::vector<ParallelTreeNodeInput> nodes;
        nodes.reserve(len);
        for (std::size_t i = 0; i < len; ++i) {
            nodes.push_back({base_tok + static_cast<std::int32_t>(i),
                             i == 0 ? -1 : static_cast<std::int32_t>(i - 1u),
                             0.0f});
        }
        return compile_tree_attention_mask(nodes);
    };

    // Five trees of sizes 20, 16, 12, 16, 8 -> total 72 tokens.
    // With max_tokens_per_batch = 64 (2x Wave32):
    // FFD order: 20 (id=10), 16 (id=20), 16 (id=40), 12 (id=30), 8 (id=50).
    // Batch 0: 20 + 16 + 16 + 12 = 64 tokens (2 waves, 0 padding, 100% utilization!).
    // Batch 1: 8 tokens (1 wave of 32, 24 padding, 25% utilization).
    std::vector<TreeVerifyBatchRequest> reqs = {
        {10u, make_chain(20u, 100)},
        {20u, make_chain(16u, 200)},
        {30u, make_chain(12u, 300)},
        {40u, make_chain(16u, 400)},
        {50u, make_chain(8u, 500)},
    };

    ParallelTreeVerifyConfig rdna3_cfg{};
    rdna3_cfg.backend = ParallelTreeBackend::Rdna3Gfx1101Wave32;
    rdna3_cfg.max_tokens_per_batch = 64u;

    const auto plan_rdna3 = pack_verification_batches(reqs, rdna3_cfg);
    assert(plan_rdna3.ok());
    assert(plan_rdna3.lane_width == 32u);
    assert(plan_rdna3.batches.size() == 2u);
    assert(plan_rdna3.total_trees == 5u);
    assert(plan_rdna3.total_used_tokens == 72u);
    assert(plan_rdna3.total_padded_tokens == 96u);
    assert(plan_rdna3.total_waves == 3u);

    // Verify Batch 0: 100% Wave32 utilization, deterministic FFD placement, block-diagonal masks.
    const auto& b0 = plan_rdna3.batches[0];
    assert(b0.used_tokens == 64u);
    assert(b0.padded_tokens == 64u);
    assert(b0.padding_tokens == 0u);
    assert(b0.num_waves == 2u);
    assert(std::fabs(b0.lane_utilization - 1.0) < 1e-9);
    assert(b0.use_dpp_wave32_reduce);
    assert(!b0.use_warp_shuffle_reduce);
    assert(b0.has_packed_u64_mask);
    assert(b0.placements.size() == 4u);
    // Tie-break between id=20 (size 16) and id=40 (size 16): id=20 comes first.
    assert(b0.placements[0].request_id == 10u && b0.placements[0].token_offset == 0u);
    assert(b0.placements[1].request_id == 20u && b0.placements[1].token_offset == 20u);
    assert(b0.placements[2].request_id == 40u && b0.placements[2].token_offset == 36u);
    assert(b0.placements[3].request_id == 30u && b0.placements[3].token_offset == 52u);

    // Block-diagonal isolation: no token in tree 1 (offset 20..35) attends to tree 0 (0..19)
    // or tree 2 (36..51).
    const std::uint64_t tree1_window = ((1ULL << 16) - 1ULL) << 20u;
    for (std::uint32_t k = 20u; k < 36u; ++k) {
        assert((b0.packed_ancestor_mask[k] & ~tree1_window) == 0ULL);
        assert(((b0.packed_ancestor_mask[k] >> k) & 1ULL) == 1ULL);
    }

    // Verify Batch 1.
    const auto& b1 = plan_rdna3.batches[1];
    assert(b1.used_tokens == 8u);
    assert(b1.padded_tokens == 32u);
    assert(b1.padding_tokens == 24u);
    assert(b1.num_waves == 1u);
    assert(std::fabs(b1.lane_utilization - 0.25) < 1e-9);
    assert(b1.placements.size() == 1u && b1.placements[0].request_id == 50u);

    // CUDA sm_86 Warp32 backend packing check.
    ParallelTreeVerifyConfig cuda_cfg{};
    cuda_cfg.backend = ParallelTreeBackend::CudaSm86Warp32;
    cuda_cfg.max_tokens_per_batch = 32u;
    const auto plan_cuda = pack_verification_batches(reqs, cuda_cfg);
    assert(plan_cuda.ok());
    assert(plan_cuda.lane_width == 32u);
    assert(plan_cuda.batches.size() == 3u);
    for (const auto& b : plan_cuda.batches) {
        assert((b.padded_tokens % 32u) == 0u);
        assert(!b.use_dpp_wave32_reduce);
        assert(b.use_warp_shuffle_reduce);
    }

    // Invalid batch config (not a multiple of 32).
    ParallelTreeVerifyConfig bad_cfg{};
    bad_cfg.max_tokens_per_batch = 48u;
    assert(pack_verification_batches(reqs, bad_cfg).status ==
           ParallelTreeStatus::InvalidBatchConfig);
}

// 10. End-to-end ParallelTreeVerifyPlanner orchestrator & telemetry stats.
void test_planner_end_to_end_and_stats() {
    ParallelTreeVerifyConfig cfg{};
    cfg.backend = ParallelTreeBackend::Rdna3Gfx1101Wave32;
    cfg.spec_mode = ParallelTreeSpecMode::Mtp;
    cfg.max_nodes = 64u;
    cfg.max_tokens_per_batch = 64u;

    ParallelTreeVerifyPlanner planner(cfg);
    assert(planner.validate_invariants());

    const std::vector<ParallelTreeNodeInput> nodes = {
        {1, -1, 0.0f},
        {2, 0, -0.1f},
        {3, 1, -0.1f},
        {4, 0, -0.5f},
    };
    const auto mask = planner.compile_mask(nodes);
    assert(mask.ok());

    const auto greedy = planner.solve_greedy(mask, {2, 3, 9, 8});
    assert(greedy.ok());
    assert(greedy.accepted_draft_count == 2u);
    assert(greedy.bonus_token == 9);

    const auto plan = planner.pack_batches({{1u, mask}, {2u, mask}});
    assert(plan.ok());
    assert(plan.batches.size() == 1u);
    assert(plan.batches[0].used_tokens == 8u);
    assert(plan.batches[0].padded_tokens == 32u);

    const auto& st = planner.stats();
    assert(st.trees_compiled == 1u);
    assert(st.compile_failures == 0u);
    assert(st.greedy_solves == 1u);
    assert(st.stochastic_solves == 0u);
    assert(st.total_draft_tokens_accepted == 2u);
    assert(st.total_bonus_tokens_emitted == 1u);
    assert(st.total_batches_packed == 1u);
    assert(st.total_waves_dispatched == 1u);
    assert(st.invariant_violations == 0u);

    planner.reset_stats();
    assert(planner.stats().trees_compiled == 0u);
}


// 11. Adversarial regression tests for OOB, overflow, enum, invariant, and distribution bugs.
void test_adversarial_regressions() {
    // Regression 12: Partially constructed / corrupted CompiledTreeAttentionMask rejected by ok() (no OOB).
    {
        CompiledTreeAttentionMask corrupt{};
        corrupt.status = ParallelTreeStatus::Ok;
        corrupt.num_nodes = 4u;
        corrupt.root_idx = 0;
        // Vectors intentionally left empty!
        assert(!corrupt.ok());
        assert(!corrupt.can_attend(0, 0));
        assert(corrupt.popcount_ancestors(0) == 0u);
        assert(corrupt.to_dense_mask().empty());
        assert(corrupt.path_from_root(0).empty());
        assert(solve_greedy_longest_path(corrupt, {1, 2, 3, 4}).status ==
               ParallelTreeStatus::EmptyTree);
        assert(pack_verification_batches({{1u, corrupt}}).status ==
               ParallelTreeStatus::EmptyTree);
    }

    // Regression 13: round_up_multiple overflow guard & large max_tokens_per_batch capacity check.
    {
        const std::uint32_t umax = std::numeric_limits<std::uint32_t>::max();
        assert(parallel_tree_detail::round_up_multiple(umax, 32u) == 0u);
        assert(parallel_tree_detail::round_up_multiple(umax - 31u, 32u) == umax - 31u);

        const auto m = compile_tree_attention_mask({{1, -1, 0.0f}, {2, 0, 0.0f}});
        assert(m.ok());
        ParallelTreeVerifyConfig big_cfg{};
        big_cfg.max_tokens_per_batch = umax - 31u;  // exact multiple of 32
        const auto plan = pack_verification_batches({{1u, m}, {2u, m}}, big_cfg);
        assert(plan.ok());
        assert(plan.batches.size() == 1u);
        assert(plan.batches[0].used_tokens == 4u);
    }

    // Regression 14: Unvalidated ParallelTreeBackend and ParallelTreeSpecMode fail-closed.
    {
        const auto m = compile_tree_attention_mask({{1, -1, 0.0f}, {2, 0, 0.0f}});
        assert(m.ok());

        ParallelTreeVerifyConfig bad_backend{};
        bad_backend.backend = static_cast<ParallelTreeBackend>(99);
        assert(pack_verification_batches({{1u, m}}, bad_backend).status ==
               ParallelTreeStatus::InvalidBatchConfig);

        ParallelTreeVerifyConfig bad_mode{};
        bad_mode.spec_mode = static_cast<ParallelTreeSpecMode>(99);
        assert(pack_verification_batches({{1u, m}}, bad_mode).status ==
               ParallelTreeStatus::InvalidBatchConfig);
    }

    // Regression 15: Config hard invariants cannot be bypassed via enforce_runtime_invariants=false,
    // and STRATA_ALLOW_SSD_KV_SPILL=1 is rejected by runtime invariants.
    {
        const std::vector<ParallelTreeNodeInput> nodes = {{1, -1, 0.0f}, {2, 0, 0.0f}};
        ParallelTreeVerifyConfig bypass_cfg{};
        bypass_cfg.enforce_runtime_invariants = false;
        bypass_cfg.kv_fp8_enabled = true;
        ParallelTreeVerifyPlanner p_fp8(bypass_cfg);
        assert(p_fp8.compile_mask(nodes).status == ParallelTreeStatus::InvariantViolation);
        assert(pack_verification_batches({}, bypass_cfg).status ==
               ParallelTreeStatus::InvariantViolation);

        ScopedEnvGuard g_ssd(kEnvParallelTreeAllowSsdSpill);
        set_env_var(kEnvParallelTreeAllowSsdSpill, "1");
        const auto inv = check_parallel_tree_invariants();
        assert(!inv.zero_ssd_pass);
        assert(!inv.ok());
        set_env_var(kEnvParallelTreeAllowSsdSpill, nullptr);
    }

    // Regression 16: solve_specinfer_tree_rejection rejects child_draft_prob > 1.0,
    // rejects mismatched draft_probs sizes, and clears partial results on mid-loop error.
    {
        const auto m = compile_tree_attention_mask({
            {0, -1, 0.0f},
            {1, 0, 0.0f},
            {2, 1, 0.0f},
        });
        assert(m.ok());

        SpecInferTreeVerifyInput in{};
        in.target_probs = {{0.1f, 0.9f, 0.0f}, {0.0f, 0.1f, 0.9f}, {1.0f, 0.0f, 0.0f}};
        in.child_draft_prob = {1.0f, 5.0f, 0.5f};  // > 1.0 invalid
        in.child_uniform_draw = {0.0f, 0.1f, 0.1f};
        in.fallback_uniform_draw = {0.5f, 0.5f, 0.5f};
        assert(solve_specinfer_tree_rejection(m, in).status ==
               ParallelTreeStatus::InvalidDistribution);

        // Mismatched draft_probs outer size rejected.
        in.child_draft_prob = {1.0f, 0.5f, 0.5f};
        in.draft_probs = {{0.1f, 0.9f, 0.0f}};  // size 1 != 3
        assert(solve_specinfer_tree_rejection(m, in).status ==
               ParallelTreeStatus::InvalidDistribution);

        // Mid-loop invalid target_probs at node 1 returns clean empty accepted vectors.
        in.draft_probs.clear();
        in.target_probs[1].clear();
        const auto mid_err = solve_specinfer_tree_rejection(m, in);
        assert(mid_err.status == ParallelTreeStatus::InvalidDistribution);
        assert(mid_err.accepted_node_indices.empty());
        assert(mid_err.accepted_draft_tokens.empty());
    }

    // Regression 17: NaN u_draw in deterministic_sample_categorical & all-NaN in deterministic_argmax.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        assert(parallel_tree_detail::deterministic_sample_categorical(
                   {0.5, 0.5}, 1.0, std::numeric_limits<double>::quiet_NaN()) == -1);
        assert(parallel_tree_detail::deterministic_argmax({qnan, qnan}) == -1);
    }
}

}  // namespace

int main() {
    RUN_TEST(test_dynamic_env_toggle);
    RUN_TEST(test_runtime_and_config_invariants);
    RUN_TEST(test_bitmask_compiler_multi_branch);
    RUN_TEST(test_arbitrary_order_and_64_node_boundary);
    RUN_TEST(test_compiler_validation_errors);
    RUN_TEST(test_greedy_longest_path_and_tie_breaking);
    RUN_TEST(test_stochastic_scalar_longest_path);
    RUN_TEST(test_specinfer_lossless_rejection_and_exactness);
    RUN_TEST(test_wave32_and_warp32_batch_packing);
    RUN_TEST(test_planner_end_to_end_and_stats);
    RUN_TEST(test_adversarial_regressions);

    std::cout << "All " << g_tests_passed << " parallel_tree_verify_planner tests PASSED.\n";
    return 0;
}
