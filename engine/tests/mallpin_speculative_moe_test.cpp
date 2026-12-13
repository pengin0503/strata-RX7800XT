// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/mallpin_speculative_moe_test.cpp
//
// Standalone C++20 unit tests for strata::core::mallpin_speculative_moe.hpp.

#include "strata/core/mallpin_speculative_moe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>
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

void test_dynamic_env_toggle() {
    unsetenv("STRATA_MALLPIN_SPEC_MOE");
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "1", 1);
    CHECK(mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "0", 1);
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "true", 1);
    CHECK(mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "FALSE", 1);
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "  On  ", 1);
    CHECK(mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "off", 1);
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "YeS", 1);
    CHECK(mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "no", 1);
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "   ", 1);
    CHECK(!mallpin_spec_moe_enabled());

    setenv("STRATA_MALLPIN_SPEC_MOE", "invalid", 1);
    CHECK(!mallpin_spec_moe_enabled());

    unsetenv("STRATA_MALLPIN_SPEC_MOE");
    CHECK(!mallpin_spec_moe_enabled());
}

void test_jaccard_clustering_16node_tree_reuse_and_52mib_budget() {
    // 16-node speculative EAGLE-3/MTP draft tree with top-4 experts per token
    // (6 MiB per expert -> 52 MiB MALL holds at most 8 unique experts = 48 MiB).
    // Two interleaved topic clusters:
    //   Cluster A (even nodes): experts from {0..7}  (8 experts = 48 MiB <= 52 MiB)
    //   Cluster B (odd nodes):  experts from {10..17} (8 experts = 48 MiB <= 52 MiB)
    // Naive interleaved order would thrash MALL on every token; Jaccard clustering
    // should group Cluster A and Cluster B into 2 clean micro-batches with 4.0x reuse!
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;  // 52 MiB
    cfg.default_expert_bytes  = 6ULL * 1024ULL * 1024ULL;    // 6 MiB

    std::vector<SpeculativeDraftNode> tree;
    tree.reserve(16U);
    for (uint32_t i = 0; i < 16U; ++i) {
        SpeculativeDraftNode n{};
        n.node_id   = i;
        n.parent_id = (i == 0U) ? -1 : static_cast<int32_t>((i - 1U) / 2U);
        n.depth     = (i == 0U) ? 0U : (i <= 2U ? 1U : (i <= 6U ? 2U : 3U));

        const uint32_t base   = (i % 2U == 0U) ? 0U : 10U;
        const uint32_t offset = (i / 2U) % 5U;
        n.expert_ids = {
            base + (offset % 8U),
            base + ((offset + 1U) % 8U),
            base + ((offset + 2U) % 8U),
            base + ((offset + 3U) % 8U),
        };
        n.expert_weights = {0.40f, 0.30f, 0.20f, 0.10f};
        tree.push_back(std::move(n));
    }

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree);

    CHECK(plan.stats.total_nodes == 16ULL);
    CHECK(plan.stats.total_expert_invocations == 64ULL);
    CHECK(plan.micro_batches.size() == 2U);
    CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);

    std::unordered_set<uint32_t> scheduled_nodes;
    for (const auto& mb : plan.micro_batches) {
        CHECK(mb.mall_pinned_bytes <= kDefaultMallPinBudgetBytes);
        CHECK(mb.mall_pinned_bytes == 48ULL * 1024ULL * 1024ULL);
        CHECK(mb.node_ids.size() == 8U);
        CHECK(mb.direct_vram_experts.empty());
        for (uint32_t nid : mb.node_ids) {
            CHECK(scheduled_nodes.insert(nid).second);
        }
    }
    CHECK(scheduled_nodes.size() == 16U);

    // 64 invocations / 16 unique VRAM loads = 4.0x (> 2.0x required).
    CHECK(plan.stats.unique_vram_loads == 16ULL);
    CHECK(plan.stats.mall_weight_reuse_ratio > 2.0);
    CHECK(std::fabs(plan.stats.mall_weight_reuse_ratio - 4.0) < 1e-9);

    // Exact saved VRAM bandwidth: naive 64*6 MiB = 384 MiB, MallPin 16*6 MiB = 96 MiB -> saved 288 MiB.
    const uint64_t expected_naive = 64ULL * 6ULL * 1024ULL * 1024ULL;
    const uint64_t expected_mall  = 16ULL * 6ULL * 1024ULL * 1024ULL;
    CHECK(plan.stats.naive_vram_load_bytes == expected_naive);
    CHECK(plan.stats.rx7800xt_vram_load_bytes == expected_mall);
    CHECK(plan.stats.saved_vram_bandwidth_bytes == (expected_naive - expected_mall));
    CHECK(plan.stats.saved_total_bandwidth_bytes == (expected_naive - expected_mall));
}

void test_single_gpu_rx7800xt_100pct_execution() {
    // Single-GPU mode: spillover disabled even with cold-tail experts exceeding 52 MiB.
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes     = kDefaultMallPinBudgetBytes;
    cfg.default_expert_bytes      = 6ULL * 1024ULL * 1024ULL;
    cfg.enable_rtx3060_spillover  = false;
    cfg.enable_zen5_cpu_spillover = false;

    std::vector<SpeculativeDraftNode> tree;
    for (uint32_t i = 0; i < 12U; ++i) {
        SpeculativeDraftNode n{};
        n.node_id    = i;
        n.depth      = i / 4U;
        // 3 hot shared experts {0, 1, 2} + 1 unique cold-tail expert {100 + i}
        n.expert_ids = {0U, 1U, 2U, 100U + i};
        tree.push_back(std::move(n));
    }

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree);

    CHECK(plan.cold_tail_spills.empty());
    CHECK(plan.stats.rtx3060_spilled_experts == 0ULL);
    CHECK(plan.stats.zen5_spilled_experts == 0ULL);
    CHECK(plan.stats.rtx3060_spill_bytes == 0ULL);
    CHECK(plan.stats.zen5_cpu_spill_bytes == 0ULL);
    CHECK(std::fabs(plan.stats.rx7800xt_invocation_ratio - 1.0) < 1e-9);
    CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);
    for (const auto& [eid, target] : plan.expert_target_map) {
        (void)eid;
        CHECK(target == MallPinExecTarget::Rx7800XtMallPinned);
    }
}

void test_heterogeneous_cold_tail_spillover_rtx3060_and_zen5() {
    // 16 nodes sharing 6 hot experts {0..5} (36 MiB <= 52 MiB) plus 6 cold-tail
    // freq==1 experts {200..205} (36 MiB). Total unique = 72 MiB > 52 MiB.
    // Spilling at least 4 cold-tail experts (24 MiB) brings MALL down to 48 MiB <= 52 MiB!
    std::vector<SpeculativeDraftNode> tree;
    for (uint32_t i = 0; i < 16U; ++i) {
        SpeculativeDraftNode n{};
        n.node_id = i;
        n.depth   = i / 4U;
        n.expert_ids = {i % 6U, (i + 1U) % 6U, (i + 2U) % 6U};
        n.expert_weights = {0.5f, 0.3f, 0.2f};
        if (i < 6U) {
            n.expert_ids.push_back(200U + i);
            n.expert_weights.push_back(0.05f);
        }
        tree.push_back(std::move(n));
    }

    // Subcase A: RTX 3060 (sm_86) enabled only.
    {
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes     = kDefaultMallPinBudgetBytes;
        cfg.default_expert_bytes      = 6ULL * 1024ULL * 1024ULL;
        cfg.enable_rtx3060_spillover  = true;
        cfg.enable_zen5_cpu_spillover = false;

        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan(tree);

        CHECK(plan.stats.rtx3060_spilled_experts == 4ULL);
        CHECK(plan.stats.zen5_spilled_experts == 0ULL);
        CHECK(plan.stats.rtx3060_spill_bytes == 24ULL * 1024ULL * 1024ULL);
        CHECK(plan.micro_batches.size() == 1U);
        CHECK(plan.micro_batches[0].mall_pinned_bytes == 48ULL * 1024ULL * 1024ULL);
        CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);
        CHECK(plan.stats.rx7800xt_invocation_ratio < 1.0);
        // Hot shared experts {0..5} must remain MALL-pinned on RX 7800 XT.
        for (uint32_t hot = 0; hot < 6U; ++hot) {
            CHECK(plan.expert_target_map.at(hot) == MallPinExecTarget::Rx7800XtMallPinned);
        }
        // Reuse ratio: 54 invocations / (8 MALL loads + 4 RTX3060 loads) = 4.5x
        CHECK(plan.stats.mall_weight_reuse_ratio > 2.0);
    }

    // Subcase B: Zen 5 AVX-512 (0-SSD PASS) enabled only.
    {
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes     = kDefaultMallPinBudgetBytes;
        cfg.default_expert_bytes      = 6ULL * 1024ULL * 1024ULL;
        cfg.enable_rtx3060_spillover  = false;
        cfg.enable_zen5_cpu_spillover = true;

        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan(tree);

        CHECK(plan.stats.rtx3060_spilled_experts == 0ULL);
        CHECK(plan.stats.zen5_spilled_experts == 4ULL);
        CHECK(plan.stats.zen5_cpu_spill_bytes == 24ULL * 1024ULL * 1024ULL);
        CHECK(plan.micro_batches.size() == 1U);
        CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);
        for (const auto& spill : plan.cold_tail_spills) {
            CHECK(spill.target == MallPinExecTarget::Zen5Avx512Spill);
        }
    }

    // Subcase C: Both RTX 3060 (capped to 12 MiB = 2 experts) and Zen 5 enabled.
    {
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes      = kDefaultMallPinBudgetBytes;
        cfg.default_expert_bytes       = 6ULL * 1024ULL * 1024ULL;
        cfg.enable_rtx3060_spillover   = true;
        cfg.enable_zen5_cpu_spillover  = true;
        cfg.rtx3060_spill_budget_bytes = 12ULL * 1024ULL * 1024ULL;  // fits 2 experts
        cfg.prefer_rtx3060_over_zen5   = true;

        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan(tree);

        CHECK(plan.stats.rtx3060_spilled_experts == 2ULL);
        CHECK(plan.stats.zen5_spilled_experts == 2ULL);
        CHECK(plan.micro_batches.size() == 1U);
        CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);
    }
}

void test_oversized_expert_safe_fallback() {
    // Single expert larger than 52 MiB MALL budget -> graceful direct-VRAM fallback, no infinite loop.
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;  // 52 MiB
    cfg.default_expert_bytes  = 6ULL * 1024ULL * 1024ULL;

    std::unordered_map<uint32_t, uint64_t> overrides;
    overrides[99U] = 60ULL * 1024ULL * 1024ULL;  // 60 MiB > 52 MiB MALL budget!

    std::vector<SpeculativeDraftNode> tree = {
        SpeculativeDraftNode{0U, -1, 0U, {99U}, {1.0f}},
        SpeculativeDraftNode{1U,  0, 1U, {1U, 99U}, {0.5f, 0.5f}},
        SpeculativeDraftNode{2U,  0, 1U, {1U, 2U}, {0.6f, 0.4f}},
    };

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree, overrides);

    CHECK(plan.stats.total_nodes == 3ULL);
    CHECK(plan.stats.total_expert_invocations == 5ULL);
    CHECK(plan.stats.oversized_fallback_count == 2ULL);
    CHECK(plan.stats.max_microbatch_mall_bytes <= kDefaultMallPinBudgetBytes);
    CHECK(plan.expert_target_map.at(99U) == MallPinExecTarget::Rx7800XtDirectVram);
    CHECK(plan.expert_target_map.at(1U) == MallPinExecTarget::Rx7800XtMallPinned);

    // Zero MALL budget edge case: all non-zero experts fall back to direct VRAM safely.
    cfg.mall_pin_budget_bytes = 0ULL;
    MallPinSpeculativeMoePlanner zero_planner(cfg);
    const MallPinExecutionPlan zero_plan = zero_planner.plan(tree, overrides);
    CHECK(zero_plan.stats.total_nodes == 3ULL);
    CHECK(zero_plan.stats.max_microbatch_mall_bytes == 0ULL);
    CHECK(zero_plan.stats.oversized_fallback_count == 5ULL);
}

void test_single_node_aggregate_overflow_fallback() {
    // One node activates 10 experts x 6 MiB = 60 MiB > 52 MiB budget.
    // Must pin 8 experts (48 MiB <= 52 MiB) and demote 2 experts to direct VRAM without infinite loop.
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;
    cfg.default_expert_bytes  = 6ULL * 1024ULL * 1024ULL;

    SpeculativeDraftNode heavy{};
    heavy.node_id    = 42U;
    heavy.expert_ids = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U};

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan({heavy});

    CHECK(plan.micro_batches.size() == 1U);
    CHECK(plan.micro_batches[0].mall_pinned_bytes == 48ULL * 1024ULL * 1024ULL);
    CHECK(plan.micro_batches[0].mall_pinned_bytes <= kDefaultMallPinBudgetBytes);
    CHECK(plan.micro_batches[0].direct_vram_experts.size() == 2U);
    CHECK(plan.stats.oversized_fallback_count == 2ULL);
}

void test_empty_batch_and_empty_node_experts() {
    MallPinSpeculativeMoePlanner planner{};

    // Completely empty batch.
    const MallPinExecutionPlan empty_plan = planner.plan({});
    CHECK(empty_plan.micro_batches.empty());
    CHECK(empty_plan.cold_tail_spills.empty());
    CHECK(empty_plan.stats.total_nodes == 0ULL);
    CHECK(empty_plan.stats.total_expert_invocations == 0ULL);
    CHECK(empty_plan.stats.mall_weight_reuse_ratio == 0.0);

    // Nodes with empty expert lists.
    std::vector<SpeculativeDraftNode> empty_nodes = {
        SpeculativeDraftNode{0U, -1, 0U, {}, {}},
        SpeculativeDraftNode{1U,  0, 1U, {}, {}},
    };
    const MallPinExecutionPlan plan = planner.plan(empty_nodes);
    CHECK(plan.stats.total_nodes == 2ULL);
    CHECK(plan.stats.total_expert_invocations == 0ULL);
    CHECK(plan.micro_batches.size() == 1U);
    CHECK(plan.micro_batches[0].node_ids.size() == 2U);
    CHECK(plan.micro_batches[0].mall_pinned_bytes == 0ULL);
}

void test_duplicate_expert_ids_and_nan_weights() {
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;
    cfg.default_expert_bytes  = 4ULL * 1024ULL * 1024ULL;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();

    std::vector<SpeculativeDraftNode> tree = {
        SpeculativeDraftNode{0U, -1, 0U, {3U, 7U, 3U, 7U, 3U}, {qnan, inf, -1.0f, 0.5f, 0.2f}},
        SpeculativeDraftNode{1U,  0, 1U, {7U, 3U, 7U}, {0.4f, qnan, -inf}},
    };

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree);

    CHECK(plan.stats.duplicate_expert_ids_removed == 4ULL);
    CHECK(plan.stats.total_expert_invocations == 4ULL);  // 2 nodes x 2 unique experts
    CHECK(plan.stats.unique_vram_loads == 2ULL);         // {3, 7} loaded once in MALL
    CHECK(std::fabs(plan.stats.mall_weight_reuse_ratio - 2.0) < 1e-9);
    CHECK(std::isfinite(plan.stats.mall_weight_reuse_ratio));
    CHECK(std::isfinite(plan.micro_batches[0].mean_jaccard_overlap));
}

void test_uint64_overflow_guards() {
    const uint64_t huge = std::numeric_limits<uint64_t>::max() - 1024ULL;
    CHECK(mallpin_saturating_add_u64(huge, 4096ULL) == std::numeric_limits<uint64_t>::max());

    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;
    cfg.default_expert_bytes  = huge;

    std::vector<SpeculativeDraftNode> tree = {
        SpeculativeDraftNode{0U, -1, 0U, {0U, 1U}, {}},
        SpeculativeDraftNode{1U,  0, 1U, {1U, 2U}, {}},
    };

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree);

    CHECK(plan.stats.total_nodes == 2ULL);
    CHECK(plan.stats.naive_vram_load_bytes == std::numeric_limits<uint64_t>::max());
    CHECK(plan.stats.rx7800xt_vram_load_bytes == std::numeric_limits<uint64_t>::max());
    CHECK(plan.stats.max_microbatch_mall_bytes == 0ULL);
    CHECK(plan.stats.oversized_fallback_count == 4ULL);
}

void test_mixed_expert_quant_sizes() {
    // Mixed IQ3_XXS (4 MiB) and Q4_K (8 MiB) expert sizes.
    // Nodes 0, 1, 2 share heavy overlap over {0..5} (6x8 = 48 MiB) + {6} (4 MiB) = exact 52 MiB cap;
    // Node 3 uses disjoint {7, 8} (2x4 = 8 MiB) which would push to 60 MiB > 52 MiB, forcing a 2nd batch.
    MallPinConfig cfg{};
    cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;  // 52 MiB
    cfg.default_expert_bytes  = 4ULL * 1024ULL * 1024ULL;

    std::unordered_map<uint32_t, uint64_t> overrides;
    for (uint32_t e = 0; e < 6U; ++e) {
        overrides[e] = 8ULL * 1024ULL * 1024ULL;  // 6 x 8 MiB = 48 MiB
    }
    overrides[6U] = 4ULL * 1024ULL * 1024ULL;     // +4 MiB = exact 52 MiB cap!

    std::vector<SpeculativeDraftNode> tree = {
        SpeculativeDraftNode{0U, -1, 0U, {0U, 1U, 2U, 3U}, {}},
        SpeculativeDraftNode{1U,  0, 1U, {1U, 2U, 3U, 4U}, {}},
        SpeculativeDraftNode{2U,  1, 2U, {2U, 3U, 4U, 5U, 6U}, {}},
        SpeculativeDraftNode{3U,  2, 3U, {7U, 8U}, {}},
    };

    MallPinSpeculativeMoePlanner planner(cfg);
    const MallPinExecutionPlan plan = planner.plan(tree, overrides);

    CHECK(plan.micro_batches.size() == 2U);
    CHECK(plan.stats.max_microbatch_mall_bytes == kDefaultMallPinBudgetBytes);
    for (const auto& mb : plan.micro_batches) {
        CHECK(mb.mall_pinned_bytes <= kDefaultMallPinBudgetBytes);
    }
}


void test_adversarial_regressions() {
    // Regression 1: Budget overflow guard when budget == UINT64_MAX.
    {
        const uint64_t half_plus = (std::numeric_limits<uint64_t>::max() / 2ULL) + 1024ULL;
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes = std::numeric_limits<uint64_t>::max();
        cfg.default_expert_bytes  = half_plus;

        std::vector<SpeculativeDraftNode> tree = {
            SpeculativeDraftNode{0U, -1, 0U, {0U, 1U}, {}},
        };
        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan(tree);
        CHECK(plan.micro_batches.size() == 1U);
        CHECK(plan.micro_batches[0].mall_pinned_experts.size() == 1U);
        CHECK(plan.micro_batches[0].direct_vram_experts.size() == 1U);
        CHECK(plan.micro_batches[0].mall_pinned_bytes == half_plus);
        CHECK(plan.stats.oversized_fallback_count == 1ULL);
    }

    // Regression 2: 0-byte cold-tail experts are never needlessly spilled.
    {
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes    = 12ULL * 1024ULL * 1024ULL;
        cfg.default_expert_bytes     = 6ULL * 1024ULL * 1024ULL;
        cfg.enable_rtx3060_spillover = true;

        std::unordered_map<uint32_t, uint64_t> overrides;
        overrides[999U] = 0ULL;  // 0-byte cold-tail expert

        std::vector<SpeculativeDraftNode> tree = {
            SpeculativeDraftNode{0U, -1, 0U, {0U, 1U, 999U}, {}},
            SpeculativeDraftNode{1U,  0, 1U, {0U, 1U, 2U}, {}},
        };
        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan(tree, overrides);
        for (const auto& sp : plan.cold_tail_spills) {
            CHECK(sp.expert_id != 999U);
            CHECK(sp.expert_bytes > 0ULL);
        }
        CHECK(plan.expert_target_map.at(999U) == MallPinExecTarget::Rx7800XtMallPinned);
    }

    // Regression 3: Single-node aggregate overflow demoted experts report Rx7800XtDirectVram.
    {
        MallPinConfig cfg{};
        cfg.mall_pin_budget_bytes = kDefaultMallPinBudgetBytes;  // 52 MiB
        cfg.default_expert_bytes  = 6ULL * 1024ULL * 1024ULL;

        SpeculativeDraftNode heavy{};
        heavy.node_id    = 7U;
        heavy.expert_ids = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U};

        MallPinSpeculativeMoePlanner planner(cfg);
        const MallPinExecutionPlan plan = planner.plan({heavy});
        CHECK(plan.micro_batches.size() == 1U);
        CHECK(plan.micro_batches[0].direct_vram_experts.size() == 2U);
        for (uint32_t eid : plan.micro_batches[0].direct_vram_experts) {
            CHECK(plan.expert_target_map.at(eid) == MallPinExecTarget::Rx7800XtDirectVram);
        }
        for (uint32_t eid : plan.micro_batches[0].mall_pinned_experts) {
            CHECK(plan.expert_target_map.at(eid) == MallPinExecTarget::Rx7800XtMallPinned);
        }
    }
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("jaccard_clustering_16node_tree_reuse_and_52mib_budget",
             test_jaccard_clustering_16node_tree_reuse_and_52mib_budget);
    run_test("single_gpu_rx7800xt_100pct_execution",
             test_single_gpu_rx7800xt_100pct_execution);
    run_test("heterogeneous_cold_tail_spillover_rtx3060_and_zen5",
             test_heterogeneous_cold_tail_spillover_rtx3060_and_zen5);
    run_test("oversized_expert_safe_fallback", test_oversized_expert_safe_fallback);
    run_test("single_node_aggregate_overflow_fallback",
             test_single_node_aggregate_overflow_fallback);
    run_test("empty_batch_and_empty_node_experts", test_empty_batch_and_empty_node_experts);
    run_test("duplicate_expert_ids_and_nan_weights", test_duplicate_expert_ids_and_nan_weights);
    run_test("uint64_overflow_guards", test_uint64_overflow_guards);
    run_test("mixed_expert_quant_sizes", test_mixed_expert_quant_sizes);
    run_test("adversarial_regressions", test_adversarial_regressions);

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
