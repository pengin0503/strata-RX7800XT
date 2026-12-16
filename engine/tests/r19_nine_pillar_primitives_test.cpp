// Standalone C++20 verification suite for R19 9-pillar primitives.
// Compile & run on any host (hardware-free):
//   g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include \
//       engine/tests/r19_nine_pillar_primitives_test.cpp -o r19_test && ./r19_test

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "strata/spec/r19_adaptive_depth_and_head_bound.hpp"

using namespace strata::spec::r19;

static void test_exact_block_norm_head_pruner() {
    constexpr int32_t kVocab = 8192;
    constexpr int32_t kDim = 64;
    std::mt19937 rng(20261216);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> weights(static_cast<size_t>(kVocab) * kDim);
    std::vector<float> row_norms(kVocab, 0.0f);
    for (int32_t r = 0; r < kVocab; ++r) {
        double sq = 0.0;
        for (int32_t d = 0; d < kDim; ++d) {
            const float w = dist(rng);
            weights[static_cast<size_t>(r) * kDim + d] = w;
            sq += static_cast<double>(w) * static_cast<double>(w);
        }
        row_norms[static_cast<size_t>(r)] = static_cast<float>(std::sqrt(sq));
    }

    // Plant a strong peaked winner row to mimic real peaked LLM logits.
    const int32_t planted_row = 4099;
    std::vector<float> x(kDim);
    double x_sq = 0.0;
    for (int32_t d = 0; d < kDim; ++d) {
        x[static_cast<size_t>(d)] = dist(rng);
        x_sq += static_cast<double>(x[static_cast<size_t>(d)]) * x[static_cast<size_t>(d)];
    }
    const float x_norm = static_cast<float>(std::sqrt(x_sq));

    double p_sq = 0.0;
    for (int32_t d = 0; d < kDim; ++d) {
        const float w = x[static_cast<size_t>(d)] * 2.5f;
        weights[static_cast<size_t>(planted_row) * kDim + d] = w;
        p_sq += static_cast<double>(w) * static_cast<double>(w);
    }
    row_norms[static_cast<size_t>(planted_row)] = static_cast<float>(std::sqrt(p_sq));

    ExactBlockNormHeadPruner pruner;
    pruner.build_from_row_norms(row_norms, 256);

    auto dot_row = [&](int32_t r) -> float {
        float acc = 0.0f;
        const size_t base = static_cast<size_t>(r) * kDim;
        for (int32_t d = 0; d < kDim; ++d) {
            acc += weights[base + d] * x[static_cast<size_t>(d)];
        }
        return acc;
    };

    // Brute-force exact reference
    float ref_best = -std::numeric_limits<float>::infinity();
    int32_t ref_id = -1;
    for (int32_t r = 0; r < kVocab; ++r) {
        const float v = dot_row(r);
        if (v > ref_best) {
            ref_best = v;
            ref_id = r;
        }
    }

    // Warm-start with the planted candidate (simulating MTP draft proposal)
    const auto stats = pruner.exact_greedy_argmax(x_norm, {planted_row}, dot_row);
    assert(stats.winner_id == ref_id);
    assert(stats.winner_id == planted_row);
    assert(stats.blocks_pruned > 0);
    assert(stats.blocks_evaluated + stats.blocks_pruned == stats.blocks_total);

    // Cold-start without warm candidate must STILL match ref_id bit-for-bit!
    const auto cold_stats = pruner.exact_greedy_argmax(x_norm, {}, dot_row);
    assert(cold_stats.winner_id == ref_id);
    std::cout << "[PASS] ExactBlockNormHeadPruner: exact argmax=" << stats.winner_id
              << " pruned=" << stats.blocks_pruned << "/" << stats.blocks_total << " blocks\n";
}

static void test_roofline_adaptive_spec_controller() {
    // Default OFF must always stay at T=3
    RooflineAdaptiveSpecController off_ctrl{};
    for (int i = 0; i < 10; ++i) off_ctrl.observe_round(2, 0);
    assert(off_ctrl.recommend_width() == 3);

    // Enabled: low acceptance collapses toward T=1
    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    RooflineAdaptiveSpecController low_ctrl(cfg);
    for (int i = 0; i < 20; ++i) low_ctrl.observe_round(2, 0);
    assert(low_ctrl.recommend_width() == 1);

    // Enabled: high acceptance expands to T=4 or T=6
    RooflineAdaptiveSpecController high_ctrl(cfg);
    for (int i = 0; i < 20; ++i) high_ctrl.observe_round(2, 2);
    assert(high_ctrl.recommend_width() >= 4);

    std::cout << "[PASS] RooflineAdaptiveSpecController: low->T=" << low_ctrl.recommend_width()
              << " high->T=" << high_ctrl.recommend_width() << "\n";
}

static void test_cross_row_expert_dedup_planner() {
    // 3 rows x top-4 experts with overlap
    const std::vector<int32_t> routed = {
        10, 2, 5, 1,
        5,  1, 9, 2,
        10, 1, 2, 7,
    };
    const auto plan = CrossRowExpertDedupPlanner::build_plan(routed, 3, 4);
    assert(plan.total_raw_slots == 12);
    assert(plan.unique_count == 6);  // {1, 2, 5, 7, 9, 10}
    for (int32_t i = 0; i < plan.total_raw_slots; ++i) {
        const int32_t idx = plan.row_slot_to_unique_idx[static_cast<size_t>(i)];
        assert(plan.unique_experts[static_cast<size_t>(idx)] == routed[static_cast<size_t>(i)]);
    }
    assert(plan.dedup_savings_ratio == 0.5);
    std::cout << "[PASS] CrossRowExpertDedupPlanner: 12 slots -> " << plan.unique_count
              << " unique experts (50% dedup)\n";
}

int main() {
    test_exact_block_norm_head_pruner();
    test_roofline_adaptive_spec_controller();
    test_cross_row_expert_dedup_planner();
    std::cout << "ALL R19 PRIMITIVE TESTS PASSED.\n";
    return 0;
}
