#include "strata/core/r20_moe_cross_row_dma.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace strata::core::r20;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE("   \
                      << #cond << ")\n";                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _va = (a);                                                          \
        const auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                           \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_EQ("     \
                      << #a << ", " << #b << ") got " << _va << " vs " << _vb << "\n"; \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

#define EXPECT_NEAR(a, b, eps)                                                         \
    do {                                                                               \
        const double _va = static_cast<double>(a);                                     \
        const double _vb = static_cast<double>(b);                                     \
        if (std::fabs(_va - _vb) > (eps)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR("   \
                      << #a << ", " << #b << ") got " << _va << " vs " << _vb << "\n"; \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

void test_default_off_config_invariants() {
    const MoeCrossRowDmaConfig cfg{};
    EXPECT_TRUE(!cfg.enable_cross_row_dedup);
    EXPECT_TRUE(!cfg.enable_async_h2d_dma);
    EXPECT_TRUE(!cfg.enable_mall_hot_ordering);
    EXPECT_TRUE(!cfg.is_enabled());
    EXPECT_TRUE(cfg.is_valid());
    EXPECT_EQ(cfg.num_experts, 256U);
    EXPECT_EQ(cfg.top_k, 8U);
    EXPECT_EQ(cfg.num_layers, 40U);
    EXPECT_EQ(cfg.dma_ring_stages, 2U);

    MoeCrossRowDmaConfig bad = cfg;
    bad.dma_ring_stages = 1;  // Must be >= 2 for double-buffering
    EXPECT_TRUE(!bad.is_valid());
}

void test_exact_routing_reconstruction_and_fma_order_t1_to_t8() {
    std::mt19937 rng(20261216U);

    // Precompute deterministic per-(row, expert) synthetic scalar expert outputs
    // to verify bit-exact FMA reduction order (Delta-KLD = 0.0 invariant).
    auto synth_expert_output = [](uint32_t row, uint16_t expert_id) -> double {
        const uint64_t h = (static_cast<uint64_t>(row + 1) * 0x9E3779B97F4A7C15ULL) ^
                           (static_cast<uint64_t>(expert_id + 17) * 0xBF58476D1CE4E5B9ULL);
        return static_cast<double>(static_cast<int64_t>(h & 0xFFFFU) - 32768) * 1.0e-4;
    };

    for (uint32_t T = 1; T <= 8; ++T) {
        // Test 3 distinct routing distributions per T:
        //   mode 0: skewed hot experts (high cross-row overlap)
        //   mode 1: uniform random over [0, 255]
        //   mode 2: adversarial boundary IDs (0, 1, 63, 64, 127, 128, 191, 255)
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint16_t> routing(static_cast<size_t>(T) * kDefaultTopK);
            std::vector<double> weights(static_cast<size_t>(T) * kDefaultTopK);

            for (uint32_t r = 0; r < T; ++r) {
                std::set<uint16_t> used_in_row;
                for (uint32_t s = 0; s < kDefaultTopK; ++s) {
                    uint16_t eid = 0;
                    if (mode == 2) {
                        static constexpr std::array<uint16_t, 8> kBoundary = {
                            255, 0, 128, 63, 191, 64, 127, 1};
                        eid = kBoundary[(s + r) % 8];
                    } else if (mode == 0) {
                        // Draw from a 24-expert hot pool with distinct experts per row.
                        do {
                            eid = static_cast<uint16_t>(rng() % 24U);
                        } while (!used_in_row.insert(eid).second);
                    } else {
                        do {
                            eid = static_cast<uint16_t>(rng() % kDefaultNumExperts);
                        } while (!used_in_row.insert(eid).second);
                    }
                    const size_t idx = static_cast<size_t>(r) * kDefaultTopK + s;
                    routing[idx] = eid;
                    weights[idx] = 0.05 + 0.02 * static_cast<double>(s) + 0.001 * static_cast<double>(r);
                }
            }

            const CrossRowDedupPlan plan =
                build_cross_row_dedup_plan(routing, T, kDefaultTopK, kDefaultNumExperts);
            EXPECT_TRUE(plan.valid);
            EXPECT_EQ(plan.window_rows, T);
            EXPECT_EQ(plan.top_k, kDefaultTopK);

            // 1. Strictly ascending unique experts.
            EXPECT_TRUE(!plan.unique_experts.empty());
            for (size_t u = 1; u < plan.unique_experts.size(); ++u) {
                EXPECT_TRUE(plan.unique_experts[u - 1] < plan.unique_experts[u]);
            }

            // 2. Exact inverse gather reconstruction for every (row, slot).
            for (uint32_t r = 0; r < T; ++r) {
                for (uint32_t s = 0; s < kDefaultTopK; ++s) {
                    const uint16_t orig = routing[static_cast<size_t>(r) * kDefaultTopK + s];
                    EXPECT_EQ(plan.reconstruct_expert(r, s), orig);
                }
            }

            // 3. CSR forward buckets visit every (row, slot) exactly once.
            std::vector<uint8_t> visited(static_cast<size_t>(T) * kDefaultTopK, 0);
            for (uint32_t u = 0; u < plan.unique_experts.size(); ++u) {
                const uint16_t eid = plan.unique_experts[u];
                for (const RowSlotRef ref : plan.occurrences_for_unique(u)) {
                    const size_t flat = static_cast<size_t>(ref.row) * kDefaultTopK + ref.slot;
                    EXPECT_EQ(routing[flat], eid);
                    EXPECT_EQ(visited[flat], 0U);
                    visited[flat] = 1;
                }
            }
            for (uint8_t v : visited) {
                EXPECT_EQ(v, 1U);
            }

            // 4. Bit-exact FMA order preservation: compute each unique expert once per
            //    requesting row, then accumulate in original slot order s = 0..7.
            std::vector<double> dedup_slot_outputs(static_cast<size_t>(T) * kDefaultTopK, 0.0);
            for (uint32_t u = 0; u < plan.unique_experts.size(); ++u) {
                const uint16_t eid = plan.unique_experts[u];
                for (const RowSlotRef ref : plan.occurrences_for_unique(u)) {
                    const size_t flat = static_cast<size_t>(ref.row) * kDefaultTopK + ref.slot;
                    dedup_slot_outputs[flat] = synth_expert_output(ref.row, eid);
                }
            }

            for (uint32_t r = 0; r < T; ++r) {
                double ref_acc = 0.0;
                double dedup_acc = 0.0;
                for (uint32_t s = 0; s < kDefaultTopK; ++s) {
                    const size_t flat = static_cast<size_t>(r) * kDefaultTopK + s;
                    ref_acc = std::fma(weights[flat], synth_expert_output(r, routing[flat]), ref_acc);
                    const uint16_t uidx = plan.gather_index(r, s);
                    const uint16_t eid = plan.unique_experts[uidx];
                    EXPECT_EQ(eid, routing[flat]);
                    dedup_acc = std::fma(weights[flat], dedup_slot_outputs[flat], dedup_acc);
                }
                EXPECT_EQ(std::bit_cast<uint64_t>(ref_acc), std::bit_cast<uint64_t>(dedup_acc));
            }
        }
    }

    // Reject out-of-range expert ID cleanly.
    std::array<uint16_t, 8> invalid_routing = {0, 1, 2, 3, 4, 5, 6, 256};
    const CrossRowDedupPlan bad_plan = build_cross_row_dedup_plan(invalid_routing, 1, 8, 256);
    EXPECT_TRUE(!bad_plan.valid);
}

void test_deterministic_hot_cold_partitioning_and_mall_ordering() {
    std::array<uint64_t, kDefaultNumExperts> counts{};
    // Create deliberate ties to verify ascending expert_id tie-breaking.
    for (uint32_t i = 0; i < kDefaultNumExperts; ++i) {
        counts[i] = (i % 16U) * 100ULL;
    }
    // Give expert 200 and expert 10 identical top frequency.
    counts[200] = 50000;
    counts[10] = 50000;
    counts[99] = 40000;

    const ExpertResidencyTable t1 = ExpertResidencyTable::build_deterministic(counts, 64);
    const ExpertResidencyTable t2 = ExpertResidencyTable::build_deterministic(counts, 64);

    EXPECT_EQ(t1.hot_count(), 64U);
    EXPECT_EQ(t2.hot_count(), 64U);

    // Tie-break: expert 10 gets MALL slot 0, expert 200 gets MALL slot 1, expert 99 gets slot 2.
    EXPECT_EQ(t1.mall_slot(10), 0U);
    EXPECT_EQ(t1.mall_slot(200), 1U);
    EXPECT_EQ(t1.mall_slot(99), 2U);

    for (uint16_t e = 0; e < kDefaultNumExperts; ++e) {
        EXPECT_EQ(t1.is_hot(e), t2.is_hot(e));
        EXPECT_EQ(t1.mall_slot(e), t2.mall_slot(e));
    }

    // Schedule a window containing both hot and cold experts and verify MALL-slot ordering.
    std::array<uint16_t, 16> routing = {
        200, 99, 10, 5, 1, 2, 3, 4,
        10, 200, 15, 25, 35, 45, 55, 65,
    };
    const CrossRowDedupPlan dedup = build_cross_row_dedup_plan(routing, 2, 8, 256);
    EXPECT_TRUE(dedup.valid);

    MoeCrossRowDmaConfig cfg{};
    cfg.enable_cross_row_dedup = true;
    cfg.enable_async_h2d_dma = true;
    cfg.enable_mall_hot_ordering = true;
    cfg.hot_slot_capacity = 64;

    AsyncExpertDmaPlanner planner(cfg);
    const LayerDmaSchedule sched = planner.plan_layer(0, dedup, t1);
    EXPECT_TRUE(sched.valid);

    // Hot and cold must be disjoint and partition dedup.unique_experts exactly.
    EXPECT_EQ(sched.hot_dispatches.size() + sched.cold_dma_ops.size(),
              dedup.unique_experts.size());

    // Verify MALL-friendly ascending mall_slot_id ordering of hot dispatches.
    for (size_t i = 1; i < sched.hot_dispatches.size(); ++i) {
        EXPECT_TRUE(sched.hot_dispatches[i - 1].mall_slot_id <
                    sched.hot_dispatches[i].mall_slot_id);
    }

    std::set<uint16_t> reconstructed;
    for (const auto& h : sched.hot_dispatches) {
        EXPECT_TRUE(t1.is_hot(h.expert_id));
        EXPECT_TRUE(reconstructed.insert(h.expert_id).second);
    }
    for (const auto& c : sched.cold_dma_ops) {
        EXPECT_TRUE(!t1.is_hot(c.expert_id));
        EXPECT_TRUE(reconstructed.insert(c.expert_id).second);
    }
    EXPECT_EQ(reconstructed.size(), dedup.unique_experts.size());
}

void test_double_buffer_ring_wrap_around_safety() {
    std::array<uint64_t, kDefaultNumExperts> counts{};
    for (uint32_t i = 0; i < 64; ++i) {
        counts[i] = 1000 - i;  // Experts 0..63 are hot, 64..255 are cold.
    }
    const ExpertResidencyTable residency = ExpertResidencyTable::build_deterministic(counts, 64);

    MoeCrossRowDmaConfig cfg{};
    cfg.enable_cross_row_dedup = true;
    cfg.enable_async_h2d_dma = true;
    cfg.enable_mall_hot_ordering = true;
    cfg.dma_ring_stages = 2;
    cfg.max_cold_per_stage = 32;

    AsyncExpertDmaPlanner planner(cfg, /*compute_stream_id=*/0, /*copy_stream_id=*/1);

    // Window T=4 with 4 hot + 8 cold unique experts.
    std::array<uint16_t, 32> routing = {
        0, 1, 2, 3, 100, 101, 102, 103,
        0, 1, 2, 3, 101, 102, 104, 105,
        0, 1, 2, 3, 102, 103, 106, 107,
        0, 1, 2, 3, 100, 104, 106, 107,
    };
    const CrossRowDedupPlan dedup = build_cross_row_dedup_plan(routing, 4, 8, 256);
    EXPECT_TRUE(dedup.valid);
    EXPECT_EQ(dedup.unique_experts.size(), 12U);

    // 1. Schedule layer 0 (stage 0) and layer 1 (stage 1) without retiring either yet.
    const LayerDmaSchedule s0 = planner.plan_layer(0, dedup, residency);
    const LayerDmaSchedule s1 = planner.plan_layer(1, dedup, residency);
    EXPECT_TRUE(s0.valid);
    EXPECT_TRUE(s1.valid);
    EXPECT_EQ(s0.ring_stage, 0U);
    EXPECT_EQ(s1.ring_stage, 1U);
    EXPECT_EQ(s0.wait_consumed_event_id, kInvalidEventId);
    EXPECT_EQ(s1.wait_consumed_event_id, kInvalidEventId);
    EXPECT_EQ(static_cast<int>(s0.overlap_phase),
              static_cast<int>(OverlapComputePhase::kCurrentLayerGdnQsa));
    EXPECT_EQ(static_cast<int>(s1.overlap_phase),
              static_cast<int>(OverlapComputePhase::kPrecedingLayerGdnQsa));
    EXPECT_EQ(s1.overlap_source_layer, 0U);

    // 2. Attempting to wrap around to layer 2 (stage 0) BEFORE retiring layer 0 MUST block.
    const LayerDmaSchedule blocked = planner.plan_layer(2, dedup, residency);
    EXPECT_TRUE(!blocked.valid);
    EXPECT_TRUE(blocked.wrap_around_blocked);

    // Retiring wrong layer on stage 0 must fail.
    EXPECT_TRUE(!planner.mark_stage_consumed(0, 99));
    // Retiring layer 0 on stage 0 succeeds.
    EXPECT_TRUE(planner.mark_stage_consumed(0, 0));

    // 3. Now run through layers 2..39 in steady-state double-buffered ping-pong.
    std::array<uint64_t, 2> expected_prev_consumed = {
        s0.record_consumed_event_id,
        s1.record_consumed_event_id,
    };

    for (uint32_t layer = 2; layer < kDefaultNumLayers; ++layer) {
        const uint32_t stage = layer % 2;
        if (layer >= 3) {
            // Retire layer - 2 before scheduling layer.
            EXPECT_TRUE(planner.mark_stage_consumed(stage, layer - 2));
        }
        const LayerDmaSchedule sched = planner.plan_layer(layer, dedup, residency);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(!sched.wrap_around_blocked);
        EXPECT_EQ(sched.ring_stage, stage);
        EXPECT_EQ(sched.wait_consumed_event_id, expected_prev_consumed[stage]);
        EXPECT_EQ(sched.ring_generation, static_cast<uint64_t>((layer / 2) + 1));
        EXPECT_EQ(static_cast<int>(sched.overlap_phase),
                  static_cast<int>(OverlapComputePhase::kPrecedingLayerGdnQsa));
        EXPECT_EQ(sched.overlap_source_layer, layer - 1);
        EXPECT_EQ(sched.cold_dma_ops.size(), 8U);
        EXPECT_EQ(sched.hot_dispatches.size(), 4U);

        // Verify analytical overlap estimator.
        const DmaOverlapEstimate est = planner.estimate_overlap(sched, /*overlap_compute_us=*/300.0);
        EXPECT_TRUE(est.dma_time_us > 0.0);
        EXPECT_TRUE(est.hidden_dma_ratio > 0.0 && est.hidden_dma_ratio <= 1.0);
        EXPECT_NEAR(est.exposed_dma_stall_us, std::max(0.0, est.dma_time_us - 300.0), 1e-6);

        expected_prev_consumed[stage] = sched.record_consumed_event_id;
    }

    // Drain final two stages (layers 38 and 39).
    EXPECT_TRUE(planner.mark_stage_consumed(0, 38));
    EXPECT_TRUE(planner.mark_stage_consumed(1, 39));
    EXPECT_TRUE(planner.is_stage_available(0));
    EXPECT_TRUE(planner.is_stage_available(1));

    // 4. Verify stage overflow detection when cold count exceeds max_cold_per_stage.
    MoeCrossRowDmaConfig tiny_cfg = cfg;
    tiny_cfg.max_cold_per_stage = 4;
    AsyncExpertDmaPlanner tiny_planner(tiny_cfg);
    const LayerDmaSchedule overflow_sched = tiny_planner.plan_layer(0, dedup, residency);
    EXPECT_TRUE(!overflow_sched.valid);
    EXPECT_TRUE(overflow_sched.stage_overflow);
}

void test_deduplication_savings_calculation() {
    // Case A: T=1 (8 unique experts) -> 0 loads saved, 0% reduction, reuse = 1.0.
    std::array<uint16_t, 8> t1_routing = {0, 10, 20, 30, 40, 50, 60, 70};
    const CrossRowDedupPlan p1 = build_cross_row_dedup_plan(t1_routing, 1, 8, 256);
    EXPECT_TRUE(p1.valid);
    EXPECT_EQ(p1.stats.raw_expert_loads, 8U);
    EXPECT_EQ(p1.stats.unique_expert_loads, 8U);
    EXPECT_EQ(p1.stats.loads_saved, 0U);
    EXPECT_EQ(p1.stats.bytes_saved, 0ULL);
    EXPECT_NEAR(p1.stats.bandwidth_reduction_ratio, 0.0, 1e-9);
    EXPECT_NEAR(p1.stats.reuse_factor, 1.0, 1e-9);

    // Case B: T=4 with identical top-8 across all 4 rows -> 32 raw, 8 unique, 24 saved (75%).
    std::array<uint16_t, 32> t4_identical{};
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t s = 0; s < 8; ++s) {
            t4_identical[r * 8 + s] = t1_routing[s];
        }
    }
    const CrossRowDedupPlan p4 = build_cross_row_dedup_plan(t4_identical, 4, 8, 256);
    EXPECT_TRUE(p4.valid);
    EXPECT_EQ(p4.stats.raw_expert_loads, 32U);
    EXPECT_EQ(p4.stats.unique_expert_loads, 8U);
    EXPECT_EQ(p4.stats.loads_saved, 24U);
    EXPECT_EQ(p4.stats.bytes_saved, 24ULL * kDefaultBytesPerExpert);
    EXPECT_NEAR(p4.stats.bandwidth_reduction_ratio, 0.75, 1e-9);
    EXPECT_NEAR(p4.stats.reuse_factor, 4.0, 1e-9);

    // Case C: T=4 realistic 50% cross-row overlap (32 raw -> 16 unique) across 40 layers.
    std::array<uint16_t, 32> t4_half = {
        0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 8, 9, 10, 11,
        4, 5, 6, 7, 12, 13, 14, 15,
        8, 9, 10, 11, 12, 13, 14, 15,
    };
    const CrossRowDedupPlan p4_half = build_cross_row_dedup_plan(t4_half, 4, 8, 256);
    EXPECT_TRUE(p4_half.valid);
    EXPECT_EQ(p4_half.stats.raw_expert_loads, 32U);
    EXPECT_EQ(p4_half.stats.unique_expert_loads, 16U);
    EXPECT_EQ(p4_half.stats.loads_saved, 16U);
    EXPECT_NEAR(p4_half.stats.bandwidth_reduction_ratio, 0.50, 1e-9);
    EXPECT_NEAR(p4_half.stats.reuse_factor, 2.0, 1e-9);

    // 40-layer aggregate savings per speculative token step (~189.2 MB/token saved at 50% overlap).
    const uint64_t saved_per_step_40l = p4_half.stats.bytes_saved * kDefaultNumLayers;
    const uint64_t saved_per_token_40l = saved_per_step_40l / 4ULL;
    EXPECT_EQ(saved_per_token_40l, 160ULL * kDefaultBytesPerExpert);
}

}  // namespace

int main() {
    test_default_off_config_invariants();
    test_exact_routing_reconstruction_and_fma_order_t1_to_t8();
    test_deterministic_hot_cold_partitioning_and_mall_ordering();
    test_double_buffer_ring_wrap_around_safety();
    test_deduplication_savings_calculation();

    if (g_failures == 0) {
        std::cout << "[PASS] r20_moe_cross_row_dma_test: all 5 test suites passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] r20_moe_cross_row_dma_test: " << g_failures << " failure(s).\n";
    return 1;
}
