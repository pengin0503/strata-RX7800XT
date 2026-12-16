#include "strata/core/r21_hip_graph_supernode_plan.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using strata::core::r21::FallbackReason;
using strata::core::r21::GraphCacheKey;
using strata::core::r21::HipGraphSupernodeConfig;
using strata::core::r21::HipGraphSupernodeScheduler;
using strata::core::r21::PartitionPlan;

uint32_t sum_fused_ops(const PartitionPlan& plan) {
    uint32_t total = 0;
    for (const auto& seg : plan.segments) {
        total += seg.fused_op_count;
    }
    return total;
}

void test_default_off_safety_rail() {
    HipGraphSupernodeConfig default_cfg{};
    assert(!default_cfg.enabled);
    assert(default_cfg.num_layers == 40);
    assert(default_cfg.ring_depth == 4);

    HipGraphSupernodeScheduler sched(default_cfg);
    const GraphCacheKey key{1, 4096, 0x1ULL};
    const PartitionPlan plan = sched.schedule_round(key, {});

    assert(plan.used_fallback_eager);
    assert(plan.fallback_reason == FallbackReason::Disabled);
    assert(!plan.cache_hit);
    assert(plan.overhead.eager_launch_count == 412);
    assert(plan.overhead.graph_submission_count == 412);
    assert(plan.sync_barriers_scheduled == 1);
    assert(sched.cached_graph_count() == 0);
}

void test_single_supernode_zero_cold_dma() {
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    HipGraphSupernodeScheduler sched(cfg);

    const GraphCacheKey key{1, 4096, 0x0001ULL};
    const PartitionPlan plan = sched.schedule_round(key, {});

    assert(!plan.used_fallback_eager);
    assert(plan.fallback_reason == FallbackReason::None);
    assert(!plan.cache_hit);
    assert(plan.cold_dma_layer_count == 0);
    assert(plan.segments.size() == 1);
    assert(plan.segments[0].start_layer == 0);
    assert(plan.segments[0].end_layer == 40);
    assert(!plan.segments[0].preceded_by_cold_dma);
    assert(sum_fused_ops(plan) == 412);

    // 412 eager launches -> 1 graph submission/round; zero per-round stream sync.
    assert(plan.overhead.eager_launch_count == 412);
    assert(plan.overhead.graph_submission_count == 1);
    assert(plan.sync_barriers_scheduled == 0);
    assert(plan.overhead.launch_reduction_ratio == 412.0);
    assert(plan.overhead.overhead_reduction_pct > 99.0);
}

void test_bounded_splits_three_cold_dma_layers() {
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    HipGraphSupernodeScheduler sched(cfg);

    const GraphCacheKey key{4, 8192, 0x0007ULL};
    // Pass unsorted with a duplicate to verify normalization.
    const std::vector<uint32_t> cold_layers = {31, 7, 19, 19};
    const PartitionPlan plan = sched.schedule_round(key, cold_layers);

    assert(!plan.used_fallback_eager);
    assert(plan.cold_dma_layer_count == 3);
    assert(plan.segments.size() == 4);

    assert(plan.segments[0].start_layer == 0 && plan.segments[0].end_layer == 7);
    assert(!plan.segments[0].preceded_by_cold_dma);

    assert(plan.segments[1].start_layer == 7 && plan.segments[1].end_layer == 19);
    assert(plan.segments[1].preceded_by_cold_dma);

    assert(plan.segments[2].start_layer == 19 && plan.segments[2].end_layer == 31);
    assert(plan.segments[2].preceded_by_cold_dma);

    assert(plan.segments[3].start_layer == 31 && plan.segments[3].end_layer == 40);
    assert(plan.segments[3].preceded_by_cold_dma);

    // Exact op conservation (Track A Delta-KLD = 0.0).
    assert(sum_fused_ops(plan) == 412);
    assert(plan.overhead.graph_submission_count == 4);
    assert(plan.overhead.launch_reduction_ratio == 103.0);
    assert(plan.overhead.overhead_reduction_pct > 98.0);

    // Edge case: layer 0 is cold DMA -> 3 segments, all preceded by DMA.
    const GraphCacheKey key_l0{4, 8192, 0x0009ULL};
    const PartitionPlan plan_l0 = sched.schedule_round(key_l0, {0, 19, 31});
    assert(!plan_l0.used_fallback_eager);
    assert(plan_l0.segments.size() == 3);
    assert(plan_l0.segments[0].start_layer == 0 && plan_l0.segments[0].end_layer == 19);
    assert(plan_l0.segments[0].preceded_by_cold_dma);
    assert(sum_fused_ops(plan_l0) == 412);
}

void test_graph_cache_key_hit_miss_and_lru() {
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    cfg.max_cached_graphs = 3;
    HipGraphSupernodeScheduler sched(cfg);

    const GraphCacheKey k1{1, 4096, 0x1ULL};
    const GraphCacheKey k2{4, 4096, 0x1ULL};   // width_t differs
    const GraphCacheKey k3{1, 8192, 0x1ULL};   // kv_bucket differs
    const GraphCacheKey k4{1, 4096, 0x3ULL};   // active_flags_mask differs

    // Miss on first capture, hit on repeat.
    assert(!sched.schedule_round(k1, {}).cache_hit);
    assert(sched.schedule_round(k1, {}).cache_hit);

    // Distinct keys miss and populate cache up to capacity 3.
    assert(!sched.schedule_round(k2, {}).cache_hit);
    assert(!sched.schedule_round(k3, {}).cache_hit);
    assert(sched.cached_graph_count() == 3);

    // Touch k1 so k2 becomes LRU.
    assert(sched.schedule_round(k1, {}).cache_hit);

    // Inserting k4 evicts k2 (LRU).
    assert(!sched.schedule_round(k4, {}).cache_hit);
    assert(sched.cached_graph_count() == 3);
    assert(sched.stats().cache_evictions == 1);

    // k1, k3, k4 hit; k2 misses.
    assert(sched.schedule_round(k1, {}).cache_hit);
    assert(sched.schedule_round(k3, {}).cache_hit);
    assert(sched.schedule_round(k4, {}).cache_hit);
    assert(!sched.schedule_round(k2, {}).cache_hit);

    // Same key with changed cold-DMA topology triggers safe recapture (miss).
    const PartitionPlan recapture = sched.schedule_round(k2, {10, 20});
    assert(!recapture.cache_hit);
    assert(recapture.segments.size() == 3);
    assert(sched.schedule_round(k2, {10, 20}).cache_hit);
}

void test_ring_buffer_wrap_around_safety() {
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    cfg.ring_depth = 4;
    HipGraphSupernodeScheduler sched(cfg);

    const GraphCacheKey key{1, 4096, 0x1ULL};

    // Fill all 4 ring slots with zero blocking waits.
    for (uint32_t i = 0; i < 4; ++i) {
        const PartitionPlan p = sched.schedule_round(key, {});
        assert(!p.used_fallback_eager);
        assert(p.ring_slot_index == i);
        assert(p.sync_barriers_scheduled == 0);
    }
    assert(sched.ring().in_flight_count() == 4);
    assert(sched.ring().wrap_count() == 1);
    assert(sched.stats().ring_zero_sync_acquires == 4);
    assert(sched.stats().ring_wrap_waits == 0);

    // 5th round wraps to slot 0 while slot 0 is still InFlight -> safe blocking retire.
    const PartitionPlan p5 = sched.schedule_round(key, {});
    assert(p5.ring_slot_index == 0);
    assert(p5.sync_barriers_scheduled == 1);
    assert(sched.ring().in_flight_count() == 4);
    assert(sched.stats().ring_wrap_waits == 1);

    // Now simulate pipelined GPU completion: retire all in-flight work asynchronously.
    const uint32_t completed = sched.poll_completions(p5.submission_seq);
    assert(completed == 4);
    assert(sched.ring().in_flight_count() == 0);

    // Run 8 consecutive rounds (2 full ring wraps) with async completion 1 round behind.
    uint64_t last_seq = p5.submission_seq;
    for (uint32_t step = 0; step < 8; ++step) {
        const PartitionPlan p = sched.schedule_round(key, {});
        assert(p.sync_barriers_scheduled == 0);
        assert(p.ring_slot_index == ((1 + step) % 4));
        sched.poll_completions(last_seq);
        last_seq = p.submission_seq;
    }
    assert(sched.stats().ring_wrap_waits == 1);  // Zero additional waits during steady pipelining.
    assert(sched.ring().wrap_count() == 3);
}

void test_automatic_fallback_rails() {
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    cfg.max_supported_width_t = 16;
    cfg.max_kv_bucket = 32768;
    cfg.max_cold_dma_splits = 4;
    HipGraphSupernodeScheduler sched(cfg);

    // 1. Capture failure falls back cleanly and does NOT poison cache.
    const GraphCacheKey k_cap{1, 4096, 0xAAULL};
    const PartitionPlan cap_fail = sched.schedule_round(k_cap, {}, true);
    assert(cap_fail.used_fallback_eager);
    assert(cap_fail.fallback_reason == FallbackReason::CaptureFailure);
    assert(sched.cached_graph_count() == 0);

    // Subsequent call with healthy capture succeeds.
    const PartitionPlan cap_ok = sched.schedule_round(k_cap, {}, false);
    assert(!cap_ok.used_fallback_eager);
    assert(sched.cached_graph_count() == 1);

    // 2. Dynamic shape misses (width_t == 0, width_t > max, kv_bucket > max).
    assert(sched.schedule_round({0, 4096, 0x1ULL}, {}).fallback_reason ==
           FallbackReason::DynamicShapeMiss);
    assert(sched.schedule_round({32, 4096, 0x1ULL}, {}).fallback_reason ==
           FallbackReason::DynamicShapeMiss);
    assert(sched.schedule_round({1, 65536, 0x1ULL}, {}).fallback_reason ==
           FallbackReason::DynamicShapeMiss);
    assert(sched.stats().shape_miss_fallbacks == 3);

    // 3. Invalid layer index (>= 40).
    assert(sched.schedule_round({1, 4096, 0x1ULL}, {40}).fallback_reason ==
           FallbackReason::InvalidLayerIndex);

    // 4. Cold-DMA split budget overflow (> 4).
    assert(sched.schedule_round({1, 4096, 0x1ULL}, {2, 8, 16, 24, 32}).fallback_reason ==
           FallbackReason::ColdDmaSplitBudgetExceeded);
}

}  // namespace

int main() {
    test_default_off_safety_rail();
    test_single_supernode_zero_cold_dma();
    test_bounded_splits_three_cold_dma_layers();
    test_graph_cache_key_hit_miss_and_lru();
    test_ring_buffer_wrap_around_safety();
    test_automatic_fallback_rails();

    // Print concise verification summary for R21 Lane 08 metrics.
    HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    HipGraphSupernodeScheduler demo(cfg);
    const PartitionPlan p0 = demo.schedule_round({1, 4096, 0x1ULL}, {});
    const PartitionPlan p3 = demo.schedule_round({1, 4096, 0x2ULL}, {7, 19, 31});

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] r21_hip_graph_supernode_plan_test: all 6 test suites verified\n";
    std::cout << "  0-cold-DMA: " << p0.overhead.eager_launch_count << " eager -> "
              << p0.overhead.graph_submission_count << " graph sub ("
              << p0.overhead.launch_reduction_ratio << "x, -"
              << p0.overhead.overhead_reduction_pct << "% host overhead, "
              << p0.overhead.saved_overhead_us << " us saved/round)\n";
    std::cout << "  3-cold-DMA: " << p3.overhead.eager_launch_count << " eager -> "
              << p3.overhead.graph_submission_count << " graph subs ("
              << p3.overhead.launch_reduction_ratio << "x, -"
              << p3.overhead.overhead_reduction_pct << "% host overhead, "
              << p3.overhead.saved_overhead_us << " us saved/round)\n";
    return 0;
}
