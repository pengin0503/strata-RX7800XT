#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core::r21 {

// Track A Exact (Delta-KLD = 0.0) — Pillars #2 & #8:
// 40-Layer HIP Graph Super-Node Partitioner & Ring-Buffered Zero-Sync Completion Scheduler.
//
// Safety invariants:
//   - Default-OFF explicit configuration struct (HipGraphSupernodeConfig::enabled == false).
//   - Zero environment variable reads (explicit config struct only).
//   - Zero unchecked DPP flags or numerical/kernel-math mutations.
//   - Automatic fallback to eager launch on capture failure, dynamic shape miss,
//     invalid config/layer index, or cold-DMA split budget overflow.

struct GraphCacheKey {
    uint32_t width_t = 0;
    uint32_t kv_bucket = 0;
    uint64_t active_flags_mask = 0;

    bool operator==(const GraphCacheKey& other) const = default;
};

struct GraphCacheKeyHash {
    size_t operator()(const GraphCacheKey& k) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        auto mix = [&h](uint64_t v) noexcept {
            v += 0x9e3779b97f4a7c15ULL;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
            v ^= (v >> 31);
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(k.width_t));
        mix(static_cast<uint64_t>(k.kv_bucket));
        mix(k.active_flags_mask);
        return static_cast<size_t>(h);
    }
};

enum class FallbackReason : uint8_t {
    None = 0,
    Disabled,
    InvalidConfig,
    DynamicShapeMiss,
    InvalidLayerIndex,
    ColdDmaSplitBudgetExceeded,
    CaptureFailure,
};

struct HipGraphSupernodeConfig {
    // Default-OFF until physical RX 7800 XT (gfx1101, ROCm 10.2) A/B gate passes.
    bool enabled = false;

    uint32_t num_layers = 40;
    uint32_t ops_per_layer = 10;
    uint32_t head_tail_ops = 12;

    // Ring-buffered pinned completion slot depth (eliminates per-round hipStreamSynchronize).
    uint32_t ring_depth = 4;

    // Bounded LRU cache of captured HIP graphs.
    uint32_t max_cached_graphs = 64;

    // Dynamic shape bounds; requests outside bounds fall back cleanly to eager launch.
    uint32_t max_supported_width_t = 32;
    uint32_t max_kv_bucket = 65536;

    // Bounded split points for cold PCIe DMA boundaries.
    uint32_t max_cold_dma_splits = 8;

    // Modeled host-to-device dispatch & sync overheads (microseconds) for RX 7800 XT gfx1101.
    double eager_launch_overhead_us = 12.5;
    double graph_launch_overhead_us = 18.0;
    double sync_barrier_overhead_us = 120.0;
};

struct SupernodeSegment {
    uint32_t start_layer = 0;  // inclusive
    uint32_t end_layer = 0;    // exclusive
    bool preceded_by_cold_dma = false;
    uint32_t fused_op_count = 0;
};

struct OverheadMetrics {
    uint32_t eager_launch_count = 0;
    uint32_t graph_submission_count = 0;
    double launch_reduction_ratio = 1.0;
    double eager_overhead_us = 0.0;
    double scheduled_overhead_us = 0.0;
    double saved_overhead_us = 0.0;
    double overhead_reduction_pct = 0.0;
};

struct PartitionPlan {
    GraphCacheKey key{};
    uint64_t cold_dma_mask = 0;
    bool used_fallback_eager = false;
    FallbackReason fallback_reason = FallbackReason::None;
    bool cache_hit = false;

    uint32_t ring_slot_index = 0;
    uint64_t submission_seq = 0;
    uint32_t cold_dma_layer_count = 0;
    uint32_t sync_barriers_eager = 1;
    uint32_t sync_barriers_scheduled = 0;

    std::vector<SupernodeSegment> segments{};
    OverheadMetrics overhead{};
};

struct SchedulerStats {
    uint64_t total_rounds = 0;
    uint64_t graph_rounds = 0;
    uint64_t fallback_rounds = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cache_evictions = 0;
    uint64_t capture_failures = 0;
    uint64_t shape_miss_fallbacks = 0;
    uint64_t ring_zero_sync_acquires = 0;
    uint64_t ring_wrap_waits = 0;
    uint64_t total_eager_launches_avoided = 0;
    double total_saved_overhead_us = 0.0;
};

enum class SlotState : uint8_t {
    Free = 0,
    InFlight,
    Completed,
};

struct CompletionSlot {
    SlotState state = SlotState::Free;
    uint64_t seq_id = 0;
    uint32_t graph_submissions = 0;
};

struct RingAcquireResult {
    uint32_t slot_index = 0;
    bool required_blocking_wait = false;
    uint64_t retired_seq_id = 0;
};

class RingCompletionBuffer {
public:
    explicit RingCompletionBuffer(uint32_t depth = 4)
        : depth_(depth == 0 ? 1U : depth), slots_(depth_) {}

    uint32_t depth() const noexcept { return depth_; }

    uint32_t in_flight_count() const noexcept {
        uint32_t count = 0;
        for (const auto& s : slots_) {
            if (s.state == SlotState::InFlight) {
                ++count;
            }
        }
        return count;
    }

    uint64_t wrap_count() const noexcept { return wrap_count_; }
    uint64_t total_blocking_waits() const noexcept { return blocking_waits_; }
    uint64_t total_zero_sync_acquires() const noexcept { return zero_sync_acquires_; }

    const CompletionSlot& slot(uint32_t idx) const {
        return slots_.at(idx % depth_);
    }

    // Acquire next pinned completion slot in ring order.
    // If the target slot is still InFlight (all `depth_` slots occupied),
    // safely waits on and retires that oldest slot before reuse.
    RingAcquireResult acquire(uint64_t seq_id, uint32_t graph_submissions) noexcept {
        const uint32_t idx = next_slot_;
        CompletionSlot& target = slots_[idx];

        RingAcquireResult res{};
        res.slot_index = idx;

        if (target.state == SlotState::InFlight) {
            res.required_blocking_wait = true;
            res.retired_seq_id = target.seq_id;
            ++blocking_waits_;
        } else {
            res.required_blocking_wait = false;
            ++zero_sync_acquires_;
        }

        target.state = SlotState::InFlight;
        target.seq_id = seq_id;
        target.graph_submissions = graph_submissions;

        ++next_slot_;
        if (next_slot_ == depth_) {
            next_slot_ = 0;
            ++wrap_count_;
        }

        return res;
    }

    // Non-blocking poll: mark all InFlight slots with seq_id <= gpu_completed_seq as Completed.
    uint32_t poll_completions(uint64_t gpu_completed_seq) noexcept {
        uint32_t newly_completed = 0;
        for (auto& s : slots_) {
            if (s.state == SlotState::InFlight && s.seq_id <= gpu_completed_seq) {
                s.state = SlotState::Completed;
                ++newly_completed;
            }
        }
        return newly_completed;
    }

    void reset() noexcept {
        for (auto& s : slots_) {
            s = CompletionSlot{};
        }
        next_slot_ = 0;
        wrap_count_ = 0;
        blocking_waits_ = 0;
        zero_sync_acquires_ = 0;
    }

private:
    uint32_t depth_ = 4;
    std::vector<CompletionSlot> slots_;
    uint32_t next_slot_ = 0;
    uint64_t wrap_count_ = 0;
    uint64_t blocking_waits_ = 0;
    uint64_t zero_sync_acquires_ = 0;
};

class HipGraphSupernodeScheduler {
public:
    explicit HipGraphSupernodeScheduler(const HipGraphSupernodeConfig& config = {})
        : config_(config), ring_(config.ring_depth == 0 ? 1U : config.ring_depth) {}

    const HipGraphSupernodeConfig& config() const noexcept { return config_; }
    const SchedulerStats& stats() const noexcept { return stats_; }
    const RingCompletionBuffer& ring() const noexcept { return ring_; }
    size_t cached_graph_count() const noexcept { return cache_map_.size(); }

    uint32_t poll_completions(uint64_t gpu_completed_seq) noexcept {
        return ring_.poll_completions(gpu_completed_seq);
    }

    void clear_cache() noexcept {
        cache_map_.clear();
        lru_order_.clear();
    }

    PartitionPlan schedule_round(
        const GraphCacheKey& key,
        const std::vector<uint32_t>& cold_dma_layers,
        bool simulate_capture_failure = false) {
        ++stats_.total_rounds;
        const uint64_t seq_id = ++next_seq_id_;

        PartitionPlan plan{};
        plan.key = key;
        plan.submission_seq = seq_id;

        const uint32_t eager_ops = compute_eager_op_count();
        plan.overhead.eager_launch_count = eager_ops;
        plan.overhead.eager_overhead_us =
            static_cast<double>(eager_ops) * config_.eager_launch_overhead_us +
            config_.sync_barrier_overhead_us;

        // Safety Rail 1: Default-OFF gate.
        if (!config_.enabled) {
            return make_fallback_plan(std::move(plan), FallbackReason::Disabled);
        }

        // Safety Rail 2: Config validity check (up to 64 layers for 64-bit DMA mask).
        if (config_.num_layers == 0 || config_.num_layers > 64 ||
            config_.ops_per_layer == 0 || config_.ring_depth == 0 ||
            config_.ops_per_layer > ((std::numeric_limits<uint32_t>::max)() - config_.head_tail_ops) / config_.num_layers ||
            !std::isfinite(config_.eager_launch_overhead_us) || config_.eager_launch_overhead_us < 0.0 ||
            !std::isfinite(config_.graph_launch_overhead_us) || config_.graph_launch_overhead_us < 0.0 ||
            !std::isfinite(config_.sync_barrier_overhead_us) || config_.sync_barrier_overhead_us < 0.0) {
            return make_fallback_plan(std::move(plan), FallbackReason::InvalidConfig);
        }

        // Safety Rail 3: Dynamic shape bounds check.
        if (key.width_t == 0 || key.width_t > config_.max_supported_width_t ||
            key.kv_bucket > config_.max_kv_bucket) {
            ++stats_.shape_miss_fallbacks;
            return make_fallback_plan(std::move(plan), FallbackReason::DynamicShapeMiss);
        }

        // Normalize and validate cold PCIe DMA boundary layers.
        std::vector<uint32_t> sorted_cold = cold_dma_layers;
        std::sort(sorted_cold.begin(), sorted_cold.end());
        sorted_cold.erase(std::unique(sorted_cold.begin(), sorted_cold.end()), sorted_cold.end());

        uint64_t dma_mask = 0;
        for (uint32_t layer_idx : sorted_cold) {
            if (layer_idx >= config_.num_layers) {
                return make_fallback_plan(std::move(plan), FallbackReason::InvalidLayerIndex);
            }
            dma_mask |= (uint64_t{1} << layer_idx);
        }

        // Safety Rail 4: Bounded cold-DMA split points.
        if (sorted_cold.size() > config_.max_cold_dma_splits) {
            return make_fallback_plan(std::move(plan), FallbackReason::ColdDmaSplitBudgetExceeded);
        }

        plan.cold_dma_mask = dma_mask;
        plan.cold_dma_layer_count = static_cast<uint32_t>(sorted_cold.size());

        // Graph Cache lookup by (width_t, kv_bucket, active_flags_mask) + verified DMA topology.
        auto it = cache_map_.find(key);
        if (it != cache_map_.end() && it->second->cold_dma_mask == dma_mask) {
            plan.cache_hit = true;
            ++stats_.cache_hits;
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second);
            plan.segments = it->second->segments;
        } else {
            plan.cache_hit = false;
            ++stats_.cache_misses;

            // Safety Rail 5: Automatic fallback to eager on HIP graph capture failure.
            if (simulate_capture_failure) {
                ++stats_.capture_failures;
                return make_fallback_plan(std::move(plan), FallbackReason::CaptureFailure);
            }

            plan.segments = build_supernode_segments(sorted_cold);
            upsert_cache(key, dma_mask, plan.segments);
        }

        const uint32_t graph_subs = static_cast<uint32_t>(plan.segments.size());
        const RingAcquireResult acquire = ring_.acquire(seq_id, graph_subs);
        plan.ring_slot_index = acquire.slot_index;
        plan.sync_barriers_scheduled = acquire.required_blocking_wait ? 1U : 0U;

        if (acquire.required_blocking_wait) {
            ++stats_.ring_wrap_waits;
        } else {
            ++stats_.ring_zero_sync_acquires;
        }

        ++stats_.graph_rounds;
        populate_graph_overhead(plan, graph_subs);
        stats_.total_eager_launches_avoided +=
            (plan.overhead.eager_launch_count > graph_subs)
                ? (plan.overhead.eager_launch_count - graph_subs)
                : 0U;
        stats_.total_saved_overhead_us += plan.overhead.saved_overhead_us;

        return plan;
    }

private:
    struct CacheEntry {
        GraphCacheKey key{};
        uint64_t cold_dma_mask = 0;
        std::vector<SupernodeSegment> segments{};
    };

    uint32_t compute_eager_op_count() const noexcept {
        const uint64_t prod = static_cast<uint64_t>(config_.num_layers) * static_cast<uint64_t>(config_.ops_per_layer);
        const uint64_t max_u32 = (std::numeric_limits<uint32_t>::max)();
        if (prod >= max_u32 || config_.head_tail_ops > max_u32 - prod) return static_cast<uint32_t>(max_u32);
        return static_cast<uint32_t>(prod + config_.head_tail_ops);
    }

    std::vector<SupernodeSegment> build_supernode_segments(
        const std::vector<uint32_t>& sorted_cold_dma_layers) const {
        std::vector<SupernodeSegment> segments;
        const uint32_t total_layers = config_.num_layers;

        if (sorted_cold_dma_layers.empty()) {
            // Optimal path: all routed experts are VRAM-resident -> single 40-layer super-node.
            segments.push_back(SupernodeSegment{
                0,
                total_layers,
                false,
                total_layers * config_.ops_per_layer + config_.head_tail_ops,
            });
            return segments;
        }

        // Split strictly at cold PCIe DMA boundaries so each VRAM-resident run stays fused.
        uint32_t cursor = 0;
        bool preceded_by_dma = false;
        const uint32_t head_ops = config_.head_tail_ops / 2;
        const uint32_t tail_ops = config_.head_tail_ops - head_ops;

        for (uint32_t dma_layer : sorted_cold_dma_layers) {
            if (dma_layer > cursor) {
                uint32_t ops = (dma_layer - cursor) * config_.ops_per_layer;
                if (cursor == 0) {
                    ops += head_ops;
                }
                segments.push_back(SupernodeSegment{
                    cursor,
                    dma_layer,
                    preceded_by_dma,
                    ops,
                });
            }
            cursor = dma_layer;
            preceded_by_dma = true;
        }

        if (cursor < total_layers) {
            uint32_t ops = (total_layers - cursor) * config_.ops_per_layer + tail_ops;
            if (cursor == 0) {
                ops += head_ops;
            }
            segments.push_back(SupernodeSegment{
                cursor,
                total_layers,
                preceded_by_dma,
                ops,
            });
        }

        return segments;
    }

    void upsert_cache(
        const GraphCacheKey& key,
        uint64_t dma_mask,
        const std::vector<SupernodeSegment>& segments) {
        if (config_.max_cached_graphs == 0) {
            return;
        }

        auto existing = cache_map_.find(key);
        if (existing != cache_map_.end()) {
            existing->second->cold_dma_mask = dma_mask;
            existing->second->segments = segments;
            lru_order_.splice(lru_order_.begin(), lru_order_, existing->second);
            return;
        }

        if (cache_map_.size() >= config_.max_cached_graphs && !lru_order_.empty()) {
            const GraphCacheKey evict_key = lru_order_.back().key;
            cache_map_.erase(evict_key);
            lru_order_.pop_back();
            ++stats_.cache_evictions;
        }

        lru_order_.push_front(CacheEntry{key, dma_mask, segments});
        try {
            cache_map_[key] = lru_order_.begin();
        } catch (...) {
            lru_order_.pop_front();
            throw;
        }
    }

    PartitionPlan make_fallback_plan(PartitionPlan plan, FallbackReason reason) {
        ++stats_.fallback_rounds;
        plan.used_fallback_eager = true;
        plan.fallback_reason = reason;
        plan.cache_hit = false;
        plan.sync_barriers_scheduled = 1;
        plan.overhead.graph_submission_count = plan.overhead.eager_launch_count;
        plan.overhead.launch_reduction_ratio = 1.0;
        plan.overhead.scheduled_overhead_us = plan.overhead.eager_overhead_us;
        plan.overhead.saved_overhead_us = 0.0;
        plan.overhead.overhead_reduction_pct = 0.0;
        return plan;
    }

    void populate_graph_overhead(PartitionPlan& plan, uint32_t graph_subs) const noexcept {
        plan.overhead.graph_submission_count = graph_subs;
        if (graph_subs > 0) {
            plan.overhead.launch_reduction_ratio =
                static_cast<double>(plan.overhead.eager_launch_count) /
                static_cast<double>(graph_subs);
        } else {
            plan.overhead.launch_reduction_ratio = 1.0;
        }

        const double sync_cost =
            static_cast<double>(plan.sync_barriers_scheduled) * config_.sync_barrier_overhead_us;
        plan.overhead.scheduled_overhead_us =
            static_cast<double>(graph_subs) * config_.graph_launch_overhead_us + sync_cost;

        if (plan.overhead.eager_overhead_us > plan.overhead.scheduled_overhead_us) {
            plan.overhead.saved_overhead_us =
                plan.overhead.eager_overhead_us - plan.overhead.scheduled_overhead_us;
        } else {
            plan.overhead.saved_overhead_us = 0.0;
        }

        if (plan.overhead.eager_overhead_us > 0.0) {
            plan.overhead.overhead_reduction_pct =
                (plan.overhead.saved_overhead_us / plan.overhead.eager_overhead_us) * 100.0;
        } else {
            plan.overhead.overhead_reduction_pct = 0.0;
        }
    }

    HipGraphSupernodeConfig config_{};
    RingCompletionBuffer ring_;
    std::list<CacheEntry> lru_order_{};
    std::unordered_map<GraphCacheKey, std::list<CacheEntry>::iterator, GraphCacheKeyHash> cache_map_{};
    SchedulerStats stats_{};
    uint64_t next_seq_id_ = 0;
};


// Wave s11p76: Supernode graph node cache keys, skippable filter & 16 GiB capture buckets.
using Wave5GraphNodeKind = ::strata::gfx1101::ext_wave5::GraphNodeKind;
using Wave5GraphNodeCacheKey = ::strata::gfx1101::ext_wave5::GraphNodeCacheKey;
using Wave5CaptureBucketList = ::strata::gfx1101::ext_wave5::CaptureBucketList;

struct Wave5GraphNodeCacheKeyHash {
    std::size_t operator()(const Wave5GraphNodeCacheKey& k) const noexcept {
        std::uint64_t x = static_cast<std::uint64_t>(k.raw_handle) ^ (k.capture_id * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

[[nodiscard]] constexpr bool is_skippable_supernode_node_kind(Wave5GraphNodeKind kind) noexcept {
    return ::strata::gfx1101::ext_wave5::is_skippable_graph_node_kind(kind);
}

[[nodiscard]] constexpr Wave5GraphNodeCacheKey make_wave5_node_cache_key(
    uintptr_t raw_handle,
    uint64_t capture_id) noexcept {
    return Wave5GraphNodeCacheKey{raw_handle, capture_id};
}

[[nodiscard]] constexpr Wave5CaptureBucketList compute_supernode_capture_buckets(
    uint32_t max_num_seqs,
    bool tight_16gb_vram = true,
    uint32_t spec_align = 1u) noexcept {
    return ::strata::gfx1101::ext_wave5::compute_capture_buckets(
        max_num_seqs, tight_16gb_vram, spec_align);
}

}  // namespace strata::core::r21
