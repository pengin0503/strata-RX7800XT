#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::core::r20 {

// =============================================================================
// R20 Lane 03: Exact Cross-Row MoE Expert Deduplication &
//              Double-Buffered 2-Stage Async H2D DMA Ring Scheduler
//
// Target: pengin0503/strata-RX7800XT (RX 7800 XT gfx1101, 16 GiB GDDR6,
//         624 GB/s, 64 MiB MALL, ROCm 10.2)
// Bottleneck: Routed MoE 40 layers x top-8 of 256 experts
//             (378,404,864 B/token, 17.0% of post-R18 decode bandwidth)
// Track A Exactness: Delta-KLD = 0.0 (preserves routing sets & FMA order)
//
// Hard Invariants:
//   - ZERO std::getenv / static-const env reads / raw raw env integer parsing
//   - Default-OFF explicit configuration struct
// =============================================================================

inline constexpr uint32_t kDefaultNumExperts = 256;
inline constexpr uint32_t kDefaultTopK = 8;
inline constexpr uint32_t kDefaultNumLayers = 40;
inline constexpr uint32_t kMaxSpecWindow = 16;
inline constexpr uint32_t kMaxRingStages = 4;
inline constexpr uint32_t kInvalidSlot = (std::numeric_limits<uint32_t>::max)();
inline constexpr uint64_t kInvalidEventId = 0;

// Post-R18 baseline routed MoE traffic: 378,404,864 B/token across 40 layers x top-8.
inline constexpr uint64_t kBaselineMoeBytesPerToken = 378404864ULL;
inline constexpr uint64_t kDefaultBytesPerExpert =
    kBaselineMoeBytesPerToken / (kDefaultNumLayers * kDefaultTopK);

/// Explicit, default-OFF configuration for Lane 03 cross-row dedup and async DMA.
/// Callers must explicitly opt in; no environment variables are read here.
struct MoeCrossRowDmaConfig {
    bool enable_cross_row_dedup = false;
    bool enable_async_h2d_dma = false;
    bool enable_mall_hot_ordering = false;

    uint32_t num_experts = kDefaultNumExperts;
    uint32_t top_k = kDefaultTopK;
    uint32_t num_layers = kDefaultNumLayers;
    uint32_t hot_slot_capacity = 64;   // VRAM-resident hot experts per layer
    uint32_t dma_ring_stages = 2;      // Double-buffered 2-stage H2D ring
    uint32_t max_cold_per_stage = 64;  // Max cold experts staged per ring slot

    uint64_t bytes_per_expert = kDefaultBytesPerExpert;
    double pcie_h2d_gbps = 24.0;       // Effective PCIe Gen4 x16 H2D bandwidth

    [[nodiscard]] constexpr bool is_enabled() const noexcept {
        return enable_cross_row_dedup || enable_async_h2d_dma || enable_mall_hot_ordering;
    }

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return num_experts > 0 &&
               num_experts <= kDefaultNumExperts &&
               top_k > 0 &&
               top_k <= kDefaultTopK &&
               num_layers > 0 &&
               hot_slot_capacity <= num_experts &&
               dma_ring_stages >= 2 &&
               dma_ring_stages <= kMaxRingStages &&
               max_cold_per_stage > 0 &&
               bytes_per_expert > 0 &&
               std::isfinite(pcie_h2d_gbps) && pcie_h2d_gbps > 0.0;
    }
};

/// Reference to a specific (row, routing_slot) occurrence in a speculative window.
struct RowSlotRef {
    uint16_t row = 0;
    uint16_t slot = 0;
};

/// Deduplication bandwidth & load-reduction telemetry for a single layer window.
struct DeduplicationStats {
    uint32_t window_rows = 0;
    uint32_t top_k = 0;
    uint32_t raw_expert_loads = 0;
    uint32_t unique_expert_loads = 0;
    uint32_t loads_saved = 0;
    uint64_t raw_bytes = 0;
    uint64_t unique_bytes = 0;
    uint64_t bytes_saved = 0;
    double bandwidth_reduction_ratio = 0.0;
    double reuse_factor = 1.0;
};

/// Output of exact cross-row MoE expert deduplication for a speculative window T >= 1.
///
/// Exactness guarantee (Delta-KLD = 0.0):
///   - `unique_experts` is strictly sorted ascending and contains the exact union of
///     selected expert IDs across all rows r in [0, T) and slots s in [0, K).
///   - `inverse_gather[r * top_k + s]` gives `unique_idx` such that:
///       unique_experts[unique_idx] == input_expert_ids[r * top_k + s].
///   - Downstream reduction loops over s = 0..top_k-1 in original slot order using
///     `inverse_gather`, preserving exact FMA accumulation order.
struct CrossRowDedupPlan {
    uint32_t window_rows = 0;
    uint32_t top_k = 0;
    bool valid = false;

    // Strictly ascending sorted unique expert IDs (size U <= min(num_experts, T * K)).
    std::vector<uint16_t> unique_experts;

    // Flat inverse map of size (window_rows * top_k):
    //   inverse_gather[row * top_k + slot] -> index into `unique_experts`.
    std::vector<uint16_t> inverse_gather;

    // CSR-style forward index mapping each unique_idx -> list of (row, slot) occurrences.
    // Useful for batched expert evaluation where weights are loaded once per unique expert.
    std::vector<uint32_t> unique_offsets;  // size U + 1
    std::vector<RowSlotRef> unique_row_slots;

    DeduplicationStats stats{};

    [[nodiscard]] uint16_t gather_index(uint32_t row, uint32_t slot) const noexcept {
        if (!valid || row >= window_rows || slot >= top_k) return (std::numeric_limits<uint16_t>::max)();
        const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(top_k) + static_cast<size_t>(slot);
        return idx < inverse_gather.size() ? inverse_gather[idx] : (std::numeric_limits<uint16_t>::max)();
    }

    [[nodiscard]] uint16_t reconstruct_expert(uint32_t row, uint32_t slot) const noexcept {
        const uint16_t g = gather_index(row, slot);
        return g < unique_experts.size() ? unique_experts[g] : (std::numeric_limits<uint16_t>::max)();
    }

    [[nodiscard]] std::span<const RowSlotRef> occurrences_for_unique(
        uint32_t unique_idx) const noexcept {
        if (unique_idx >= unique_experts.size() ||
            static_cast<size_t>(unique_idx) + 1u >= unique_offsets.size()) {
            return {};
        }
        const uint32_t begin = unique_offsets[unique_idx];
        const uint32_t end = unique_offsets[unique_idx + 1];
        if (begin > end || end > unique_row_slots.size()) {
            return {};
        }
        return std::span<const RowSlotRef>(unique_row_slots.data() + begin, end - begin);
    }
};

/// Build an exact cross-row deduplication plan for a speculative window of T rows x K slots.
///
/// `routing_expert_ids` is a row-major flat span of length `window_rows * top_k`.
/// Every ID must be in `[0, num_experts)`.
/// Uses a 256-bit bitset (`4 x uint64_t`) for O(T*K + 256) deterministic sorted extraction.
[[nodiscard]] inline CrossRowDedupPlan build_cross_row_dedup_plan(
    std::span<const uint16_t> routing_expert_ids,
    uint32_t window_rows,
    uint32_t top_k = kDefaultTopK,
    uint32_t num_experts = kDefaultNumExperts,
    uint64_t bytes_per_expert = kDefaultBytesPerExpert) {
    CrossRowDedupPlan plan{};
    plan.window_rows = window_rows;
    plan.top_k = top_k;

    if (window_rows == 0 || top_k == 0 || num_experts == 0 ||
        num_experts > kDefaultNumExperts ||
        window_rows > (std::numeric_limits<uint16_t>::max)() ||
        top_k > (std::numeric_limits<uint16_t>::max)()) {
        return plan;
    }

    const uint64_t total_entries_u64 = static_cast<uint64_t>(window_rows) * static_cast<uint64_t>(top_k);
    if (total_entries_u64 > (std::numeric_limits<uint32_t>::max)() ||
        total_entries_u64 > (std::numeric_limits<size_t>::max)()) {
        return plan;
    }
    const size_t total_entries = static_cast<size_t>(total_entries_u64);
    if (routing_expert_ids.size() != total_entries) {
        return plan;
    }
    if (bytes_per_expert > 0 && total_entries_u64 > (std::numeric_limits<uint64_t>::max)() / bytes_per_expert) {
        return plan;
    }

    // 256-bit presence bitmask and per-expert occurrence counts.
    std::array<uint64_t, 4> mask = {0, 0, 0, 0};
    std::array<uint32_t, kDefaultNumExperts> counts{};

    for (size_t i = 0; i < total_entries; ++i) {
        const uint16_t eid = routing_expert_ids[i];
        if (eid >= num_experts) {
            return plan;  // Out-of-range expert ID
        }
        mask[eid >> 6] |= (uint64_t{1} << (eid & 63U));
        ++counts[eid];
    }

    // Extract sorted unique expert IDs using bit-scan (std::countr_zero).
    std::array<uint16_t, kDefaultNumExperts> expert_to_unique{};
    expert_to_unique.fill(std::numeric_limits<uint16_t>::max());

    plan.unique_experts.reserve(std::min<size_t>(total_entries, num_experts));
    for (uint32_t word_idx = 0; word_idx < 4; ++word_idx) {
        uint64_t w = mask[word_idx];
        while (w != 0) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
            const uint16_t eid = static_cast<uint16_t>((word_idx << 6) | bit);
            const uint16_t uidx = static_cast<uint16_t>(plan.unique_experts.size());
            expert_to_unique[eid] = uidx;
            plan.unique_experts.push_back(eid);
            w &= (w - 1);
        }
    }

    const size_t num_unique = plan.unique_experts.size();

    // Build CSR offsets for occurrences per unique expert.
    plan.unique_offsets.resize(num_unique + 1, 0);
    for (size_t u = 0; u < num_unique; ++u) {
        plan.unique_offsets[u + 1] = plan.unique_offsets[u] + counts[plan.unique_experts[u]];
    }

    // Populate inverse_gather and CSR row-slot buckets in deterministic row-major order.
    plan.inverse_gather.resize(total_entries);
    plan.unique_row_slots.resize(total_entries);
    std::vector<uint32_t> write_cursor(plan.unique_offsets.begin(),
                                       plan.unique_offsets.begin() + static_cast<std::ptrdiff_t>(num_unique));

    for (uint32_t r = 0; r < window_rows; ++r) {
        for (uint32_t s = 0; s < top_k; ++s) {
            const size_t flat_idx = static_cast<size_t>(r) * top_k + s;
            const uint16_t eid = routing_expert_ids[flat_idx];
            const uint16_t uidx = expert_to_unique[eid];
            plan.inverse_gather[flat_idx] = uidx;
            plan.unique_row_slots[write_cursor[uidx]++] = RowSlotRef{
                static_cast<uint16_t>(r),
                static_cast<uint16_t>(s),
            };
        }
    }

    // Populate deduplication statistics.
    const uint32_t raw_loads = static_cast<uint32_t>(total_entries);
    const uint32_t unique_loads = static_cast<uint32_t>(num_unique);
    const uint32_t saved = raw_loads - unique_loads;

    plan.stats.window_rows = window_rows;
    plan.stats.top_k = top_k;
    plan.stats.raw_expert_loads = raw_loads;
    plan.stats.unique_expert_loads = unique_loads;
    plan.stats.loads_saved = saved;
    plan.stats.raw_bytes = static_cast<uint64_t>(raw_loads) * bytes_per_expert;
    plan.stats.unique_bytes = static_cast<uint64_t>(unique_loads) * bytes_per_expert;
    plan.stats.bytes_saved = static_cast<uint64_t>(saved) * bytes_per_expert;
    plan.stats.bandwidth_reduction_ratio =
        raw_loads > 0 ? static_cast<double>(saved) / static_cast<double>(raw_loads) : 0.0;
    plan.stats.reuse_factor =
        unique_loads > 0 ? static_cast<double>(raw_loads) / static_cast<double>(unique_loads) : 1.0;

    plan.valid = true;
    return plan;
}

/// Deterministic VRAM-hot / PCIe-cold residency map for a single MoE layer.
/// Hot experts are assigned contiguous MALL-friendly slot IDs in `[0, hot_count)`
/// ordered by descending access frequency (tie-broken by ascending expert_id).
class ExpertResidencyTable {
public:
    ExpertResidencyTable() {
        mall_slot_by_expert_.fill(kInvalidSlot);
    }

    /// Deterministically partition `num_experts` into VRAM-resident hot slots (up to
    /// `hot_slot_capacity`) and PCIe-staged cold experts based on observed activation counts.
    static ExpertResidencyTable build_deterministic(
        std::span<const uint64_t> activation_counts,
        uint32_t hot_slot_capacity) {
        ExpertResidencyTable table;
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>(activation_counts.size(), kDefaultNumExperts));
        table.num_experts_ = n;
        table.hot_capacity_ = (std::min)(hot_slot_capacity, n);

        std::vector<uint16_t> order(n);
        for (uint32_t i = 0; i < n; ++i) {
            order[i] = static_cast<uint16_t>(i);
        }

        // Strict deterministic ordering: descending activation count, tie-break ascending expert_id.
        std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
            if (activation_counts[a] != activation_counts[b]) {
                return activation_counts[a] > activation_counts[b];
            }
            return a < b;
        });

        table.hot_experts_by_mall_slot_.reserve(table.hot_capacity_);
        for (uint32_t slot = 0; slot < table.hot_capacity_; ++slot) {
            const uint16_t eid = order[slot];
            table.mall_slot_by_expert_[eid] = slot;
            table.hot_experts_by_mall_slot_.push_back(eid);
        }
        return table;
    }

    [[nodiscard]] bool is_hot(uint16_t expert_id) const noexcept {
        return expert_id < num_experts_ && mall_slot_by_expert_[expert_id] != kInvalidSlot;
    }

    [[nodiscard]] uint32_t mall_slot(uint16_t expert_id) const noexcept {
        if (expert_id >= num_experts_) {
            return kInvalidSlot;
        }
        return mall_slot_by_expert_[expert_id];
    }

    [[nodiscard]] uint32_t num_experts() const noexcept {
        return num_experts_;
    }

    [[nodiscard]] uint32_t hot_count() const noexcept {
        return static_cast<uint32_t>(hot_experts_by_mall_slot_.size());
    }

    [[nodiscard]] std::span<const uint16_t> hot_experts_ordered() const noexcept {
        return hot_experts_by_mall_slot_;
    }

private:
    uint32_t num_experts_ = 0;
    uint32_t hot_capacity_ = 0;
    std::array<uint32_t, kDefaultNumExperts> mall_slot_by_expert_{};
    std::vector<uint16_t> hot_experts_by_mall_slot_;
};

/// Identifies which compute phase overlaps with the copy-stream cold expert H2D DMA.
enum class OverlapComputePhase : uint8_t {
    kNone = 0,
    kCurrentLayerGdnQsa = 1,
    kPrecedingLayerGdnQsa = 2,
};

/// Descriptor for a single VRAM-resident hot expert scheduled for execution.
struct HotExpertDispatch {
    uint16_t expert_id = 0;
    uint16_t unique_idx = 0;
    uint32_t mall_slot_id = kInvalidSlot;
};

/// Descriptor for a single PCIe-staged cold expert scheduled for async H2D DMA.
struct ColdExpertDmaOp {
    uint16_t expert_id = 0;
    uint16_t unique_idx = 0;
    uint32_t stage_slot_idx = 0;
    uint64_t stage_byte_offset = 0;
    uint64_t byte_size = 0;
};

/// Analytical H2D overlap timing estimate for a scheduled layer.
struct DmaOverlapEstimate {
    double dma_time_us = 0.0;
    double overlap_compute_us = 0.0;
    double exposed_dma_stall_us = 0.0;
    double hidden_dma_ratio = 1.0;
};

/// Complete async DMA & hot/cold dispatch plan for one MoE layer.
struct LayerDmaSchedule {
    uint32_t layer_idx = 0;
    uint32_t ring_stage = 0;
    uint64_t ring_generation = 0;

    uint32_t compute_stream_id = 0;
    uint32_t copy_stream_id = 1;

    OverlapComputePhase overlap_phase = OverlapComputePhase::kNone;
    uint32_t overlap_source_layer = 0;

    // Synchronization events enforcing double-buffer wrap-around safety:
    //   1. copy_stream waits on `wait_consumed_event_id` (if != kInvalidEventId)
    //      before writing into `ring_stage`.
    //   2. copy_stream performs H2D transfers for `cold_dma_ops`, then records
    //      `record_ready_event_id`.
    //   3. compute_stream waits on `record_ready_event_id` before executing cold experts,
    //      then records `record_consumed_event_id` once MoE FFN completes.
    uint64_t wait_consumed_event_id = kInvalidEventId;
    uint64_t record_ready_event_id = kInvalidEventId;
    uint64_t record_consumed_event_id = kInvalidEventId;

    std::vector<HotExpertDispatch> hot_dispatches;
    std::vector<ColdExpertDmaOp> cold_dma_ops;

    uint64_t cold_transfer_bytes = 0;
    bool stage_overflow = false;
    bool wrap_around_blocked = false;
    bool valid = false;
};

/// Double-buffered 2-stage (configurable up to 4-stage) async H2D DMA ring scheduler.
/// Separates VRAM-resident hot slots from PCIe-staged cold experts, schedules cold
/// fetches on a dedicated copy stream overlapped with preceding layer GDN/QSA compute,
/// and enforces strict ring wrap-around consumption safety.
class AsyncExpertDmaPlanner {
public:
    explicit AsyncExpertDmaPlanner(MoeCrossRowDmaConfig config,
                                   uint32_t compute_stream_id = 0,
                                   uint32_t copy_stream_id = 1)
        : config_(config),
          compute_stream_id_(compute_stream_id),
          copy_stream_id_(copy_stream_id) {
        reset();
    }

    void reset() noexcept {
        next_event_id_ = 1;
        for (auto& st : stages_) {
            st = StageState{};
        }
    }

    [[nodiscard]] const MoeCrossRowDmaConfig& config() const noexcept { return config_; }

    /// Returns true if `stage_idx` is currently idle (not occupied by an unconsumed layer).
    [[nodiscard]] bool is_stage_available(uint32_t stage_idx) const noexcept {
        if (stage_idx >= config_.dma_ring_stages) {
            return false;
        }
        return !stages_[stage_idx].in_flight;
    }

    /// Marks `stage_idx` as consumed by `compute_stream` after MoE FFN finishes for `layer_idx`.
    /// Returns false if `stage_idx` is invalid, not in flight, or bound to a different layer.
    [[nodiscard]] bool mark_stage_consumed(uint32_t stage_idx, uint32_t layer_idx) noexcept {
        if (stage_idx >= config_.dma_ring_stages) {
            return false;
        }
        StageState& st = stages_[stage_idx];
        if (!st.in_flight || st.bound_layer_idx != layer_idx) {
            return false;
        }
        st.in_flight = false;
        st.last_consumed_event_id = st.active_consumed_event_id;
        return true;
    }

    /// Plan hot/cold dispatch and async H2D DMA scheduling for `layer_idx`.
    ///
    /// If the target ring stage (`layer_idx % dma_ring_stages`) is still in flight
    /// (i.e., `mark_stage_consumed` was not yet called for `layer_idx - dma_ring_stages`),
    /// returns `schedule.wrap_around_blocked = true` and `schedule.valid = false`
    /// without corrupting ring state.
    [[nodiscard]] LayerDmaSchedule plan_layer(
        uint32_t layer_idx,
        const CrossRowDedupPlan& dedup_plan,
        const ExpertResidencyTable& residency) {
        LayerDmaSchedule sched{};
        sched.layer_idx = layer_idx;
        sched.compute_stream_id = compute_stream_id_;
        sched.copy_stream_id = copy_stream_id_;

        if (!config_.is_valid() || !dedup_plan.valid || copy_stream_id_ == compute_stream_id_) {
            return sched;
        }

        const uint32_t stage_idx = layer_idx % config_.dma_ring_stages;
        sched.ring_stage = stage_idx;

        StageState& st = stages_[stage_idx];
        if (st.in_flight) {
            sched.wrap_around_blocked = true;
            sched.valid = false;
            return sched;
        }

        // Partition unique experts into VRAM-resident hot dispatches and PCIe cold DMA ops.
        sched.hot_dispatches.reserve(dedup_plan.unique_experts.size());
        sched.cold_dma_ops.reserve(dedup_plan.unique_experts.size());

        uint32_t cold_slot_cursor = 0;
        for (size_t u = 0; u < dedup_plan.unique_experts.size(); ++u) {
            const uint16_t eid = dedup_plan.unique_experts[u];
            if (eid >= residency.num_experts()) {
                sched.valid = false;
                return sched;
            }
            const uint16_t uidx = static_cast<uint16_t>(u);
            if (residency.is_hot(eid)) {
                sched.hot_dispatches.push_back(HotExpertDispatch{
                    eid,
                    uidx,
                    residency.mall_slot(eid),
                });
            } else {
                constexpr uint64_t kMaxU64 = (std::numeric_limits<uint64_t>::max)();
                if (config_.bytes_per_expert > kMaxU64 - sched.cold_transfer_bytes ||
                    (cold_slot_cursor > 0 && config_.bytes_per_expert > kMaxU64 / static_cast<uint64_t>(cold_slot_cursor))) {
                    sched.valid = false;
                    return sched;
                }
                const uint64_t offset =
                    static_cast<uint64_t>(cold_slot_cursor) * config_.bytes_per_expert;
                sched.cold_dma_ops.push_back(ColdExpertDmaOp{
                    eid,
                    uidx,
                    cold_slot_cursor,
                    offset,
                    config_.bytes_per_expert,
                });
                sched.cold_transfer_bytes += config_.bytes_per_expert;
                ++cold_slot_cursor;
            }
        }

        // MALL-friendly hot-slot ordering: sort hot dispatches by contiguous ascending mall_slot_id.
        if (config_.enable_mall_hot_ordering) {
            std::sort(sched.hot_dispatches.begin(), sched.hot_dispatches.end(),
                      [](const HotExpertDispatch& a, const HotExpertDispatch& b) {
                          if (a.mall_slot_id != b.mall_slot_id) {
                              return a.mall_slot_id < b.mall_slot_id;
                          }
                          return a.expert_id < b.expert_id;
                      });
        }

        if (sched.cold_dma_ops.size() > config_.max_cold_per_stage) {
            sched.stage_overflow = true;
            sched.valid = false;
            return sched;
        }

        // Overlap policy: prefetch cold experts on copy_stream during preceding layer's
        // GDN/QSA compute for layer_idx > 0, or current layer's GDN/QSA compute for layer 0.
        if (config_.enable_async_h2d_dma && !sched.cold_dma_ops.empty()) {
            if (layer_idx > 0) {
                sched.overlap_phase = OverlapComputePhase::kPrecedingLayerGdnQsa;
                sched.overlap_source_layer = layer_idx - 1;
            } else {
                sched.overlap_phase = OverlapComputePhase::kCurrentLayerGdnQsa;
                sched.overlap_source_layer = 0;
            }
        } else {
            sched.overlap_phase = OverlapComputePhase::kNone;
            sched.overlap_source_layer = layer_idx;
        }

        // Assign ring synchronization events and commit stage state.
        sched.wait_consumed_event_id = st.last_consumed_event_id;
        sched.record_ready_event_id = next_event_id_++;
        sched.record_consumed_event_id = next_event_id_++;

        st.generation += 1;
        st.in_flight = true;
        st.bound_layer_idx = layer_idx;
        st.active_ready_event_id = sched.record_ready_event_id;
        st.active_consumed_event_id = sched.record_consumed_event_id;

        sched.ring_generation = st.generation;
        sched.valid = true;
        return sched;
    }

    /// Estimate exposed vs hidden H2D DMA stall time given the available GDN/QSA compute window.
    [[nodiscard]] DmaOverlapEstimate estimate_overlap(
        const LayerDmaSchedule& schedule,
        double overlap_compute_us) const noexcept {
        DmaOverlapEstimate est{};
        est.overlap_compute_us = (std::isfinite(overlap_compute_us) && overlap_compute_us > 0.0)
            ? overlap_compute_us : 0.0;
        const double denom = config_.pcie_h2d_gbps * 1000.0;
        if (schedule.cold_transfer_bytes == 0 || !std::isfinite(denom) || denom <= 0.0) {
            est.dma_time_us = 0.0;
            est.exposed_dma_stall_us = 0.0;
            est.hidden_dma_ratio = 1.0;
            return est;
        }
        // bytes / (GB/s * 1e9 B/s) * 1e6 us/s = bytes / (GB/s * 1e3)
        est.dma_time_us = static_cast<double>(schedule.cold_transfer_bytes) / denom;
        if (!std::isfinite(est.dma_time_us)) {
            est.dma_time_us = 0.0;
            est.exposed_dma_stall_us = 0.0;
            est.hidden_dma_ratio = 0.0;
            return est;
        }

        if (!config_.enable_async_h2d_dma ||
            schedule.overlap_phase == OverlapComputePhase::kNone) {
            est.exposed_dma_stall_us = est.dma_time_us;
            est.hidden_dma_ratio = 0.0;
            return est;
        }

        est.exposed_dma_stall_us = (std::max)(0.0, est.dma_time_us - est.overlap_compute_us);
        const double hidden = est.dma_time_us - est.exposed_dma_stall_us;
        est.hidden_dma_ratio = est.dma_time_us > 0.0 ? (hidden / est.dma_time_us) : 1.0;
        return est;
    }

private:
    struct StageState {
        bool in_flight = false;
        uint32_t bound_layer_idx = 0;
        uint64_t generation = 0;
        uint64_t active_ready_event_id = kInvalidEventId;
        uint64_t active_consumed_event_id = kInvalidEventId;
        uint64_t last_consumed_event_id = kInvalidEventId;
    };

    MoeCrossRowDmaConfig config_{};
    uint32_t compute_stream_id_ = 0;
    uint32_t copy_stream_id_ = 1;
    uint64_t next_event_id_ = 1;
    std::array<StageState, kMaxRingStages> stages_{};
};

}  // namespace strata::core::r20
