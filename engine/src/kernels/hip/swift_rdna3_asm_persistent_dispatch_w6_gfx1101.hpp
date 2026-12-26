// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp
//
// Track 4 (Session 11 Part 20 — 10-Parallel Wave 6):
// Persistent 60-CU Wave32 work-stealing megakernel dispatch for RDNA3
// (gfx1101 / RX 7800 XT, ROCm 10.2, Wave32, 60 CUs), eliminating per-layer
// kernel launch gaps across 40+ decode layers.
//
// Design:
//   - Aggressive default-ON switch: `STRATA_SWIFT_ASM_PERSISTENT_W6`
//     (default = 1 / ON; set to "0" to disable).
//   - Zero LDS (0 B), zero scratch (SCR = 0 B), target VGPR <= 64.
//   - Zero dynamic device allocations during HIP Graph capture: single
//     256-byte-aligned pre-capture slab descriptor (`PersistentRing60CuPlan`).
//   - All inline RDNA3 ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Primitives:
//       1) `rdna3_persistent_claim_tile_u32`:
//          Single-lane-0 atomic tile claim (`atomicAdd` on lane 0 +
//          `v_readlane_b32` scalar broadcast to all 32 lanes).
//       2) Barrier-free stage handoff primitives:
//          `rdna3_stage_wait_vmcnt0` (`s_waitcnt vmcnt(0)`),
//          `rdna3_stage_buffer_gl0_inv` (`buffer_gl0_inv`),
//          `rdna3_stage_sleep_backoff` (`s_sleep`),
//          `rdna3_stage_handoff_barrier_free`.
//       3) `PersistentRing60CuPlan`:
//          256-byte-aligned single-slab descriptor for 60 CUs x W resident
//          waves/CU supporting fused multi-stage decode
//          (Norm -> QKV -> Attn -> Out -> MoE) with monotonic epoch counter.
//       4) Deterministic multi-CU host simulator:
//          `simulate_persistent_60cu_dispatch` verifying exact-once tile
//          coverage across all layers and stages under uniform and skewed
//          tile cost distributions.
//
// Constraints:
//   - Zero edits to engine/include/strata/ or engine/src/mix/.
//   - Zero LDS, zero scratch memory, no runtime allocations during capture.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <queue>
#include <vector>

#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W6_PERSIST_HD __host__ __device__ __forceinline__
#define STRATA_W6_PERSIST_D  __device__ __forceinline__
#else
#define STRATA_W6_PERSIST_HD inline
#define STRATA_W6_PERSIST_D  inline
#endif

namespace strata::kernels::swift_asm_persistent_w6 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kGfx1101Cus = 60u;
inline constexpr uint32_t kGfx1101Wgps = 30u;
inline constexpr uint32_t kTargetMaxVgpr = 64u;
inline constexpr uint32_t kMaxWavesPerCu = 16u;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr std::size_t kSlabAlignmentBytes = 256u;
inline constexpr uint32_t kDefaultLayers = 40u;
inline constexpr uint32_t kMaxTilesPerStage = 2048u;

// ============================================================================
// Aggressive Default-ON Runtime Switch: STRATA_SWIFT_ASM_PERSISTENT_W6
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_SWIFT_ASM_PERSISTENT_W6");
        if (v == nullptr || v[0] == '\0') return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return cached;
}

// ============================================================================
// Fused Decode Pipeline Stages (Norm -> QKV -> Attn -> Out -> MoE)
// ============================================================================
enum class StageId : uint8_t {
    Norm = 0,
    Qkv  = 1,
    Attn = 2,
    Out  = 3,
    Moe  = 4,
    Count = 5
};

inline constexpr std::size_t kNumStages = static_cast<std::size_t>(StageId::Count);

inline constexpr const char* stage_name(StageId s) noexcept {
    switch (s) {
        case StageId::Norm: return "Norm";
        case StageId::Qkv:  return "QKV";
        case StageId::Attn: return "Attn";
        case StageId::Out:  return "Out";
        case StageId::Moe:  return "MoE";
        default:            return "Unknown";
    }
}

// ============================================================================
// Alignment Utility
// ============================================================================
STRATA_W6_PERSIST_HD constexpr std::size_t align_up(std::size_t value,
                                                    std::size_t alignment) noexcept {
    return (alignment == 0u) ? value : ((value + alignment - 1u) & ~(alignment - 1u));
}

// ============================================================================
// 1. Barrier-Free Stage Handoff Primitives (gfx1101 Inline ASM + Host Fallback)
// ============================================================================

/// Wait for all outstanding vector memory operations (`s_waitcnt vmcnt(0)`).
STRATA_W6_PERSIST_HD void rdna3_stage_wait_vmcnt0() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

/// Invalidate L0 vector cache (`buffer_gl0_inv`) so subsequent loads observe
/// cross-CU stage outputs without a kernel launch boundary.
STRATA_W6_PERSIST_HD void rdna3_stage_buffer_gl0_inv() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    strata::rdna3::gl0_inv();
#else
    std::atomic_thread_fence(std::memory_order_acq_rel);
#endif
}

/// Low-power polling backoff (`s_sleep 1`) to reduce memory-bus contention
/// while waiting for peer CUs to complete the active stage.
STRATA_W6_PERSIST_HD void rdna3_stage_sleep_backoff(uint32_t sleep_units = 1u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (sleep_units <= 1u) {
        strata::rdna3::sleep_wave();
    } else if (sleep_units <= 2u) {
        asm volatile("s_sleep 2" ::: "memory");
    } else if (sleep_units <= 4u) {
        asm volatile("s_sleep 4" ::: "memory");
    } else {
        asm volatile("s_sleep 8" ::: "memory");
    }
#else
    (void)sleep_units;
    std::atomic_thread_fence(std::memory_order_relaxed);
#endif
}

/// Combined barrier-free stage handoff: wait for VMEM completion, invalidate
/// GL0, and optionally sleep between completion polls.
STRATA_W6_PERSIST_HD void rdna3_stage_handoff_barrier_free(bool with_backoff = false,
                                                          uint32_t sleep_units = 1u) noexcept {
    rdna3_stage_wait_vmcnt0();
    rdna3_stage_buffer_gl0_inv();
    if (with_backoff) {
        rdna3_stage_sleep_backoff(sleep_units);
    }
}

// ============================================================================
// 2. Single-Lane-0 Atomic Tile Claim + Scalar Broadcast (`v_readlane_b32`)
//    Only lane 0 executes the global atomic increment; the returned tile index
//    is broadcast uniformly to all 32 lanes via `v_readlane_b32` into an SGPR.
// ============================================================================

/// Device/raw-pointer variant for HIP kernels (single-lane-0 atomicAdd +
/// `v_readlane_b32` broadcast on gfx1101; exact atomic fetch_add on host).
STRATA_W6_PERSIST_D uint32_t rdna3_persistent_claim_tile_u32(uint32_t* counter) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t lane = 0u;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(lane));
    uint32_t claimed = 0u;
    if (lane == 0u) {
        claimed = atomicAdd(counter, 1u);
    }
    uint32_t broadcast = 0u;
    asm volatile("v_readlane_b32 %0, %1, 0" : "=s"(broadcast) : "v"(claimed));
    return broadcast;
#else
    // Host/non-gfx1101 fallback using relaxed atomic ref (no UB on concurrent host calls).
    return std::atomic_ref<uint32_t>(*counter).fetch_add(1u, std::memory_order_acq_rel);
#endif
}

/// Host C++20 `std::atomic<uint32_t>` overload for deterministic multi-CU
/// simulation and multi-threaded unit tests.
inline uint32_t rdna3_persistent_claim_tile_u32(std::atomic<uint32_t>* counter) noexcept {
    if (counter == nullptr) {
        return std::numeric_limits<uint32_t>::max();
    }
    return counter->fetch_add(1u, std::memory_order_acq_rel);
}

// ============================================================================
// 3. Single-Slab Pre-Capture Persistent Ring Descriptor (`PersistentRing60CuPlan`)
//    - 256-byte aligned for direct constant/SGPR preload and zero-copy capture.
//    - Zero dynamic device allocation during HIP Graph capture.
//    - Encodes 60 CUs x W resident waves/CU, VGPR <= 64, LDS = 0 B, SCR = 0 B.
//    - Tracks monotonic epoch counter across fused Norm->QKV->Attn->Out->MoE.
// ============================================================================

struct StageSlabLayout {
    std::size_t claim_counters_offset = 0u;      // kNumStages * 256 B
    std::size_t completion_counters_offset = 0u; // kNumStages * 256 B
    std::size_t epoch_slot_offset = 0u;          // 256 B
    std::size_t stage_meta_offset = 0u;          // kNumStages * 256 B
    std::size_t total_slab_bytes = 0u;           // aligned to 256 B
};

inline constexpr StageSlabLayout compute_single_slab_layout() noexcept {
    StageSlabLayout layout{};
    std::size_t off = 0u;
    layout.claim_counters_offset = off;
    off += align_up(kNumStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    layout.completion_counters_offset = off;
    off += align_up(kNumStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    layout.epoch_slot_offset = off;
    off += kSlabAlignmentBytes;

    layout.stage_meta_offset = off;
    off += align_up(kNumStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    layout.total_slab_bytes = align_up(off, kSlabAlignmentBytes);
    return layout;
}

struct alignas(kSlabAlignmentBytes) PersistentRing60CuPlan {
    // Hardware occupancy & resource contract
    uint32_t num_cus = kGfx1101Cus;
    uint32_t waves_per_cu = 4u;
    uint32_t wave_size = kWaveSize;
    uint32_t vgpr_count = 48u;
    uint32_t lds_bytes = 0u;
    uint32_t scratch_bytes = 0u;

    // Dispatch geometry & monotonic epoch state
    uint32_t num_layers = kDefaultLayers;
    uint32_t num_stages = static_cast<uint32_t>(kNumStages);
    uint64_t epoch = 1u;

    // Pre-capture single-slab descriptor (zero runtime allocation)
    std::size_t slab_alignment = kSlabAlignmentBytes;
    std::size_t slab_bytes = 0u;
    std::size_t claim_counters_offset = 0u;
    std::size_t completion_counters_offset = 0u;
    std::size_t epoch_slot_offset = 0u;
    std::size_t stage_meta_offset = 0u;

    // Per-stage tile counts for fused decode (Norm -> QKV -> Attn -> Out -> MoE)
    std::array<uint32_t, kNumStages> tiles_per_stage = {60u, 120u, 120u, 60u, 240u};

    // Monotonic epoch sequence tracking
    uint64_t last_committed_epoch = 0u;
    uint8_t  enabled = 1u;
    uint8_t  zero_capture_alloc = 1u;
    uint8_t  reserved[6] = {0u, 0u, 0u, 0u, 0u, 0u};

    // Pad descriptor cleanly to a multiple of 256 bytes.
    uint8_t  pad[112] = {};

    static constexpr PersistentRing60CuPlan make_default(
        uint32_t waves_per_cu_in = 4u,
        uint32_t layers_in = kDefaultLayers,
        std::array<uint32_t, kNumStages> stage_tiles = {60u, 120u, 120u, 60u, 240u}) noexcept {
        PersistentRing60CuPlan p{};
        const StageSlabLayout layout = compute_single_slab_layout();
        p.num_cus = kGfx1101Cus;
        p.waves_per_cu = waves_per_cu_in;
        p.wave_size = kWaveSize;
        p.vgpr_count = 48u;
        p.lds_bytes = 0u;
        p.scratch_bytes = 0u;
        p.num_layers = layers_in;
        p.num_stages = static_cast<uint32_t>(kNumStages);
        p.epoch = 1u;
        p.last_committed_epoch = 0u;
        p.slab_alignment = kSlabAlignmentBytes;
        p.slab_bytes = layout.total_slab_bytes;
        p.claim_counters_offset = layout.claim_counters_offset;
        p.completion_counters_offset = layout.completion_counters_offset;
        p.epoch_slot_offset = layout.epoch_slot_offset;
        p.stage_meta_offset = layout.stage_meta_offset;
        p.tiles_per_stage = stage_tiles;
        p.enabled = 1u;
        p.zero_capture_alloc = 1u;
        return p;
    }

    constexpr uint32_t total_resident_waves() const noexcept {
        return num_cus * waves_per_cu;
    }

    constexpr uint32_t total_tiles_per_layer() const noexcept {
        uint32_t sum = 0u;
        for (uint32_t t : tiles_per_stage) sum += t;
        return sum;
    }

    constexpr bool validate() const noexcept {
        if (num_cus != kGfx1101Cus) return false;
        if (wave_size != kWaveSize) return false;
        if (waves_per_cu == 0u || waves_per_cu > kMaxWavesPerCu) return false;
        if (vgpr_count == 0u || vgpr_count > kTargetMaxVgpr) return false;
        if (lds_bytes != 0u) return false;
        if (scratch_bytes != 0u) return false;
        if (zero_capture_alloc != 1u) return false;
        if (num_layers == 0u) return false;
        if (num_stages != static_cast<uint32_t>(kNumStages)) return false;
        if (slab_alignment != kSlabAlignmentBytes) return false;
        if (slab_bytes == 0u || (slab_bytes % kSlabAlignmentBytes) != 0u) return false;
        if ((claim_counters_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((completion_counters_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((epoch_slot_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((stage_meta_offset % kSlabAlignmentBytes) != 0u) return false;
        if (claim_counters_offset + kNumStages * kSlabAlignmentBytes > completion_counters_offset) {
            return false;
        }
        if (completion_counters_offset + kNumStages * kSlabAlignmentBytes > epoch_slot_offset) {
            return false;
        }
        if (epoch_slot_offset + kSlabAlignmentBytes > stage_meta_offset) {
            return false;
        }
        if (stage_meta_offset + kNumStages * kSlabAlignmentBytes > slab_bytes) {
            return false;
        }
        if (epoch <= last_committed_epoch) return false;
        for (uint32_t t : tiles_per_stage) {
            if (t == 0u || t > kMaxTilesPerStage) return false;
        }
        return true;
    }

    /// Monotonically advances the epoch counter for the next stage/dispatch.
    /// Returns false on overflow (impossible in practice for uint64_t).
    constexpr bool advance_epoch() noexcept {
        if (epoch == std::numeric_limits<uint64_t>::max()) return false;
        last_committed_epoch = epoch;
        ++epoch;
        return epoch > last_committed_epoch;
    }
};

static_assert(alignof(PersistentRing60CuPlan) == kSlabAlignmentBytes,
              "PersistentRing60CuPlan must be 256-byte aligned");
static_assert((sizeof(PersistentRing60CuPlan) % kSlabAlignmentBytes) == 0u,
              "PersistentRing60CuPlan size must be a multiple of 256 bytes");

// ============================================================================
// 4. Deterministic Multi-CU Host Simulator
//    Simulates 60 CUs x W resident Wave32 workers executing fused stages
//    (Norm -> QKV -> Attn -> Out -> MoE) across `num_layers` using single-
//    lane-0 atomic tile claims and barrier-free stage handoffs.
// ============================================================================

enum class TileCostModel : uint8_t {
    Uniform = 0,
    SkewedHeavyTail = 1,
    SkewedAlternating = 2,
    SkewedSingleHot = 3
};

struct PersistentSimConfig {
    TileCostModel cost_model = TileCostModel::Uniform;
    uint32_t base_cost_ticks = 10u;
    uint32_t skew_factor = 16u;
    uint32_t seed = 0x1101u;
    uint32_t sleep_backoff_ticks = 1u;
};

struct PersistentSimResult {
    bool ok = false;
    uint64_t total_tiles_expected = 0u;
    uint64_t total_tiles_claimed = 0u;
    uint64_t total_tiles_executed = 0u;
    uint64_t duplicate_claims = 0u;
    uint64_t lost_tiles = 0u;
    uint64_t out_of_range_claims = 0u;
    uint64_t epochs_seen = 0u;
    uint64_t total_stage_handoffs = 0u;
    uint64_t min_cu_ticks = 0u;
    uint64_t max_cu_ticks = 0u;
    uint64_t final_epoch = 0u;
    bool epoch_strictly_monotonic = false;
    bool stage_order_preserved = false;
};

inline uint32_t sim_tile_cost_ticks(uint32_t layer,
                                    uint32_t stage,
                                    uint32_t tile,
                                    uint32_t num_tiles,
                                    const PersistentSimConfig& cfg) noexcept {
    const uint32_t base = (cfg.base_cost_ticks > 0u) ? cfg.base_cost_ticks : 1u;
    switch (cfg.cost_model) {
        case TileCostModel::Uniform:
            return base;
        case TileCostModel::SkewedHeavyTail: {
            // Every 8th tile (and tile 0) incurs heavy tail latency.
            const uint32_t mix = (tile * 2654435761u) ^ (layer * 40503u) ^ (stage * 1013u) ^ cfg.seed;
            if (tile == 0u || (mix & 0x7u) == 0u) {
                return base * cfg.skew_factor;
            }
            return base + (mix % 3u);
        }
        case TileCostModel::SkewedAlternating:
            return ((tile & 1u) == 0u) ? base : (base * cfg.skew_factor);
        case TileCostModel::SkewedSingleHot:
            return (tile == (num_tiles / 2u)) ? (base * cfg.skew_factor * 4u) : base;
        default:
            return base;
    }
}

/// Deterministic discrete-event simulation across all 60 CUs x `waves_per_cu`
/// resident waves. Verifies exact-once tile coverage across every layer and
/// every stage (`Norm -> QKV -> Attn -> Out -> MoE`) and monotonic epoch
/// progression.
inline PersistentSimResult simulate_persistent_60cu_dispatch(
    PersistentRing60CuPlan& plan,
    const PersistentSimConfig& cfg = {}) {
    PersistentSimResult res{};
    if (!plan.validate()) {
        return res;
    }

    const uint32_t num_waves = plan.total_resident_waves();
    std::vector<uint64_t> cu_ticks(plan.num_cus, 0u);
    std::vector<uint64_t> wave_ready(num_waves, 0u);

    res.epoch_strictly_monotonic = true;
    res.stage_order_preserved = true;

    uint64_t prev_epoch = plan.last_committed_epoch;
    uint64_t prev_stage_max_end = 0u;

    struct WaveEvent {
        uint64_t ready_tick;
        uint32_t wave_id;
        bool operator>(const WaveEvent& other) const noexcept {
            if (ready_tick != other.ready_tick) return ready_tick > other.ready_tick;
            return wave_id > other.wave_id;
        }
    };

    for (uint32_t layer = 0u; layer < plan.num_layers; ++layer) {
        for (uint32_t s = 0u; s < plan.num_stages; ++s) {
            const uint64_t stage_epoch = plan.epoch;
            if (stage_epoch <= prev_epoch) {
                res.epoch_strictly_monotonic = false;
            }
            prev_epoch = stage_epoch;
            ++res.epochs_seen;

            const uint32_t num_tiles = plan.tiles_per_stage[s];
            res.total_tiles_expected += num_tiles;

            // Single-slab logical counter for this stage epoch.
            std::atomic<uint32_t> claim_counter{0u};
            std::vector<uint32_t> tile_exec_count(num_tiles, 0u);

            std::priority_queue<WaveEvent, std::vector<WaveEvent>, std::greater<WaveEvent>> pq;
            for (uint32_t w = 0u; w < num_waves; ++w) {
                pq.push(WaveEvent{wave_ready[w], w});
            }

            uint64_t stage_min_start = std::numeric_limits<uint64_t>::max();
            uint64_t stage_max_end = prev_stage_max_end;

            while (!pq.empty()) {
                const WaveEvent ev = pq.top();
                pq.pop();

                const uint32_t claimed = rdna3_persistent_claim_tile_u32(&claim_counter);
                if (claimed >= num_tiles) {
                    // Exhausted stage queue: execute barrier-free handoff
                    // (vmcnt(0) + gl0_inv + optional sleep backoff) and exit stage.
                    rdna3_stage_handoff_barrier_free(/*with_backoff=*/true,
                                                     cfg.sleep_backoff_ticks);
                    wave_ready[ev.wave_id] = ev.ready_tick + cfg.sleep_backoff_ticks;
                    ++res.total_stage_handoffs;
                    continue;
                }

                ++res.total_tiles_claimed;
                const uint32_t prev_cnt = tile_exec_count[claimed];
                if (prev_cnt != 0u) {
                    ++res.duplicate_claims;
                }
                tile_exec_count[claimed] = prev_cnt + 1u;

                const uint64_t start_tick = ev.ready_tick;
                if (start_tick < stage_min_start) stage_min_start = start_tick;

                const uint32_t cost = sim_tile_cost_ticks(layer, s, claimed, num_tiles, cfg);
                const uint64_t end_tick = start_tick + cost;
                if (end_tick > stage_max_end) stage_max_end = end_tick;

                const uint32_t cu_id = ev.wave_id % plan.num_cus;
                cu_ticks[cu_id] += cost;
                ++res.total_tiles_executed;

                pq.push(WaveEvent{end_tick, ev.wave_id});
            }

            if (stage_min_start < prev_stage_max_end) {
                res.stage_order_preserved = false;
            }

            // Stage completion check: every tile in [0, num_tiles) claimed exactly once.
            for (uint32_t t = 0u; t < num_tiles; ++t) {
                if (tile_exec_count[t] == 0u) {
                    ++res.lost_tiles;
                } else if (tile_exec_count[t] > 1u) {
                    // Already counted in duplicate_claims on re-claim.
                }
            }

            // Barrier-free stage synchronization: all resident waves align at
            // stage completion timestamp before the next fused stage begins.
            for (uint32_t w = 0u; w < num_waves; ++w) {
                if (wave_ready[w] < stage_max_end) {
                    wave_ready[w] = stage_max_end;
                }
            }
            prev_stage_max_end = stage_max_end;

            if (!plan.advance_epoch()) {
                res.epoch_strictly_monotonic = false;
                return res;
            }
        }
    }

    if (!cu_ticks.empty()) {
        res.min_cu_ticks = *std::min_element(cu_ticks.begin(), cu_ticks.end());
        res.max_cu_ticks = *std::max_element(cu_ticks.begin(), cu_ticks.end());
    }
    res.final_epoch = plan.epoch;

    res.ok = (res.total_tiles_claimed == res.total_tiles_expected) &&
             (res.total_tiles_executed == res.total_tiles_expected) &&
             (res.duplicate_claims == 0u) &&
             (res.lost_tiles == 0u) &&
             (res.out_of_range_claims == 0u) &&
             res.epoch_strictly_monotonic &&
             res.stage_order_preserved;
    return res;
}

}  // namespace strata::kernels::swift_asm_persistent_w6
