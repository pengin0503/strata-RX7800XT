// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/glimmer/hip/glimmer_rdna3_asm_e2e_megagraph_w7_gfx1101.hpp
//
// Track 7 (Wave 7 / Session 11 Part 21):
// Muse Glimmer 1.5-30B E2E Zero-Bubble Mega-Graph RDNA3 ASM Scheduler &
// `buffer_gl0_inv` / `s_sleep` Cross-Layer Barrier for RX 7800 XT (gfx1101).
//
// Architecture & Contracts:
//   - Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs, ROCm 10.2).
//   - Default-ON env flag: `STRATA_GLIMMER_ASM_MEGAGRAPH_W7`
//       * unset / empty / anything != "0" -> enabled (default = 1 / ON).
//       * "0" -> disabled (kill-switch).
//   - Zero-bubble 60-CU persistent E2E mega-graph covering:
//       * Verify stage (54.53 ms baseline, 52 layers: 39 SWA + 13 Global)
//       * Draft  stage ( 7.67 ms baseline, DFlash-2 draft)
//       * Ctx    stage ( 0.92 ms baseline, context / KV slot commit)
//   - Resource budget: VGPR <= 64, LDS = 0 B, SCR = 0 B, zero hipMalloc during
//     HIP Graph capture (single 256-byte-aligned pre-capture slab descriptor).
//   - All device inline ASM strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - Primitives:
//       * `rdna3_w7_claim_tile_u32` (lane-0 atomicAdd + `v_readlane_b32`)
//       * `rdna3_w7_wait_vmcnt0` (`s_waitcnt vmcnt(0)`)
//       * `rdna3_w7_buffer_gl0_inv` (`buffer_gl0_inv`)
//       * `rdna3_w7_sleep_backoff` (`s_sleep` 1 -> 2 -> 4 -> 8 backoff)
//       * `rdna3_w7_s_barrier` (`s_barrier`)
//       * `rdna3_w7_cross_layer_barrier`
//   - Deterministic host-side graph-node + 60-CU work-stealing ring simulator
//     verifying exact-once tile coverage across verify + draft + ctx stages
//     for both LoRA-fused and 0-LoRA paths.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <queue>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W7_MG_HD __host__ __device__ __forceinline__
#define STRATA_W7_MG_D  __device__ __forceinline__
#else
#define STRATA_W7_MG_HD inline
#define STRATA_W7_MG_D  inline
#endif

namespace strata::glimmer::megagraph_w7 {

// ============================================================================
// Hardware & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr uint32_t kGfx1101Cus = 60u;
inline constexpr uint32_t kGfx1101Wgps = 30u;
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kMaxWavesPerCu = 16u;
inline constexpr uint32_t kDefaultWavesPerCu = 4u;
inline constexpr uint32_t kTargetMaxVgpr = 64u;
inline constexpr uint32_t kDefaultVgprCount = 48u;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr std::size_t kSlabAlignmentBytes = 256u;
inline constexpr uint32_t kMaxTilesPerNode = 4096u;

// Muse Glimmer 1.5-30B topology constants
inline constexpr uint32_t kVerifyLayers = 52u;
inline constexpr uint32_t kVerifySwaLayers = 39u;
inline constexpr uint32_t kVerifyGlobalLayers = 13u;
inline constexpr uint32_t kDraftLayers = 8u;
inline constexpr uint32_t kCtxNodes = 1u;

static_assert(kVerifySwaLayers + kVerifyGlobalLayers == kVerifyLayers,
              "Glimmer verify layers must partition into 39 SWA + 13 Global");

// E2E measured stage latency baselines (milliseconds)
inline constexpr double kBaselineVerifyMs = 54.53;
inline constexpr double kBaselineDraftMs = 7.67;
inline constexpr double kBaselineCtxMs = 0.92;
inline constexpr double kBaselineTotalMs =
    kBaselineVerifyMs + kBaselineDraftMs + kBaselineCtxMs;  // 63.12 ms

// Exponential backoff ladder for `s_sleep` polling (1 -> 2 -> 4 -> 8)
inline constexpr std::array<uint32_t, 4> kSleepBackoffLadder = {1u, 2u, 4u, 8u};

// ============================================================================
// Default-ON Runtime Kill-Switch: STRATA_GLIMMER_ASM_MEGAGRAPH_W7
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Stage & LoRA Execution Path Definitions
// ============================================================================
enum class MegaStage : uint8_t {
    Verify = 0,
    Draft  = 1,
    Ctx    = 2,
    Count  = 3
};

inline constexpr std::size_t kNumMegaStages = static_cast<std::size_t>(MegaStage::Count);

inline constexpr const char* stage_name(MegaStage s) noexcept {
    switch (s) {
        case MegaStage::Verify: return "Verify";
        case MegaStage::Draft:  return "Draft";
        case MegaStage::Ctx:    return "Ctx";
        default:                return "Unknown";
    }
}

inline constexpr double stage_baseline_ms(MegaStage s) noexcept {
    switch (s) {
        case MegaStage::Verify: return kBaselineVerifyMs;
        case MegaStage::Draft:  return kBaselineDraftMs;
        case MegaStage::Ctx:    return kBaselineCtxMs;
        default:                return 0.0;
    }
}

enum class LoraPath : uint8_t {
    ZeroLora = 0,
    Fused    = 1
};

inline constexpr const char* lora_path_name(LoraPath p) noexcept {
    switch (p) {
        case LoraPath::ZeroLora: return "0-LoRA";
        case LoraPath::Fused:    return "LoRA-fused";
        default:                 return "Unknown";
    }
}

// ============================================================================
// Utility Helpers
// ============================================================================
STRATA_W7_MG_HD constexpr std::size_t align_up(std::size_t value,
                                               std::size_t alignment) noexcept {
    return (alignment == 0u) ? value : ((value + alignment - 1u) & ~(alignment - 1u));
}

STRATA_W7_MG_HD constexpr uint32_t next_sleep_backoff(uint32_t current_units) noexcept {
    if (current_units < 1u) return 1u;
    if (current_units == 1u) return 2u;
    if (current_units <= 2u) return 4u;
    return 8u;
}

// ============================================================================
// 1. RDNA3 gfx1101 Inline ASM Primitives + Exact C++20 Host Fallback
// ============================================================================

/// Wait for all outstanding vector memory transactions (`s_waitcnt vmcnt(0)`).
STRATA_W7_MG_D void rdna3_w7_wait_vmcnt0() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

/// Invalidate L0 vector cache (`buffer_gl0_inv`) for cross-layer visibility
/// across all 60 CUs without tearing down the persistent mega-graph.
STRATA_W7_MG_D void rdna3_w7_buffer_gl0_inv() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("buffer_gl0_inv" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_acq_rel);
#endif
}

/// Exponential backoff sleep (`s_sleep` 1 -> 2 -> 4 -> 8) to cut memory
/// controller contention while polling the cross-layer completion ring.
STRATA_W7_MG_D void rdna3_w7_sleep_backoff(uint32_t sleep_units = 1u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (sleep_units <= 1u) {
        asm volatile("s_sleep 1" ::: "memory");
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

/// Workgroup-level RDNA3 barrier (`s_barrier`).
STRATA_W7_MG_D void rdna3_w7_s_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("s_barrier" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

/// Full cross-layer barrier combining:
///   1) `s_waitcnt vmcnt(0)`
///   2) `buffer_gl0_inv`
///   3) optional `s_sleep` backoff (1 -> 2 -> 4 -> 8)
///   4) `s_barrier`
STRATA_W7_MG_D void rdna3_w7_cross_layer_barrier(bool with_backoff = false,
                                                 uint32_t sleep_units = 1u) noexcept {
    rdna3_w7_wait_vmcnt0();
    rdna3_w7_buffer_gl0_inv();
    if (with_backoff) {
        rdna3_w7_sleep_backoff(sleep_units);
    }
    rdna3_w7_s_barrier();
}

/// Single-lane-0 atomic tile claim with `v_readlane_b32` scalar broadcast to
/// all 32 lanes in a Wave32.
STRATA_W7_MG_D uint32_t rdna3_w7_claim_tile_u32(uint32_t* counter) noexcept {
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
    return std::atomic_ref<uint32_t>(*counter).fetch_add(1u, std::memory_order_acq_rel);
#endif
}

/// Host `std::atomic<uint32_t>` overload for deterministic simulator and tests.
inline uint32_t rdna3_w7_claim_tile_u32(std::atomic<uint32_t>* counter) noexcept {
    if (counter == nullptr) {
        return std::numeric_limits<uint32_t>::max();
    }
    return counter->fetch_add(1u, std::memory_order_acq_rel);
}

// ============================================================================
// 2. Single-Slab Pre-Capture Mega-Graph Descriptor (`GlimmerMegaGraph60CuPlan`)
//    - 256-byte aligned.
//    - Zero hipMalloc during graph capture.
//    - VGPR <= 64, LDS = 0 B, SCR = 0 B.
// ============================================================================

struct MegaGraphSlabLayout {
    std::size_t claim_counters_offset = 0u;       // kNumMegaStages * 256 B
    std::size_t completion_counters_offset = 0u;  // kNumMegaStages * 256 B
    std::size_t epoch_slot_offset = 0u;           // 256 B
    std::size_t node_table_offset = 0u;           // kNumMegaStages * 256 B
    std::size_t barrier_ring_offset = 0u;         // 256 B
    std::size_t total_slab_bytes = 0u;            // 256 B aligned
};

inline constexpr MegaGraphSlabLayout compute_megagraph_slab_layout() noexcept {
    MegaGraphSlabLayout l{};
    std::size_t off = 0u;
    l.claim_counters_offset = off;
    off += align_up(kNumMegaStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    l.completion_counters_offset = off;
    off += align_up(kNumMegaStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    l.epoch_slot_offset = off;
    off += kSlabAlignmentBytes;

    l.node_table_offset = off;
    off += align_up(kNumMegaStages * kSlabAlignmentBytes, kSlabAlignmentBytes);

    l.barrier_ring_offset = off;
    off += kSlabAlignmentBytes;

    l.total_slab_bytes = align_up(off, kSlabAlignmentBytes);
    return l;
}

struct alignas(64) MegaGraphNodeDesc {
    uint32_t node_id = 0u;
    uint32_t layer_idx = 0u;
    MegaStage stage = MegaStage::Verify;
    uint8_t is_global_attn = 0u;
    LoraPath lora_path = LoraPath::ZeroLora;
    uint8_t requires_cross_layer_barrier = 1u;
    uint32_t base_tiles = 0u;
    uint32_t lora_extra_tiles = 0u;
    uint32_t total_tiles = 0u;
    double est_stage_ms = 0.0;
    uint32_t reserved[8] = {};
};
static_assert(sizeof(MegaGraphNodeDesc) == 64u);
static_assert(alignof(MegaGraphNodeDesc) == 64u);

struct alignas(kSlabAlignmentBytes) GlimmerMegaGraph60CuPlan {
    // Hardware occupancy & resource contract
    uint32_t num_cus = kGfx1101Cus;
    uint32_t wave_size = kWaveSize;
    uint32_t waves_per_cu = kDefaultWavesPerCu;
    uint32_t vgpr_count = kDefaultVgprCount;
    uint32_t lds_bytes = 0u;
    uint32_t scratch_bytes = 0u;

    // E2E mega-graph stage node counts & latency budget
    uint32_t verify_layers = kVerifyLayers;
    uint32_t draft_layers = kDraftLayers;
    uint32_t ctx_nodes = kCtxNodes;
    uint32_t num_stages = static_cast<uint32_t>(kNumMegaStages);

    // Base tiles per node for {Verify, Draft, Ctx}
    std::array<uint32_t, kNumMegaStages> base_tiles_per_node = {120u, 90u, 60u};
    // Extra LoRA adapter tiles per node when `lora_path == LoraPath::Fused`
    std::array<uint32_t, kNumMegaStages> lora_tiles_per_node = {24u, 12u, 0u};

    // Baseline stage times (ms)
    double verify_baseline_ms = kBaselineVerifyMs;
    double draft_baseline_ms = kBaselineDraftMs;
    double ctx_baseline_ms = kBaselineCtxMs;

    // Single-slab pre-capture layout (zero runtime hipMalloc during capture)
    std::size_t slab_alignment = kSlabAlignmentBytes;
    std::size_t slab_bytes = 0u;
    std::size_t claim_counters_offset = 0u;
    std::size_t completion_counters_offset = 0u;
    std::size_t epoch_slot_offset = 0u;
    std::size_t node_table_offset = 0u;
    std::size_t barrier_ring_offset = 0u;

    // Monotonic epoch state & flags
    uint64_t epoch = 1u;
    uint64_t last_committed_epoch = 0u;
    uint32_t graph_capture_allocs = 0u;  // Must remain strictly 0
    uint8_t enabled = 1u;
    uint8_t zero_capture_alloc = 1u;
    LoraPath lora_path = LoraPath::ZeroLora;
    uint8_t reserved0 = 0u;

    uint8_t pad[88] = {};

    static constexpr GlimmerMegaGraph60CuPlan make_default(
        LoraPath path = LoraPath::ZeroLora,
        uint32_t waves_per_cu_in = kDefaultWavesPerCu,
        uint32_t verify_layers_in = kVerifyLayers,
        uint32_t draft_layers_in = kDraftLayers,
        uint32_t ctx_nodes_in = kCtxNodes) noexcept {
        GlimmerMegaGraph60CuPlan p{};
        const MegaGraphSlabLayout l = compute_megagraph_slab_layout();
        p.num_cus = kGfx1101Cus;
        p.wave_size = kWaveSize;
        p.waves_per_cu = waves_per_cu_in;
        p.vgpr_count = kDefaultVgprCount;
        p.lds_bytes = 0u;
        p.scratch_bytes = 0u;
        p.verify_layers = verify_layers_in;
        p.draft_layers = draft_layers_in;
        p.ctx_nodes = ctx_nodes_in;
        p.num_stages = static_cast<uint32_t>(kNumMegaStages);
        p.slab_alignment = kSlabAlignmentBytes;
        p.slab_bytes = l.total_slab_bytes;
        p.claim_counters_offset = l.claim_counters_offset;
        p.completion_counters_offset = l.completion_counters_offset;
        p.epoch_slot_offset = l.epoch_slot_offset;
        p.node_table_offset = l.node_table_offset;
        p.barrier_ring_offset = l.barrier_ring_offset;
        p.epoch = 1u;
        p.last_committed_epoch = 0u;
        p.graph_capture_allocs = 0u;
        p.enabled = 1u;
        p.zero_capture_alloc = 1u;
        p.lora_path = path;
        return p;
    }

    constexpr uint32_t total_resident_waves() const noexcept {
        return num_cus * waves_per_cu;
    }

    constexpr uint32_t total_graph_nodes() const noexcept {
        return verify_layers + draft_layers + ctx_nodes;
    }

    constexpr double total_baseline_ms() const noexcept {
        return verify_baseline_ms + draft_baseline_ms + ctx_baseline_ms;
    }

    constexpr uint32_t tiles_for_stage(MegaStage s) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(s);
        if (idx >= kNumMegaStages) return 0u;
        const uint32_t base = base_tiles_per_node[idx];
        const uint32_t extra = (lora_path == LoraPath::Fused) ? lora_tiles_per_node[idx] : 0u;
        return base + extra;
    }

    constexpr bool validate() const noexcept {
        if (num_cus != kGfx1101Cus) return false;
        if (wave_size != kWaveSize) return false;
        if (waves_per_cu == 0u || waves_per_cu > kMaxWavesPerCu) return false;
        if (vgpr_count == 0u || vgpr_count > kTargetMaxVgpr) return false;
        if (lds_bytes != 0u) return false;
        if (scratch_bytes != 0u) return false;
        if (zero_capture_alloc != 1u || graph_capture_allocs != 0u) return false;
        if (verify_layers == 0u || draft_layers == 0u || ctx_nodes == 0u) return false;
        if (num_stages != static_cast<uint32_t>(kNumMegaStages)) return false;
        if (slab_alignment != kSlabAlignmentBytes) return false;
        if (slab_bytes == 0u || (slab_bytes % kSlabAlignmentBytes) != 0u) return false;
        if ((claim_counters_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((completion_counters_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((epoch_slot_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((node_table_offset % kSlabAlignmentBytes) != 0u) return false;
        if ((barrier_ring_offset % kSlabAlignmentBytes) != 0u) return false;
        if (claim_counters_offset + kNumMegaStages * kSlabAlignmentBytes >
            completion_counters_offset) {
            return false;
        }
        if (completion_counters_offset + kNumMegaStages * kSlabAlignmentBytes >
            epoch_slot_offset) {
            return false;
        }
        if (epoch_slot_offset + kSlabAlignmentBytes > node_table_offset) return false;
        if (node_table_offset + kNumMegaStages * kSlabAlignmentBytes > barrier_ring_offset) {
            return false;
        }
        if (barrier_ring_offset + kSlabAlignmentBytes > slab_bytes) return false;
        if (epoch <= last_committed_epoch) return false;
        for (std::size_t i = 0u; i < kNumMegaStages; ++i) {
            const uint32_t t = tiles_for_stage(static_cast<MegaStage>(i));
            if (t == 0u || t > kMaxTilesPerNode) return false;
        }
        if (!(verify_baseline_ms > 0.0 && draft_baseline_ms > 0.0 && ctx_baseline_ms > 0.0)) {
            return false;
        }
        return true;
    }

    constexpr bool advance_epoch() noexcept {
        if (epoch == std::numeric_limits<uint64_t>::max()) return false;
        last_committed_epoch = epoch;
        ++epoch;
        return epoch > last_committed_epoch;
    }
};

static_assert(alignof(GlimmerMegaGraph60CuPlan) == kSlabAlignmentBytes,
              "GlimmerMegaGraph60CuPlan must be 256-byte aligned");
static_assert((sizeof(GlimmerMegaGraph60CuPlan) % kSlabAlignmentBytes) == 0u,
              "GlimmerMegaGraph60CuPlan size must be a multiple of 256 bytes");

// Builds the flat deterministic node list for the E2E mega-graph:
//   Verify (52 layers: 39 SWA + 13 Global) -> Draft (8 layers) -> Ctx (1 node)
inline std::vector<MegaGraphNodeDesc> build_megagraph_nodes(
    const GlimmerMegaGraph60CuPlan& plan) {
    std::vector<MegaGraphNodeDesc> nodes;
    nodes.reserve(plan.total_graph_nodes());

    uint32_t next_id = 0u;
    const auto append_stage = [&](MegaStage st, uint32_t count, double stage_ms) {
        const std::size_t sidx = static_cast<std::size_t>(st);
        const uint32_t base = plan.base_tiles_per_node[sidx];
        const uint32_t extra =
            (plan.lora_path == LoraPath::Fused) ? plan.lora_tiles_per_node[sidx] : 0u;
        const double per_node_ms = (count > 0u) ? (stage_ms / static_cast<double>(count)) : 0.0;
        for (uint32_t i = 0u; i < count; ++i) {
            MegaGraphNodeDesc n{};
            n.node_id = next_id++;
            n.layer_idx = i;
            n.stage = st;
            // Glimmer 3:1 SWA:Global pattern -> every 4th layer (3, 7, 11, ...) is Global
            n.is_global_attn = (st == MegaStage::Verify && ((i & 3u) == 3u)) ? 1u : 0u;
            n.lora_path = plan.lora_path;
            n.requires_cross_layer_barrier = 1u;
            n.base_tiles = base;
            n.lora_extra_tiles = extra;
            n.total_tiles = base + extra;
            n.est_stage_ms = per_node_ms;
            nodes.push_back(n);
        }
    };

    append_stage(MegaStage::Verify, plan.verify_layers, plan.verify_baseline_ms);
    append_stage(MegaStage::Draft, plan.draft_layers, plan.draft_baseline_ms);
    append_stage(MegaStage::Ctx, plan.ctx_nodes, plan.ctx_baseline_ms);
    return nodes;
}

// ============================================================================
// 3. Deterministic Host-Side Graph-Node + 60-CU Work-Stealing Ring Simulator
// ============================================================================

enum class MegaCostModel : uint8_t {
    Uniform = 0,
    SkewedHeavyTail = 1,
    SkewedAlternating = 2
};

struct MegaGraphSimConfig {
    MegaCostModel cost_model = MegaCostModel::Uniform;
    uint32_t base_cost_ticks = 8u;
    uint32_t skew_factor = 12u;
    uint32_t seed = 0x7800u;
};

struct MegaGraphSimResult {
    bool ok = false;
    bool skipped_disabled = false;
    uint32_t nodes_executed = 0u;
    uint64_t total_tiles_expected = 0u;
    uint64_t total_tiles_claimed = 0u;
    uint64_t total_tiles_executed = 0u;
    std::array<uint64_t, kNumMegaStages> stage_tiles_executed = {};
    uint64_t duplicate_claims = 0u;
    uint64_t lost_tiles = 0u;
    uint64_t out_of_range_claims = 0u;
    uint64_t cross_layer_barriers = 0u;
    uint64_t max_sleep_backoff_used = 0u;
    uint64_t graph_capture_allocs = 0u;
    uint64_t min_cu_ticks = 0u;
    uint64_t max_cu_ticks = 0u;
    uint64_t final_epoch = 0u;
    double baseline_total_ms = 0.0;
    bool epoch_strictly_monotonic = false;
    bool stage_order_preserved = false;
};

inline uint32_t sim_megagraph_tile_cost(uint32_t node_id,
                                        uint32_t tile,
                                        const MegaGraphSimConfig& cfg) noexcept {
    const uint32_t base = (cfg.base_cost_ticks > 0u) ? cfg.base_cost_ticks : 1u;
    switch (cfg.cost_model) {
        case MegaCostModel::Uniform:
            return base;
        case MegaCostModel::SkewedHeavyTail: {
            const uint32_t h = (tile * 2654435761u) ^ (node_id * 40503u) ^ cfg.seed;
            if (tile == 0u || (h & 0x7u) == 0u) {
                return base * cfg.skew_factor;
            }
            return base + (h & 0x3u);
        }
        case MegaCostModel::SkewedAlternating:
            return ((tile & 1u) == 0u) ? base : (base * cfg.skew_factor);
        default:
            return base;
    }
}

inline MegaGraphSimResult simulate_glimmer_megagraph_60cu(
    GlimmerMegaGraph60CuPlan& plan,
    const MegaGraphSimConfig& cfg = {}) {
    MegaGraphSimResult res{};
    if (!env_enabled() || plan.enabled == 0u) {
        res.skipped_disabled = true;
        return res;
    }
    if (!plan.validate()) {
        return res;
    }

    const std::vector<MegaGraphNodeDesc> nodes = build_megagraph_nodes(plan);
    const uint32_t num_waves = plan.total_resident_waves();
    std::vector<uint64_t> cu_ticks(plan.num_cus, 0u);
    std::vector<uint64_t> wave_ready(num_waves, 0u);

    res.epoch_strictly_monotonic = true;
    res.stage_order_preserved = true;
    res.graph_capture_allocs = plan.graph_capture_allocs;
    res.baseline_total_ms = plan.total_baseline_ms();

    uint64_t prev_epoch = plan.last_committed_epoch;
    uint64_t prev_node_max_end = 0u;
    uint8_t prev_stage = 0u;

    struct WaveEvent {
        uint64_t ready_tick;
        uint32_t wave_id;
        bool operator>(const WaveEvent& other) const noexcept {
            if (ready_tick != other.ready_tick) return ready_tick > other.ready_tick;
            return wave_id > other.wave_id;
        }
    };

    for (const MegaGraphNodeDesc& node : nodes) {
        const uint8_t cur_stage = static_cast<uint8_t>(node.stage);
        if (cur_stage < prev_stage) {
            res.stage_order_preserved = false;
        }
        prev_stage = cur_stage;

        const uint64_t node_epoch = plan.epoch;
        if (node_epoch <= prev_epoch) {
            res.epoch_strictly_monotonic = false;
        }
        prev_epoch = node_epoch;

        const uint32_t num_tiles = node.total_tiles;
        res.total_tiles_expected += num_tiles;

        std::atomic<uint32_t> claim_counter{0u};
        std::vector<uint32_t> tile_exec_count(num_tiles, 0u);
        std::vector<uint32_t> wave_sleep(num_waves, 1u);

        std::priority_queue<WaveEvent, std::vector<WaveEvent>, std::greater<WaveEvent>> pq;
        for (uint32_t w = 0u; w < num_waves; ++w) {
            pq.push(WaveEvent{wave_ready[w], w});
        }

        uint64_t node_min_start = std::numeric_limits<uint64_t>::max();
        uint64_t node_max_end = prev_node_max_end;

        while (!pq.empty()) {
            const WaveEvent ev = pq.top();
            pq.pop();

            const uint32_t claimed = rdna3_w7_claim_tile_u32(&claim_counter);
            if (claimed >= num_tiles) {
                const uint32_t su = wave_sleep[ev.wave_id];
                rdna3_w7_cross_layer_barrier(/*with_backoff=*/true, su);
                if (su > res.max_sleep_backoff_used) {
                    res.max_sleep_backoff_used = su;
                }
                wave_sleep[ev.wave_id] = next_sleep_backoff(su);
                wave_ready[ev.wave_id] = ev.ready_tick + su;
                ++res.cross_layer_barriers;
                continue;
            }

            ++res.total_tiles_claimed;
            if (tile_exec_count[claimed] != 0u) {
                ++res.duplicate_claims;
            }
            tile_exec_count[claimed] += 1u;

            if (ev.ready_tick < node_min_start) node_min_start = ev.ready_tick;
            const uint32_t cost = sim_megagraph_tile_cost(node.node_id, claimed, cfg);
            const uint64_t end_tick = ev.ready_tick + cost;
            if (end_tick > node_max_end) node_max_end = end_tick;

            cu_ticks[ev.wave_id % plan.num_cus] += cost;
            ++res.total_tiles_executed;
            res.stage_tiles_executed[static_cast<std::size_t>(node.stage)] += 1u;

            pq.push(WaveEvent{end_tick, ev.wave_id});
        }

        if (node_min_start < prev_node_max_end) {
            res.stage_order_preserved = false;
        }

        for (uint32_t t = 0u; t < num_tiles; ++t) {
            if (tile_exec_count[t] == 0u) {
                ++res.lost_tiles;
            }
        }

        // Cross-layer barrier aligns all 60 CUs before the next graph node.
        rdna3_w7_cross_layer_barrier(/*with_backoff=*/false, 1u);
        for (uint32_t w = 0u; w < num_waves; ++w) {
            if (wave_ready[w] < node_max_end) {
                wave_ready[w] = node_max_end;
            }
        }
        prev_node_max_end = node_max_end;
        ++res.nodes_executed;

        if (!plan.advance_epoch()) {
            res.epoch_strictly_monotonic = false;
            return res;
        }
    }

    if (!cu_ticks.empty()) {
        res.min_cu_ticks = *std::min_element(cu_ticks.begin(), cu_ticks.end());
        res.max_cu_ticks = *std::max_element(cu_ticks.begin(), cu_ticks.end());
    }
    res.final_epoch = plan.epoch;

    res.ok = (res.nodes_executed == plan.total_graph_nodes()) &&
             (res.total_tiles_claimed == res.total_tiles_expected) &&
             (res.total_tiles_executed == res.total_tiles_expected) &&
             (res.duplicate_claims == 0u) &&
             (res.lost_tiles == 0u) &&
             (res.out_of_range_claims == 0u) &&
             (res.graph_capture_allocs == 0u) &&
             res.epoch_strictly_monotonic &&
             res.stage_order_preserved;
    return res;
}

}  // namespace strata::glimmer::megagraph_w7
