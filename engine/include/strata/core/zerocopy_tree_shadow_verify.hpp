// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/zerocopy_tree_shadow_verify.hpp
//
// Pack 25 Lane 7 — Original Novel Hybrid #16:
// ZeroCopy-Tree-ShadowVerify Co-Scheduler
// (Bitmask-Tree Verification + CoW-KV Rollback + Zen 5 Shadow-Expert Prefetch Overlap)
//
// Coordinates a single speculative verification step across three tightly coupled planes:
//   1. uint64_t Bitmask Causal-Tree Verification Cost & Accepted-Branch Commit Plan:
//      - Compiles arbitrary-order speculative draft trees (up to 64 nodes) into packed
//        uint64_t ancestor, descendant, and children bitmasks, depths, RoPE offsets,
//        and deterministic BFS topological order.
//      - Computes longest accepted root-to-node branch (greedy match or stochastic
//        rejection sampling) with deterministic tie-breaking and disjoint accepted/rejected
//        uint64_t node bitmasks.
//      - Models Wave32 (AMD RX 7800 XT, gfx1101) and Warp32 (NVIDIA RTX 3060, sm_86)
//        verification lane packing, utilization, and GPU verification latency window.
//   2. Zero-Copy CoW KV Slot Accounting:
//      - Manages a physical paged KV slot pool with O(1) slot-index promotion for the
//        accepted branch and immediate slot reclamation for all rejected branches.
//      - Strictly guarantees kv_bytes_copied == 0, exact slot conservation
//        (committed + free == total), and 0 slot leaks across commit, full-tree reject,
//        and transactional OOM abort paths.
//   3. Overlapped Zen 5 L3-Aligned DDR5 Shadow-Expert Prefetch:
//      - Schedules next-step top predicted MoE experts from Zen 5 L3-aligned (4 KiB /
//        64 B cacheline) DDR5 shadow memory over PCIe H2D inside the GPU verification
//        latency window.
//      - Computes exact hidden PCIe latency ratio, exposed tail latency, and verification
//        window utilization.
//      - Strictly enforces GPU fast-cache pin caps: 52 MiB MALL on RX 7800 XT (gfx1101)
//        and 2.4 MiB L2 on RTX 3060 (sm_86).
//
// Hard Safety Invariants:
//   - Header-only C++20 in namespace strata::core.
//   - Dynamic runtime env toggle `STRATA_ZEROCOPY_TREE_SHADOW` via
//     `zerocopy_tree_shadow_enabled()` (default OFF, NEVER static-const cached).
//   - Strictly enforces 0-SSD PASS (`kZeroCopyTreeShadowZeroSsdPass == true`, zero SSD I/O).
//   - Strictly enforces `STRATA_KV_FP8 == 0` and `STRATA_HC_Q8 == 0` at both compile time
//     and runtime.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kZeroCopyTreeShadowEnvVar = "STRATA_ZEROCOPY_TREE_SHADOW";
inline constexpr const char* kZeroCopyTreeShadowKvFp8EnvVar = "STRATA_KV_FP8";
inline constexpr const char* kZeroCopyTreeShadowHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kZeroCopyTreeShadowAllowSsdSpillEnvVar = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kZeroCopyTreeShadowZeroSsdPassEnvVar = "STRATA_ZERO_SSD_PASS";

inline constexpr bool kZeroCopyTreeShadowZeroSsdPass = true;
inline constexpr std::size_t kZeroCopyTreeShadowMaxDraftNodes = 64u;
inline constexpr std::uint32_t kZeroCopyTreeShadowWave32Width = 32u;  // RDNA 3 gfx1101 Wave32
inline constexpr std::uint32_t kZeroCopyTreeShadowWarp32Width = 32u;  // CUDA sm_86 Warp32

// Hardware architectural memory & cache constants.
inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtMallTotalBytes = 64ULL << 20;      // 64 MiB
inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtMallPinCapBytes = 52ULL << 20;     // 52 MiB
inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtVramUsableBytes = 14848ULL << 20;  // 14.5 GiB
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060L2TotalBytes = 3ULL << 20;          // 3 MiB
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060L2PinCapBytes = 2516582ULL;         // 2.4 MiB (80% of 3 MiB)
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060VramUsableBytes = 11264ULL << 20;   // 11.0 GiB
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5L3Bytes = 32ULL << 20;                 // 32 MiB L3
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5CacheLineBytes = 64ULL;                // 64 B cacheline
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5L3PageAlignBytes = 4096ULL;            // 4 KiB L3-aligned page

inline constexpr std::uint32_t kZeroCopyTreeShadowInvalidNode =
    std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t kZeroCopyTreeShadowInvalidSlot =
    std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t kZeroCopyTreeShadowMaxPoolSlots = 1u << 24;  // 16M physical slots cap

namespace zerocopy_tree_shadow_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline bool env_one_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '1' && v[1] == '\0';
}

inline constexpr std::uint64_t mask_for_node_count(std::size_t n) noexcept {
    if (n == 0u) {
        return 0ULL;
    }
    if (n >= kZeroCopyTreeShadowMaxDraftNodes) {
        return ~0ULL;
    }
    return (1ULL << n) - 1ULL;
}

inline std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t align) noexcept {
    if (value == 0ULL || align <= 1ULL) return value;
    const std::uint64_t rem = value % align;
    return (rem == 0ULL) ? value : sota_common::saturating_add_u64(value, align - rem);
}

inline constexpr std::uint32_t round_up_u32(std::uint32_t value, std::uint32_t align) noexcept {
    if (value == 0u || align <= 1u) {
        return value;
    }
    const std::uint32_t rem = value % align;
    if (rem == 0u) {
        return value;
    }
    const std::uint32_t pad = align - rem;
    const std::uint32_t max_v = std::numeric_limits<std::uint32_t>::max();
    return (value > max_v - pad) ? max_v : (value + pad);
}

inline double clamp_unit(double v) noexcept {
    const double s = sota_common::sanitize_finite_f64(v, 0.0);
    return s <= 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
}

inline double safe_nonneg(double v) noexcept {
    const double s = sota_common::sanitize_finite_f64(v, 0.0);
    return s > 0.0 ? s : 0.0;
}

}  // namespace zerocopy_tree_shadow_detail

// Dynamic runtime environment toggle: reads STRATA_ZEROCOPY_TREE_SHADOW on every
// invocation (NEVER static-const cached). Defaults to OFF; only exact "1" enables.
inline bool zerocopy_tree_shadow_enabled() noexcept {
    return env_flag_enabled(kZeroCopyTreeShadowEnvVar);
}

// Runtime policy guards: STRATA_KV_FP8 and STRATA_HC_Q8 must be unset, empty, or "0".
inline bool zerocopy_tree_shadow_kv_fp8_forbidden_ok() noexcept {
    return zerocopy_tree_shadow_detail::env_zero_or_unset(kZeroCopyTreeShadowKvFp8EnvVar);
}

inline bool zerocopy_tree_shadow_hc_q8_forbidden_ok() noexcept {
    return zerocopy_tree_shadow_detail::env_zero_or_unset(kZeroCopyTreeShadowHcQ8EnvVar);
}

inline bool zerocopy_tree_shadow_zero_ssd_env_ok() noexcept {
    return zerocopy_tree_shadow_detail::env_zero_or_unset(kZeroCopyTreeShadowAllowSsdSpillEnvVar) &&
           zerocopy_tree_shadow_detail::env_one_or_unset(kZeroCopyTreeShadowZeroSsdPassEnvVar);
}

inline bool zerocopy_tree_shadow_policy_guards_ok() noexcept {
    return zerocopy_tree_shadow_kv_fp8_forbidden_ok() &&
           zerocopy_tree_shadow_hc_q8_forbidden_ok() &&
           zerocopy_tree_shadow_zero_ssd_env_ok();
}

enum class ZeroCopyTreeShadowStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    ForbiddenKvFp8 = 2,
    ForbiddenHcQ8 = 3,
    ForbiddenSsdSpill = 4,
    InvalidConfig = 5,
    EmptyTree = 6,
    TreeExceeds64Nodes = 7,
    InvalidTreeStructure = 8,
    InvalidParent = 9,
    CycleDetected = 10,
    OutOfKvSlots = 11,
    InvalidPinCap = 12,
    ActiveTreeConflict = 13,
    NoActiveTree = 14,
};

inline constexpr const char* zerocopy_tree_shadow_status_name(
    ZeroCopyTreeShadowStatus status) noexcept {
    switch (status) {
        case ZeroCopyTreeShadowStatus::Ok: return "Ok";
        case ZeroCopyTreeShadowStatus::FeatureDisabled: return "FeatureDisabled";
        case ZeroCopyTreeShadowStatus::ForbiddenKvFp8: return "ForbiddenKvFp8";
        case ZeroCopyTreeShadowStatus::ForbiddenHcQ8: return "ForbiddenHcQ8";
        case ZeroCopyTreeShadowStatus::ForbiddenSsdSpill: return "ForbiddenSsdSpill";
        case ZeroCopyTreeShadowStatus::InvalidConfig: return "InvalidConfig";
        case ZeroCopyTreeShadowStatus::EmptyTree: return "EmptyTree";
        case ZeroCopyTreeShadowStatus::TreeExceeds64Nodes: return "TreeExceeds64Nodes";
        case ZeroCopyTreeShadowStatus::InvalidTreeStructure: return "InvalidTreeStructure";
        case ZeroCopyTreeShadowStatus::InvalidParent: return "InvalidParent";
        case ZeroCopyTreeShadowStatus::CycleDetected: return "CycleDetected";
        case ZeroCopyTreeShadowStatus::OutOfKvSlots: return "OutOfKvSlots";
        case ZeroCopyTreeShadowStatus::InvalidPinCap: return "InvalidPinCap";
        case ZeroCopyTreeShadowStatus::ActiveTreeConflict: return "ActiveTreeConflict";
        case ZeroCopyTreeShadowStatus::NoActiveTree: return "NoActiveTree";
    }
    return "Unknown";
}

enum class ZeroCopyTreeShadowBackend : std::uint8_t {
    Rx7800XtGfx1101 = 0,  // AMD Radeon RX 7800 XT (RDNA 3 Wave32, 52 MiB MALL pin cap)
    Rtx3060Sm86 = 1,      // NVIDIA GeForce RTX 3060 (Ampere Warp32, 2.4 MiB L2 pin cap)
};

inline constexpr const char* zerocopy_tree_shadow_backend_name(
    ZeroCopyTreeShadowBackend backend) noexcept {
    switch (backend) {
        case ZeroCopyTreeShadowBackend::Rx7800XtGfx1101: return "RX7800XT_gfx1101_Wave32";
        case ZeroCopyTreeShadowBackend::Rtx3060Sm86: return "RTX3060_sm86_Warp32";
    }
    return "Unknown";
}

enum class ZeroCopyTreeShadowPrefetchTarget : std::uint8_t {
    FastCachePinned = 0,  // Pinned in RX 7800 XT MALL (<=52 MiB) or RTX 3060 L2 (<=2.4 MiB)
    VramUnpinned = 1,     // Staged into GPU VRAM without consuming fast-cache pin cap
    Skipped = 2,          // Not scheduled (already resident, window full, or rejected)
};

inline constexpr const char* zerocopy_tree_shadow_prefetch_target_name(
    ZeroCopyTreeShadowPrefetchTarget target) noexcept {
    switch (target) {
        case ZeroCopyTreeShadowPrefetchTarget::FastCachePinned: return "FastCachePinned";
        case ZeroCopyTreeShadowPrefetchTarget::VramUnpinned: return "VramUnpinned";
        case ZeroCopyTreeShadowPrefetchTarget::Skipped: return "Skipped";
    }
    return "Unknown";
}

struct ZeroCopyTreeShadowHardwareProfile {
    ZeroCopyTreeShadowBackend backend = ZeroCopyTreeShadowBackend::Rx7800XtGfx1101;
    std::uint32_t lane_width = kZeroCopyTreeShadowWave32Width;
    std::uint64_t fast_cache_total_bytes = kZeroCopyTreeShadowRx7800XtMallTotalBytes;
    std::uint64_t fast_cache_pin_cap_bytes = kZeroCopyTreeShadowRx7800XtMallPinCapBytes;
    std::uint64_t vram_usable_bytes = kZeroCopyTreeShadowRx7800XtVramUsableBytes;
    std::uint64_t zen5_l3_bytes = kZeroCopyTreeShadowZen5L3Bytes;
    std::uint64_t zen5_page_align_bytes = kZeroCopyTreeShadowZen5L3PageAlignBytes;
    double vram_bandwidth_gbps = 624.0;      // RX 7800 XT 256-bit GDDR6
    double pcie_h2d_bandwidth_gbps = 26.0;   // PCIe 4.0 x16 effective H2D
    double zen5_ddr5_bandwidth_gbps = 75.0;  // Ryzen 7 9700X DDR5-5600 dual-channel
    double base_verify_kernel_us = 120.0;    // Kernel launch + dispatch baseline
    double per_layer_token_verify_us = 0.85; // Compute/attention cost per layer per padded token
    double dma_setup_overhead_us = 6.0;      // Per-expert async DMA command setup

    static constexpr ZeroCopyTreeShadowHardwareProfile rx7800xt_gfx1101() noexcept {
        ZeroCopyTreeShadowHardwareProfile p{};
        p.backend = ZeroCopyTreeShadowBackend::Rx7800XtGfx1101;
        p.lane_width = kZeroCopyTreeShadowWave32Width;
        p.fast_cache_total_bytes = kZeroCopyTreeShadowRx7800XtMallTotalBytes;
        p.fast_cache_pin_cap_bytes = kZeroCopyTreeShadowRx7800XtMallPinCapBytes;
        p.vram_usable_bytes = kZeroCopyTreeShadowRx7800XtVramUsableBytes;
        p.zen5_l3_bytes = kZeroCopyTreeShadowZen5L3Bytes;
        p.zen5_page_align_bytes = kZeroCopyTreeShadowZen5L3PageAlignBytes;
        p.vram_bandwidth_gbps = 624.0;
        p.pcie_h2d_bandwidth_gbps = 26.0;
        p.zen5_ddr5_bandwidth_gbps = 75.0;
        p.base_verify_kernel_us = 120.0;
        p.per_layer_token_verify_us = 0.85;
        p.dma_setup_overhead_us = 6.0;
        return p;
    }

    static constexpr ZeroCopyTreeShadowHardwareProfile rtx3060_sm86() noexcept {
        ZeroCopyTreeShadowHardwareProfile p{};
        p.backend = ZeroCopyTreeShadowBackend::Rtx3060Sm86;
        p.lane_width = kZeroCopyTreeShadowWarp32Width;
        p.fast_cache_total_bytes = kZeroCopyTreeShadowRtx3060L2TotalBytes;
        p.fast_cache_pin_cap_bytes = kZeroCopyTreeShadowRtx3060L2PinCapBytes;
        p.vram_usable_bytes = kZeroCopyTreeShadowRtx3060VramUsableBytes;
        p.zen5_l3_bytes = kZeroCopyTreeShadowZen5L3Bytes;
        p.zen5_page_align_bytes = kZeroCopyTreeShadowZen5L3PageAlignBytes;
        p.vram_bandwidth_gbps = 360.0;
        p.pcie_h2d_bandwidth_gbps = 24.0;
        p.zen5_ddr5_bandwidth_gbps = 75.0;
        p.base_verify_kernel_us = 140.0;
        p.per_layer_token_verify_us = 1.35;
        p.dma_setup_overhead_us = 7.0;
        return p;
    }

    constexpr std::uint64_t hard_pin_cap_limit_bytes() const noexcept {
        return (backend == ZeroCopyTreeShadowBackend::Rx7800XtGfx1101)
                   ? kZeroCopyTreeShadowRx7800XtMallPinCapBytes
                   : kZeroCopyTreeShadowRtx3060L2PinCapBytes;
    }
};

struct ZeroCopyTreeShadowConfig {
    ZeroCopyTreeShadowHardwareProfile hw = ZeroCopyTreeShadowHardwareProfile::rx7800xt_gfx1101();
    std::uint32_t total_kv_slots = 4096u;
    std::uint32_t initial_committed_slots = 0u;
    std::uint32_t kv_bytes_per_slot = 131072u;  // 128 KiB per KV slot (reference for bandwidth model)
    std::uint32_t num_model_layers = 40u;
    std::uint32_t max_prefetch_experts_per_step = 8u;
    std::uint64_t max_prefetch_bytes_per_step = 64ULL << 20;  // 64 MiB PCIe step cap
    std::uint64_t available_vram_prefetch_budget_bytes = 512ULL << 20;  // 512 MiB staging headroom
    bool allow_vram_unpinned_overflow = true;
    bool allow_tail_spill_into_next_step = false;
    bool allow_ssd_spill = false;  // MUST remain false (0-SSD PASS invariant)
};

struct ZeroCopyTreeShadowDraftNode {
    std::int32_t parent_index = -1;  // -1 for root; 0..N-1 for children
    std::int32_t token_id = 0;
    double target_prob = 1.0;        // Target model probability p(x) in [0, 1]
    double draft_prob = 1.0;         // Draft model probability q(x) in (0, 1]
    double uniform_draw = 0.0;       // Deterministic u in [0, 1) for stochastic rejection
    bool use_greedy_match = true;    // True -> use target_matches_draft; False -> stochastic p/q
    bool target_matches_draft = true;
};

struct ZeroCopyTreeShadowCompiledTree {
    std::uint32_t node_count = 0u;
    std::uint32_t root_index = kZeroCopyTreeShadowInvalidNode;
    std::uint32_t max_depth = 0u;
    std::uint32_t total_causal_edges = 0u;
    std::uint64_t valid_node_mask = 0ULL;
    std::array<std::uint64_t, kZeroCopyTreeShadowMaxDraftNodes> ancestor_masks{};
    std::array<std::uint64_t, kZeroCopyTreeShadowMaxDraftNodes> descendant_masks{};
    std::array<std::uint64_t, kZeroCopyTreeShadowMaxDraftNodes> children_masks{};
    std::array<std::uint32_t, kZeroCopyTreeShadowMaxDraftNodes> depths{};
    std::array<std::uint32_t, kZeroCopyTreeShadowMaxDraftNodes> rope_offsets{};
    std::vector<std::uint32_t> bfs_order;
};

struct ZeroCopyTreeShadowCommitPlan {
    ZeroCopyTreeShadowBackend backend = ZeroCopyTreeShadowBackend::Rx7800XtGfx1101;
    std::uint32_t draft_node_count = 0u;
    std::uint32_t lane_width = kZeroCopyTreeShadowWave32Width;
    std::uint32_t padded_tokens = 0u;
    std::uint32_t active_waves_or_warps = 0u;
    double lane_utilization = 0.0;
    std::uint32_t total_causal_edges = 0u;
    double mask_sparsity_ratio = 0.0;

    std::uint64_t valid_node_mask = 0ULL;
    std::uint64_t accepted_branch_mask = 0ULL;
    std::uint64_t rejected_node_mask = 0ULL;
    std::vector<std::uint32_t> accepted_path_nodes;
    std::uint32_t accepted_len = 0u;
    std::uint32_t rejected_count = 0u;
    double accepted_path_score = 0.0;

    double verify_latency_us = 0.0;
};

struct ZeroCopyTreeShadowKvAccounting {
    std::uint32_t total_pool_slots = 0u;
    std::uint32_t committed_slots_before = 0u;
    std::uint32_t committed_slots_after = 0u;
    std::uint32_t free_slots_before = 0u;
    std::uint32_t free_slots_after = 0u;
    std::uint32_t speculative_slots_allocated = 0u;
    std::uint32_t accepted_slots_promoted = 0u;
    std::uint32_t rejected_slots_reclaimed = 0u;
    std::uint32_t active_speculative_slots_after = 0u;
    std::uint32_t leaked_slots = 0u;
    std::uint64_t kv_bytes_copied = 0ULL;  // Strictly 0 (zero-copy CoW)
    bool slot_conservation_ok = true;
    std::vector<std::uint32_t> promoted_physical_slots;
    std::vector<std::uint32_t> reclaimed_physical_slots;
};

struct ZeroCopyTreeShadowExpertCandidate {
    std::uint32_t expert_id = 0u;
    std::uint32_t layer_id = 0u;
    std::uint64_t raw_size_bytes = 0ULL;
    double predicted_routing_prob = 0.0;
    bool already_gpu_resident = false;
    bool mirrored_in_zen5_ddr5 = true;  // False -> SSD-backed; strictly rejected under 0-SSD PASS
    bool request_fast_cache_pin = true;
};

struct ZeroCopyTreeShadowPrefetchEntry {
    std::uint32_t expert_id = 0u;
    std::uint32_t layer_id = 0u;
    std::uint64_t raw_size_bytes = 0ULL;
    std::uint64_t zen5_l3_aligned_bytes = 0ULL;
    double predicted_routing_prob = 0.0;
    double ddr5_stream_us = 0.0;
    double pcie_h2d_us = 0.0;
    double effective_transfer_us = 0.0;
    ZeroCopyTreeShadowPrefetchTarget target = ZeroCopyTreeShadowPrefetchTarget::Skipped;
};

struct ZeroCopyTreeShadowPrefetchPlan {
    double verify_window_us = 0.0;
    std::uint64_t fast_cache_pin_cap_bytes = 0ULL;
    std::uint64_t existing_pinned_bytes = 0ULL;
    std::uint64_t newly_pinned_bytes = 0ULL;
    std::uint64_t total_pinned_bytes_after = 0ULL;
    std::uint64_t total_scheduled_aligned_bytes = 0ULL;

    std::uint32_t eligible_candidate_count = 0u;
    std::uint32_t scheduled_expert_count = 0u;
    std::uint32_t pinned_expert_count = 0u;
    std::uint32_t vram_unpinned_expert_count = 0u;
    std::uint32_t already_resident_count = 0u;
    std::uint32_t window_deferred_count = 0u;
    std::uint32_t ssd_spill_rejected_count = 0u;

    double total_requested_pcie_us = 0.0;
    double scheduled_pcie_us = 0.0;
    double hidden_pcie_us = 0.0;
    double exposed_pcie_us = 0.0;
    double hidden_pcie_latency_ratio = 1.0;  // hidden_pcie_us / total_requested_pcie_us (1.0 if none needed)
    double scheduled_overlap_ratio = 1.0;    // hidden_pcie_us / scheduled_pcie_us (1.0 if none scheduled)
    double verify_window_utilization = 0.0;  // hidden_pcie_us / verify_window_us

    bool pin_cap_respected = true;
    bool zero_ssd_pass = true;
    std::uint64_t ssd_io_bytes = 0ULL;

    std::vector<ZeroCopyTreeShadowPrefetchEntry> scheduled_experts;
};

struct ZeroCopyTreeShadowStepInput {
    std::vector<ZeroCopyTreeShadowDraftNode> draft_nodes;
    std::vector<ZeroCopyTreeShadowExpertCandidate> next_step_experts;
    std::uint64_t existing_fast_cache_pinned_bytes = 0ULL;
    double verify_window_override_us = 0.0;  // >0 overrides modeled GPU verify latency window
};

struct ZeroCopyTreeShadowStepReport {
    ZeroCopyTreeShadowStatus status = ZeroCopyTreeShadowStatus::Ok;
    ZeroCopyTreeShadowCommitPlan commit_plan;
    ZeroCopyTreeShadowKvAccounting kv_accounting;
    ZeroCopyTreeShadowPrefetchPlan prefetch_plan;

    bool zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass;
    bool kv_fp8_disabled = true;
    bool hc_q8_disabled = true;
    std::uint64_t ssd_io_bytes = 0ULL;
    std::uint64_t kv_bytes_copied = 0ULL;
};

struct ZeroCopyTreeShadowLifetimeStats {
    std::uint64_t steps_executed = 0ULL;
    std::uint64_t total_draft_nodes_verified = 0ULL;
    std::uint64_t total_tokens_accepted = 0ULL;
    std::uint64_t total_slots_reclaimed = 0ULL;
    std::uint64_t total_kv_bytes_copied = 0ULL;
    std::uint64_t total_experts_prefetched = 0ULL;
    std::uint64_t total_prefetch_aligned_bytes = 0ULL;
    std::uint64_t total_ssd_spills_rejected = 0ULL;
    std::uint64_t total_ssd_io_bytes = 0ULL;
    double cumulative_hidden_pcie_us = 0.0;
    double cumulative_requested_pcie_us = 0.0;
};

// Compiles a speculative draft tree (<= 64 nodes) into packed uint64_t causal bitmasks.
inline ZeroCopyTreeShadowStatus zerocopy_tree_shadow_compile_tree(
    const std::vector<ZeroCopyTreeShadowDraftNode>& nodes,
    ZeroCopyTreeShadowCompiledTree& out) {
    out = ZeroCopyTreeShadowCompiledTree{};
    if (nodes.empty()) {
        return ZeroCopyTreeShadowStatus::EmptyTree;
    }
    if (nodes.size() > kZeroCopyTreeShadowMaxDraftNodes) {
        return ZeroCopyTreeShadowStatus::TreeExceeds64Nodes;
    }

    const std::uint32_t n = static_cast<std::uint32_t>(nodes.size());
    std::uint32_t root = kZeroCopyTreeShadowInvalidNode;
    std::uint32_t root_count = 0u;

    for (std::uint32_t i = 0u; i < n; ++i) {
        const std::int32_t parent = nodes[i].parent_index;
        if (parent == -1) {
            root = i;
            ++root_count;
        } else if (parent < 0 || static_cast<std::uint32_t>(parent) >= n) {
            return ZeroCopyTreeShadowStatus::InvalidParent;
        } else if (static_cast<std::uint32_t>(parent) == i) {
            return ZeroCopyTreeShadowStatus::CycleDetected;
        } else {
            out.children_masks[static_cast<std::size_t>(parent)] |= (1ULL << i);
        }
    }

    if (root_count != 1u || root == kZeroCopyTreeShadowInvalidNode) {
        return ZeroCopyTreeShadowStatus::InvalidTreeStructure;
    }

    // BFS from root to compute depths, RoPE offsets, ancestor masks, and detect cycles/disconnected nodes.
    std::queue<std::uint32_t> q;
    std::uint64_t visited_mask = 0ULL;
    q.push(root);
    visited_mask |= (1ULL << root);
    out.depths[root] = 0u;
    out.rope_offsets[root] = 0u;
    out.ancestor_masks[root] = (1ULL << root);

    out.bfs_order.reserve(n);
    while (!q.empty()) {
        const std::uint32_t u = q.front();
        q.pop();
        out.bfs_order.push_back(u);
        if (out.depths[u] > out.max_depth) {
            out.max_depth = out.depths[u];
        }

        std::uint64_t cm = out.children_masks[u];
        while (cm != 0ULL) {
            const std::uint32_t child = static_cast<std::uint32_t>(std::countr_zero(cm));
            cm &= (cm - 1ULL);
            if ((visited_mask & (1ULL << child)) != 0ULL) {
                return ZeroCopyTreeShadowStatus::CycleDetected;
            }
            visited_mask |= (1ULL << child);
            out.depths[child] = out.depths[u] + 1u;
            out.rope_offsets[child] = out.depths[child];
            out.ancestor_masks[child] = out.ancestor_masks[u] | (1ULL << child);
            q.push(child);
        }
    }

    if (out.bfs_order.size() != n) {
        return ZeroCopyTreeShadowStatus::CycleDetected;
    }

    // Bottom-up accumulation of descendant masks.
    for (std::size_t idx = n; idx > 0u; --idx) {
        const std::uint32_t u = out.bfs_order[idx - 1u];
        std::uint64_t dmask = (1ULL << u);
        std::uint64_t cm = out.children_masks[u];
        while (cm != 0ULL) {
            const std::uint32_t child = static_cast<std::uint32_t>(std::countr_zero(cm));
            cm &= (cm - 1ULL);
            dmask |= out.descendant_masks[child];
        }
        out.descendant_masks[u] = dmask;
    }

    std::uint32_t causal_edges = 0u;
    for (std::uint32_t i = 0u; i < n; ++i) {
        causal_edges += static_cast<std::uint32_t>(std::popcount(out.ancestor_masks[i]));
    }

    out.node_count = n;
    out.root_index = root;
    out.total_causal_edges = causal_edges;
    out.valid_node_mask = zerocopy_tree_shadow_detail::mask_for_node_count(n);
    return ZeroCopyTreeShadowStatus::Ok;
}

class ZeroCopyTreeShadowCoScheduler {
public:
    explicit ZeroCopyTreeShadowCoScheduler(const ZeroCopyTreeShadowConfig& config = {})
        : config_(config) {
        init_status_ = validate_and_initialize(config_);
    }

    ZeroCopyTreeShadowStatus init_status() const noexcept { return init_status_; }
    bool is_initialized() const noexcept { return init_status_ == ZeroCopyTreeShadowStatus::Ok; }
    const ZeroCopyTreeShadowConfig& config() const noexcept { return config_; }
    const ZeroCopyTreeShadowLifetimeStats& lifetime_stats() const noexcept { return stats_; }

    std::uint32_t total_kv_slots() const noexcept { return config_.total_kv_slots; }
    std::uint32_t committed_kv_slot_count() const noexcept {
        return static_cast<std::uint32_t>(committed_slots_.size());
    }
    std::uint32_t free_kv_slot_count() const noexcept {
        return static_cast<std::uint32_t>(free_slots_.size());
    }
    std::uint32_t active_speculative_slot_count() const noexcept {
        return static_cast<std::uint32_t>(active_speculative_slots_.size());
    }
    bool has_active_tree() const noexcept { return active_tree_; }
    const std::vector<std::uint32_t>& committed_slots() const noexcept { return committed_slots_; }

    bool check_slot_conservation() const noexcept {
        const std::uint64_t accounted =
            static_cast<std::uint64_t>(committed_slots_.size()) +
            static_cast<std::uint64_t>(free_slots_.size()) +
            static_cast<std::uint64_t>(active_speculative_slots_.size());
        return accounted == static_cast<std::uint64_t>(config_.total_kv_slots);
    }

    // Resets the KV pool and lifetime counters back to initial config state.
    ZeroCopyTreeShadowStatus reset() {
        stats_ = ZeroCopyTreeShadowLifetimeStats{};
        active_tree_ = false;
        active_speculative_slots_.clear();
        init_status_ = validate_and_initialize(config_);
        return init_status_;
    }

    // Two-phase CoW API: begin a speculative tree snapshot with zero KV copy.
    ZeroCopyTreeShadowStatus begin_speculative_tree(std::uint32_t draft_node_count) {
        const ZeroCopyTreeShadowStatus guard = check_runtime_guards();
        if (guard != ZeroCopyTreeShadowStatus::Ok) {
            return guard;
        }
        if (!is_initialized()) {
            return init_status_;
        }
        if (active_tree_) {
            return ZeroCopyTreeShadowStatus::ActiveTreeConflict;
        }
        if (draft_node_count == 0u) {
            return ZeroCopyTreeShadowStatus::EmptyTree;
        }
        if (draft_node_count > kZeroCopyTreeShadowMaxDraftNodes) {
            return ZeroCopyTreeShadowStatus::TreeExceeds64Nodes;
        }
        if (free_slots_.size() < draft_node_count) {
            return ZeroCopyTreeShadowStatus::OutOfKvSlots;
        }

        active_speculative_slots_.clear();
        active_speculative_slots_.reserve(draft_node_count);
        for (std::uint32_t i = 0u; i < draft_node_count; ++i) {
            active_speculative_slots_.push_back(free_slots_.back());
            free_slots_.pop_back();
        }
        active_tree_ = true;
        return ZeroCopyTreeShadowStatus::Ok;
    }

    // Two-phase CoW API: abort an active speculative tree (idempotent if none active? returns
    // NoActiveTree when none active, leaves pool untouched with zero leaks).
    ZeroCopyTreeShadowStatus abort_speculative_tree() noexcept {
        if (!active_tree_) {
            return ZeroCopyTreeShadowStatus::NoActiveTree;
        }
        while (!active_speculative_slots_.empty()) {
            free_slots_.push_back(active_speculative_slots_.back());
            active_speculative_slots_.pop_back();
        }
        active_tree_ = false;
        return ZeroCopyTreeShadowStatus::Ok;
    }

    // Single-step Co-Scheduler gated by dynamic STRATA_ZEROCOPY_TREE_SHADOW toggle.
    ZeroCopyTreeShadowStepReport schedule_verification_step_if_enabled(
        const ZeroCopyTreeShadowStepInput& input) {
        if (!zerocopy_tree_shadow_enabled()) {
            return make_error_report(ZeroCopyTreeShadowStatus::FeatureDisabled);
        }
        return schedule_verification_step(input);
    }

    // Single-step Co-Scheduler coordinating:
    //   1) uint64_t bitmask causal-tree verification & Wave32/Warp32 cost
    //   2) Zero-copy CoW KV slot allocation, accepted promotion, rejected reclamation
    //   3) Overlapped Zen 5 L3-aligned DDR5 shadow-expert prefetch within verify window
    ZeroCopyTreeShadowStepReport schedule_verification_step(
        const ZeroCopyTreeShadowStepInput& input) {
        const ZeroCopyTreeShadowStatus guard = check_runtime_guards();
        if (guard != ZeroCopyTreeShadowStatus::Ok) {
            return make_error_report(guard);
        }
        if (!is_initialized()) {
            return make_error_report(init_status_);
        }
        if (active_tree_) {
            return make_error_report(ZeroCopyTreeShadowStatus::ActiveTreeConflict);
        }

        // Validate pin cap state before touching any state.
        const std::uint64_t effective_pin_cap = config_.hw.fast_cache_pin_cap_bytes;
        if (effective_pin_cap > config_.hw.hard_pin_cap_limit_bytes() ||
            input.existing_fast_cache_pinned_bytes > effective_pin_cap) {
            return make_error_report(ZeroCopyTreeShadowStatus::InvalidPinCap);
        }

        // 1. Compile bitmask causal tree.
        ZeroCopyTreeShadowCompiledTree compiled{};
        const ZeroCopyTreeShadowStatus compile_status =
            zerocopy_tree_shadow_compile_tree(input.draft_nodes, compiled);
        if (compile_status != ZeroCopyTreeShadowStatus::Ok) {
            return make_error_report(compile_status);
        }

        // 2. Reserve speculative CoW KV slots transactionally (0 leaks on OOM).
        const std::uint32_t committed_before =
            static_cast<std::uint32_t>(committed_slots_.size());
        const std::uint32_t free_before = static_cast<std::uint32_t>(free_slots_.size());
        if (free_slots_.size() < compiled.node_count) {
            return make_error_report(ZeroCopyTreeShadowStatus::OutOfKvSlots);
        }

        std::vector<std::uint32_t> step_spec_slots;
        step_spec_slots.reserve(compiled.node_count);
        for (std::uint32_t i = 0u; i < compiled.node_count; ++i) {
            step_spec_slots.push_back(free_slots_.back());
            free_slots_.pop_back();
        }

        // 3. Solve longest accepted causal branch & Wave32/Warp32 verification cost.
        ZeroCopyTreeShadowStepReport report{};
        report.status = ZeroCopyTreeShadowStatus::Ok;
        report.commit_plan = build_commit_plan(
            input.draft_nodes, compiled, committed_before, input.verify_window_override_us);

        // 4. Commit accepted path slots (zero-copy) & reclaim rejected branch slots.
        ZeroCopyTreeShadowKvAccounting& kv = report.kv_accounting;
        kv.total_pool_slots = config_.total_kv_slots;
        kv.committed_slots_before = committed_before;
        kv.free_slots_before = free_before;
        kv.speculative_slots_allocated = compiled.node_count;
        kv.kv_bytes_copied = 0ULL;

        kv.promoted_physical_slots.reserve(report.commit_plan.accepted_path_nodes.size());
        for (const std::uint32_t node_idx : report.commit_plan.accepted_path_nodes) {
            const std::uint32_t phys_slot = step_spec_slots[node_idx];
            committed_slots_.push_back(phys_slot);
            kv.promoted_physical_slots.push_back(phys_slot);
        }

        kv.reclaimed_physical_slots.reserve(report.commit_plan.rejected_count);
        std::uint64_t rej_mask = report.commit_plan.rejected_node_mask;
        while (rej_mask != 0ULL) {
            const std::uint32_t node_idx = static_cast<std::uint32_t>(std::countr_zero(rej_mask));
            rej_mask &= (rej_mask - 1ULL);
            const std::uint32_t phys_slot = step_spec_slots[node_idx];
            free_slots_.push_back(phys_slot);
            kv.reclaimed_physical_slots.push_back(phys_slot);
        }

        kv.accepted_slots_promoted =
            static_cast<std::uint32_t>(kv.promoted_physical_slots.size());
        kv.rejected_slots_reclaimed =
            static_cast<std::uint32_t>(kv.reclaimed_physical_slots.size());
        kv.committed_slots_after = static_cast<std::uint32_t>(committed_slots_.size());
        kv.free_slots_after = static_cast<std::uint32_t>(free_slots_.size());
        kv.active_speculative_slots_after = 0u;
        const std::uint64_t accounted =
            static_cast<std::uint64_t>(kv.committed_slots_after) +
            static_cast<std::uint64_t>(kv.free_slots_after);
        kv.leaked_slots = (accounted <= config_.total_kv_slots)
                              ? static_cast<std::uint32_t>(config_.total_kv_slots - accounted)
                              : 0u;
        kv.slot_conservation_ok =
            (accounted == config_.total_kv_slots) &&
            (kv.leaked_slots == 0u) &&
            (kv.accepted_slots_promoted + kv.rejected_slots_reclaimed == compiled.node_count) &&
            (kv.kv_bytes_copied == 0ULL);

        // 5. Schedule overlapped Zen 5 L3-aligned DDR5 shadow-expert prefetch within
        //    the GPU verification latency window.
        report.prefetch_plan = build_prefetch_plan(
            input.next_step_experts,
            report.commit_plan.verify_latency_us,
            input.existing_fast_cache_pinned_bytes);

        report.zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass && report.prefetch_plan.zero_ssd_pass;
        report.kv_fp8_disabled = true;
        report.hc_q8_disabled = true;
        report.ssd_io_bytes = 0ULL;
        report.kv_bytes_copied = 0ULL;

        // Update lifetime counters.
        ++stats_.steps_executed;
        stats_.total_draft_nodes_verified += compiled.node_count;
        stats_.total_tokens_accepted += report.commit_plan.accepted_len;
        stats_.total_slots_reclaimed += kv.rejected_slots_reclaimed;
        stats_.total_kv_bytes_copied += kv.kv_bytes_copied;
        stats_.total_experts_prefetched += report.prefetch_plan.scheduled_expert_count;
        stats_.total_prefetch_aligned_bytes = sota_common::saturating_add_u64(
            stats_.total_prefetch_aligned_bytes,
            report.prefetch_plan.total_scheduled_aligned_bytes);
        stats_.total_ssd_spills_rejected += report.prefetch_plan.ssd_spill_rejected_count;
        stats_.total_ssd_io_bytes += report.ssd_io_bytes;
        stats_.cumulative_hidden_pcie_us += report.prefetch_plan.hidden_pcie_us;
        stats_.cumulative_requested_pcie_us += report.prefetch_plan.total_requested_pcie_us;

        return report;
    }

private:
    ZeroCopyTreeShadowStatus check_runtime_guards() const noexcept {
        if (!zerocopy_tree_shadow_kv_fp8_forbidden_ok()) {
            return ZeroCopyTreeShadowStatus::ForbiddenKvFp8;
        }
        if (!zerocopy_tree_shadow_hc_q8_forbidden_ok()) {
            return ZeroCopyTreeShadowStatus::ForbiddenHcQ8;
        }
        if (config_.allow_ssd_spill || !zerocopy_tree_shadow_zero_ssd_env_ok()) {
            return ZeroCopyTreeShadowStatus::ForbiddenSsdSpill;
        }
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStatus validate_and_initialize(const ZeroCopyTreeShadowConfig& cfg) {
        if (cfg.allow_ssd_spill) {
            return ZeroCopyTreeShadowStatus::ForbiddenSsdSpill;
        }
        if (cfg.total_kv_slots == 0u ||
            cfg.total_kv_slots > kZeroCopyTreeShadowMaxPoolSlots ||
            cfg.initial_committed_slots > cfg.total_kv_slots ||
            cfg.hw.lane_width != 32u ||
            cfg.hw.zen5_page_align_bytes == 0ULL ||
            (cfg.hw.zen5_page_align_bytes % kZeroCopyTreeShadowZen5CacheLineBytes) != 0ULL ||
            !std::isfinite(cfg.hw.vram_bandwidth_gbps) || cfg.hw.vram_bandwidth_gbps <= 0.0 ||
            !std::isfinite(cfg.hw.pcie_h2d_bandwidth_gbps) || cfg.hw.pcie_h2d_bandwidth_gbps <= 0.0 ||
            !std::isfinite(cfg.hw.zen5_ddr5_bandwidth_gbps) || cfg.hw.zen5_ddr5_bandwidth_gbps <= 0.0 ||
            !std::isfinite(cfg.hw.base_verify_kernel_us) || cfg.hw.base_verify_kernel_us < 0.0 ||
            !std::isfinite(cfg.hw.per_layer_token_verify_us) || cfg.hw.per_layer_token_verify_us < 0.0 ||
            !std::isfinite(cfg.hw.dma_setup_overhead_us) || cfg.hw.dma_setup_overhead_us < 0.0) {
            return ZeroCopyTreeShadowStatus::InvalidConfig;
        }
        if (cfg.hw.fast_cache_pin_cap_bytes == 0ULL ||
            cfg.hw.fast_cache_pin_cap_bytes > cfg.hw.hard_pin_cap_limit_bytes() ||
            cfg.hw.fast_cache_pin_cap_bytes > cfg.hw.fast_cache_total_bytes) {
            return ZeroCopyTreeShadowStatus::InvalidPinCap;
        }

        committed_slots_.clear();
        free_slots_.clear();
        committed_slots_.reserve(cfg.initial_committed_slots);
        free_slots_.reserve(cfg.total_kv_slots - cfg.initial_committed_slots);

        for (std::uint32_t s = 0u; s < cfg.initial_committed_slots; ++s) {
            committed_slots_.push_back(s);
        }
        // Push free slots in descending order so pop_back() yields lowest slot IDs deterministically.
        for (std::uint32_t s = cfg.total_kv_slots; s > cfg.initial_committed_slots; --s) {
            free_slots_.push_back(s - 1u);
        }
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStepReport make_error_report(
        ZeroCopyTreeShadowStatus status) const noexcept {
        ZeroCopyTreeShadowStepReport r{};
        r.status = status;
        r.zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass &&
                          !config_.allow_ssd_spill &&
                          zerocopy_tree_shadow_zero_ssd_env_ok();
        r.kv_fp8_disabled = zerocopy_tree_shadow_kv_fp8_forbidden_ok();
        r.hc_q8_disabled = zerocopy_tree_shadow_hc_q8_forbidden_ok();
        r.ssd_io_bytes = 0ULL;
        r.kv_bytes_copied = 0ULL;
        r.kv_accounting.total_pool_slots = config_.total_kv_slots;
        r.kv_accounting.committed_slots_before =
            static_cast<std::uint32_t>(committed_slots_.size());
        r.kv_accounting.committed_slots_after = r.kv_accounting.committed_slots_before;
        r.kv_accounting.free_slots_before = static_cast<std::uint32_t>(free_slots_.size());
        r.kv_accounting.free_slots_after = r.kv_accounting.free_slots_before;
        r.kv_accounting.active_speculative_slots_after =
            static_cast<std::uint32_t>(active_speculative_slots_.size());
        r.kv_accounting.slot_conservation_ok = check_slot_conservation();
        r.prefetch_plan.fast_cache_pin_cap_bytes = config_.hw.fast_cache_pin_cap_bytes;
        r.prefetch_plan.zero_ssd_pass = r.zero_ssd_pass;
        return r;
    }

    static bool node_locally_accepted(const ZeroCopyTreeShadowDraftNode& node) noexcept {
        if (node.use_greedy_match) {
            return node.target_matches_draft;
        }
        if (!std::isfinite(node.target_prob) || !std::isfinite(node.draft_prob) ||
            !std::isfinite(node.uniform_draw)) {
            return false;
        }
        const double p = zerocopy_tree_shadow_detail::clamp_unit(node.target_prob);
        const double q = zerocopy_tree_shadow_detail::clamp_unit(node.draft_prob);
        const double u = zerocopy_tree_shadow_detail::clamp_unit(node.uniform_draw);
        if (p <= 0.0) {
            return false;
        }
        if (q <= 0.0) {
            return true;
        }
        const double accept_prob = std::min(1.0, p / q);
        return u < accept_prob;
    }

    ZeroCopyTreeShadowCommitPlan build_commit_plan(
        const std::vector<ZeroCopyTreeShadowDraftNode>& nodes,
        const ZeroCopyTreeShadowCompiledTree& compiled,
        std::uint32_t committed_prefix_slots,
        double verify_window_override_us) const {
        ZeroCopyTreeShadowCommitPlan plan{};
        plan.backend = config_.hw.backend;
        plan.draft_node_count = compiled.node_count;
        plan.lane_width = config_.hw.lane_width;
        plan.padded_tokens =
            zerocopy_tree_shadow_detail::round_up_u32(compiled.node_count, plan.lane_width);
        plan.active_waves_or_warps =
            (plan.lane_width > 0u) ? (plan.padded_tokens / plan.lane_width) : 0u;
        plan.lane_utilization =
            (plan.padded_tokens > 0u)
                ? (static_cast<double>(compiled.node_count) /
                   static_cast<double>(plan.padded_tokens))
                : 0.0;
        plan.total_causal_edges = compiled.total_causal_edges;
        const double dense_pairs =
            static_cast<double>(compiled.node_count) * static_cast<double>(compiled.node_count);
        plan.mask_sparsity_ratio =
            (dense_pairs > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(
                      1.0 - (static_cast<double>(compiled.total_causal_edges) / dense_pairs))
                : 0.0;
        plan.valid_node_mask = compiled.valid_node_mask;

        // Propagate causal acceptance along BFS order.
        std::array<bool, kZeroCopyTreeShadowMaxDraftNodes> path_accepted{};
        std::array<double, kZeroCopyTreeShadowMaxDraftNodes> path_score{};

        std::uint32_t best_leaf = kZeroCopyTreeShadowInvalidNode;
        std::uint32_t best_len = 0u;
        double best_score = -1.0;

        for (const std::uint32_t u : compiled.bfs_order) {
            const std::int32_t parent = nodes[u].parent_index;
            const bool parent_ok =
                (parent == -1) ? true : path_accepted[static_cast<std::size_t>(parent)];
            if (!parent_ok || !node_locally_accepted(nodes[u])) {
                path_accepted[u] = false;
                continue;
            }
            path_accepted[u] = true;
            const double local_p = zerocopy_tree_shadow_detail::clamp_unit(nodes[u].target_prob);
            path_score[u] =
                ((parent == -1) ? 0.0 : path_score[static_cast<std::size_t>(parent)]) + local_p;

            const std::uint32_t len = compiled.depths[u] + 1u;
            const bool better =
                (len > best_len) ||
                (len == best_len && path_score[u] > best_score + 1e-12) ||
                (len == best_len && std::fabs(path_score[u] - best_score) <= 1e-12 &&
                 u < best_leaf);
            if (better) {
                best_leaf = u;
                best_len = len;
                best_score = path_score[u];
            }
        }

        if (best_leaf != kZeroCopyTreeShadowInvalidNode) {
            plan.accepted_branch_mask = compiled.ancestor_masks[best_leaf];
            plan.accepted_len =
                static_cast<std::uint32_t>(std::popcount(plan.accepted_branch_mask));
            plan.accepted_path_score = best_score;

            // Reconstruct ordered root-to-leaf path.
            std::vector<std::uint32_t> rev_path;
            rev_path.reserve(plan.accepted_len);
            std::int32_t cur = static_cast<std::int32_t>(best_leaf);
            while (cur >= 0) {
                rev_path.push_back(static_cast<std::uint32_t>(cur));
                cur = nodes[static_cast<std::size_t>(cur)].parent_index;
            }
            std::reverse(rev_path.begin(), rev_path.end());
            plan.accepted_path_nodes = std::move(rev_path);
        } else {
            plan.accepted_branch_mask = 0ULL;
            plan.accepted_len = 0u;
            plan.accepted_path_score = 0.0;
        }

        plan.rejected_node_mask = plan.valid_node_mask & ~plan.accepted_branch_mask;
        plan.rejected_count = static_cast<std::uint32_t>(std::popcount(plan.rejected_node_mask));

        // Compute GPU verification latency window (us).
        const double sanitized_override =
            zerocopy_tree_shadow_detail::safe_nonneg(verify_window_override_us);
        if (sanitized_override > 0.0) {
            plan.verify_latency_us = sanitized_override;
        } else {
            const double kv_read_bytes =
                static_cast<double>(committed_prefix_slots + plan.padded_tokens) *
                static_cast<double>(config_.kv_bytes_per_slot);
            // bytes / (GB/s) = ns -> / 1000.0 = us
            const double kv_read_us = kv_read_bytes / (config_.hw.vram_bandwidth_gbps * 1e3);
            const double compute_us =
                static_cast<double>(config_.num_model_layers) *
                static_cast<double>(plan.padded_tokens) *
                config_.hw.per_layer_token_verify_us;
            plan.verify_latency_us = config_.hw.base_verify_kernel_us + kv_read_us + compute_us;
        }

        return plan;
    }

    ZeroCopyTreeShadowPrefetchPlan build_prefetch_plan(
        const std::vector<ZeroCopyTreeShadowExpertCandidate>& candidates,
        double verify_window_us,
        std::uint64_t existing_pinned_bytes) const {
        ZeroCopyTreeShadowPrefetchPlan plan{};
        plan.verify_window_us = zerocopy_tree_shadow_detail::safe_nonneg(verify_window_us);
        plan.fast_cache_pin_cap_bytes = config_.hw.fast_cache_pin_cap_bytes;
        plan.existing_pinned_bytes = existing_pinned_bytes;
        plan.total_pinned_bytes_after = existing_pinned_bytes;
        plan.zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass;
        plan.ssd_io_bytes = 0ULL;

        struct RankedCandidate {
            std::size_t orig_idx = 0u;
            double prob = 0.0;
            std::uint32_t layer_id = 0u;
            std::uint32_t expert_id = 0u;
            std::uint64_t raw_bytes = 0ULL;
            std::uint64_t aligned_bytes = 0ULL;
            double ddr5_us = 0.0;
            double pcie_us = 0.0;
            double effective_us = 0.0;
            bool request_pin = true;
        };

        std::vector<RankedCandidate> eligible;
        eligible.reserve(candidates.size());

        for (std::size_t i = 0u; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            if (c.already_gpu_resident) {
                ++plan.already_resident_count;
                continue;
            }
            // Strict 0-SSD PASS: reject any expert not mirrored in Zen 5 DDR5 shadow RAM.
            if (!c.mirrored_in_zen5_ddr5) {
                ++plan.ssd_spill_rejected_count;
                continue;
            }
            if (c.raw_size_bytes == 0ULL) {
                continue;
            }

            const std::uint64_t aligned = zerocopy_tree_shadow_detail::align_up_u64(
                c.raw_size_bytes, config_.hw.zen5_page_align_bytes);
            const double ddr5_us =
                static_cast<double>(aligned) / (config_.hw.zen5_ddr5_bandwidth_gbps * 1e3);
            const double pcie_us =
                static_cast<double>(aligned) / (config_.hw.pcie_h2d_bandwidth_gbps * 1e3);
            const double effective_us =
                std::max(ddr5_us, pcie_us) + config_.hw.dma_setup_overhead_us;

            RankedCandidate rc{};
            rc.orig_idx = i;
            rc.prob = zerocopy_tree_shadow_detail::clamp_unit(c.predicted_routing_prob);
            rc.layer_id = c.layer_id;
            rc.expert_id = c.expert_id;
            rc.raw_bytes = c.raw_size_bytes;
            rc.aligned_bytes = aligned;
            rc.ddr5_us = ddr5_us;
            rc.pcie_us = pcie_us;
            rc.effective_us = effective_us;
            rc.request_pin = c.request_fast_cache_pin;
            eligible.push_back(rc);
        }

        // Deterministic priority order: highest routing prob, then lowest layer_id, expert_id.
        std::sort(eligible.begin(), eligible.end(),
                  [](const RankedCandidate& a, const RankedCandidate& b) {
                      if (a.prob != b.prob) {
                          return a.prob > b.prob;
                      }
                      if (a.layer_id != b.layer_id) {
                          return a.layer_id < b.layer_id;
                      }
                      if (a.expert_id != b.expert_id) {
                          return a.expert_id < b.expert_id;
                      }
                      return a.orig_idx < b.orig_idx;
                  });

        plan.eligible_candidate_count = static_cast<std::uint32_t>(eligible.size());
        for (const auto& rc : eligible) {
            plan.total_requested_pcie_us += rc.effective_us;
        }

        std::uint64_t remaining_pin_bytes =
            (existing_pinned_bytes <= plan.fast_cache_pin_cap_bytes)
                ? (plan.fast_cache_pin_cap_bytes - existing_pinned_bytes)
                : 0ULL;
        std::uint64_t remaining_step_bytes = config_.max_prefetch_bytes_per_step;
        std::uint64_t remaining_vram_bytes = config_.available_vram_prefetch_budget_bytes;
        double used_window_us = 0.0;

        for (const auto& rc : eligible) {
            if (plan.scheduled_expert_count >= config_.max_prefetch_experts_per_step) {
                ++plan.window_deferred_count;
                continue;
            }
            if (rc.aligned_bytes > remaining_step_bytes ||
                rc.aligned_bytes > remaining_vram_bytes) {
                ++plan.window_deferred_count;
                continue;
            }

            const bool fits_strict_window =
                (used_window_us + rc.effective_us <= plan.verify_window_us + 1e-9);
            const bool can_start_with_tail_spill =
                config_.allow_tail_spill_into_next_step &&
                (used_window_us < plan.verify_window_us - 1e-9);
            if (!fits_strict_window && !can_start_with_tail_spill) {
                ++plan.window_deferred_count;
                continue;
            }

            // Decide fast-cache pin vs unpinned VRAM target while strictly honoring pin cap.
            ZeroCopyTreeShadowPrefetchTarget target = ZeroCopyTreeShadowPrefetchTarget::Skipped;
            if (rc.request_pin && rc.aligned_bytes <= remaining_pin_bytes) {
                target = ZeroCopyTreeShadowPrefetchTarget::FastCachePinned;
                remaining_pin_bytes -= rc.aligned_bytes;
                plan.newly_pinned_bytes = sota_common::saturating_add_u64(
                    plan.newly_pinned_bytes, rc.aligned_bytes);
                ++plan.pinned_expert_count;
            } else if (config_.allow_vram_unpinned_overflow) {
                target = ZeroCopyTreeShadowPrefetchTarget::VramUnpinned;
                ++plan.vram_unpinned_expert_count;
            } else {
                ++plan.window_deferred_count;
                continue;
            }

            remaining_step_bytes -= rc.aligned_bytes;
            remaining_vram_bytes -= rc.aligned_bytes;
            used_window_us += rc.effective_us;

            ZeroCopyTreeShadowPrefetchEntry entry{};
            entry.expert_id = rc.expert_id;
            entry.layer_id = rc.layer_id;
            entry.raw_size_bytes = rc.raw_bytes;
            entry.zen5_l3_aligned_bytes = rc.aligned_bytes;
            entry.predicted_routing_prob = rc.prob;
            entry.ddr5_stream_us = rc.ddr5_us;
            entry.pcie_h2d_us = rc.pcie_us;
            entry.effective_transfer_us = rc.effective_us;
            entry.target = target;
            plan.scheduled_experts.push_back(entry);

            ++plan.scheduled_expert_count;
            plan.total_scheduled_aligned_bytes = sota_common::saturating_add_u64(
                plan.total_scheduled_aligned_bytes, rc.aligned_bytes);
        }

        plan.total_pinned_bytes_after = sota_common::saturating_add_u64(
            plan.existing_pinned_bytes, plan.newly_pinned_bytes);
        plan.pin_cap_respected = (plan.total_pinned_bytes_after <= plan.fast_cache_pin_cap_bytes);

        plan.scheduled_pcie_us = used_window_us;
        plan.hidden_pcie_us = std::min(plan.scheduled_pcie_us, plan.verify_window_us);
        plan.exposed_pcie_us =
            (plan.scheduled_pcie_us > plan.verify_window_us)
                ? (plan.scheduled_pcie_us - plan.verify_window_us)
                : 0.0;

        plan.hidden_pcie_latency_ratio =
            (plan.total_requested_pcie_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(
                      plan.hidden_pcie_us / plan.total_requested_pcie_us)
                : 1.0;
        plan.scheduled_overlap_ratio =
            (plan.scheduled_pcie_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(
                      plan.hidden_pcie_us / plan.scheduled_pcie_us)
                : 1.0;
        plan.verify_window_utilization =
            (plan.verify_window_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(
                      plan.hidden_pcie_us / plan.verify_window_us)
                : 0.0;

        return plan;
    }

    ZeroCopyTreeShadowConfig config_{};
    ZeroCopyTreeShadowStatus init_status_ = ZeroCopyTreeShadowStatus::Ok;
    std::vector<std::uint32_t> committed_slots_;
    std::vector<std::uint32_t> free_slots_;
    std::vector<std::uint32_t> active_speculative_slots_;
    bool active_tree_ = false;
    ZeroCopyTreeShadowLifetimeStats stats_{};
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
