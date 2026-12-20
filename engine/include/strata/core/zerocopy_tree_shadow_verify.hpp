// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/zerocopy_tree_shadow_verify.hpp
//
// ZeroCopy-Tree-ShadowVerify Co-Scheduler:
//   1. uint64_t bitmask causal-tree verification (<=64 nodes) & Wave32/Warp32 cost.
//   2. Zero-copy CoW KV slot accounting (kv_bytes_copied == 0, exact slot conservation).
//   3. Overlapped Zen 5 L3-aligned DDR5 shadow-expert prefetch within verify window.
// Dynamic env toggle STRATA_ZEROCOPY_TREE_SHADOW (default OFF; exact "1" enables).
// Enforces 0-SSD PASS, STRATA_KV_FP8 == 0, STRATA_HC_Q8 == 0.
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
inline constexpr std::uint32_t kZeroCopyTreeShadowWave32Width = 32u;
inline constexpr std::uint32_t kZeroCopyTreeShadowWarp32Width = 32u;

inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtMallTotalBytes = 64ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtMallPinCapBytes = 52ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowRx7800XtVramUsableBytes = 14848ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060L2TotalBytes = 3ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060L2PinCapBytes = 2516582ULL;
inline constexpr std::uint64_t kZeroCopyTreeShadowRtx3060VramUsableBytes = 11264ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5L3Bytes = 32ULL << 20;
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5CacheLineBytes = 64ULL;
inline constexpr std::uint64_t kZeroCopyTreeShadowZen5L3PageAlignBytes = 4096ULL;

inline constexpr std::uint32_t kZeroCopyTreeShadowInvalidNode = (std::numeric_limits<std::uint32_t>::max)();
inline constexpr std::uint32_t kZeroCopyTreeShadowMaxPoolSlots = 1u << 24;

namespace zerocopy_tree_shadow_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline bool env_one_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0');
}

inline constexpr std::uint64_t mask_for_node_count(std::size_t n) noexcept {
    if (n == 0u) return 0ULL;
    return (n >= kZeroCopyTreeShadowMaxDraftNodes) ? ~0ULL : ((1ULL << n) - 1ULL);
}

inline std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t align) noexcept {
    if (value == 0ULL || align <= 1ULL) return value;
    const std::uint64_t rem = value % align;
    return (rem == 0ULL) ? value : sota_common::saturating_add_u64(value, align - rem);
}

inline constexpr std::uint32_t round_up_u32(std::uint32_t value, std::uint32_t align) noexcept {
    if (value == 0u || align <= 1u) return value;
    const std::uint32_t rem = value % align;
    if (rem == 0u) return value;
    const std::uint32_t pad = align - rem;
    const std::uint32_t max_v = (std::numeric_limits<std::uint32_t>::max)();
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

inline bool zerocopy_tree_shadow_enabled() noexcept {
    return env_flag_enabled(kZeroCopyTreeShadowEnvVar);
}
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
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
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
    FastCachePinned = 0,
    VramUnpinned = 1,
    Skipped = 2,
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
    double vram_bandwidth_gbps = 624.0;
    double pcie_h2d_bandwidth_gbps = 26.0;
    double zen5_ddr5_bandwidth_gbps = 75.0;
    double base_verify_kernel_us = 120.0;
    double per_layer_token_verify_us = 0.85;
    double dma_setup_overhead_us = 6.0;

    static constexpr ZeroCopyTreeShadowHardwareProfile rx7800xt_gfx1101() noexcept {
        return ZeroCopyTreeShadowHardwareProfile{};
    }

    static constexpr ZeroCopyTreeShadowHardwareProfile rtx3060_sm86() noexcept {
        ZeroCopyTreeShadowHardwareProfile p{};
        p.backend = ZeroCopyTreeShadowBackend::Rtx3060Sm86;
        p.lane_width = kZeroCopyTreeShadowWarp32Width;
        p.fast_cache_total_bytes = kZeroCopyTreeShadowRtx3060L2TotalBytes;
        p.fast_cache_pin_cap_bytes = kZeroCopyTreeShadowRtx3060L2PinCapBytes;
        p.vram_usable_bytes = kZeroCopyTreeShadowRtx3060VramUsableBytes;
        p.vram_bandwidth_gbps = 360.0;
        p.pcie_h2d_bandwidth_gbps = 24.0;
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
    std::uint32_t kv_bytes_per_slot = 131072u;
    std::uint32_t num_model_layers = 40u;
    std::uint32_t max_prefetch_experts_per_step = 8u;
    std::uint64_t max_prefetch_bytes_per_step = 64ULL << 20;
    std::uint64_t available_vram_prefetch_budget_bytes = 512ULL << 20;
    bool allow_vram_unpinned_overflow = true;
    bool allow_tail_spill_into_next_step = false;
    bool allow_ssd_spill = false;
};

struct ZeroCopyTreeShadowDraftNode {
    std::int32_t parent_index = -1;
    std::int32_t token_id = 0;
    double target_prob = 1.0;
    double draft_prob = 1.0;
    double uniform_draw = 0.0;
    bool use_greedy_match = true;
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
    std::uint64_t kv_bytes_copied = 0ULL;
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
    bool mirrored_in_zen5_ddr5 = true;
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
    double hidden_pcie_latency_ratio = 1.0;
    double scheduled_overlap_ratio = 1.0;
    double verify_window_utilization = 0.0;

    bool pin_cap_respected = true;
    bool zero_ssd_pass = true;
    std::uint64_t ssd_io_bytes = 0ULL;

    std::vector<ZeroCopyTreeShadowPrefetchEntry> scheduled_experts;
};

struct ZeroCopyTreeShadowStepInput {
    std::vector<ZeroCopyTreeShadowDraftNode> draft_nodes;
    std::vector<ZeroCopyTreeShadowExpertCandidate> next_step_experts;
    std::uint64_t existing_fast_cache_pinned_bytes = 0ULL;
    double verify_window_override_us = 0.0;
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

inline ZeroCopyTreeShadowStatus zerocopy_tree_shadow_compile_tree(
    const std::vector<ZeroCopyTreeShadowDraftNode>& nodes,
    ZeroCopyTreeShadowCompiledTree& out) {
    out = ZeroCopyTreeShadowCompiledTree{};
    if (nodes.empty()) return ZeroCopyTreeShadowStatus::EmptyTree;
    if (nodes.size() > kZeroCopyTreeShadowMaxDraftNodes) return ZeroCopyTreeShadowStatus::TreeExceeds64Nodes;

    const auto n = static_cast<std::uint32_t>(nodes.size());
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

    // In-place BFS using out.bfs_order as the queue (zero extra heap allocations).
    out.bfs_order.reserve(n);
    out.bfs_order.push_back(root);
    std::uint64_t visited_mask = 1ULL << root;
    out.ancestor_masks[root] = 1ULL << root;

    for (std::size_t head = 0u; head < out.bfs_order.size(); ++head) {
        const std::uint32_t u = out.bfs_order[head];
        if (out.depths[u] > out.max_depth) out.max_depth = out.depths[u];
        for (std::uint64_t cm = out.children_masks[u]; cm != 0ULL; cm &= (cm - 1ULL)) {
            const auto child = static_cast<std::uint32_t>(std::countr_zero(cm));
            if ((visited_mask & (1ULL << child)) != 0ULL) return ZeroCopyTreeShadowStatus::CycleDetected;
            visited_mask |= (1ULL << child);
            out.depths[child] = out.depths[u] + 1u;
            out.rope_offsets[child] = out.depths[child];
            out.ancestor_masks[child] = out.ancestor_masks[u] | (1ULL << child);
            out.bfs_order.push_back(child);
        }
    }
    if (out.bfs_order.size() != n) return ZeroCopyTreeShadowStatus::CycleDetected;

    for (std::size_t idx = n; idx > 0u; --idx) {
        const std::uint32_t u = out.bfs_order[idx - 1u];
        std::uint64_t dmask = 1ULL << u;
        for (std::uint64_t cm = out.children_masks[u]; cm != 0ULL; cm &= (cm - 1ULL)) {
            dmask |= out.descendant_masks[static_cast<std::size_t>(std::countr_zero(cm))];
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
    std::uint32_t committed_kv_slot_count() const noexcept { return static_cast<std::uint32_t>(committed_slots_.size()); }
    std::uint32_t free_kv_slot_count() const noexcept { return static_cast<std::uint32_t>(free_slots_.size()); }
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

    ZeroCopyTreeShadowStatus reset() {
        stats_ = ZeroCopyTreeShadowLifetimeStats{};
        active_tree_ = false;
        active_speculative_slots_.clear();
        init_status_ = validate_and_initialize(config_);
        return init_status_;
    }

    ZeroCopyTreeShadowStatus begin_speculative_tree(std::uint32_t draft_node_count) {
        if (const auto guard = check_runtime_guards(); guard != ZeroCopyTreeShadowStatus::Ok) return guard;
        if (!is_initialized()) return init_status_;
        if (active_tree_) return ZeroCopyTreeShadowStatus::ActiveTreeConflict;
        if (draft_node_count == 0u) return ZeroCopyTreeShadowStatus::EmptyTree;
        if (draft_node_count > kZeroCopyTreeShadowMaxDraftNodes) return ZeroCopyTreeShadowStatus::TreeExceeds64Nodes;
        if (free_slots_.size() < draft_node_count) return ZeroCopyTreeShadowStatus::OutOfKvSlots;

        active_speculative_slots_.clear();
        active_speculative_slots_.reserve(draft_node_count);
        for (std::uint32_t i = 0u; i < draft_node_count; ++i) {
            active_speculative_slots_.push_back(free_slots_.back());
            free_slots_.pop_back();
        }
        active_tree_ = true;
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStatus abort_speculative_tree() noexcept {
        if (!active_tree_) return ZeroCopyTreeShadowStatus::NoActiveTree;
        while (!active_speculative_slots_.empty()) {
            free_slots_.push_back(active_speculative_slots_.back());
            active_speculative_slots_.pop_back();
        }
        active_tree_ = false;
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStepReport schedule_verification_step_if_enabled(
        const ZeroCopyTreeShadowStepInput& input) {
        if (!zerocopy_tree_shadow_enabled()) {
            return make_error_report(ZeroCopyTreeShadowStatus::FeatureDisabled);
        }
        return schedule_verification_step(input);
    }

    ZeroCopyTreeShadowStepReport schedule_verification_step(
        const ZeroCopyTreeShadowStepInput& input) {
        if (const auto guard = check_runtime_guards(); guard != ZeroCopyTreeShadowStatus::Ok) {
            return make_error_report(guard);
        }
        if (!is_initialized()) return make_error_report(init_status_);
        if (active_tree_) return make_error_report(ZeroCopyTreeShadowStatus::ActiveTreeConflict);

        const std::uint64_t effective_pin_cap = config_.hw.fast_cache_pin_cap_bytes;
        if (effective_pin_cap > config_.hw.hard_pin_cap_limit_bytes() ||
            input.existing_fast_cache_pinned_bytes > effective_pin_cap) {
            return make_error_report(ZeroCopyTreeShadowStatus::InvalidPinCap);
        }

        ZeroCopyTreeShadowCompiledTree compiled{};
        if (const auto st = zerocopy_tree_shadow_compile_tree(input.draft_nodes, compiled);
            st != ZeroCopyTreeShadowStatus::Ok) {
            return make_error_report(st);
        }

        const auto committed_before = static_cast<std::uint32_t>(committed_slots_.size());
        const auto free_before = static_cast<std::uint32_t>(free_slots_.size());
        if (free_slots_.size() < compiled.node_count) {
            return make_error_report(ZeroCopyTreeShadowStatus::OutOfKvSlots);
        }

        // Compute commit plan & reserve output buffers BEFORE mutating slot pools (exception-safe).
        ZeroCopyTreeShadowStepReport report{};
        report.status = ZeroCopyTreeShadowStatus::Ok;
        report.commit_plan = build_commit_plan(
            input.draft_nodes, compiled, committed_before, input.verify_window_override_us);

        ZeroCopyTreeShadowKvAccounting& kv = report.kv_accounting;
        kv.total_pool_slots = config_.total_kv_slots;
        kv.committed_slots_before = committed_before;
        kv.free_slots_before = free_before;
        kv.speculative_slots_allocated = compiled.node_count;
        kv.kv_bytes_copied = 0ULL;
        kv.promoted_physical_slots.reserve(report.commit_plan.accepted_path_nodes.size());
        kv.reclaimed_physical_slots.reserve(report.commit_plan.rejected_count);
        committed_slots_.reserve(committed_slots_.size() + report.commit_plan.accepted_path_nodes.size());

        std::array<std::uint32_t, kZeroCopyTreeShadowMaxDraftNodes> step_spec_slots{};
        for (std::uint32_t i = 0u; i < compiled.node_count; ++i) {
            step_spec_slots[i] = free_slots_[free_slots_.size() - 1u - i];
        }
        free_slots_.resize(free_slots_.size() - compiled.node_count);

        for (const std::uint32_t node_idx : report.commit_plan.accepted_path_nodes) {
            const std::uint32_t phys_slot = step_spec_slots[node_idx];
            committed_slots_.push_back(phys_slot);
            kv.promoted_physical_slots.push_back(phys_slot);
        }
        for (std::uint64_t rej_mask = report.commit_plan.rejected_node_mask; rej_mask != 0ULL; rej_mask &= (rej_mask - 1ULL)) {
            const std::uint32_t phys_slot = step_spec_slots[static_cast<std::size_t>(std::countr_zero(rej_mask))];
            free_slots_.push_back(phys_slot);
            kv.reclaimed_physical_slots.push_back(phys_slot);
        }

        kv.accepted_slots_promoted = static_cast<std::uint32_t>(kv.promoted_physical_slots.size());
        kv.rejected_slots_reclaimed = static_cast<std::uint32_t>(kv.reclaimed_physical_slots.size());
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
            (accounted == config_.total_kv_slots) && (kv.leaked_slots == 0u) &&
            (kv.accepted_slots_promoted + kv.rejected_slots_reclaimed == compiled.node_count) &&
            (kv.kv_bytes_copied == 0ULL);

        report.prefetch_plan = build_prefetch_plan(
            input.next_step_experts,
            report.commit_plan.verify_latency_us,
            input.existing_fast_cache_pinned_bytes);

        report.zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass && report.prefetch_plan.zero_ssd_pass;
        report.kv_fp8_disabled = true;
        report.hc_q8_disabled = true;
        report.ssd_io_bytes = 0ULL;
        report.kv_bytes_copied = 0ULL;

        ++stats_.steps_executed;
        stats_.total_draft_nodes_verified += compiled.node_count;
        stats_.total_tokens_accepted += report.commit_plan.accepted_len;
        stats_.total_slots_reclaimed += kv.rejected_slots_reclaimed;
        stats_.total_kv_bytes_copied += kv.kv_bytes_copied;
        stats_.total_experts_prefetched += report.prefetch_plan.scheduled_expert_count;
        stats_.total_prefetch_aligned_bytes = sota_common::saturating_add_u64(
            stats_.total_prefetch_aligned_bytes, report.prefetch_plan.total_scheduled_aligned_bytes);
        stats_.total_ssd_spills_rejected += report.prefetch_plan.ssd_spill_rejected_count;
        stats_.total_ssd_io_bytes += report.ssd_io_bytes;
        stats_.cumulative_hidden_pcie_us += report.prefetch_plan.hidden_pcie_us;
        stats_.cumulative_requested_pcie_us += report.prefetch_plan.total_requested_pcie_us;
        return report;
    }

private:
    ZeroCopyTreeShadowStatus check_runtime_guards() const noexcept {
        if (!zerocopy_tree_shadow_kv_fp8_forbidden_ok()) return ZeroCopyTreeShadowStatus::ForbiddenKvFp8;
        if (!zerocopy_tree_shadow_hc_q8_forbidden_ok()) return ZeroCopyTreeShadowStatus::ForbiddenHcQ8;
        if (config_.allow_ssd_spill || !zerocopy_tree_shadow_zero_ssd_env_ok()) {
            return ZeroCopyTreeShadowStatus::ForbiddenSsdSpill;
        }
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStatus validate_and_initialize(const ZeroCopyTreeShadowConfig& cfg) {
        if (cfg.allow_ssd_spill) return ZeroCopyTreeShadowStatus::ForbiddenSsdSpill;
        const bool valid_backend = (cfg.hw.backend == ZeroCopyTreeShadowBackend::Rx7800XtGfx1101 ||
                                    cfg.hw.backend == ZeroCopyTreeShadowBackend::Rtx3060Sm86);
        if (!valid_backend || cfg.total_kv_slots == 0u || cfg.total_kv_slots > kZeroCopyTreeShadowMaxPoolSlots ||
            cfg.initial_committed_slots > cfg.total_kv_slots || cfg.hw.lane_width != 32u ||
            cfg.hw.zen5_page_align_bytes == 0ULL ||
            (cfg.hw.zen5_page_align_bytes % kZeroCopyTreeShadowZen5CacheLineBytes) != 0ULL ||
            !std::isfinite(cfg.hw.vram_bandwidth_gbps) || cfg.hw.vram_bandwidth_gbps < 1e-6 ||
            !std::isfinite(cfg.hw.pcie_h2d_bandwidth_gbps) || cfg.hw.pcie_h2d_bandwidth_gbps < 1e-6 ||
            !std::isfinite(cfg.hw.zen5_ddr5_bandwidth_gbps) || cfg.hw.zen5_ddr5_bandwidth_gbps < 1e-6 ||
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

        for (std::uint32_t s = 0u; s < cfg.initial_committed_slots; ++s) committed_slots_.push_back(s);
        for (std::uint32_t s = cfg.total_kv_slots; s > cfg.initial_committed_slots; --s) {
            free_slots_.push_back(s - 1u);
        }
        return ZeroCopyTreeShadowStatus::Ok;
    }

    ZeroCopyTreeShadowStepReport make_error_report(ZeroCopyTreeShadowStatus status) const noexcept {
        ZeroCopyTreeShadowStepReport r{};
        r.status = status;
        r.zero_ssd_pass = kZeroCopyTreeShadowZeroSsdPass && !config_.allow_ssd_spill &&
                          zerocopy_tree_shadow_zero_ssd_env_ok();
        r.kv_fp8_disabled = zerocopy_tree_shadow_kv_fp8_forbidden_ok();
        r.hc_q8_disabled = zerocopy_tree_shadow_hc_q8_forbidden_ok();
        r.kv_accounting.total_pool_slots = config_.total_kv_slots;
        r.kv_accounting.committed_slots_before = static_cast<std::uint32_t>(committed_slots_.size());
        r.kv_accounting.committed_slots_after = r.kv_accounting.committed_slots_before;
        r.kv_accounting.free_slots_before = static_cast<std::uint32_t>(free_slots_.size());
        r.kv_accounting.free_slots_after = r.kv_accounting.free_slots_before;
        r.kv_accounting.active_speculative_slots_after = static_cast<std::uint32_t>(active_speculative_slots_.size());
        r.kv_accounting.slot_conservation_ok = check_slot_conservation();
        r.prefetch_plan.fast_cache_pin_cap_bytes = config_.hw.fast_cache_pin_cap_bytes;
        r.prefetch_plan.zero_ssd_pass = r.zero_ssd_pass;
        return r;
    }

    static bool node_locally_accepted(const ZeroCopyTreeShadowDraftNode& node) noexcept {
        if (node.use_greedy_match) return node.target_matches_draft;
        if (!std::isfinite(node.target_prob) || !std::isfinite(node.draft_prob) || !std::isfinite(node.uniform_draw)) {
            return false;
        }
        const double p = zerocopy_tree_shadow_detail::clamp_unit(node.target_prob);
        const double q = zerocopy_tree_shadow_detail::clamp_unit(node.draft_prob);
        const double u = zerocopy_tree_shadow_detail::clamp_unit(node.uniform_draw);
        if (p <= 0.0) return false;
        if (q <= 0.0) return true;
        return u < (std::min)(1.0, p / q);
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
        plan.padded_tokens = zerocopy_tree_shadow_detail::round_up_u32(compiled.node_count, plan.lane_width);
        plan.active_waves_or_warps = (plan.lane_width > 0u) ? (plan.padded_tokens / plan.lane_width) : 0u;
        plan.lane_utilization = (plan.padded_tokens > 0u)
                                    ? (static_cast<double>(compiled.node_count) / static_cast<double>(plan.padded_tokens))
                                    : 0.0;
        plan.total_causal_edges = compiled.total_causal_edges;
        const double dense_pairs = static_cast<double>(compiled.node_count) * static_cast<double>(compiled.node_count);
        plan.mask_sparsity_ratio =
            (dense_pairs > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(1.0 - (static_cast<double>(compiled.total_causal_edges) / dense_pairs))
                : 0.0;
        plan.valid_node_mask = compiled.valid_node_mask;

        std::array<bool, kZeroCopyTreeShadowMaxDraftNodes> path_accepted{};
        std::array<double, kZeroCopyTreeShadowMaxDraftNodes> path_score{};
        std::uint32_t best_leaf = kZeroCopyTreeShadowInvalidNode;
        std::uint32_t best_len = 0u;
        double best_score = -1.0;

        for (const std::uint32_t u : compiled.bfs_order) {
            const std::int32_t parent = nodes[u].parent_index;
            if ((parent != -1 && !path_accepted[static_cast<std::size_t>(parent)]) || !node_locally_accepted(nodes[u])) {
                path_accepted[u] = false;
                continue;
            }
            path_accepted[u] = true;
            path_score[u] = ((parent == -1) ? 0.0 : path_score[static_cast<std::size_t>(parent)]) +
                            zerocopy_tree_shadow_detail::clamp_unit(nodes[u].target_prob);

            const std::uint32_t len = compiled.depths[u] + 1u;
            if ((len > best_len) ||
                (len == best_len && path_score[u] > best_score + 1e-12) ||
                (len == best_len && std::fabs(path_score[u] - best_score) <= 1e-12 && u < best_leaf)) {
                best_leaf = u;
                best_len = len;
                best_score = path_score[u];
            }
        }

        if (best_leaf != kZeroCopyTreeShadowInvalidNode) {
            plan.accepted_branch_mask = compiled.ancestor_masks[best_leaf];
            plan.accepted_len = static_cast<std::uint32_t>(std::popcount(plan.accepted_branch_mask));
            plan.accepted_path_score = best_score;
            plan.accepted_path_nodes.reserve(plan.accepted_len);
            for (std::int32_t cur = static_cast<std::int32_t>(best_leaf); cur >= 0;
                 cur = nodes[static_cast<std::size_t>(cur)].parent_index) {
                plan.accepted_path_nodes.push_back(static_cast<std::uint32_t>(cur));
            }
            std::reverse(plan.accepted_path_nodes.begin(), plan.accepted_path_nodes.end());
        }

        plan.rejected_node_mask = plan.valid_node_mask & ~plan.accepted_branch_mask;
        plan.rejected_count = static_cast<std::uint32_t>(std::popcount(plan.rejected_node_mask));

        const double sanitized_override = zerocopy_tree_shadow_detail::safe_nonneg(verify_window_override_us);
        if (sanitized_override > 0.0) {
            plan.verify_latency_us = sanitized_override;
        } else {
            const double kv_read_bytes =
                static_cast<double>(static_cast<std::uint64_t>(committed_prefix_slots) + plan.padded_tokens) *
                static_cast<double>(config_.kv_bytes_per_slot);
            const double kv_read_us = kv_read_bytes / (config_.hw.vram_bandwidth_gbps * 1e3);
            const double compute_us = static_cast<double>(config_.num_model_layers) *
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

        struct RankedCandidate {
            std::size_t orig_idx;
            double prob;
            std::uint32_t layer_id;
            std::uint32_t expert_id;
            std::uint64_t raw_bytes;
            std::uint64_t aligned_bytes;
            double ddr5_us;
            double pcie_us;
            double effective_us;
            bool request_pin;
        };

        std::vector<RankedCandidate> eligible;
        eligible.reserve(candidates.size());

        for (std::size_t i = 0u; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            if (c.already_gpu_resident) { ++plan.already_resident_count; continue; }
            if (!c.mirrored_in_zen5_ddr5) { ++plan.ssd_spill_rejected_count; continue; }
            if (c.raw_size_bytes == 0ULL) continue;

            const std::uint64_t aligned = zerocopy_tree_shadow_detail::align_up_u64(
                c.raw_size_bytes, config_.hw.zen5_page_align_bytes);
            const double ddr5_us = (static_cast<double>(aligned) / config_.hw.zen5_ddr5_bandwidth_gbps) / 1e3;
            const double pcie_us = (static_cast<double>(aligned) / config_.hw.pcie_h2d_bandwidth_gbps) / 1e3;
            const double effective_us = (std::max)(ddr5_us, pcie_us) + config_.hw.dma_setup_overhead_us;
            if (!std::isfinite(effective_us)) {
                ++plan.window_deferred_count;
                continue;
            }

            eligible.push_back(RankedCandidate{
                i, zerocopy_tree_shadow_detail::clamp_unit(c.predicted_routing_prob),
                c.layer_id, c.expert_id, c.raw_size_bytes, aligned,
                ddr5_us, pcie_us, effective_us, c.request_fast_cache_pin});
        }

        std::sort(eligible.begin(), eligible.end(), [](const RankedCandidate& a, const RankedCandidate& b) noexcept {
            if (a.prob != b.prob) return a.prob > b.prob;
            if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
            if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
            return a.orig_idx < b.orig_idx;
        });

        plan.eligible_candidate_count = static_cast<std::uint32_t>(eligible.size());
        for (const auto& rc : eligible) plan.total_requested_pcie_us += rc.effective_us;

        std::uint64_t remaining_pin_bytes = (existing_pinned_bytes <= plan.fast_cache_pin_cap_bytes)
                                                ? (plan.fast_cache_pin_cap_bytes - existing_pinned_bytes)
                                                : 0ULL;
        std::uint64_t remaining_step_bytes = config_.max_prefetch_bytes_per_step;
        std::uint64_t remaining_vram_bytes = config_.available_vram_prefetch_budget_bytes;
        double used_window_us = 0.0;

        plan.scheduled_experts.reserve(std::min<std::size_t>(eligible.size(), config_.max_prefetch_experts_per_step));
        for (const auto& rc : eligible) {
            if (plan.scheduled_expert_count >= config_.max_prefetch_experts_per_step ||
                rc.aligned_bytes > remaining_step_bytes || rc.aligned_bytes > remaining_vram_bytes) {
                ++plan.window_deferred_count;
                continue;
            }
            const bool fits_strict = (used_window_us + rc.effective_us <= plan.verify_window_us + 1e-9);
            const bool can_tail_spill = config_.allow_tail_spill_into_next_step &&
                                        (used_window_us < plan.verify_window_us - 1e-9);
            if (!fits_strict && !can_tail_spill) {
                ++plan.window_deferred_count;
                continue;
            }

            ZeroCopyTreeShadowPrefetchTarget target = ZeroCopyTreeShadowPrefetchTarget::Skipped;
            if (rc.request_pin && rc.aligned_bytes <= remaining_pin_bytes) {
                target = ZeroCopyTreeShadowPrefetchTarget::FastCachePinned;
                remaining_pin_bytes -= rc.aligned_bytes;
                plan.newly_pinned_bytes = sota_common::saturating_add_u64(plan.newly_pinned_bytes, rc.aligned_bytes);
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

            plan.scheduled_experts.push_back(ZeroCopyTreeShadowPrefetchEntry{
                rc.expert_id, rc.layer_id, rc.raw_bytes, rc.aligned_bytes,
                rc.prob, rc.ddr5_us, rc.pcie_us, rc.effective_us, target});
            ++plan.scheduled_expert_count;
            plan.total_scheduled_aligned_bytes =
                sota_common::saturating_add_u64(plan.total_scheduled_aligned_bytes, rc.aligned_bytes);
        }

        plan.total_pinned_bytes_after =
            sota_common::saturating_add_u64(plan.existing_pinned_bytes, plan.newly_pinned_bytes);
        plan.pin_cap_respected = (plan.total_pinned_bytes_after <= plan.fast_cache_pin_cap_bytes);
        plan.scheduled_pcie_us = used_window_us;
        plan.hidden_pcie_us = (std::min)(plan.scheduled_pcie_us, plan.verify_window_us);
        plan.exposed_pcie_us = (std::max)(0.0, plan.scheduled_pcie_us - plan.verify_window_us);
        plan.hidden_pcie_latency_ratio =
            (plan.total_requested_pcie_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(plan.hidden_pcie_us / plan.total_requested_pcie_us)
                : 1.0;
        plan.scheduled_overlap_ratio =
            (plan.scheduled_pcie_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(plan.hidden_pcie_us / plan.scheduled_pcie_us)
                : 1.0;
        plan.verify_window_utilization =
            (plan.verify_window_us > 0.0)
                ? zerocopy_tree_shadow_detail::clamp_unit(plan.hidden_pcie_us / plan.verify_window_us)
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
