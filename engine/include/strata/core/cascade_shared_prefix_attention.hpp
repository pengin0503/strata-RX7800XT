#pragma once
// engine/include/strata/core/cascade_shared_prefix_attention.hpp
//
// Pack 24 Lane 3 (SOTA Inference Import — Wave 6-1):
// Cascade Shared-Prefix Attention Planner (FlashInfer Cascade Attention style)
// for multi-level shared KV prefixes:
//   - L0: System Prompt prefix (shared across batch or top-level cohort)
//   - L1: Shared RAG / Codebase Context prefix (shared across sub-cohorts)
//   - L2: Unique Request Suffix (per-request private KV tokens)
//
// Hardware targets supported:
//   - RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB MALL / 52 MiB safe cap, 16 GiB VRAM)
//   - RTX 3060   (sm_86,   Warp32, 28 SMs,  3 MiB L2,                     12 GiB VRAM)
//   - Dual-GPU 28 GiB mode (RX 7800 XT + RTX 3060 = 88 compute units, 55 MiB cache cap)
//
// Non-negotiable safety invariants:
//   - Header-only C++20 in namespace strata::core.
//   - Dynamic runtime env toggle STRATA_CASCADE_PREFIX_ATTN via
//     cascade_prefix_attn_enabled() (default OFF, NEVER static-const cached).
//   - STRATA_KV_FP8=0 enforced (FP8 KV explicitly rejected via config & env).
//   - STRATA_HC_Q8=0 enforced (HC Q8 explicitly rejected via config & env).
//   - 0-SSD PASS enforced (zero SSD spill/swap on hot path).
//   - GDN Linear-Only bypass (skip GDN linear recurrence layers; apply ONLY to
//     Softmax attention layers).

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvCascadePrefixAttn = "STRATA_CASCADE_PREFIX_ATTN";
inline constexpr const char* kEnvCascadeKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvCascadeHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvCascadeAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

inline constexpr std::uint32_t kCascadeNoParentNode = 0xFFFFFFFFu;

// Hardware constants
inline constexpr std::uint64_t kCascadeRx7800XtMallRawBytes = 64ULL << 20;      // 64 MiB MALL
inline constexpr std::uint64_t kCascadeRx7800XtMallSafeCapBytes = 52ULL << 20;  // 52 MiB safe cap
inline constexpr std::uint64_t kCascadeRx7800XtVramBytes = 16ULL << 30;         // 16 GiB
inline constexpr std::uint64_t kCascadeRx7800XtSafeVramBytes = 14848ULL << 20;  // 14848 MiB HIP cap

inline constexpr std::uint64_t kCascadeRtx3060L2Bytes = 3ULL << 20;             // 3 MiB L2
inline constexpr std::uint64_t kCascadeRtx3060VramBytes = 12ULL << 30;          // 12 GiB
inline constexpr std::uint64_t kCascadeRtx3060SafeVramBytes = 11264ULL << 20;   // 11 GiB safe cap

inline constexpr std::uint64_t kCascadeDualGpu28GVramBytes = 28ULL << 30;       // 28 GiB combined
inline constexpr std::uint64_t kCascadeDualGpu28GSafeVramBytes =
    kCascadeRx7800XtSafeVramBytes + kCascadeRtx3060SafeVramBytes;

// Dynamic runtime env toggle: reads STRATA_CASCADE_PREFIX_ATTN on every call.
// Default OFF; ONLY exact "1" enables. NEVER static-const cached.
inline bool cascade_prefix_attn_enabled() noexcept {
    return env_flag_enabled(kEnvCascadePrefixAttn);
}

namespace cascade_env_detail {
inline bool is_guard_env_disabled_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}
}  // namespace cascade_env_detail

// Fail-closed runtime guardrail checks: any value other than unset/"0"/"false"/"off"/"no"
// is treated as requesting the forbidden feature.
inline bool cascade_kv_fp8_env_requested() noexcept {
    return !cascade_env_detail::is_guard_env_disabled_or_unset(kEnvCascadeKvFp8);
}

inline bool cascade_hc_q8_env_requested() noexcept {
    return !cascade_env_detail::is_guard_env_disabled_or_unset(kEnvCascadeHcQ8);
}

inline bool cascade_ssd_spill_env_requested() noexcept {
    return !cascade_env_detail::is_guard_env_disabled_or_unset(kEnvCascadeAllowSsdSpill);
}

enum class CascadeHardwareTarget : std::uint8_t {
    Rx7800Xt = 0,
    Rtx3060 = 1,
    DualGpu28G = 2,
};

inline constexpr bool is_valid_cascade_hardware_target(CascadeHardwareTarget target) noexcept {
    return target == CascadeHardwareTarget::Rx7800Xt ||
           target == CascadeHardwareTarget::Rtx3060 ||
           target == CascadeHardwareTarget::DualGpu28G;
}

struct CascadeHardwareSpec {
    CascadeHardwareTarget target = CascadeHardwareTarget::Rx7800Xt;
    const char* name = "RX 7800 XT";
    const char* arch_tag = "gfx1101";
    std::uint32_t wave_or_warp_size = 32u;
    std::uint32_t compute_units = 60u;
    std::uint32_t primary_compute_units = 60u;
    std::uint32_t secondary_compute_units = 0u;
    std::uint64_t raw_cache_bytes = kCascadeRx7800XtMallRawBytes;
    std::uint64_t safe_cache_cap_bytes = kCascadeRx7800XtMallSafeCapBytes;
    std::uint64_t vram_bytes = kCascadeRx7800XtVramBytes;
    std::uint64_t safe_vram_budget_bytes = kCascadeRx7800XtSafeVramBytes;
    double memory_bandwidth_gbps = 624.0;
    std::uint32_t default_threads_per_block = 128u;
    std::uint32_t default_kv_chunk_tokens = 64u;
    std::uint32_t default_q_tile_requests = 32u;
    std::uint32_t max_shared_mem_per_block_bytes = 65536u;
};

inline constexpr CascadeHardwareSpec cascade_hardware_spec(CascadeHardwareTarget target) noexcept {
    switch (target) {
        case CascadeHardwareTarget::Rx7800Xt:
            return CascadeHardwareSpec{
                CascadeHardwareTarget::Rx7800Xt,
                "RX 7800 XT",
                "gfx1101",
                32u,
                60u,
                60u,
                0u,
                kCascadeRx7800XtMallRawBytes,
                kCascadeRx7800XtMallSafeCapBytes,
                kCascadeRx7800XtVramBytes,
                kCascadeRx7800XtSafeVramBytes,
                624.0,
                128u,
                64u,
                32u,
                65536u,
            };
        case CascadeHardwareTarget::Rtx3060:
            return CascadeHardwareSpec{
                CascadeHardwareTarget::Rtx3060,
                "RTX 3060",
                "sm_86",
                32u,
                28u,
                28u,
                0u,
                kCascadeRtx3060L2Bytes,
                kCascadeRtx3060L2Bytes,
                kCascadeRtx3060VramBytes,
                kCascadeRtx3060SafeVramBytes,
                360.0,
                128u,
                64u,
                16u,
                49152u,
            };
        case CascadeHardwareTarget::DualGpu28G:
            return CascadeHardwareSpec{
                CascadeHardwareTarget::DualGpu28G,
                "Dual-GPU 28G (RX 7800 XT + RTX 3060)",
                "gfx1101+sm_86",
                32u,
                88u,
                60u,
                28u,
                kCascadeRx7800XtMallRawBytes + kCascadeRtx3060L2Bytes,
                kCascadeRx7800XtMallSafeCapBytes + kCascadeRtx3060L2Bytes,
                kCascadeDualGpu28GVramBytes,
                kCascadeDualGpu28GSafeVramBytes,
                984.0,
                128u,
                64u,
                32u,
                49152u,
            };
    }
    return cascade_hardware_spec(CascadeHardwareTarget::Rx7800Xt);
}

enum class CascadeKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
    Fp32 = 4,
    Fp8E4M3 = 5,  // Explicitly REJECTED (STRATA_KV_FP8=0)
    Fp8E5M2 = 6,  // Explicitly REJECTED (STRATA_KV_FP8=0)
};

inline constexpr bool is_valid_cascade_kv_dtype(CascadeKvDtype dtype) noexcept {
    switch (dtype) {
        case CascadeKvDtype::Fp16:
        case CascadeKvDtype::Bf16:
        case CascadeKvDtype::Q8_0:
        case CascadeKvDtype::Q4_0:
        case CascadeKvDtype::Fp32:
        case CascadeKvDtype::Fp8E4M3:
        case CascadeKvDtype::Fp8E5M2:
            return true;
    }
    return false;
}

inline constexpr bool is_fp8_kv_dtype(CascadeKvDtype dtype) noexcept {
    return dtype == CascadeKvDtype::Fp8E4M3 || dtype == CascadeKvDtype::Fp8E5M2;
}

inline constexpr double kv_bytes_per_element(CascadeKvDtype dtype) noexcept {
    switch (dtype) {
        case CascadeKvDtype::Fp16:
        case CascadeKvDtype::Bf16:
            return 2.0;
        case CascadeKvDtype::Q8_0:
            return 34.0 / 32.0;  // 32 int8 + 2B fp16 scale
        case CascadeKvDtype::Q4_0:
            return 18.0 / 32.0;  // 16B packed nibbles + 2B fp16 scale
        case CascadeKvDtype::Fp32:
            return 4.0;
        case CascadeKvDtype::Fp8E4M3:
        case CascadeKvDtype::Fp8E5M2:
            return 1.0;
    }
    return 2.0;
}

enum class CascadeLayerKind : std::uint8_t {
    SoftmaxAttention = 0,
    GdnLinearRecurrence = 1,
    MlaAttention = 2,
    Unknown = 3,
};

inline constexpr bool is_valid_cascade_layer_kind(CascadeLayerKind kind) noexcept {
    switch (kind) {
        case CascadeLayerKind::SoftmaxAttention:
        case CascadeLayerKind::GdnLinearRecurrence:
        case CascadeLayerKind::MlaAttention:
        case CascadeLayerKind::Unknown:
            return true;
    }
    return false;
}

inline constexpr bool is_cascade_eligible_layer(CascadeLayerKind kind) noexcept {
    return kind == CascadeLayerKind::SoftmaxAttention;
}

enum class CascadeLevel : std::uint8_t {
    L0System = 0,
    L1SharedContext = 1,
    L2UniqueSuffix = 2,
};

enum class CascadePlanStatus : std::uint8_t {
    Planned = 0,
    DisabledByEnv = 1,
    BypassedGdnLinearLayer = 2,
    BypassedUnsupportedLayer = 3,
    RejectedFp8Kv = 4,
    RejectedHcQ8 = 5,
    RejectedZeroSsdViolation = 6,
    RejectedInvalidConfig = 7,
    FallbackNoSharedPrefix = 8,
};

inline constexpr const char* cascade_plan_status_name(CascadePlanStatus status) noexcept {
    switch (status) {
        case CascadePlanStatus::Planned:
            return "Planned";
        case CascadePlanStatus::DisabledByEnv:
            return "DisabledByEnv";
        case CascadePlanStatus::BypassedGdnLinearLayer:
            return "BypassedGdnLinearLayer";
        case CascadePlanStatus::BypassedUnsupportedLayer:
            return "BypassedUnsupportedLayer";
        case CascadePlanStatus::RejectedFp8Kv:
            return "RejectedFp8Kv";
        case CascadePlanStatus::RejectedHcQ8:
            return "RejectedHcQ8";
        case CascadePlanStatus::RejectedZeroSsdViolation:
            return "RejectedZeroSsdViolation";
        case CascadePlanStatus::RejectedInvalidConfig:
            return "RejectedInvalidConfig";
        case CascadePlanStatus::FallbackNoSharedPrefix:
            return "FallbackNoSharedPrefix";
    }
    return "Unknown";
}

struct CascadeRequestTokens {
    std::uint32_t request_id = 0u;
    std::vector<std::uint32_t> tokens;
};

struct CascadePrefixNode {
    std::uint32_t node_id = 0u;
    std::uint32_t parent_node_id = kCascadeNoParentNode;
    CascadeLevel level = CascadeLevel::L2UniqueSuffix;
    std::uint32_t token_offset = 0u;
    std::uint32_t token_count = 0u;
    std::vector<std::uint32_t> request_indices;
    std::vector<std::uint32_t> request_ids;
    std::uint64_t prefix_hash = 0u;
};

struct CascadeRequestBreakdown {
    std::uint32_t request_id = 0u;
    std::uint32_t l0_node_id = kCascadeNoParentNode;
    std::uint32_t l1_node_id = kCascadeNoParentNode;
    std::uint32_t l2_node_id = kCascadeNoParentNode;
    std::uint32_t l0_tokens = 0u;
    std::uint32_t l1_tokens = 0u;
    std::uint32_t l2_tokens = 0u;
    std::uint32_t total_tokens = 0u;
};

struct CascadePrefixTree {
    std::vector<CascadePrefixNode> l0_nodes;
    std::vector<CascadePrefixNode> l1_nodes;
    std::vector<CascadePrefixNode> l2_nodes;
    std::vector<CascadeRequestBreakdown> request_breakdowns;
    std::uint64_t total_logical_tokens = 0u;
    std::uint64_t total_unique_kv_tokens = 0u;
    std::uint32_t active_levels = 0u;
};

namespace cascade_detail {

inline bool is_neg_inf(float x) noexcept {
    return std::isinf(x) && x < 0.0f;
}

inline bool is_pos_inf(float x) noexcept {
    return std::isinf(x) && x > 0.0f;
}

inline std::uint32_t align_down_u32(std::uint32_t val, std::uint32_t align) noexcept {
    if (align <= 1u) {
        return val;
    }
    return (val / align) * align;
}

inline std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (b == 0u || a == 0u) {
        return 0u;
    }
    return 1u + ((a - 1u) / b);
}

inline std::uint32_t sat_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (a > std::numeric_limits<std::uint32_t>::max() - b) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return a + b;
}

inline std::uint32_t sat_mul_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<std::uint32_t>::max() / b) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return a * b;
}

inline std::uint64_t hash_token_slice(const std::vector<std::uint32_t>& tokens,
                                      std::uint32_t offset,
                                      std::uint32_t count) noexcept {
    constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    std::uint64_t h = kFnvOffset;
    if (static_cast<std::size_t>(offset) >= tokens.size()) {
        return h;
    }
    const std::size_t avail = tokens.size() - static_cast<std::size_t>(offset);
    const std::size_t end =
        static_cast<std::size_t>(offset) + std::min<std::size_t>(avail, static_cast<std::size_t>(count));
    for (std::size_t i = static_cast<std::size_t>(offset); i < end; ++i) {
        std::uint32_t tok = tokens[i];
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<std::uint64_t>((tok >> (b * 8)) & 0xFFu);
            h *= kFnvPrime;
        }
    }
    return h;
}

inline std::uint32_t compute_lcp_from(const std::vector<CascadeRequestTokens>& requests,
                                      const std::vector<std::uint32_t>& req_indices,
                                      std::uint32_t start_offset) noexcept {
    if (req_indices.empty()) {
        return 0u;
    }
    const auto& first_toks = requests[req_indices[0]].tokens;
    if (first_toks.size() <= start_offset) {
        return 0u;
    }
    std::size_t max_len = first_toks.size() - start_offset;
    for (std::size_t idx = 1u; idx < req_indices.size(); ++idx) {
        const auto& toks = requests[req_indices[idx]].tokens;
        if (toks.size() <= start_offset) {
            return 0u;
        }
        const std::size_t avail = toks.size() - start_offset;
        if (avail < max_len) {
            max_len = avail;
        }
        std::size_t matched = 0u;
        while (matched < max_len &&
               first_toks[start_offset + matched] == toks[start_offset + matched]) {
            ++matched;
        }
        max_len = matched;
        if (max_len == 0u) {
            return 0u;
        }
    }
    return static_cast<std::uint32_t>(max_len);
}

inline bool all_finite(const std::vector<float>& vec) noexcept {
    for (float v : vec) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

}  // namespace cascade_detail

// Exact 3-level prefix tree decomposition:
//   L0: System Prompt shared prefix(es) (root-level cohorts with fanout >= 2)
//   L1: Shared RAG / Codebase Context prefix(es) (sub-cohorts under L0 with fanout >= 2)
//   L2: Unique Request Suffix (remaining per-request tokens)
//
// Invariant: for every request r,
//   breakdown[r].l0_tokens + breakdown[r].l1_tokens + breakdown[r].l2_tokens == requests[r].tokens.size().
inline CascadePrefixTree decompose_prefix_tree(
    const std::vector<CascadeRequestTokens>& requests,
    std::uint32_t min_shared_tokens = 1u,
    std::uint32_t page_align_tokens = 1u) {
    CascadePrefixTree tree;
    const std::size_t n = requests.size();
    if (n == 0u) {
        return tree;
    }

    const std::uint32_t eff_min_shared = std::max<std::uint32_t>(1u, min_shared_tokens);
    const std::uint32_t eff_align = std::max<std::uint32_t>(1u, page_align_tokens);
    const std::uint32_t key_len = std::max<std::uint32_t>(eff_min_shared, eff_align);

    tree.request_breakdowns.resize(n);
    for (std::size_t i = 0u; i < n; ++i) {
        tree.request_breakdowns[i].request_id = requests[i].request_id;
        tree.request_breakdowns[i].total_tokens =
            static_cast<std::uint32_t>(requests[i].tokens.size());
        tree.total_logical_tokens += requests[i].tokens.size();
    }

    std::uint32_t next_node_id = 0u;

    // Helper to create a node with populated request_ids and hash.
    auto make_node = [&](CascadeLevel level,
                         std::uint32_t parent_id,
                         std::uint32_t offset,
                         std::uint32_t count,
                         std::vector<std::uint32_t> req_indices) -> CascadePrefixNode {
        CascadePrefixNode node;
        node.node_id = next_node_id++;
        node.parent_node_id = parent_id;
        node.level = level;
        node.token_offset = offset;
        node.token_count = count;
        node.request_indices = std::move(req_indices);
        node.request_ids.reserve(node.request_indices.size());
        for (std::uint32_t ri : node.request_indices) {
            node.request_ids.push_back(requests[ri].request_id);
        }
        if (!node.request_indices.empty() && count > 0u) {
            node.prefix_hash = cascade_detail::hash_token_slice(
                requests[node.request_indices[0]].tokens, offset, count);
        }
        return node;
    };

    // Step 1: L0 System Prefix detection (only possible when n >= 2).
    if (n >= 2u) {
        std::vector<std::uint32_t> all_indices;
        all_indices.reserve(n);
        for (std::size_t i = 0u; i < n; ++i) {
            all_indices.push_back(static_cast<std::uint32_t>(i));
        }

        const std::uint32_t raw_lcp_all = cascade_detail::compute_lcp_from(requests, all_indices, 0u);
        const std::uint32_t aligned_lcp_all = cascade_detail::align_down_u32(raw_lcp_all, eff_align);

        if (aligned_lcp_all >= eff_min_shared) {
            CascadePrefixNode l0 = make_node(
                CascadeLevel::L0System, kCascadeNoParentNode, 0u, aligned_lcp_all, all_indices);
            for (std::uint32_t ri : l0.request_indices) {
                tree.request_breakdowns[ri].l0_node_id = l0.node_id;
                tree.request_breakdowns[ri].l0_tokens = l0.token_count;
            }
            tree.total_unique_kv_tokens += l0.token_count;
            tree.l0_nodes.push_back(std::move(l0));
        } else {
            // Partition into multiple L0 cohorts by their leading key_len tokens.
            std::map<std::vector<std::uint32_t>, std::vector<std::uint32_t>> l0_groups;
            for (std::size_t i = 0u; i < n; ++i) {
                if (requests[i].tokens.size() >= key_len) {
                    std::vector<std::uint32_t> key(
                        requests[i].tokens.begin(),
                        requests[i].tokens.begin() + static_cast<std::ptrdiff_t>(key_len));
                    l0_groups[std::move(key)].push_back(static_cast<std::uint32_t>(i));
                }
            }
            for (auto& kv : l0_groups) {
                auto& group = kv.second;
                if (group.size() < 2u) {
                    continue;
                }
                const std::uint32_t raw_lcp = cascade_detail::compute_lcp_from(requests, group, 0u);
                const std::uint32_t aligned_lcp = cascade_detail::align_down_u32(raw_lcp, eff_align);
                if (aligned_lcp >= eff_min_shared) {
                    CascadePrefixNode l0 = make_node(
                        CascadeLevel::L0System, kCascadeNoParentNode, 0u, aligned_lcp, group);
                    for (std::uint32_t ri : l0.request_indices) {
                        tree.request_breakdowns[ri].l0_node_id = l0.node_id;
                        tree.request_breakdowns[ri].l0_tokens = l0.token_count;
                    }
                    tree.total_unique_kv_tokens += l0.token_count;
                    tree.l0_nodes.push_back(std::move(l0));
                }
            }
        }

        // Step 2: L1 Shared RAG / Codebase Context detection under each L0 node.
        for (const auto& l0 : tree.l0_nodes) {
            const std::uint32_t offset1 = l0.token_offset + l0.token_count;
            std::map<std::vector<std::uint32_t>, std::vector<std::uint32_t>> l1_groups;
            for (std::uint32_t ri : l0.request_indices) {
                const auto& toks = requests[ri].tokens;
                const std::size_t off1_sz = static_cast<std::size_t>(offset1);
                const std::size_t key_sz = static_cast<std::size_t>(key_len);
                if (toks.size() >= off1_sz && (toks.size() - off1_sz) >= key_sz) {
                    std::vector<std::uint32_t> key(
                        toks.begin() + static_cast<std::ptrdiff_t>(off1_sz),
                        toks.begin() + static_cast<std::ptrdiff_t>(off1_sz + key_sz));
                    l1_groups[std::move(key)].push_back(ri);
                }
            }
            for (auto& kv : l1_groups) {
                auto& sub = kv.second;
                if (sub.size() < 2u) {
                    continue;
                }
                const std::uint32_t raw_lcp =
                    cascade_detail::compute_lcp_from(requests, sub, offset1);
                const std::uint32_t aligned_lcp = cascade_detail::align_down_u32(raw_lcp, eff_align);
                if (aligned_lcp >= eff_min_shared) {
                    CascadePrefixNode l1 = make_node(
                        CascadeLevel::L1SharedContext, l0.node_id, offset1, aligned_lcp, sub);
                    for (std::uint32_t ri : l1.request_indices) {
                        tree.request_breakdowns[ri].l1_node_id = l1.node_id;
                        tree.request_breakdowns[ri].l1_tokens = l1.token_count;
                    }
                    tree.total_unique_kv_tokens += l1.token_count;
                    tree.l1_nodes.push_back(std::move(l1));
                }
            }
        }
    }

    // Step 3: L2 Unique Request Suffix for every request.
    for (std::size_t i = 0u; i < n; ++i) {
        auto& bd = tree.request_breakdowns[i];
        const std::uint32_t offset2 = bd.l0_tokens + bd.l1_tokens;
        const std::uint32_t l2_len =
            (bd.total_tokens >= offset2) ? (bd.total_tokens - offset2) : 0u;
        const std::uint32_t parent_id =
            (bd.l1_node_id != kCascadeNoParentNode) ? bd.l1_node_id : bd.l0_node_id;

        CascadePrefixNode l2 = make_node(
            CascadeLevel::L2UniqueSuffix,
            parent_id,
            offset2,
            l2_len,
            std::vector<std::uint32_t>{static_cast<std::uint32_t>(i)});
        bd.l2_node_id = l2.node_id;
        bd.l2_tokens = l2.token_count;
        tree.total_unique_kv_tokens += l2.token_count;
        tree.l2_nodes.push_back(std::move(l2));
    }

    std::uint32_t levels = 0u;
    if (!tree.l0_nodes.empty()) {
        ++levels;
    }
    if (!tree.l1_nodes.empty()) {
        ++levels;
    }
    bool any_l2_tokens = false;
    for (const auto& l2 : tree.l2_nodes) {
        if (l2.token_count > 0u) {
            any_l2_tokens = true;
            break;
        }
    }
    if (any_l2_tokens) {
        ++levels;
    }
    tree.active_levels = levels;

    return tree;
}

// ============================================================================
// Exact Online Log-Sum-Exp (LSE) Merge Math (FlashInfer Cascade Attention)
// ============================================================================

struct CascadeLseState {
    std::vector<float> out;
    float lse = -std::numeric_limits<float>::infinity();
    bool valid = true;

    static CascadeLseState empty(std::size_t head_dim) {
        CascadeLseState s;
        s.out.assign(head_dim, 0.0f);
        s.lse = -std::numeric_limits<float>::infinity();
        s.valid = true;
        return s;
    }
};

struct CascadeLseMergeResult {
    CascadeLseState state;
    bool ok = false;
    bool had_nonfinite_input = false;
    bool dimension_mismatch = false;
    float weight_a = 0.0f;
    float weight_b = 0.0f;
};

// Merges two partial attention states (O_a, LSE_a) and (O_b, LSE_b) using exact
// online Log-Sum-Exp reduction in double precision:
//   m        = max(LSE_a, LSE_b)
//   LSE_m    = m + log1p(exp(-|LSE_a - LSE_b|))
//   w_a      = exp(LSE_a - LSE_m)
//   w_b      = exp(LSE_b - LSE_m)
//   O_merged = w_a * O_a + w_b * O_b
//
// Safety guards:
//   - -inf LSE represents a valid empty/fully-masked partition (identity element).
//   - NaN or +inf in LSE, or any NaN/±inf in an active partition's output vector,
//     is explicitly caught and rejected (ok = false, had_nonfinite_input = true).
//   - Empty or mismatched output dimensions are rejected cleanly.
inline CascadeLseMergeResult merge_lse_states(const CascadeLseState& a,
                                              const CascadeLseState& b) {
    CascadeLseMergeResult res;

    if (a.out.empty() || b.out.empty() || a.out.size() != b.out.size()) {
        res.ok = false;
        res.dimension_mismatch = true;
        res.state.valid = false;
        return res;
    }

    const std::size_t dim = a.out.size();
    res.state = CascadeLseState::empty(dim);

    if (!a.valid || !b.valid) {
        res.ok = false;
        res.state.valid = false;
        return res;
    }

    if (std::isnan(a.lse) || std::isnan(b.lse) ||
        cascade_detail::is_pos_inf(a.lse) || cascade_detail::is_pos_inf(b.lse)) {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state.valid = false;
        return res;
    }

    const bool a_empty = cascade_detail::is_neg_inf(a.lse);
    const bool b_empty = cascade_detail::is_neg_inf(b.lse);

    if (!a_empty && !cascade_detail::all_finite(a.out)) {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state.valid = false;
        return res;
    }
    if (!b_empty && !cascade_detail::all_finite(b.out)) {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state.valid = false;
        return res;
    }

    if (a_empty && b_empty) {
        res.ok = true;
        res.state = CascadeLseState::empty(dim);
        res.weight_a = 0.0f;
        res.weight_b = 0.0f;
        return res;
    }
    if (a_empty) {
        res.ok = true;
        res.state = b;
        res.state.valid = true;
        res.weight_a = 0.0f;
        res.weight_b = 1.0f;
        return res;
    }
    if (b_empty) {
        res.ok = true;
        res.state = a;
        res.state.valid = true;
        res.weight_a = 1.0f;
        res.weight_b = 0.0f;
        return res;
    }

    const double la = static_cast<double>(a.lse);
    const double lb = static_cast<double>(b.lse);
    const double max_lse = (la >= lb) ? la : lb;
    const double diff = std::fabs(la - lb);
    const double merged_lse_d = max_lse + std::log1p(std::exp(-diff));

    if (!std::isfinite(merged_lse_d)) {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state.valid = false;
        return res;
    }

    const double wa = std::exp(la - merged_lse_d);
    const double wb = std::exp(lb - merged_lse_d);

    res.state.lse = static_cast<float>(merged_lse_d);
    if (!std::isfinite(res.state.lse)) {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state = CascadeLseState::empty(dim);
        res.state.valid = false;
        return res;
    }
    res.weight_a = static_cast<float>(wa);
    res.weight_b = static_cast<float>(wb);

    for (std::size_t k = 0u; k < dim; ++k) {
        const double val = wa * static_cast<double>(a.out[k]) + wb * static_cast<double>(b.out[k]);
        const float fval = static_cast<float>(val);
        if (!std::isfinite(fval)) {
            res.ok = false;
            res.had_nonfinite_input = true;
            res.state = CascadeLseState::empty(dim);
            res.state.valid = false;
            return res;
        }
        res.state.out[k] = fval;
    }

    res.state.valid = true;
    res.ok = true;
    return res;
}

// Multi-state sequential LSE merge (e.g. L0 + L1 + L2, or K split-KV partitions).
inline CascadeLseMergeResult merge_lse_states_multi(const std::vector<CascadeLseState>& states) {
    CascadeLseMergeResult res;
    if (states.empty()) {
        res.ok = false;
        res.dimension_mismatch = true;
        res.state.valid = false;
        return res;
    }
    if (states.size() == 1u) {
        // Validate single state using identity merge with empty state.
        if (states[0].out.empty()) {
            res.ok = false;
            res.dimension_mismatch = true;
            res.state.valid = false;
            return res;
        }
        return merge_lse_states(states[0], CascadeLseState::empty(states[0].out.size()));
    }

    CascadeLseState acc = states[0];
    // Validate acc via first merge.
    for (std::size_t i = 1u; i < states.size(); ++i) {
        CascadeLseMergeResult step = merge_lse_states(acc, states[i]);
        if (!step.ok) {
            return step;
        }
        acc = std::move(step.state);
        res = step;
    }
    res.state = std::move(acc);
    res.ok = true;
    return res;
}

// Reference single-head partition attention (for exact verification of Cascade LSE merging).
// Computes O = softmax(q * K^T * scale) * V and LSE = log(sum_j exp(q * k_j * scale)).
inline CascadeLseState compute_partition_attention_lse(
    const std::vector<float>& query,
    const std::vector<float>& keys,    // [num_tokens * head_dim]
    const std::vector<float>& values,  // [num_tokens * head_dim]
    std::size_t head_dim,
    float scale) {
    if (head_dim == 0u || query.size() != head_dim || !std::isfinite(scale) ||
        keys.size() != values.size() || (keys.size() % head_dim) != 0u ||
        !cascade_detail::all_finite(query) || !cascade_detail::all_finite(keys) ||
        !cascade_detail::all_finite(values)) {
        CascadeLseState bad;
        bad.valid = false;
        return bad;
    }
    const std::size_t num_tokens = keys.size() / head_dim;
    if (num_tokens == 0u) {
        return CascadeLseState::empty(head_dim);
    }

    std::vector<double> logits(num_tokens, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (std::size_t t = 0u; t < num_tokens; ++t) {
        double dot = 0.0;
        const std::size_t base = t * head_dim;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            dot += static_cast<double>(query[d]) * static_cast<double>(keys[base + d]);
        }
        const double s = dot * static_cast<double>(scale);
        if (!std::isfinite(s)) {
            CascadeLseState bad = CascadeLseState::empty(head_dim);
            bad.valid = false;
            return bad;
        }
        logits[t] = s;
        if (s > max_logit) {
            max_logit = s;
        }
    }

    double sum_exp = 0.0;
    std::vector<double> probs(num_tokens, 0.0);
    for (std::size_t t = 0u; t < num_tokens; ++t) {
        const double e = std::exp(logits[t] - max_logit);
        probs[t] = e;
        sum_exp += e;
    }

    CascadeLseState out = CascadeLseState::empty(head_dim);
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        out.valid = false;
        return out;
    }
    out.lse = static_cast<float>(max_logit + std::log(sum_exp));
    if (!std::isfinite(out.lse)) {
        out.valid = false;
        return out;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (std::size_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        for (std::size_t t = 0u; t < num_tokens; ++t) {
            acc += (probs[t] * inv_sum) * static_cast<double>(values[t * head_dim + d]);
        }
        const float fval = static_cast<float>(acc);
        if (!std::isfinite(fval)) {
            out = CascadeLseState::empty(head_dim);
            out.valid = false;
            return out;
        }
        out.out[d] = fval;
    }
    out.valid = true;
    return out;
}

// ============================================================================
// Model Config, Bandwidth Estimator & Split-KV Workgroup/CTA Dispatch Planner
// ============================================================================

struct CascadeModelConfig {
    CascadeHardwareTarget hardware = CascadeHardwareTarget::Rx7800Xt;
    CascadeLayerKind layer_kind = CascadeLayerKind::SoftmaxAttention;
    CascadeKvDtype kv_dtype = CascadeKvDtype::Fp16;
    std::uint32_t num_q_heads = 16u;
    std::uint32_t num_kv_heads = 2u;
    std::uint32_t head_dim = 128u;
    std::uint32_t page_align_tokens = 1u;
    std::uint32_t min_shared_tokens = 1u;

    // Hard safety invariants (must stay false / 0):
    bool hc_q8_enabled = false;
    bool allow_ssd_spill = false;
    std::uint64_t ssd_spill_bytes = 0u;

    // Optional zero-copy pinned host RAM headroom for 0-SSD budget verification.
    std::uint64_t pinned_host_ram_budget_bytes = 0u;

    // Also inspect runtime STRATA_KV_FP8 and STRATA_HC_Q8 environment variables.
    bool check_runtime_env_guardrails = true;
};

inline std::uint64_t cascade_bytes_per_kv_token(const CascadeModelConfig& cfg) noexcept {
    // Exact overflow-safe integer math (avoids float-to-uint64 UB on large configs).
    // 2 tensors (K + V) * num_kv_heads * head_dim * (num / den)
    if (cfg.num_kv_heads == 0u || cfg.head_dim == 0u ||
        !is_valid_cascade_kv_dtype(cfg.kv_dtype) || is_fp8_kv_dtype(cfg.kv_dtype)) {
        return 0u;
    }
    std::uint64_t elems = 0ULL;
    if (!sota_common::checked_mul_u64(
            static_cast<std::uint64_t>(cfg.num_kv_heads),
            static_cast<std::uint64_t>(cfg.head_dim),
            elems)) {
        return 0u;
    }
    std::uint64_t num = 0ULL;
    std::uint64_t den = 1ULL;
    switch (cfg.kv_dtype) {
        case CascadeKvDtype::Fp16:
        case CascadeKvDtype::Bf16:
            num = 4ULL;  // 2 * 2B
            den = 1ULL;
            break;
        case CascadeKvDtype::Q8_0:
            num = 17ULL;  // 2 * 34 / 32 = 17 / 8
            den = 8ULL;
            break;
        case CascadeKvDtype::Q4_0:
            num = 9ULL;  // 2 * 18 / 32 = 9 / 8
            den = 8ULL;
            break;
        case CascadeKvDtype::Fp32:
            num = 8ULL;  // 2 * 4B
            den = 1ULL;
            break;
        case CascadeKvDtype::Fp8E4M3:
        case CascadeKvDtype::Fp8E5M2:
            return 0u;
    }
    std::uint64_t scaled = 0ULL;
    if (!sota_common::checked_mul_u64(elems, num, scaled)) {
        return 0u;
    }
    if (den == 1ULL) {
        return scaled;
    }
    return 1ULL + ((scaled - 1ULL) / den);
}

struct CascadeBandwidthEstimate {
    std::uint64_t bytes_per_kv_token = 0u;
    std::uint64_t naive_kv_bytes = 0u;
    std::uint64_t cascade_kv_bytes = 0u;
    std::uint64_t lse_merge_overhead_bytes = 0u;
    std::uint64_t total_cascade_bytes = 0u;
    std::uint64_t bytes_saved = 0u;
    double savings_ratio = 0.0;
    double effective_bandwidth_multiplier = 1.0;

    std::uint64_t l0_kv_bytes = 0u;
    std::uint64_t l1_kv_bytes = 0u;
    std::uint64_t shared_prefix_kv_bytes = 0u;
    bool l0_fits_fast_cache = true;
    bool l1_fits_fast_cache = true;

    double estimated_naive_time_us = 0.0;
    double estimated_cascade_time_us = 0.0;
};

inline CascadeBandwidthEstimate estimate_cascade_bandwidth(const CascadePrefixTree& tree,
                                                           const CascadeModelConfig& cfg) noexcept {
    CascadeBandwidthEstimate est;
    const CascadeHardwareSpec spec = cascade_hardware_spec(cfg.hardware);
    const std::uint64_t bpt = cascade_bytes_per_kv_token(cfg);
    est.bytes_per_kv_token = bpt;
    if (bpt == 0u || tree.total_logical_tokens == 0u) {
        return est;
    }

    est.naive_kv_bytes = sota_common::saturating_mul_u64(tree.total_logical_tokens, bpt);

    const std::uint32_t q_tile = std::max<std::uint32_t>(1u, spec.default_q_tile_requests);
    std::uint64_t cascade_kv = 0u;

    for (const auto& node : tree.l0_nodes) {
        const std::uint64_t node_bytes =
            sota_common::saturating_mul_u64(static_cast<std::uint64_t>(node.token_count), bpt);
        est.l0_kv_bytes = sota_common::saturating_add_u64(est.l0_kv_bytes, node_bytes);
        const std::uint32_t tiles =
            cascade_detail::ceil_div_u32(static_cast<std::uint32_t>(node.request_indices.size()), q_tile);
        cascade_kv = sota_common::saturating_add_u64(
            cascade_kv,
            sota_common::saturating_mul_u64(node_bytes, static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, tiles))));
    }

    for (const auto& node : tree.l1_nodes) {
        const std::uint64_t node_bytes =
            sota_common::saturating_mul_u64(static_cast<std::uint64_t>(node.token_count), bpt);
        est.l1_kv_bytes = sota_common::saturating_add_u64(est.l1_kv_bytes, node_bytes);
        const std::uint32_t tiles =
            cascade_detail::ceil_div_u32(static_cast<std::uint32_t>(node.request_indices.size()), q_tile);
        cascade_kv = sota_common::saturating_add_u64(
            cascade_kv,
            sota_common::saturating_mul_u64(node_bytes, static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, tiles))));
    }

    for (const auto& node : tree.l2_nodes) {
        const std::uint64_t node_bytes =
            sota_common::saturating_mul_u64(static_cast<std::uint64_t>(node.token_count), bpt);
        cascade_kv = sota_common::saturating_add_u64(cascade_kv, node_bytes);
    }

    est.shared_prefix_kv_bytes = sota_common::saturating_add_u64(est.l0_kv_bytes, est.l1_kv_bytes);
    est.l0_fits_fast_cache = (est.l0_kv_bytes <= spec.safe_cache_cap_bytes);
    est.l1_fits_fast_cache = (est.shared_prefix_kv_bytes <= spec.safe_cache_cap_bytes);

    // LSE partial state write + read traffic for requests spanning >= 2 non-empty levels.
    const std::uint64_t state_elems = sota_common::saturating_mul_u64(
        static_cast<std::uint64_t>(cfg.num_q_heads),
        static_cast<std::uint64_t>(cfg.head_dim) + 1ULL);
    const std::uint64_t state_bytes_per_req_level =
        sota_common::saturating_mul_u64(state_elems, static_cast<std::uint64_t>(sizeof(float)));
    std::uint64_t merge_bytes = 0u;
    for (const auto& bd : tree.request_breakdowns) {
        std::uint32_t non_empty_levels = 0u;
        if (bd.l0_tokens > 0u) {
            ++non_empty_levels;
        }
        if (bd.l1_tokens > 0u) {
            ++non_empty_levels;
        }
        if (bd.l2_tokens > 0u) {
            ++non_empty_levels;
        }
        if (non_empty_levels >= 2u) {
            // Write partial states + read them during LSE merge (2x traffic).
            const std::uint64_t req_merge = sota_common::saturating_mul_u64(
                sota_common::saturating_mul_u64(static_cast<std::uint64_t>(non_empty_levels),
                                            state_bytes_per_req_level),
                2ULL);
            merge_bytes = sota_common::saturating_add_u64(merge_bytes, req_merge);
        }
    }

    est.cascade_kv_bytes = cascade_kv;
    est.lse_merge_overhead_bytes = merge_bytes;
    est.total_cascade_bytes = sota_common::saturating_add_u64(cascade_kv, merge_bytes);

    if (est.naive_kv_bytes > est.total_cascade_bytes) {
        est.bytes_saved = est.naive_kv_bytes - est.total_cascade_bytes;
        est.savings_ratio =
            static_cast<double>(est.bytes_saved) / static_cast<double>(est.naive_kv_bytes);
    } else {
        est.bytes_saved = 0u;
        est.savings_ratio = 0.0;
    }

    if (est.total_cascade_bytes > 0u) {
        est.effective_bandwidth_multiplier =
            static_cast<double>(est.naive_kv_bytes) / static_cast<double>(est.total_cascade_bytes);
    } else {
        est.effective_bandwidth_multiplier = 1.0;
    }

    // Time in microseconds: bytes / (GB/s * 1e3) = bytes / (1e9 B/s) * 1e6 us = bytes / (GB/s * 1000).
    if (spec.memory_bandwidth_gbps > 0.0) {
        const double bytes_per_us = spec.memory_bandwidth_gbps * 1000.0;
        est.estimated_naive_time_us = static_cast<double>(est.naive_kv_bytes) / bytes_per_us;
        est.estimated_cascade_time_us = static_cast<double>(est.total_cascade_bytes) / bytes_per_us;
    }

    return est;
}

struct CascadeNodeDispatch {
    std::uint32_t node_id = 0u;
    CascadeLevel level = CascadeLevel::L2UniqueSuffix;
    std::uint32_t token_count = 0u;
    std::uint32_t batch_fanout = 0u;
    std::uint32_t num_kv_splits = 0u;
    std::uint32_t kv_chunk_tokens = 0u;
    std::uint32_t grid_x = 0u;  // Q-tile / GQA group blocks
    std::uint32_t grid_y = 0u;  // KV split dimension
    std::uint32_t grid_z = 0u;  // KV head dimension
    std::uint32_t block_x = 128u;
    std::uint32_t shared_mem_bytes = 0u;
    std::uint32_t total_workgroups = 0u;
    std::uint32_t primary_gpu_workgroups = 0u;
    std::uint32_t secondary_gpu_workgroups = 0u;
    bool uses_lse_split_merge = false;
};

struct CascadeDispatchPlan {
    CascadeHardwareSpec hardware;
    std::vector<CascadeNodeDispatch> node_dispatches;
    std::uint32_t total_workgroups = 0u;
    std::uint32_t total_primary_gpu_workgroups = 0u;
    std::uint32_t total_secondary_gpu_workgroups = 0u;
    std::uint32_t lse_merge_workgroups = 0u;
    bool requires_lse_merge_pass = false;
};

inline CascadeDispatchPlan build_cascade_dispatch_plan(const CascadePrefixTree& tree,
                                                       const CascadeModelConfig& cfg) {
    CascadeDispatchPlan plan;
    plan.hardware = cascade_hardware_spec(cfg.hardware);
    const auto& spec = plan.hardware;

    const std::uint32_t gqa_ratio =
        (cfg.num_kv_heads > 0u) ? (cfg.num_q_heads / cfg.num_kv_heads) : 1u;
    const std::uint32_t kv_chunk = std::max<std::uint32_t>(16u, spec.default_kv_chunk_tokens);
    const std::uint32_t q_tile = std::max<std::uint32_t>(1u, spec.default_q_tile_requests);
    const std::uint32_t target_wgs = spec.compute_units * 2u;  // 2 WGs/CU or SM target

    auto plan_node = [&](const CascadePrefixNode& node) {
        if (node.token_count == 0u || node.request_indices.empty()) {
            return;
        }
        CascadeNodeDispatch d;
        d.node_id = node.node_id;
        d.level = node.level;
        d.token_count = node.token_count;
        d.batch_fanout = static_cast<std::uint32_t>(node.request_indices.size());
        d.kv_chunk_tokens = kv_chunk;
        d.block_x = spec.default_threads_per_block;

        const std::uint32_t q_tiles =
            std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(d.batch_fanout, q_tile));
        // Each WG handles one KV head and up to 4 GQA query heads per Q-tile.
        const std::uint32_t q_head_groups =
            std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(gqa_ratio, 4u));
        d.grid_x = cascade_detail::sat_mul_u32(q_tiles, q_head_groups);
        d.grid_z = std::max<std::uint32_t>(1u, cfg.num_kv_heads);

        const std::uint32_t base_wgs = cascade_detail::sat_mul_u32(d.grid_x, d.grid_z);
        const std::uint32_t max_splits_by_tokens =
            std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(node.token_count, kv_chunk));
        const std::uint32_t desired_splits =
            (base_wgs < target_wgs) ? cascade_detail::ceil_div_u32(target_wgs, base_wgs) : 1u;
        d.num_kv_splits = std::min<std::uint32_t>(32u, std::min(max_splits_by_tokens, desired_splits));
        d.grid_y = d.num_kv_splits;
        d.uses_lse_split_merge = (d.num_kv_splits > 1u);

        // Shared memory: K/V tile staging (2 * kv_chunk * head_dim * 2B fp16) capped at device limit.
        const std::uint64_t smem_need = sota_common::saturating_mul_u64(
            sota_common::saturating_mul_u64(static_cast<std::uint64_t>(kv_chunk),
                                        static_cast<std::uint64_t>(cfg.head_dim)),
            2ULL);
        d.shared_mem_bytes = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(smem_need, spec.max_shared_mem_per_block_bytes));

        d.total_workgroups = cascade_detail::sat_mul_u32(
            cascade_detail::sat_mul_u32(d.grid_x, d.grid_y), d.grid_z);
        if (spec.secondary_compute_units > 0u && spec.compute_units > 0u && d.total_workgroups > 0u) {
            // Dual-GPU 28 GiB proportional split (60:28 RX 7800 XT : RTX 3060).
            const std::uint64_t numer = sota_common::saturating_add_u64(
                sota_common::saturating_mul_u64(static_cast<std::uint64_t>(d.total_workgroups),
                                            static_cast<std::uint64_t>(spec.primary_compute_units)),
                static_cast<std::uint64_t>(spec.compute_units / 2u));
            std::uint32_t primary = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(numer / spec.compute_units, d.total_workgroups));
            primary = std::clamp<std::uint32_t>(primary, 1u, d.total_workgroups);
            d.primary_gpu_workgroups = primary;
            d.secondary_gpu_workgroups = d.total_workgroups - primary;
        } else {
            d.primary_gpu_workgroups = d.total_workgroups;
            d.secondary_gpu_workgroups = 0u;
        }

        plan.total_workgroups = cascade_detail::sat_add_u32(plan.total_workgroups, d.total_workgroups);
        plan.total_primary_gpu_workgroups =
            cascade_detail::sat_add_u32(plan.total_primary_gpu_workgroups, d.primary_gpu_workgroups);
        plan.total_secondary_gpu_workgroups =
            cascade_detail::sat_add_u32(plan.total_secondary_gpu_workgroups, d.secondary_gpu_workgroups);
        if (d.uses_lse_split_merge) {
            plan.requires_lse_merge_pass = true;
        }
        plan.node_dispatches.push_back(d);
    };

    for (const auto& n0 : tree.l0_nodes) {
        plan_node(n0);
    }
    for (const auto& n1 : tree.l1_nodes) {
        plan_node(n1);
    }
    for (const auto& n2 : tree.l2_nodes) {
        plan_node(n2);
    }

    // Cross-level LSE merge pass needed whenever any request spans >= 2 non-empty levels
    // or any node used split-KV (> 1 split).
    std::uint32_t requests_needing_merge = 0u;
    for (const auto& bd : tree.request_breakdowns) {
        std::uint32_t non_empty = 0u;
        if (bd.l0_tokens > 0u) {
            ++non_empty;
        }
        if (bd.l1_tokens > 0u) {
            ++non_empty;
        }
        if (bd.l2_tokens > 0u) {
            ++non_empty;
        }
        if (non_empty >= 2u) {
            ++requests_needing_merge;
        }
    }
    if (requests_needing_merge > 0u) {
        plan.requires_lse_merge_pass = true;
    }
    if (plan.requires_lse_merge_pass) {
        const std::uint32_t merge_reqs = std::max<std::uint32_t>(
            requests_needing_merge,
            static_cast<std::uint32_t>(tree.request_breakdowns.size()));
        plan.lse_merge_workgroups = cascade_detail::sat_mul_u32(merge_reqs, cfg.num_q_heads);
    }

    return plan;
}

struct CascadeAttentionPlan {
    CascadePlanStatus status = CascadePlanStatus::DisabledByEnv;
    bool env_enabled = false;
    bool cascade_active = false;
    bool kv_fp8_rejected = false;
    bool hc_q8_rejected = false;
    bool zero_ssd_pass = true;
    bool gdn_linear_bypassed = false;
    const char* reason = "";

    CascadePrefixTree prefix_tree;
    CascadeBandwidthEstimate bandwidth;
    CascadeDispatchPlan dispatch;
};

inline CascadeAttentionPlan plan_cascade_shared_prefix_attention(
    const std::vector<CascadeRequestTokens>& requests,
    const CascadeModelConfig& cfg,
    bool bypass_env_gate = false) {
    CascadeAttentionPlan plan;
    plan.dispatch.hardware = cascade_hardware_spec(cfg.hardware);
    plan.env_enabled = cascade_prefix_attn_enabled();

    // 1. Dynamic env toggle gate (default OFF unless STRATA_CASCADE_PREFIX_ATTN=1).
    if (!bypass_env_gate && !plan.env_enabled) {
        plan.status = CascadePlanStatus::DisabledByEnv;
        plan.reason = "STRATA_CASCADE_PREFIX_ATTN is not enabled (default OFF)";
        return plan;
    }

    // 2. Hard guardrail: STRATA_KV_FP8=0 (explicitly reject FP8 KV).
    if (is_fp8_kv_dtype(cfg.kv_dtype) ||
        (cfg.check_runtime_env_guardrails && cascade_kv_fp8_env_requested())) {
        plan.status = CascadePlanStatus::RejectedFp8Kv;
        plan.kv_fp8_rejected = true;
        plan.reason = "FP8 KV cache is forbidden (STRATA_KV_FP8=0 invariant)";
        return plan;
    }

    // 3. Hard guardrail: STRATA_HC_Q8=0.
    if (cfg.hc_q8_enabled ||
        (cfg.check_runtime_env_guardrails && cascade_hc_q8_env_requested())) {
        plan.status = CascadePlanStatus::RejectedHcQ8;
        plan.hc_q8_rejected = true;
        plan.reason = "HC Q8 quantization is forbidden (STRATA_HC_Q8=0 invariant)";
        return plan;
    }

    // 4. Hard guardrail: 0-SSD PASS (explicit spill request or env rejected).
    if (cfg.allow_ssd_spill || cfg.ssd_spill_bytes > 0u ||
        (cfg.check_runtime_env_guardrails && cascade_ssd_spill_env_requested())) {
        plan.status = CascadePlanStatus::RejectedZeroSsdViolation;
        plan.zero_ssd_pass = false;
        plan.reason = "0-SSD PASS invariant violated: SSD spill is forbidden";
        return plan;
    }

    // 4b. Fail-closed enum validation for hardware target, KV dtype, and layer kind.
    if (!is_valid_cascade_hardware_target(cfg.hardware) ||
        !is_valid_cascade_kv_dtype(cfg.kv_dtype) ||
        !is_valid_cascade_layer_kind(cfg.layer_kind)) {
        plan.status = CascadePlanStatus::RejectedInvalidConfig;
        plan.reason = "Invalid hardware target, KV dtype, or layer kind enum";
        return plan;
    }

    // 5. Hard guardrail: GDN Linear-Only bypass (skip GDN linear layers).
    if (cfg.layer_kind == CascadeLayerKind::GdnLinearRecurrence) {
        plan.status = CascadePlanStatus::BypassedGdnLinearLayer;
        plan.gdn_linear_bypassed = true;
        plan.cascade_active = false;
        plan.reason = "GDN linear recurrence layer bypassed (Softmax attention only)";
        return plan;
    }
    if (!is_cascade_eligible_layer(cfg.layer_kind)) {
        plan.status = CascadePlanStatus::BypassedUnsupportedLayer;
        plan.cascade_active = false;
        plan.reason = "Non-Softmax attention layer bypassed";
        return plan;
    }

    // 6. Validate model geometry, bytes-per-token overflow, & request batch.
    const std::uint64_t bpt = cascade_bytes_per_kv_token(cfg);
    if (requests.empty() || cfg.num_q_heads == 0u || cfg.num_kv_heads == 0u ||
        cfg.num_q_heads < cfg.num_kv_heads || (cfg.num_q_heads % cfg.num_kv_heads) != 0u ||
        cfg.head_dim == 0u || bpt == 0u) {
        plan.status = CascadePlanStatus::RejectedInvalidConfig;
        plan.reason = "Invalid attention geometry, KV byte overflow, or empty request batch";
        return plan;
    }

    // 7. Exact multi-level prefix tree decomposition.
    plan.prefix_tree =
        decompose_prefix_tree(requests, cfg.min_shared_tokens, cfg.page_align_tokens);

    // 8. 0-SSD PASS memory residency check against safe VRAM + pinned host RAM budget.
    std::uint64_t unique_kv_bytes = 0ULL;
    const bool kv_mul_ok = sota_common::checked_mul_u64(
        plan.prefix_tree.total_unique_kv_tokens, bpt, unique_kv_bytes);
    const std::uint64_t max_non_ssd_bytes = sota_common::saturating_add_u64(
        plan.dispatch.hardware.safe_vram_budget_bytes, cfg.pinned_host_ram_budget_bytes);
    if (!kv_mul_ok || unique_kv_bytes > max_non_ssd_bytes) {
        plan.status = CascadePlanStatus::RejectedZeroSsdViolation;
        plan.zero_ssd_pass = false;
        plan.reason = "0-SSD PASS invariant violated: unique KV footprint exceeds VRAM+RAM budget";
        return plan;
    }

    // 9. Bandwidth-savings estimation & Split-KV workgroup/CTA dispatch plan.
    plan.bandwidth = estimate_cascade_bandwidth(plan.prefix_tree, cfg);
    plan.dispatch = build_cascade_dispatch_plan(plan.prefix_tree, cfg);

    if (plan.prefix_tree.l0_nodes.empty() && plan.prefix_tree.l1_nodes.empty()) {
        plan.status = CascadePlanStatus::FallbackNoSharedPrefix;
        plan.cascade_active = false;
        plan.reason = "No shared L0/L1 prefix found; using standard L2 split-KV dispatch";
        return plan;
    }

    plan.status = CascadePlanStatus::Planned;
    plan.cascade_active = true;
    plan.reason = "Cascade shared-prefix attention planned";
    return plan;
}

// Hybrid model layer-schedule helper (e.g. Qwen4-35B-A3B: 40 layers, qsa_interval=4 ->
// 30 GDN linear layers bypassed + 10 Softmax/QSA layers planned).
struct CascadeHybridModelSummary {
    std::uint32_t total_layers = 0u;
    std::uint32_t softmax_layers_planned = 0u;
    std::uint32_t gdn_layers_bypassed = 0u;
    std::uint32_t rejected_layers = 0u;
    std::uint64_t total_model_bytes_saved = 0u;
    std::vector<CascadePlanStatus> per_layer_status;
};

inline CascadeHybridModelSummary plan_hybrid_model_cascade_layers(
    std::uint32_t total_layers,
    std::uint32_t softmax_interval,
    const std::vector<CascadeRequestTokens>& requests,
    const CascadeModelConfig& base_cfg,
    bool bypass_env_gate = false) {
    CascadeHybridModelSummary summary;
    summary.total_layers = total_layers;
    summary.per_layer_status.reserve(total_layers);

    for (std::uint32_t layer = 0u; layer < total_layers; ++layer) {
        CascadeModelConfig layer_cfg = base_cfg;
        // Every `softmax_interval`-th layer (e.g. L3, L7, L11, ... for interval=4) is Softmax/QSA;
        // all others are GDN linear recurrence layers.
        const bool is_softmax =
            (softmax_interval <= 1u) ||
            (((static_cast<std::uint64_t>(layer) + 1ULL) %
              static_cast<std::uint64_t>(softmax_interval)) == 0ULL);
        layer_cfg.layer_kind =
            is_softmax ? CascadeLayerKind::SoftmaxAttention : CascadeLayerKind::GdnLinearRecurrence;

        const CascadeAttentionPlan p =
            plan_cascade_shared_prefix_attention(requests, layer_cfg, bypass_env_gate);
        summary.per_layer_status.push_back(p.status);
        if (p.status == CascadePlanStatus::Planned) {
            ++summary.softmax_layers_planned;
            summary.total_model_bytes_saved = sota_common::saturating_add_u64(
                summary.total_model_bytes_saved, p.bandwidth.bytes_saved);
        } else if (p.status == CascadePlanStatus::BypassedGdnLinearLayer) {
            ++summary.gdn_layers_bypassed;
        } else if (p.status == CascadePlanStatus::RejectedFp8Kv ||
                   p.status == CascadePlanStatus::RejectedHcQ8 ||
                   p.status == CascadePlanStatus::RejectedZeroSsdViolation ||
                   p.status == CascadePlanStatus::RejectedInvalidConfig) {
            ++summary.rejected_layers;
        }
    }
    return summary;
}

}  // namespace strata::core
