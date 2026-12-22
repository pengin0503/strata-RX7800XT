#pragma once
// engine/include/strata/core/cascade_shared_prefix_attention.hpp
//
// Cascade Shared-Prefix Attention Planner (FlashInfer Cascade Attention style)
// for 3-level shared KV prefixes (L0 System, L1 Shared RAG/Codebase, L2 Unique Suffix)
// with exact online Log-Sum-Exp (LSE) merge math and Split-KV CTA dispatch planning.
// Header-only C++20 in namespace strata::core.
//
// Invariants:
//   - Dynamic runtime env toggle STRATA_CASCADE_PREFIX_ATTN (default OFF; exact "1").
//   - STRATA_KV_FP8=0, STRATA_HC_Q8=0, 0-SSD PASS, GDN Linear-Only bypass.
//   - RX 7800 XT <= 52 MiB safe MALL cap.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/external_wave2_adapt.hpp"
#include "strata/core/strata_opt_common.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvCascadePrefixAttn = "STRATA_CASCADE_PREFIX_ATTN";
inline constexpr const char* kEnvCascadeKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvCascadeHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvCascadeAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

inline constexpr std::uint32_t kCascadeNoParentNode = 0xFFFFFFFFu;

inline bool cascade_prefix_attn_enabled() noexcept {
    return env_flag_enabled(kEnvCascadePrefixAttn);
}

namespace cascade_env_detail {
inline bool is_guard_env_disabled_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || sota_common::env_flag_explicitly_disabled(name);
}
}  // namespace cascade_env_detail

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
    return static_cast<std::uint8_t>(target) <= static_cast<std::uint8_t>(CascadeHardwareTarget::DualGpu28G);
}

struct CascadeHardwareSpec {
    CascadeHardwareTarget target = CascadeHardwareTarget::Rx7800Xt;
    const char* name = "RX 7800 XT";
    const char* arch_tag = "gfx1101";
    std::uint32_t wave_or_warp_size = 32u;
    std::uint32_t compute_units = 60u;
    std::uint32_t primary_compute_units = 60u;
    std::uint32_t secondary_compute_units = 0u;
    std::uint64_t raw_cache_bytes = sota_common::kRx7800XtMallBytes;
    std::uint64_t safe_cache_cap_bytes = sota_common::kRx7800XtMallSafePinBytes;
    std::uint64_t vram_bytes = sota_common::kRx7800XtVramBytes;
    std::uint64_t safe_vram_budget_bytes = 14848ULL << 20;
    double memory_bandwidth_gbps = 624.0;
    std::uint32_t default_threads_per_block = 128u;
    std::uint32_t default_kv_chunk_tokens = 64u;
    std::uint32_t default_q_tile_requests = 32u;
    std::uint32_t max_shared_mem_per_block_bytes = sota_common::kRx7800XtLdsBytes;
};

inline constexpr CascadeHardwareSpec cascade_hardware_spec(CascadeHardwareTarget target) noexcept {
    constexpr std::uint64_t kRxSafeVram = 14848ULL << 20;
    constexpr std::uint64_t kRtxSafeVram = 11264ULL << 20;
    switch (target) {
        case CascadeHardwareTarget::Rx7800Xt:
            return CascadeHardwareSpec{};
        case CascadeHardwareTarget::Rtx3060:
            return {CascadeHardwareTarget::Rtx3060, "RTX 3060", "sm_86", 32u, 28u, 28u, 0u,
                    sota_common::kRtx3060L2Bytes, sota_common::kRtx3060L2Bytes,
                    sota_common::kRtx3060VramBytes, kRtxSafeVram,
                    360.0, 128u, 64u, 16u, sota_common::kRtx3060SmemBytes};
        case CascadeHardwareTarget::DualGpu28G:
            return {CascadeHardwareTarget::DualGpu28G, "Dual-GPU 28G (RX 7800 XT + RTX 3060)",
                    "gfx1101+sm_86", 32u, 88u, 60u, 28u,
                    sota_common::kRx7800XtMallBytes + sota_common::kRtx3060L2Bytes,
                    sota_common::kRx7800XtMallSafePinBytes + sota_common::kRtx3060L2Bytes,
                    sota_common::kRx7800XtVramBytes + sota_common::kRtx3060VramBytes,
                    kRxSafeVram + kRtxSafeVram,
                    984.0, 128u, 64u, 32u, sota_common::kRtx3060SmemBytes};
    }
    return CascadeHardwareSpec{};
}

enum class CascadeKvDtype : std::uint8_t {
    Fp16 = 0,
    Bf16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
    Fp32 = 4,
    Fp8E4M3 = 5,
    Fp8E5M2 = 6,
};

inline constexpr bool is_valid_cascade_kv_dtype(CascadeKvDtype dtype) noexcept {
    return static_cast<std::uint8_t>(dtype) <= static_cast<std::uint8_t>(CascadeKvDtype::Fp8E5M2);
}

inline constexpr bool is_fp8_kv_dtype(CascadeKvDtype dtype) noexcept {
    return dtype == CascadeKvDtype::Fp8E4M3 || dtype == CascadeKvDtype::Fp8E5M2;
}

enum class CascadeLayerKind : std::uint8_t {
    SoftmaxAttention = 0,
    GdnLinearRecurrence = 1,
    MlaAttention = 2,
    Unknown = 3,
};

inline constexpr bool is_valid_cascade_layer_kind(CascadeLayerKind kind) noexcept {
    return static_cast<std::uint8_t>(kind) <= static_cast<std::uint8_t>(CascadeLayerKind::Unknown);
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
        case CascadePlanStatus::Planned:                  return "Planned";
        case CascadePlanStatus::DisabledByEnv:            return "DisabledByEnv";
        case CascadePlanStatus::BypassedGdnLinearLayer:   return "BypassedGdnLinearLayer";
        case CascadePlanStatus::BypassedUnsupportedLayer: return "BypassedUnsupportedLayer";
        case CascadePlanStatus::RejectedFp8Kv:            return "RejectedFp8Kv";
        case CascadePlanStatus::RejectedHcQ8:             return "RejectedHcQ8";
        case CascadePlanStatus::RejectedZeroSsdViolation: return "RejectedZeroSsdViolation";
        case CascadePlanStatus::RejectedInvalidConfig:    return "RejectedInvalidConfig";
        case CascadePlanStatus::FallbackNoSharedPrefix:   return "FallbackNoSharedPrefix";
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

inline bool is_neg_inf(float x) noexcept { return std::isinf(x) && x < 0.0f; }
inline bool is_pos_inf(float x) noexcept { return std::isinf(x) && x > 0.0f; }

inline std::uint32_t align_down_u32(std::uint32_t val, std::uint32_t align) noexcept {
    return (align <= 1u) ? val : ((val / align) * align);
}

inline std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
    return (b == 0u || a == 0u) ? 0u : (1u + ((a - 1u) / b));
}

inline std::uint32_t sat_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    return (a > std::numeric_limits<std::uint32_t>::max() - b)
               ? std::numeric_limits<std::uint32_t>::max()
               : (a + b);
}

inline std::uint32_t sat_mul_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return (a > std::numeric_limits<std::uint32_t>::max() / b)
               ? std::numeric_limits<std::uint32_t>::max()
               : (a * b);
}

inline std::uint32_t count_non_empty_levels(const CascadeRequestBreakdown& bd) noexcept {
    return static_cast<std::uint32_t>(bd.l0_tokens > 0u) +
           static_cast<std::uint32_t>(bd.l1_tokens > 0u) +
           static_cast<std::uint32_t>(bd.l2_tokens > 0u);
}

inline std::uint64_t hash_token_slice(const std::vector<std::uint32_t>& tokens,
                                      std::uint32_t offset,
                                      std::uint32_t count) noexcept {
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    std::uint64_t h = 14695981039346656037ULL;
    if (static_cast<std::size_t>(offset) >= tokens.size()) return h;
    const std::size_t avail = tokens.size() - static_cast<std::size_t>(offset);
    const std::size_t end = static_cast<std::size_t>(offset) + std::min<std::size_t>(avail, count);
    for (std::size_t i = offset; i < end; ++i) {
        const std::uint32_t tok = tokens[i];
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
    if (req_indices.empty()) return 0u;
    const auto& first_toks = requests[req_indices[0]].tokens;
    if (first_toks.size() <= start_offset) return 0u;
    std::size_t max_len = first_toks.size() - start_offset;
    for (std::size_t idx = 1u; idx < req_indices.size(); ++idx) {
        const auto& toks = requests[req_indices[idx]].tokens;
        if (toks.size() <= start_offset) return 0u;
        max_len = std::min(max_len, toks.size() - start_offset);
        std::size_t matched = 0u;
        while (matched < max_len && first_toks[start_offset + matched] == toks[start_offset + matched]) {
            ++matched;
        }
        max_len = matched;
        if (max_len == 0u) return 0u;
    }
    return static_cast<std::uint32_t>(max_len);
}

inline bool all_finite(const std::vector<float>& vec) noexcept {
    for (float v : vec) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

}  // namespace cascade_detail

// Exact 3-level prefix tree decomposition (L0 System -> L1 Shared Context -> L2 Unique Suffix).
// Uses zero-key-allocation index sorting instead of std::map<vector<uint32_t>, ...>.
inline CascadePrefixTree decompose_prefix_tree(
    const std::vector<CascadeRequestTokens>& requests,
    std::uint32_t min_shared_tokens = 1u,
    std::uint32_t page_align_tokens = 1u) {
    CascadePrefixTree tree;
    const std::size_t n = requests.size();
    if (n == 0u) return tree;

    const std::uint32_t eff_min_shared = std::max<std::uint32_t>(1u, min_shared_tokens);
    const std::uint32_t eff_align = std::max<std::uint32_t>(1u, page_align_tokens);
    const std::uint32_t key_len = std::max<std::uint32_t>(eff_min_shared, eff_align);

    tree.request_breakdowns.resize(n);
    for (std::size_t i = 0u; i < n; ++i) {
        tree.request_breakdowns[i].request_id = requests[i].request_id;
        tree.request_breakdowns[i].total_tokens = static_cast<std::uint32_t>(requests[i].tokens.size());
        tree.total_logical_tokens += requests[i].tokens.size();
    }

    std::uint32_t next_node_id = 0u;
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
        for (std::uint32_t ri : node.request_indices) node.request_ids.push_back(requests[ri].request_id);
        if (!node.request_indices.empty() && count > 0u) {
            node.prefix_hash = cascade_detail::hash_token_slice(
                requests[node.request_indices[0]].tokens, offset, count);
        }
        return node;
    };

    // Group candidate request indices by equal [offset, offset + key_len) slice in lexicographical order.
    auto emit_shared_cohorts = [&](const std::vector<std::uint32_t>& pool,
                                   CascadeLevel level,
                                   std::uint32_t parent_id,
                                   std::uint32_t offset,
                                   std::vector<CascadePrefixNode>& out_nodes) {
        std::vector<std::uint32_t> eligible;
        eligible.reserve(pool.size());
        const std::size_t off_sz = static_cast<std::size_t>(offset);
        const std::size_t key_sz = static_cast<std::size_t>(key_len);
        for (std::uint32_t ri : pool) {
            const auto& toks = requests[ri].tokens;
            if (toks.size() >= off_sz && (toks.size() - off_sz) >= key_sz) eligible.push_back(ri);
        }
        if (eligible.size() < 2u) return;

        auto slice_less = [&](std::uint32_t a, std::uint32_t b) noexcept {
            const std::uint32_t* pa = requests[a].tokens.data() + off_sz;
            const std::uint32_t* pb = requests[b].tokens.data() + off_sz;
            for (std::size_t k = 0u; k < key_sz; ++k) {
                if (pa[k] != pb[k]) return pa[k] < pb[k];
            }
            return a < b;
        };
        auto slice_equal = [&](std::uint32_t a, std::uint32_t b) noexcept {
            const std::uint32_t* pa = requests[a].tokens.data() + off_sz;
            const std::uint32_t* pb = requests[b].tokens.data() + off_sz;
            for (std::size_t k = 0u; k < key_sz; ++k) {
                if (pa[k] != pb[k]) return false;
            }
            return true;
        };

        std::sort(eligible.begin(), eligible.end(), slice_less);
        for (std::size_t i = 0u; i < eligible.size(); ) {
            std::size_t j = i + 1u;
            while (j < eligible.size() && slice_equal(eligible[i], eligible[j])) ++j;
            if (j - i >= 2u) {
                std::vector<std::uint32_t> group(eligible.begin() + static_cast<std::ptrdiff_t>(i),
                                                 eligible.begin() + static_cast<std::ptrdiff_t>(j));
                const std::uint32_t raw_lcp = cascade_detail::compute_lcp_from(requests, group, offset);
                const std::uint32_t aligned_lcp = cascade_detail::align_down_u32(raw_lcp, eff_align);
                if (aligned_lcp >= eff_min_shared) {
                    CascadePrefixNode node = make_node(level, parent_id, offset, aligned_lcp, std::move(group));
                    for (std::uint32_t ri : node.request_indices) {
                        if (level == CascadeLevel::L0System) {
                            tree.request_breakdowns[ri].l0_node_id = node.node_id;
                            tree.request_breakdowns[ri].l0_tokens = node.token_count;
                        } else {
                            tree.request_breakdowns[ri].l1_node_id = node.node_id;
                            tree.request_breakdowns[ri].l1_tokens = node.token_count;
                        }
                    }
                    tree.total_unique_kv_tokens += node.token_count;
                    out_nodes.push_back(std::move(node));
                }
            }
            i = j;
        }
    };

    if (n >= 2u) {
        std::vector<std::uint32_t> all_indices(n);
        for (std::size_t i = 0u; i < n; ++i) all_indices[i] = static_cast<std::uint32_t>(i);

        const std::uint32_t aligned_lcp_all =
            cascade_detail::align_down_u32(cascade_detail::compute_lcp_from(requests, all_indices, 0u), eff_align);
        if (aligned_lcp_all >= eff_min_shared) {
            CascadePrefixNode l0 = make_node(
                CascadeLevel::L0System, kCascadeNoParentNode, 0u, aligned_lcp_all, std::move(all_indices));
            for (std::uint32_t ri : l0.request_indices) {
                tree.request_breakdowns[ri].l0_node_id = l0.node_id;
                tree.request_breakdowns[ri].l0_tokens = l0.token_count;
            }
            tree.total_unique_kv_tokens += l0.token_count;
            tree.l0_nodes.push_back(std::move(l0));
        } else {
            emit_shared_cohorts(all_indices, CascadeLevel::L0System, kCascadeNoParentNode, 0u, tree.l0_nodes);
        }

        for (const auto& l0 : tree.l0_nodes) {
            emit_shared_cohorts(
                l0.request_indices, CascadeLevel::L1SharedContext, l0.node_id,
                l0.token_offset + l0.token_count, tree.l1_nodes);
        }
    }

    tree.l2_nodes.reserve(n);
    for (std::size_t i = 0u; i < n; ++i) {
        auto& bd = tree.request_breakdowns[i];
        const std::uint32_t offset2 = bd.l0_tokens + bd.l1_tokens;
        const std::uint32_t l2_len = (bd.total_tokens >= offset2) ? (bd.total_tokens - offset2) : 0u;
        const std::uint32_t parent_id = (bd.l1_node_id != kCascadeNoParentNode) ? bd.l1_node_id : bd.l0_node_id;

        CascadePrefixNode l2 = make_node(
            CascadeLevel::L2UniqueSuffix, parent_id, offset2, l2_len, {static_cast<std::uint32_t>(i)});
        bd.l2_node_id = l2.node_id;
        bd.l2_tokens = l2.token_count;
        tree.total_unique_kv_tokens += l2.token_count;
        tree.l2_nodes.push_back(std::move(l2));
    }

    bool any_l2_tokens = false;
    for (const auto& l2 : tree.l2_nodes) {
        if (l2.token_count > 0u) {
            any_l2_tokens = true;
            break;
        }
    }
    tree.active_levels = static_cast<std::uint32_t>(!tree.l0_nodes.empty()) +
                         static_cast<std::uint32_t>(!tree.l1_nodes.empty()) +
                         static_cast<std::uint32_t>(any_l2_tokens);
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

inline CascadeLseMergeResult merge_lse_states(const CascadeLseState& a,
                                              const CascadeLseState& b) {
    CascadeLseMergeResult res;
    if (a.out.empty() || b.out.empty() || a.out.size() != b.out.size()) {
        res.dimension_mismatch = true;
        res.state.valid = false;
        return res;
    }

    const std::size_t dim = a.out.size();
    auto fail_nonfinite = [&]() {
        res.ok = false;
        res.had_nonfinite_input = true;
        res.state = CascadeLseState::empty(dim);
        res.state.valid = false;
        return res;
    };

    res.state = CascadeLseState::empty(dim);
    if (!a.valid || !b.valid) {
        res.state.valid = false;
        return res;
    }
    if (std::isnan(a.lse) || std::isnan(b.lse) ||
        cascade_detail::is_pos_inf(a.lse) || cascade_detail::is_pos_inf(b.lse)) {
        return fail_nonfinite();
    }

    const bool a_empty = cascade_detail::is_neg_inf(a.lse);
    const bool b_empty = cascade_detail::is_neg_inf(b.lse);
    if ((!a_empty && !cascade_detail::all_finite(a.out)) ||
        (!b_empty && !cascade_detail::all_finite(b.out))) {
        return fail_nonfinite();
    }

    if (a_empty && b_empty) {
        res.ok = true;
        return res;
    }
    if (a_empty || b_empty) {
        res.ok = true;
        res.state = a_empty ? b : a;
        res.state.valid = true;
        res.weight_a = a_empty ? 0.0f : 1.0f;
        res.weight_b = a_empty ? 1.0f : 0.0f;
        return res;
    }

    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kLn2 = 0.69314718055994530942f;
    const auto w2 = strata::core::ext_wave2::flashinfer_base2_lse_merge(a.lse * kLog2E, b.lse * kLog2E);
    const float merged_lse_f = w2.lse_out_log2 * kLn2;
    if (!std::isfinite(merged_lse_f)) return fail_nonfinite();
    res.state.lse = merged_lse_f;
    res.weight_a = w2.w_a;
    res.weight_b = w2.w_b;
    for (std::size_t k = 0u; k < dim; ++k) {
        const float fval = w2.w_a * a.out[k] + w2.w_b * b.out[k];
        if (!std::isfinite(fval)) return fail_nonfinite();
        res.state.out[k] = fval;
    }
    res.state.valid = true;
    res.ok = true;
    return res;
}

inline CascadeLseMergeResult merge_lse_states_multi(const std::vector<CascadeLseState>& states) {
    CascadeLseMergeResult res;
    if (states.empty() || states[0].out.empty()) {
        res.dimension_mismatch = true;
        res.state.valid = false;
        return res;
    }
    if (states.size() == 1u) {
        return merge_lse_states(states[0], CascadeLseState::empty(states[0].out.size()));
    }
    CascadeLseState acc = states[0];
    for (std::size_t i = 1u; i < states.size(); ++i) {
        CascadeLseMergeResult step = merge_lse_states(acc, states[i]);
        if (!step.ok) return step;
        acc = step.state;
        res = std::move(step);
    }
    res.state = std::move(acc);
    res.ok = true;
    return res;
}

inline CascadeLseState compute_partition_attention_lse(
    const std::vector<float>& query,
    const std::vector<float>& keys,
    const std::vector<float>& values,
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
    if (num_tokens == 0u) return CascadeLseState::empty(head_dim);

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
        if (s > max_logit) max_logit = s;
    }

    double sum_exp = 0.0;
    for (std::size_t t = 0u; t < num_tokens; ++t) {
        logits[t] = std::exp(logits[t] - max_logit);
        sum_exp += logits[t];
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
            acc += (logits[t] * inv_sum) * static_cast<double>(values[t * head_dim + d]);
        }
        const float fval = static_cast<float>(acc);
        if (!std::isfinite(fval)) {
            out = CascadeLseState::empty(head_dim);
            out.valid = false;
            return out;
        }
        out.out[d] = fval;
    }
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

    bool hc_q8_enabled = false;
    bool allow_ssd_spill = false;
    std::uint64_t ssd_spill_bytes = 0u;
    std::uint64_t pinned_host_ram_budget_bytes = 0u;
    bool check_runtime_env_guardrails = true;
};

inline std::uint64_t cascade_bytes_per_kv_token(const CascadeModelConfig& cfg) noexcept {
    if (cfg.num_kv_heads == 0u || cfg.head_dim == 0u ||
        !is_valid_cascade_kv_dtype(cfg.kv_dtype) || is_fp8_kv_dtype(cfg.kv_dtype)) {
        return 0u;
    }
    std::uint64_t elems = 0ULL;
    if (!sota_common::checked_mul_u64(cfg.num_kv_heads, cfg.head_dim, elems)) return 0u;

    std::uint64_t num = 4ULL;
    std::uint64_t den = 1ULL;
    switch (cfg.kv_dtype) {
        case CascadeKvDtype::Fp16:
        case CascadeKvDtype::Bf16: num = 4ULL; den = 1ULL; break;
        case CascadeKvDtype::Q8_0: num = 17ULL; den = 8ULL; break;
        case CascadeKvDtype::Q4_0: num = 9ULL; den = 8ULL; break;
        case CascadeKvDtype::Fp32: num = 8ULL; den = 1ULL; break;
        default:                   return 0u;
    }
    std::uint64_t scaled = 0ULL;
    if (!sota_common::checked_mul_u64(elems, num, scaled)) return 0u;
    return (den == 1ULL) ? scaled : (1ULL + ((scaled - 1ULL) / den));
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
    if (bpt == 0u || tree.total_logical_tokens == 0u) return est;

    est.naive_kv_bytes = sota_common::saturating_mul_u64(tree.total_logical_tokens, bpt);
    const std::uint32_t q_tile = std::max<std::uint32_t>(1u, spec.default_q_tile_requests);
    std::uint64_t cascade_kv = 0u;

    auto accumulate_shared = [&](const std::vector<CascadePrefixNode>& nodes, std::uint64_t& level_bytes) {
        for (const auto& node : nodes) {
            const std::uint64_t nb = sota_common::saturating_mul_u64(node.token_count, bpt);
            level_bytes = sota_common::saturating_add_u64(level_bytes, nb);
            const std::uint32_t tiles = std::max<std::uint32_t>(
                1u, cascade_detail::ceil_div_u32(static_cast<std::uint32_t>(node.request_indices.size()), q_tile));
            cascade_kv = sota_common::saturating_add_u64(cascade_kv, sota_common::saturating_mul_u64(nb, tiles));
        }
    };
    accumulate_shared(tree.l0_nodes, est.l0_kv_bytes);
    accumulate_shared(tree.l1_nodes, est.l1_kv_bytes);
    for (const auto& node : tree.l2_nodes) {
        cascade_kv = sota_common::saturating_add_u64(cascade_kv, sota_common::saturating_mul_u64(node.token_count, bpt));
    }

    est.shared_prefix_kv_bytes = sota_common::saturating_add_u64(est.l0_kv_bytes, est.l1_kv_bytes);
    est.l0_fits_fast_cache = (est.l0_kv_bytes <= spec.safe_cache_cap_bytes);
    est.l1_fits_fast_cache = (est.shared_prefix_kv_bytes <= spec.safe_cache_cap_bytes);

    const std::uint64_t state_bytes_per_req_level = sota_common::saturating_mul_u64(
        sota_common::saturating_mul_u64(cfg.num_q_heads, static_cast<std::uint64_t>(cfg.head_dim) + 1ULL),
        sizeof(float));
    std::uint64_t merge_bytes = 0u;
    for (const auto& bd : tree.request_breakdowns) {
        const std::uint32_t non_empty = cascade_detail::count_non_empty_levels(bd);
        if (non_empty >= 2u) {
            merge_bytes = sota_common::saturating_add_u64(
                merge_bytes,
                sota_common::saturating_mul_u64(
                    sota_common::saturating_mul_u64(non_empty, state_bytes_per_req_level), 2ULL));
        }
    }

    est.cascade_kv_bytes = cascade_kv;
    est.lse_merge_overhead_bytes = merge_bytes;
    est.total_cascade_bytes = sota_common::saturating_add_u64(cascade_kv, merge_bytes);
    if (est.naive_kv_bytes > est.total_cascade_bytes) {
        est.bytes_saved = est.naive_kv_bytes - est.total_cascade_bytes;
        est.savings_ratio = static_cast<double>(est.bytes_saved) / static_cast<double>(est.naive_kv_bytes);
    }
    if (est.total_cascade_bytes > 0u) {
        est.effective_bandwidth_multiplier =
            static_cast<double>(est.naive_kv_bytes) / static_cast<double>(est.total_cascade_bytes);
    }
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
    std::uint32_t grid_x = 0u;
    std::uint32_t grid_y = 0u;
    std::uint32_t grid_z = 0u;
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

    const std::uint32_t gqa_ratio = (cfg.num_kv_heads > 0u) ? (cfg.num_q_heads / cfg.num_kv_heads) : 1u;
    const std::uint32_t kv_chunk = std::max<std::uint32_t>(16u, spec.default_kv_chunk_tokens);
    const std::uint32_t q_tile = std::max<std::uint32_t>(1u, spec.default_q_tile_requests);
    const std::uint32_t target_wgs = spec.compute_units * 2u;
    plan.node_dispatches.reserve(tree.l0_nodes.size() + tree.l1_nodes.size() + tree.l2_nodes.size());

    auto plan_node = [&](const CascadePrefixNode& node) {
        if (node.token_count == 0u || node.request_indices.empty()) return;
        CascadeNodeDispatch d;
        d.node_id = node.node_id;
        d.level = node.level;
        d.token_count = node.token_count;
        d.batch_fanout = static_cast<std::uint32_t>(node.request_indices.size());
        d.kv_chunk_tokens = kv_chunk;
        d.block_x = spec.default_threads_per_block;

        const std::uint32_t q_tiles = std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(d.batch_fanout, q_tile));
        const std::uint32_t q_head_groups = std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(gqa_ratio, 4u));
        d.grid_x = cascade_detail::sat_mul_u32(q_tiles, q_head_groups);
        d.grid_z = std::max<std::uint32_t>(1u, cfg.num_kv_heads);

        const std::uint32_t base_wgs = cascade_detail::sat_mul_u32(d.grid_x, d.grid_z);
        const std::uint32_t max_splits = std::max<std::uint32_t>(1u, cascade_detail::ceil_div_u32(node.token_count, kv_chunk));
        const std::uint32_t pages_per_node = cascade_detail::ceil_div_u32(node.token_count, kv_chunk);
        const std::vector<std::uint32_t> req_pages(d.batch_fanout, std::max<std::uint32_t>(1u, pages_per_node));
        const std::uint32_t min_pages_per_batch = strata::core::ext_wave2::partition_paged_kv_binary_search(
            req_pages, std::max<std::uint32_t>(1u, d.grid_z), kv_chunk, target_wgs);
        const std::uint32_t bs_splits = cascade_detail::ceil_div_u32(std::max<std::uint32_t>(1u, pages_per_node),
                                                                     std::max<std::uint32_t>(1u, min_pages_per_batch));
        const std::uint32_t desired_splits = (base_wgs < target_wgs) ? std::max(bs_splits, cascade_detail::ceil_div_u32(target_wgs, base_wgs)) : 1u;
        d.num_kv_splits = std::min<std::uint32_t>(32u, std::min(max_splits, desired_splits));
        d.grid_y = d.num_kv_splits;
        d.uses_lse_split_merge = (d.num_kv_splits > 1u);

        const std::uint64_t smem_need = sota_common::saturating_mul_u64(
            sota_common::saturating_mul_u64(kv_chunk, cfg.head_dim), 2ULL);
        d.shared_mem_bytes = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(smem_need, spec.max_shared_mem_per_block_bytes));
        if (cfg.hardware == CascadeHardwareTarget::Rx7800Xt) {
            const auto occ = strata::gfx1101::ext_wave4::check_gfx1101_occupancy(
                strata::gfx1101::ext_wave4::kMaxVgprsPerThread, d.shared_mem_bytes, 1u);
            if (!occ.lds_ok) {
                d.shared_mem_bytes = std::min<std::uint32_t>(
                    d.shared_mem_bytes, strata::gfx1101::ext_wave4::kLdsBytesPerCU);
            }
        }

        d.total_workgroups = cascade_detail::sat_mul_u32(cascade_detail::sat_mul_u32(d.grid_x, d.grid_y), d.grid_z);
        if (spec.secondary_compute_units > 0u && spec.compute_units > 0u && d.total_workgroups > 0u) {
            const std::uint64_t numer = sota_common::saturating_add_u64(
                sota_common::saturating_mul_u64(d.total_workgroups, spec.primary_compute_units),
                spec.compute_units / 2u);
            const std::uint32_t primary = std::clamp<std::uint32_t>(
                static_cast<std::uint32_t>(std::min<std::uint64_t>(numer / spec.compute_units, d.total_workgroups)),
                1u, d.total_workgroups);
            d.primary_gpu_workgroups = primary;
            d.secondary_gpu_workgroups = d.total_workgroups - primary;
        } else {
            d.primary_gpu_workgroups = d.total_workgroups;
            d.secondary_gpu_workgroups = 0u;
        }

        plan.total_workgroups = cascade_detail::sat_add_u32(plan.total_workgroups, d.total_workgroups);
        plan.total_primary_gpu_workgroups = cascade_detail::sat_add_u32(plan.total_primary_gpu_workgroups, d.primary_gpu_workgroups);
        plan.total_secondary_gpu_workgroups = cascade_detail::sat_add_u32(plan.total_secondary_gpu_workgroups, d.secondary_gpu_workgroups);
        if (d.uses_lse_split_merge) plan.requires_lse_merge_pass = true;
        plan.node_dispatches.push_back(d);
    };

    for (const auto& n0 : tree.l0_nodes) plan_node(n0);
    for (const auto& n1 : tree.l1_nodes) plan_node(n1);
    for (const auto& n2 : tree.l2_nodes) plan_node(n2);

    std::uint32_t requests_needing_merge = 0u;
    for (const auto& bd : tree.request_breakdowns) {
        if (cascade_detail::count_non_empty_levels(bd) >= 2u) ++requests_needing_merge;
    }
    if (requests_needing_merge > 0u) plan.requires_lse_merge_pass = true;
    if (plan.requires_lse_merge_pass) {
        const std::uint32_t merge_reqs = std::max<std::uint32_t>(
            requests_needing_merge, static_cast<std::uint32_t>(tree.request_breakdowns.size()));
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

    auto finish = [&](CascadePlanStatus st, const char* msg) -> CascadeAttentionPlan {
        plan.status = st;
        plan.reason = msg;
        return plan;
    };

    if (!bypass_env_gate && !plan.env_enabled) {
        return finish(CascadePlanStatus::DisabledByEnv, "STRATA_CASCADE_PREFIX_ATTN is not enabled (default OFF)");
    }
    if (is_fp8_kv_dtype(cfg.kv_dtype) || (cfg.check_runtime_env_guardrails && cascade_kv_fp8_env_requested())) {
        plan.kv_fp8_rejected = true;
        return finish(CascadePlanStatus::RejectedFp8Kv, "FP8 KV cache is forbidden (STRATA_KV_FP8=0 invariant)");
    }
    if (cfg.hc_q8_enabled || (cfg.check_runtime_env_guardrails && cascade_hc_q8_env_requested())) {
        plan.hc_q8_rejected = true;
        return finish(CascadePlanStatus::RejectedHcQ8, "HC Q8 quantization is forbidden (STRATA_HC_Q8=0 invariant)");
    }
    if (cfg.allow_ssd_spill || cfg.ssd_spill_bytes > 0u ||
        (cfg.check_runtime_env_guardrails && cascade_ssd_spill_env_requested())) {
        plan.zero_ssd_pass = false;
        return finish(CascadePlanStatus::RejectedZeroSsdViolation, "0-SSD PASS invariant violated: SSD spill is forbidden");
    }
    if (!is_valid_cascade_hardware_target(cfg.hardware) ||
        !is_valid_cascade_kv_dtype(cfg.kv_dtype) ||
        !is_valid_cascade_layer_kind(cfg.layer_kind)) {
        return finish(CascadePlanStatus::RejectedInvalidConfig, "Invalid hardware target, KV dtype, or layer kind enum");
    }
    if (cfg.layer_kind == CascadeLayerKind::GdnLinearRecurrence) {
        plan.gdn_linear_bypassed = true;
        return finish(CascadePlanStatus::BypassedGdnLinearLayer, "GDN linear recurrence layer bypassed (Softmax attention only)");
    }
    if (!is_cascade_eligible_layer(cfg.layer_kind)) {
        return finish(CascadePlanStatus::BypassedUnsupportedLayer, "Non-Softmax attention layer bypassed");
    }

    const std::uint64_t bpt = cascade_bytes_per_kv_token(cfg);
    if (requests.empty() || cfg.num_q_heads == 0u || cfg.num_kv_heads == 0u ||
        cfg.num_q_heads < cfg.num_kv_heads || (cfg.num_q_heads % cfg.num_kv_heads) != 0u ||
        cfg.head_dim == 0u || bpt == 0u) {
        return finish(CascadePlanStatus::RejectedInvalidConfig, "Invalid attention geometry, KV byte overflow, or empty request batch");
    }

    plan.prefix_tree = decompose_prefix_tree(requests, cfg.min_shared_tokens, cfg.page_align_tokens);

    std::uint64_t unique_kv_bytes = 0ULL;
    const bool kv_mul_ok = sota_common::checked_mul_u64(plan.prefix_tree.total_unique_kv_tokens, bpt, unique_kv_bytes);
    const std::uint64_t max_non_ssd_bytes = sota_common::saturating_add_u64(
        plan.dispatch.hardware.safe_vram_budget_bytes, cfg.pinned_host_ram_budget_bytes);
    if (!kv_mul_ok || unique_kv_bytes > max_non_ssd_bytes) {
        plan.zero_ssd_pass = false;
        return finish(CascadePlanStatus::RejectedZeroSsdViolation,
                      "0-SSD PASS invariant violated: unique KV footprint exceeds VRAM+RAM budget");
    }

    plan.bandwidth = estimate_cascade_bandwidth(plan.prefix_tree, cfg);
    plan.dispatch = build_cascade_dispatch_plan(plan.prefix_tree, cfg);

    if (plan.prefix_tree.l0_nodes.empty() && plan.prefix_tree.l1_nodes.empty()) {
        return finish(CascadePlanStatus::FallbackNoSharedPrefix,
                      "No shared L0/L1 prefix found; using standard L2 split-KV dispatch");
    }
    const std::uint32_t gqa_ratio = cfg.num_q_heads / cfg.num_kv_heads;
    const std::uint32_t kv_bytes_per_tok_head = static_cast<std::uint32_t>(bpt / cfg.num_kv_heads);
    const std::uint32_t shared_len = plan.prefix_tree.l0_nodes.empty()
        ? plan.prefix_tree.l1_nodes.front().token_count
        : plan.prefix_tree.l0_nodes.front().token_count;
    const bool breakeven = strata::core::ext_wave2::cascade_attention_breakeven_ok(
        static_cast<std::uint32_t>(requests.size()), shared_len, kv_bytes_per_tok_head, gqa_ratio, cfg.head_dim);
    if (!breakeven && requests.size() > 1u && shared_len < cfg.page_align_tokens * 2u) {
        return finish(CascadePlanStatus::FallbackNoSharedPrefix,
                      "Shared prefix below FlashInfer cascade break-even threshold");
    }

    plan.cascade_active = true;
    return finish(CascadePlanStatus::Planned, "Cascade shared-prefix attention planned");
}

struct CascadeHybridModelSummary {
    std::uint32_t total_layers = 0u;
    std::uint32_t softmax_layers_planned = 0u;
    std::uint32_t gdn_layers_bypassed = 0u;
    std::uint32_t rejected_layers = 0u;
    std::uint64_t total_model_bytes_saved = 0u;
    std::vector<CascadePlanStatus> per_layer_status;
};

// Plans Softmax and GDN layer templates at most once each instead of recomputing per layer.
inline CascadeHybridModelSummary plan_hybrid_model_cascade_layers(
    std::uint32_t total_layers,
    std::uint32_t softmax_interval,
    const std::vector<CascadeRequestTokens>& requests,
    const CascadeModelConfig& base_cfg,
    bool bypass_env_gate = false) {
    CascadeHybridModelSummary summary;
    summary.total_layers = total_layers;
    summary.per_layer_status.reserve(total_layers);

    bool have_softmax = false;
    bool have_gdn = false;
    CascadeAttentionPlan softmax_plan;
    CascadeAttentionPlan gdn_plan;

    auto is_rejected = [](CascadePlanStatus st) noexcept {
        return st == CascadePlanStatus::RejectedFp8Kv ||
               st == CascadePlanStatus::RejectedHcQ8 ||
               st == CascadePlanStatus::RejectedZeroSsdViolation ||
               st == CascadePlanStatus::RejectedInvalidConfig;
    };

    for (std::uint32_t layer = 0u; layer < total_layers; ++layer) {
        const bool is_softmax =
            (softmax_interval <= 1u) ||
            (((static_cast<std::uint64_t>(layer) + 1ULL) % static_cast<std::uint64_t>(softmax_interval)) == 0ULL);

        const CascadeAttentionPlan* p = nullptr;
        if (is_softmax) {
            if (!have_softmax) {
                CascadeModelConfig scfg = base_cfg;
                scfg.layer_kind = CascadeLayerKind::SoftmaxAttention;
                softmax_plan = plan_cascade_shared_prefix_attention(requests, scfg, bypass_env_gate);
                have_softmax = true;
            }
            p = &softmax_plan;
        } else {
            if (!have_gdn) {
                CascadeModelConfig gcfg = base_cfg;
                gcfg.layer_kind = CascadeLayerKind::GdnLinearRecurrence;
                gdn_plan = plan_cascade_shared_prefix_attention(requests, gcfg, bypass_env_gate);
                have_gdn = true;
            }
            p = &gdn_plan;
        }

        summary.per_layer_status.push_back(p->status);
        if (p->status == CascadePlanStatus::Planned) {
            ++summary.softmax_layers_planned;
            summary.total_model_bytes_saved = sota_common::saturating_add_u64(
                summary.total_model_bytes_saved, p->bandwidth.bytes_saved);
        } else if (p->status == CascadePlanStatus::BypassedGdnLinearLayer) {
            ++summary.gdn_layers_bypassed;
        } else if (is_rejected(p->status)) {
            ++summary.rejected_layers;
        }
    }
    return summary;
}

}  // namespace strata::core
