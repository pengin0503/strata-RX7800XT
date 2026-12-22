// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/parallel_tree_verify_planner.hpp
//
// Pack 24 Lane 5 — SOTA Inference Import (Wave 6-3):
// Parallel Tree Verification Planner for Multi-Branch Speculative Decoding
// (Medusa / EAGLE-3 / MTP).
//
// Capabilities:
//   1. Bitmask Causal-Tree Attention Mask Compiler:
//      - Compiles arbitrary-order speculative draft trees (up to 64 nodes) into
//        packed uint64_t ancestor, descendant, and children bitmasks, RoPE
//        position offsets, depths, and deterministic BFS topological order.
//      - Validates empty trees, >64-node overflow, out-of-bounds parents,
//        multiple/missing roots, self-loops, and arbitrary directed cycles.
//   2. Greedy & Stochastic Rejection-Sampling Longest-Accepted-Path Solvers:
//      - Exact O(N) DP greedy longest-accepted-path solver with deterministic
//        tie-breaking and bonus token emission.
//      - Branch-parallel scalar stochastic rejection-sampling longest-path
//        solver (Medusa / MTP multi-branch verification) with deterministic
//        tie-breaking.
//      - Full-distribution SpecInfer / EAGLE-3 sequential-sibling lossless
//        rejection sampling with residual distribution renormalization
//        (Delta-KLD = 0.000) and deterministic bonus/fallback token sampling.
//      - Produces accepted/rejected uint64_t node bitmasks directly usable for
//        zero-copy KV rollback.
//   3. Wave32 (gfx1101 / RX 7800 XT) & Warp32 (sm_86 / RTX 3060) Verification
//      Batch Packer:
//      - Packs one or more compiled draft trees into 32-lane-aligned
//        verification batches using deterministic First-Fit Decreasing.
//      - Emits block-diagonal uint64_t packed attention masks for <=64-token
//        batches, lane utilization, padding counts, and backend dispatch hints.
//
// Hard invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic runtime env toggle STRATA_PARALLEL_TREE_VERIFY via
//     parallel_tree_verify_enabled() (default OFF; NEVER static-const cached).
//   - Strictly enforces STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, and
//     deterministic tie-breaking across all solvers and packers.
#pragma once

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvParallelTreeVerify = "STRATA_PARALLEL_TREE_VERIFY";
inline constexpr const char* kEnvParallelTreeHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvParallelTreeKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvParallelTreeAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

inline constexpr std::size_t kParallelTreeMaxNodes = 64u;
inline constexpr std::uint32_t kParallelTreeWave32Width = 32u;  // RDNA 3 gfx1101 Wave32
inline constexpr std::uint32_t kParallelTreeWarp32Width = 32u;  // CUDA sm_86 Warp32
inline constexpr std::uint32_t kParallelTreeDefaultMaxBatchTokens = 64u;
inline constexpr std::uint64_t kParallelTreeSm86L2Bytes = 3ULL << 20;  // 3 MiB RTX 3060 L2
inline constexpr bool kParallelTreeZeroSsdPass = true;

// Dynamic runtime env toggle: reads STRATA_PARALLEL_TREE_VERIFY on every call
// (NEVER static-const cached). Default OFF; ONLY exact "1" enables.
inline bool parallel_tree_verify_enabled() noexcept {
    return env_flag_enabled(kEnvParallelTreeVerify);
}

#ifndef STRATA_CORE_SWIFT_TREE_ENV_DEFINED
#define STRATA_CORE_SWIFT_TREE_ENV_DEFINED
inline constexpr const char* kEnvSwiftTreeSpec = "STRATA_SWIFT_TREE_SPEC";
inline constexpr const char* kEnvSwiftTreeMaxNodes = "STRATA_SWIFT_TREE_MAX_NODES";
inline constexpr std::size_t kSwiftTreeHardMaxNodes = 64u;
inline constexpr std::size_t kSwiftTreeDefaultMaxNodes = 16u;
inline constexpr std::uint64_t kSwiftRx7800XtDisplayCapBytes = 15360ULL << 20;
inline constexpr std::uint64_t kSwiftRx7800XtMallCapBytes = 52ULL << 20;

// Dynamic runtime env toggle for Swift bounded-cost tree speculative verification.
// Strict exact "1" enables; NEVER static-const cached.
inline bool swift_tree_spec_enabled() noexcept {
    return env_flag_enabled(kEnvSwiftTreeSpec);
}

// Dynamic max-nodes cap from STRATA_SWIFT_TREE_MAX_NODES (NEVER cached).
inline std::size_t swift_tree_max_nodes(std::size_t fallback = kSwiftTreeDefaultMaxNodes) noexcept {
    const std::size_t clamped_fb = std::clamp<std::size_t>(fallback, 1u, kSwiftTreeHardMaxNodes);
    const int parsed = env_int(kEnvSwiftTreeMaxNodes, -1);
    if (parsed <= 0) return clamped_fb;
    return std::clamp<std::size_t>(static_cast<std::size_t>(parsed), 1u, kSwiftTreeHardMaxNodes);
}
#endif

// Computes a bounded tree verification node cap that keeps verify latency and memory
// within the RX 7800 XT 15360 MiB display cap and <= 52 MiB RDNA3 MALL working-set sweet spot.
inline std::size_t compute_swift_bounded_tree_budget(
    std::size_t requested_max_nodes,
    std::uint64_t kv_slot_bytes,
    std::uint64_t available_vram_bytes,
    std::uint64_t per_node_activation_bytes = 262144ULL,
    std::uint64_t mall_budget_bytes = kSwiftRx7800XtMallCapBytes) noexcept {
    if (requested_max_nodes == 0u) return 0u;
    std::size_t cap = std::min<std::size_t>(requested_max_nodes, kParallelTreeMaxNodes);
    if (swift_tree_spec_enabled()) {
        cap = std::min<std::size_t>(cap, swift_tree_max_nodes(cap));
    }
    if (kv_slot_bytes > 0u) {
        const std::uint64_t safe_vram = (std::min)(available_vram_bytes, kSwiftRx7800XtDisplayCapBytes);
        const std::uint64_t max_by_vram = safe_vram / kv_slot_bytes;
        if (max_by_vram == 0u) return 1u;
        cap = std::min<std::size_t>(cap, static_cast<std::size_t>(std::min<std::uint64_t>(max_by_vram, kParallelTreeMaxNodes)));
    }
    if (per_node_activation_bytes > 0u && mall_budget_bytes > 0u) {
        const std::uint64_t safe_mall = (std::min)(mall_budget_bytes, kSwiftRx7800XtMallCapBytes);
        const std::uint64_t max_by_mall = safe_mall / per_node_activation_bytes;
        if (max_by_mall == 0u) return 1u;
        cap = std::min<std::size_t>(cap, static_cast<std::size_t>(std::min<std::uint64_t>(max_by_mall, kParallelTreeMaxNodes)));
    }
    return std::max<std::size_t>(1u, cap);
}

namespace parallel_tree_detail {

inline constexpr std::uint64_t bitmask_for_n_nodes(std::size_t n) noexcept {
    if (n == 0u) {
        return 0ULL;
    }
    if (n >= kParallelTreeMaxNodes) {
        return ~0ULL;
    }
    return (1ULL << n) - 1ULL;
}

inline bool env_is_unset_or_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline bool checked_add_u32(std::uint32_t a, std::uint32_t b, std::uint32_t& out) noexcept {
    if (a > std::numeric_limits<std::uint32_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline std::uint32_t round_up_multiple(std::uint32_t value, std::uint32_t align) noexcept {
    if (align == 0u || value == 0u) {
        return value;
    }
    const std::uint32_t rem = value % align;
    if (rem == 0u) {
        return value;
    }
    const std::uint32_t add = align - rem;
    if (value > std::numeric_limits<std::uint32_t>::max() - add) {
        return 0u;  // Overflow signal
    }
    return value + add;
}

inline std::int32_t deterministic_argmax(const std::vector<float>& probs) noexcept {
    if (probs.empty()) {
        return -1;
    }
    bool found = false;
    std::int32_t best_tok = -1;
    double best_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double v = static_cast<double>(probs[i]);
        if (std::isfinite(v) && (!found || v > best_val)) {
            found = true;
            best_val = v;
            best_tok = static_cast<std::int32_t>(i);
        }
    }
    return best_tok;
}

inline std::int32_t deterministic_sample_categorical(const std::vector<double>& weights,
                                                     double total_weight,
                                                     double u_draw) noexcept {
    if (weights.empty() || !(total_weight > 0.0) || !std::isfinite(total_weight) ||
        !std::isfinite(u_draw)) {
        return -1;
    }
    const double clamped_u = std::clamp(u_draw, 0.0, 1.0 - std::numeric_limits<double>::epsilon());
    const double target = clamped_u * total_weight;
    double acc = 0.0;
    std::int32_t last_positive = -1;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double w = weights[i];
        if (w > 0.0) {
            last_positive = static_cast<std::int32_t>(i);
            acc += w;
            if (target < acc) {
                return static_cast<std::int32_t>(i);
            }
        }
    }
    return last_positive;
}

}  // namespace parallel_tree_detail

// Runtime invariant check snapshot for STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS.
struct ParallelTreeRuntimeInvariants {
    bool hc_q8_zero = true;
    bool kv_fp8_zero = true;
    bool zero_ssd_pass = kParallelTreeZeroSsdPass;

    bool ok() const noexcept {
        return hc_q8_zero && kv_fp8_zero && zero_ssd_pass;
    }
};

// Dynamically checks STRATA_HC_Q8=0, STRATA_KV_FP8=0, and 0-SSD PASS (never cached).
inline ParallelTreeRuntimeInvariants check_parallel_tree_invariants() noexcept {
    ParallelTreeRuntimeInvariants inv{};
    inv.hc_q8_zero = parallel_tree_detail::env_is_unset_or_zero(kEnvParallelTreeHcQ8Guard);
    inv.kv_fp8_zero = parallel_tree_detail::env_is_unset_or_zero(kEnvParallelTreeKvFp8Guard);
    inv.zero_ssd_pass = kParallelTreeZeroSsdPass &&
                        parallel_tree_detail::env_is_unset_or_zero(kEnvParallelTreeAllowSsdSpill);
    return inv;
}

inline bool parallel_tree_invariants_ok() noexcept {
    return check_parallel_tree_invariants().ok();
}

enum class ParallelTreeStatus : std::uint8_t {
    Ok = 0,
    EmptyTree = 1,
    ExceedsMaxNodes = 2,
    InvalidRoot = 3,
    InvalidParent = 4,
    CycleDetected = 5,
    InvalidDistribution = 6,
    InvariantViolation = 7,
    InvalidBatchConfig = 8,
};

inline constexpr const char* parallel_tree_status_name(ParallelTreeStatus status) noexcept {
    switch (status) {
        case ParallelTreeStatus::Ok:                  return "Ok";
        case ParallelTreeStatus::EmptyTree:           return "EmptyTree";
        case ParallelTreeStatus::ExceedsMaxNodes:     return "ExceedsMaxNodes";
        case ParallelTreeStatus::InvalidRoot:         return "InvalidRoot";
        case ParallelTreeStatus::InvalidParent:       return "InvalidParent";
        case ParallelTreeStatus::CycleDetected:       return "CycleDetected";
        case ParallelTreeStatus::InvalidDistribution: return "InvalidDistribution";
        case ParallelTreeStatus::InvariantViolation:  return "InvariantViolation";
        case ParallelTreeStatus::InvalidBatchConfig:  return "InvalidBatchConfig";
    }
    return "Unknown";
}

enum class ParallelTreeBackend : std::uint8_t {
    Rdna3Gfx1101Wave32 = 0,  // AMD RX 7800 XT (gfx1101), Wave32 (32 lanes), 64 MiB MALL
    CudaSm86Warp32 = 1,      // NVIDIA RTX 3060 (sm_86), Warp32 (32 lanes), 3 MiB L2
};

enum class ParallelTreeSpecMode : std::uint8_t {
    Medusa = 0,
    Eagle3 = 1,
    Mtp = 2,
};

enum class ParallelTreeVerifyMode : std::uint8_t {
    Greedy = 0,
    StochasticRejection = 1,
};

inline constexpr bool is_valid_parallel_tree_backend(ParallelTreeBackend backend) noexcept {
    return backend == ParallelTreeBackend::Rdna3Gfx1101Wave32 ||
           backend == ParallelTreeBackend::CudaSm86Warp32;
}

inline constexpr bool is_valid_parallel_tree_spec_mode(ParallelTreeSpecMode mode) noexcept {
    return mode == ParallelTreeSpecMode::Medusa ||
           mode == ParallelTreeSpecMode::Eagle3 ||
           mode == ParallelTreeSpecMode::Mtp;
}

inline constexpr std::uint32_t parallel_tree_backend_lane_width(ParallelTreeBackend backend) noexcept {
    switch (backend) {
        case ParallelTreeBackend::Rdna3Gfx1101Wave32: return kParallelTreeWave32Width;
        case ParallelTreeBackend::CudaSm86Warp32:     return kParallelTreeWarp32Width;
    }
    return kParallelTreeWave32Width;
}

inline constexpr const char* parallel_tree_backend_arch_name(ParallelTreeBackend backend) noexcept {
    switch (backend) {
        case ParallelTreeBackend::Rdna3Gfx1101Wave32: return "gfx1101";
        case ParallelTreeBackend::CudaSm86Warp32:     return "sm_86";
    }
    return "gfx1101";
}

struct ParallelTreeVerifyConfig {
    ParallelTreeBackend backend = ParallelTreeBackend::Rdna3Gfx1101Wave32;
    ParallelTreeSpecMode spec_mode = ParallelTreeSpecMode::Eagle3;
    std::size_t max_nodes = kParallelTreeMaxNodes;
    std::uint32_t max_tokens_per_batch = kParallelTreeDefaultMaxBatchTokens;  // Multiple of 32
    bool enforce_runtime_invariants = true;
    bool hc_q8_enabled = false;        // MUST be false (STRATA_HC_Q8=0)
    bool kv_fp8_enabled = false;       // MUST be false (STRATA_KV_FP8=0)
    bool ssd_paging_enabled = false;   // MUST be false (0-SSD PASS)

    bool config_invariants_ok() const noexcept {
        return !hc_q8_enabled && !kv_fp8_enabled && !ssd_paging_enabled && kParallelTreeZeroSsdPass;
    }
};

// Node descriptor for compiling a speculative draft tree into a 64-bit bitmask.
struct ParallelTreeNodeInput {
    std::int32_t token_id = 0;
    std::int32_t parent_idx = -1;  // -1 for the unique root anchor node
    float draft_score = 0.0f;      // Optional confidence/log-prob used for deterministic tie-breaking
};

// Compiled causal-tree attention mask & topology for up to 64 speculative nodes.
// Bit j of ancestor_mask[i] is 1 iff node j is an ancestor of (or equal to) node i.
struct CompiledTreeAttentionMask {
    ParallelTreeStatus status = ParallelTreeStatus::Ok;
    std::size_t num_nodes = 0;
    std::int32_t root_idx = -1;
    std::uint32_t max_depth = 0;

    std::vector<std::int32_t> parent_idx;
    std::vector<std::int32_t> token_id;
    std::vector<float> draft_score;
    std::vector<std::uint32_t> depth;
    std::vector<std::int32_t> position_offset;
    std::vector<std::uint64_t> ancestor_mask;
    std::vector<std::uint64_t> descendant_mask;
    std::vector<std::uint64_t> children_mask;
    std::vector<std::vector<std::int32_t>> children;
    std::vector<std::int32_t> topo_order;

    bool ok() const noexcept {
        return status == ParallelTreeStatus::Ok && num_nodes > 0 &&
               num_nodes <= kParallelTreeMaxNodes && root_idx >= 0 &&
               static_cast<std::size_t>(root_idx) < num_nodes &&
               parent_idx.size() == num_nodes &&
               token_id.size() == num_nodes &&
               draft_score.size() == num_nodes &&
               depth.size() == num_nodes &&
               position_offset.size() == num_nodes &&
               ancestor_mask.size() == num_nodes &&
               descendant_mask.size() == num_nodes &&
               children_mask.size() == num_nodes &&
               children.size() == num_nodes &&
               topo_order.size() == num_nodes;
    }

    bool can_attend(std::size_t query_node, std::size_t key_node) const noexcept {
        if (!ok() || query_node >= num_nodes || key_node >= num_nodes) {
            return false;
        }
        return ((ancestor_mask[query_node] >> key_node) & 1ULL) != 0ULL;
    }

    std::uint32_t popcount_ancestors(std::size_t node_idx) const noexcept {
        if (!ok() || node_idx >= num_nodes) {
            return 0u;
        }
        return static_cast<std::uint32_t>(std::popcount(ancestor_mask[node_idx]));
    }

    // Row-major N x N binary causal tree attention mask (1 = attend, 0 = masked).
    std::vector<std::uint8_t> to_dense_mask() const {
        if (!ok()) {
            return {};
        }
        std::vector<std::uint8_t> mask(num_nodes * num_nodes, 0u);
        for (std::size_t i = 0; i < num_nodes; ++i) {
            const std::uint64_t row = ancestor_mask[i];
            for (std::size_t j = 0; j < num_nodes; ++j) {
                mask[i * num_nodes + j] = static_cast<std::uint8_t>((row >> j) & 1ULL);
            }
        }
        return mask;
    }

    // Row-major N x N additive attention bias (0.0f for attend, masked_value for masked).
    std::vector<float> to_additive_attention_bias(
        float masked_value = -std::numeric_limits<float>::infinity()) const {
        if (!ok()) {
            return {};
        }
        std::vector<float> bias(num_nodes * num_nodes, masked_value);
        for (std::size_t i = 0; i < num_nodes; ++i) {
            const std::uint64_t row = ancestor_mask[i];
            for (std::size_t j = 0; j < num_nodes; ++j) {
                if (((row >> j) & 1ULL) != 0ULL) {
                    bias[i * num_nodes + j] = 0.0f;
                }
            }
        }
        return bias;
    }

    // Returns node indices along the unique path from root_idx down to node_idx (inclusive).
    std::vector<std::int32_t> path_from_root(std::size_t node_idx) const {
        std::vector<std::int32_t> path;
        if (!ok() || node_idx >= num_nodes) {
            return path;
        }
        std::int32_t curr = static_cast<std::int32_t>(node_idx);
        std::size_t guard = 0;
        while (curr >= 0 && static_cast<std::size_t>(curr) < num_nodes && guard <= num_nodes) {
            path.push_back(curr);
            if (curr == root_idx) {
                break;
            }
            curr = parent_idx[static_cast<std::size_t>(curr)];
            ++guard;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }
};

// Compiles a speculative draft tree (<= 64 nodes, arbitrary node ordering) into
// uint64_t causal-tree ancestor/descendant/children bitmasks with full validation.
inline CompiledTreeAttentionMask compile_tree_attention_mask(
    const std::vector<ParallelTreeNodeInput>& nodes,
    std::size_t max_nodes_cap = kParallelTreeMaxNodes) {
    CompiledTreeAttentionMask out{};
    const std::size_t n = nodes.size();
    if (n == 0u) {
        out.status = ParallelTreeStatus::EmptyTree;
        return out;
    }
    const std::size_t effective_cap = (std::min)(max_nodes_cap, kParallelTreeMaxNodes);
    if (effective_cap == 0u || n > effective_cap) {
        out.status = ParallelTreeStatus::ExceedsMaxNodes;
        return out;
    }

    // Pass 1: Validate parent bounds, self-loops, and unique root.
    std::int32_t root = -1;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t p = nodes[i].parent_idx;
        if (p == -1) {
            if (root != -1) {
                out.status = ParallelTreeStatus::InvalidRoot;
                return out;
            }
            root = static_cast<std::int32_t>(i);
        } else if (p < -1 || static_cast<std::size_t>(p) >= n) {
            out.status = ParallelTreeStatus::InvalidParent;
            return out;
        } else if (static_cast<std::size_t>(p) == i) {
            out.status = ParallelTreeStatus::CycleDetected;
            return out;
        }
    }

    // Pass 2: 3-color parent-chain walk to detect any directed cycle (including
    // cycles disconnected from root or graphs with zero roots).
    // state: 0 = unvisited, 1 = visiting in current walk, 2 = verified acyclic.
    std::vector<std::uint8_t> state(n, 0u);
    std::vector<std::size_t> chain;
    chain.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        if (state[i] == 2u) {
            continue;
        }
        chain.clear();
        std::int32_t curr = static_cast<std::int32_t>(i);
        while (curr != -1) {
            const std::size_t u = static_cast<std::size_t>(curr);
            if (state[u] == 1u) {
                out.status = ParallelTreeStatus::CycleDetected;
                return out;
            }
            if (state[u] == 2u) {
                break;
            }
            state[u] = 1u;
            chain.push_back(u);
            curr = nodes[u].parent_idx;
        }
        for (std::size_t u : chain) {
            state[u] = 2u;
        }
    }

    if (root == -1) {
        out.status = ParallelTreeStatus::InvalidRoot;
        return out;
    }

    // Pass 3: Populate topology, sorted children lists, deterministic BFS topo_order,
    // depths, position offsets, and uint64_t ancestor/children/descendant bitmasks.
    out.status = ParallelTreeStatus::Ok;
    out.num_nodes = n;
    out.root_idx = root;
    out.parent_idx.resize(n);
    out.token_id.resize(n);
    out.draft_score.resize(n);
    out.depth.assign(n, 0u);
    out.position_offset.assign(n, 0);
    out.ancestor_mask.assign(n, 0ULL);
    out.descendant_mask.assign(n, 0ULL);
    out.children_mask.assign(n, 0ULL);
    out.children.assign(n, {});
    out.topo_order.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        out.parent_idx[i] = nodes[i].parent_idx;
        out.token_id[i] = nodes[i].token_id;
        out.draft_score[i] = nodes[i].draft_score;
        if (nodes[i].parent_idx >= 0) {
            const std::size_t p = static_cast<std::size_t>(nodes[i].parent_idx);
            out.children[p].push_back(static_cast<std::int32_t>(i));
            out.children_mask[p] |= (1ULL << i);
        }
    }

    // Children are already inserted in ascending node index order (0..n-1),
    // ensuring deterministic BFS traversal with zero heap queue allocations.
    out.depth[static_cast<std::size_t>(root)] = 0u;
    out.position_offset[static_cast<std::size_t>(root)] = 0;
    out.ancestor_mask[static_cast<std::size_t>(root)] = (1ULL << static_cast<std::size_t>(root));
    out.topo_order.push_back(root);

    std::uint32_t max_d = 0u;
    for (std::size_t head = 0u; head < out.topo_order.size(); ++head) {
        const std::size_t u = static_cast<std::size_t>(out.topo_order[head]);
        const std::uint32_t next_d = out.depth[u] + 1u;
        const std::uint64_t u_anc = out.ancestor_mask[u];

        for (std::int32_t c_i32 : out.children[u]) {
            const std::size_t c = static_cast<std::size_t>(c_i32);
            out.depth[c] = next_d;
            out.position_offset[c] = static_cast<std::int32_t>(next_d);
            out.ancestor_mask[c] = u_anc | (1ULL << c);
            if (next_d > max_d) {
                max_d = next_d;
            }
            out.topo_order.push_back(c_i32);
        }
    }

    // Sanity check: every node must be reachable from root.
    if (out.topo_order.size() != n) {
        out.status = ParallelTreeStatus::CycleDetected;
        out.num_nodes = 0;
        out.root_idx = -1;
        return out;
    }

    // Bottom-up accumulation for descendant_mask.
    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t u = static_cast<std::size_t>(out.topo_order[idx - 1u]);
        std::uint64_t desc = (1ULL << u);
        for (std::int32_t c_i32 : out.children[u]) {
            desc |= out.descendant_mask[static_cast<std::size_t>(c_i32)];
        }
        out.descendant_mask[u] = desc;
    }

    out.max_depth = max_d;
    return out;
}

// Verification result for greedy, branch-parallel stochastic, or SpecInfer solvers.
struct ParallelTreeVerifyResult {
    ParallelTreeStatus status = ParallelTreeStatus::Ok;
    ParallelTreeVerifyMode mode = ParallelTreeVerifyMode::Greedy;

    // Indices of accepted tree nodes starting with root_idx (size = 1 + accepted_draft_count).
    std::vector<std::int32_t> accepted_node_indices;
    // Accepted draft tokens (excluding root_idx anchor; size = accepted_draft_count).
    std::vector<std::int32_t> accepted_draft_tokens;
    // Bonus/fallback token predicted by target model after the deepest accepted node.
    std::int32_t bonus_token = -1;
    // All newly committed tokens: accepted_draft_tokens followed by bonus_token (if >= 0).
    std::vector<std::int32_t> committed_tokens;

    // Bitmasks over tree nodes [0, N): directly usable for KV CoW commit/rollback.
    std::uint64_t accepted_node_mask = 0ULL;
    std::uint64_t rejected_node_mask = 0ULL;

    std::size_t accepted_draft_count = 0;
    std::size_t total_emitted_tokens = 0;
    double cumulative_path_score = 0.0;
    double acceptance_rate = 0.0;  // accepted_draft_count / max_depth (0.0 if max_depth == 0)

    bool ok() const noexcept {
        return status == ParallelTreeStatus::Ok;
    }
};

// Greedy longest-accepted-path solver:
// target_argmax_tokens[u] is the target model's greedy next-token prediction at node u.
// A child c of u matches iff mask.token_id[c] == target_argmax_tokens[u].
// Deterministic tie-breaking:
//   1. Longest accepted path length
//   2. Highest cumulative finite draft_score along the accepted suffix
//   3. Lowest child node index at the point of divergence
inline ParallelTreeVerifyResult solve_greedy_longest_path(
    const CompiledTreeAttentionMask& mask,
    const std::vector<std::int32_t>& target_argmax_tokens) {
    ParallelTreeVerifyResult res{};
    res.mode = ParallelTreeVerifyMode::Greedy;

    if (!mask.ok()) {
        res.status = mask.status == ParallelTreeStatus::Ok
                         ? ParallelTreeStatus::EmptyTree
                         : mask.status;
        return res;
    }
    const std::size_t n = mask.num_nodes;
    if (target_argmax_tokens.size() != n) {
        res.status = ParallelTreeStatus::InvalidDistribution;
        return res;
    }

    // Bottom-up exact DP over reverse topological order.
    std::vector<std::size_t> best_len(n, 0u);
    std::vector<double> best_score(n, 0.0);
    std::vector<std::int32_t> best_next(n, -1);

    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t u = static_cast<std::size_t>(mask.topo_order[idx - 1u]);
        const std::int32_t target_tok = target_argmax_tokens[u];

        bool found = false;
        std::size_t chosen_len = 0u;
        double chosen_score = -std::numeric_limits<double>::infinity();
        std::int32_t chosen_child = -1;

        for (std::int32_t c_i32 : mask.children[u]) {
            const std::size_t c = static_cast<std::size_t>(c_i32);
            if (mask.token_id[c] != target_tok) {
                continue;
            }
            const std::size_t cand_len = 1u + best_len[c];
            const double c_score = std::isfinite(mask.draft_score[c])
                                       ? static_cast<double>(mask.draft_score[c])
                                       : 0.0;
            const double cand_score = c_score + best_score[c];

            const bool better =
                !found ||
                (cand_len > chosen_len) ||
                (cand_len == chosen_len && cand_score > chosen_score) ||
                (cand_len == chosen_len && cand_score == chosen_score && c_i32 < chosen_child);

            if (better) {
                found = true;
                chosen_len = cand_len;
                chosen_score = cand_score;
                chosen_child = c_i32;
            }
        }

        if (found) {
            best_len[u] = chosen_len;
            best_score[u] = chosen_score;
            best_next[u] = chosen_child;
        }
    }

    // Trace longest accepted path starting at root_idx.
    std::int32_t curr = mask.root_idx;
    std::uint64_t acc_mask = 0ULL;
    while (curr >= 0) {
        res.accepted_node_indices.push_back(curr);
        acc_mask |= (1ULL << static_cast<std::size_t>(curr));
        const std::int32_t nxt = best_next[static_cast<std::size_t>(curr)];
        if (nxt >= 0) res.accepted_draft_tokens.push_back(mask.token_id[static_cast<std::size_t>(nxt)]);
        curr = nxt;
    }
    const std::int32_t deepest_node = res.accepted_node_indices.back();
    res.bonus_token = target_argmax_tokens[static_cast<std::size_t>(deepest_node)];
    res.committed_tokens = res.accepted_draft_tokens;
    if (res.bonus_token >= 0) {
        res.committed_tokens.push_back(res.bonus_token);
    }
    res.accepted_node_mask = acc_mask;
    res.rejected_node_mask = parallel_tree_detail::bitmask_for_n_nodes(n) & ~acc_mask;
    res.accepted_draft_count = res.accepted_draft_tokens.size();
    res.total_emitted_tokens = res.committed_tokens.size();
    res.cumulative_path_score = best_score[static_cast<std::size_t>(mask.root_idx)];
    res.acceptance_rate = (mask.max_depth > 0u)
                              ? (static_cast<double>(res.accepted_draft_count) / static_cast<double>(mask.max_depth))
                              : 0.0;
    res.status = ParallelTreeStatus::Ok;
    return res;
}

// Per-node scalar probabilities for branch-parallel stochastic rejection sampling.
// For each non-root node c, target_prob[c] = p_target(token_id[c] | parent(c)),
// draft_prob[c] = q_draft(token_id[c] | parent(c)), and uniform_draw[c] in [0, 1).
// Node c passes stochastic rejection iff uniform_draw[c] < min(1.0, target_prob[c] / draft_prob[c]).
struct StochasticBranchScalarInput {
    std::vector<float> target_prob;        // size N (root entry ignored)
    std::vector<float> draft_prob;         // size N (root entry ignored; must be > 0 for non-root)
    std::vector<float> uniform_draw;       // size N (root entry ignored; must be in [0, 1))
    std::vector<std::int32_t> bonus_token; // size N: fallback/bonus token at each node
};

// Branch-parallel stochastic rejection-sampling longest-accepted-path solver.
// Finds the longest accepted root-to-descendant path where every edge passes
// rejection sampling. Deterministic tie-breaking:
//   1. Longest accepted path length
//   2. Highest cumulative target_prob along the accepted suffix
//   3. Lowest child node index at the point of divergence
inline ParallelTreeVerifyResult solve_stochastic_longest_path(
    const CompiledTreeAttentionMask& mask,
    const StochasticBranchScalarInput& input) {
    ParallelTreeVerifyResult res{};
    res.mode = ParallelTreeVerifyMode::StochasticRejection;

    if (!mask.ok()) {
        res.status = mask.status == ParallelTreeStatus::Ok
                         ? ParallelTreeStatus::EmptyTree
                         : mask.status;
        return res;
    }
    const std::size_t n = mask.num_nodes;
    if (input.target_prob.size() != n || input.draft_prob.size() != n ||
        input.uniform_draw.size() != n || input.bonus_token.size() != n) {
        res.status = ParallelTreeStatus::InvalidDistribution;
        return res;
    }

    // Validate probabilities & uniform draws for all non-root nodes.
    std::vector<bool> node_passes(n, false);
    node_passes[static_cast<std::size_t>(mask.root_idx)] = true;
    for (std::size_t i = 0; i < n; ++i) {
        if (static_cast<std::int32_t>(i) == mask.root_idx) {
            continue;
        }
        const double p = static_cast<double>(input.target_prob[i]);
        const double q = static_cast<double>(input.draft_prob[i]);
        const double u = static_cast<double>(input.uniform_draw[i]);
        if (!std::isfinite(p) || !std::isfinite(q) || !std::isfinite(u) ||
            p < 0.0 || p > 1.0 + 1e-6 || q <= 0.0 || q > 1.0 + 1e-6 ||
            u < 0.0 || u >= 1.0) {
            res.status = ParallelTreeStatus::InvalidDistribution;
            return res;
        }
        const double alpha = (std::min)(1.0, p / q);
        node_passes[i] = (u < alpha);
    }

    // Bottom-up DP for longest accepted path among passing nodes.
    std::vector<std::size_t> best_len(n, 0u);
    std::vector<double> best_score(n, 0.0);
    std::vector<std::int32_t> best_next(n, -1);

    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t u = static_cast<std::size_t>(mask.topo_order[idx - 1u]);
        bool found = false;
        std::size_t chosen_len = 0u;
        double chosen_score = -std::numeric_limits<double>::infinity();
        std::int32_t chosen_child = -1;

        for (std::int32_t c_i32 : mask.children[u]) {
            const std::size_t c = static_cast<std::size_t>(c_i32);
            if (!node_passes[c]) {
                continue;
            }
            const std::size_t cand_len = 1u + best_len[c];
            const double cand_score = static_cast<double>(input.target_prob[c]) + best_score[c];

            const bool better =
                !found ||
                (cand_len > chosen_len) ||
                (cand_len == chosen_len && cand_score > chosen_score) ||
                (cand_len == chosen_len && cand_score == chosen_score && c_i32 < chosen_child);

            if (better) {
                found = true;
                chosen_len = cand_len;
                chosen_score = cand_score;
                chosen_child = c_i32;
            }
        }

        if (found) {
            best_len[u] = chosen_len;
            best_score[u] = chosen_score;
            best_next[u] = chosen_child;
        }
    }

    std::int32_t curr = mask.root_idx;
    std::uint64_t acc_mask = 0ULL;
    while (curr >= 0) {
        res.accepted_node_indices.push_back(curr);
        acc_mask |= (1ULL << static_cast<std::size_t>(curr));
        const std::int32_t nxt = best_next[static_cast<std::size_t>(curr)];
        if (nxt >= 0) {
            res.accepted_draft_tokens.push_back(mask.token_id[static_cast<std::size_t>(nxt)]);
        }
        curr = nxt;
    }

    const std::int32_t deepest_node = res.accepted_node_indices.back();
    res.bonus_token = input.bonus_token[static_cast<std::size_t>(deepest_node)];
    res.committed_tokens = res.accepted_draft_tokens;
    if (res.bonus_token >= 0) {
        res.committed_tokens.push_back(res.bonus_token);
    }

    const std::uint64_t all_mask = parallel_tree_detail::bitmask_for_n_nodes(n);
    res.accepted_node_mask = acc_mask;
    res.rejected_node_mask = all_mask & ~acc_mask;
    res.accepted_draft_count = res.accepted_draft_tokens.size();
    res.total_emitted_tokens = res.committed_tokens.size();
    res.cumulative_path_score = best_score[static_cast<std::size_t>(mask.root_idx)];
    res.acceptance_rate = (mask.max_depth > 0u)
                              ? (static_cast<double>(res.accepted_draft_count) /
                                 static_cast<double>(mask.max_depth))
                              : 0.0;
    res.status = ParallelTreeStatus::Ok;
    return res;
}

// Full-distribution lossless SpecInfer / EAGLE-3 sequential-sibling tree rejection input.
struct SpecInferTreeVerifyInput {
    // target_probs[u] is the target probability distribution over [0, V) at node u.
    std::vector<std::vector<float>> target_probs;
    // Optional full draft distribution draft_probs[u] over [0, V) at node u.
    // When provided (size == N and draft_probs[u].size() == target_probs[u].size()),
    // rejection updates the exact Leviathan/EAGLE-3 residual p_res = max(0, p_res - q_u).
    // When empty, falls back to sparse per-child residual p_res[tok] = max(0, p_res[tok] - q_c).
    std::vector<std::vector<float>> draft_probs;
    // child_draft_prob[c] is q_draft(token_id[c] | parent(c)) > 0 for non-root nodes.
    std::vector<float> child_draft_prob;
    // child_uniform_draw[c] in [0, 1) used when testing child c.
    std::vector<float> child_uniform_draw;
    // fallback_uniform_draw[u] in [0, 1) used to sample the residual/bonus token at node u.
    std::vector<float> fallback_uniform_draw;
};

// Exact lossless SpecInfer / EAGLE-3 multi-branch tree verification (Delta-KLD = 0.000).
// At each accepted node u, siblings c are verified in deterministic order
// (descending child_draft_prob, ties broken by ascending node index):
//   - Accept c if u_draw < min(1, p_res[tok] / q_c), then descend into c.
//   - Otherwise reject c, subtract q_c from p_res[tok] (clamped at 0), and
//     continue to the next sibling.
//   - When no sibling is accepted (or u is a leaf), sample the bonus token
//     from the normalized residual distribution p_res.
inline ParallelTreeVerifyResult solve_specinfer_tree_rejection(
    const CompiledTreeAttentionMask& mask,
    const SpecInferTreeVerifyInput& input) {
    ParallelTreeVerifyResult res{};
    res.mode = ParallelTreeVerifyMode::StochasticRejection;

    if (!mask.ok()) {
        res.status = mask.status == ParallelTreeStatus::Ok
                         ? ParallelTreeStatus::EmptyTree
                         : mask.status;
        return res;
    }
    const std::size_t n = mask.num_nodes;
    if (input.target_probs.size() != n || input.child_draft_prob.size() != n ||
        input.child_uniform_draw.size() != n || input.fallback_uniform_draw.size() != n) {
        res.status = ParallelTreeStatus::InvalidDistribution;
        return res;
    }

    // Validate non-root draft probs and uniform draws.
    for (std::size_t i = 0; i < n; ++i) {
        const double fu = static_cast<double>(input.fallback_uniform_draw[i]);
        if (!std::isfinite(fu) || fu < 0.0 || fu >= 1.0) {
            res.status = ParallelTreeStatus::InvalidDistribution;
            return res;
        }
        if (static_cast<std::int32_t>(i) == mask.root_idx) {
            continue;
        }
        const double q = static_cast<double>(input.child_draft_prob[i]);
        const double cu = static_cast<double>(input.child_uniform_draw[i]);
        if (!std::isfinite(q) || q <= 0.0 || q > 1.0 + 1e-6 ||
            !std::isfinite(cu) || cu < 0.0 || cu >= 1.0) {
            res.status = ParallelTreeStatus::InvalidDistribution;
            return res;
        }
    }
    if (!input.draft_probs.empty() && input.draft_probs.size() != n) {
        res.status = ParallelTreeStatus::InvalidDistribution;
        return res;
    }

    auto make_invalid_dist = []() {
        ParallelTreeVerifyResult err{};
        err.mode = ParallelTreeVerifyMode::StochasticRejection;
        err.status = ParallelTreeStatus::InvalidDistribution;
        return err;
    };

    std::int32_t curr = mask.root_idx;
    std::uint64_t acc_mask = 0ULL;
    double score_sum = 0.0;
    std::vector<double> p_res;
    std::vector<std::int32_t> ordered_children;

    while (curr >= 0) {
        const std::size_t u = static_cast<std::size_t>(curr);
        res.accepted_node_indices.push_back(curr);
        acc_mask |= (1ULL << u);

        const auto& p_raw = input.target_probs[u];
        if (p_raw.empty()) {
            return make_invalid_dist();
        }
        if (!input.draft_probs.empty() && input.draft_probs[u].size() != p_raw.size()) {
            return make_invalid_dist();
        }

        // Normalize target distribution p_res at node u (reuses buffer capacity across depths).
        p_res.resize(p_raw.size());
        double p_sum = 0.0;
        for (std::size_t v = 0; v < p_raw.size(); ++v) {
            const double pv = static_cast<double>(p_raw[v]);
            if (!std::isfinite(pv) || pv < 0.0) {
                return make_invalid_dist();
            }
            p_res[v] = pv;
            p_sum += pv;
        }
        if (!(p_sum > 0.0) || !std::isfinite(p_sum)) {
            return make_invalid_dist();
        }
        const double inv_p_sum = 1.0 / p_sum;
        for (double& pv : p_res) {
            pv *= inv_p_sum;
        }

        const bool has_full_q =
            (input.draft_probs.size() == n && input.draft_probs[u].size() == p_res.size());

        // Deterministic sibling ordering:
        // - With full draft_probs (SpecInfer i.i.d. stochastic tree verification), preserve
        //   canonical node-index order so siblings stay statistically independent (sorting
        //   by draft_prob introduces order-statistic bias and breaks Delta-KLD = 0).
        // - Without full draft_probs, sort by descending draft_prob then ascending node index.
        ordered_children = mask.children[u];
        if (!has_full_q) {
            std::sort(ordered_children.begin(), ordered_children.end(),
                      [&](std::int32_t a, std::int32_t b) noexcept {
                          const double qa = static_cast<double>(
                              input.child_draft_prob[static_cast<std::size_t>(a)]);
                          const double qb = static_cast<double>(
                              input.child_draft_prob[static_cast<std::size_t>(b)]);
                          if (qa != qb) {
                              return qa > qb;
                          }
                          return a < b;
                      });
        }

        std::int32_t accepted_child = -1;
        bool full_q_validated = false;
        double inv_q_sum = 0.0;

        for (std::int32_t c_i32 : ordered_children) {
            const std::size_t c = static_cast<std::size_t>(c_i32);
            const std::int32_t tok = mask.token_id[c];
            if (tok < 0 || static_cast<std::size_t>(tok) >= p_res.size()) {
                return make_invalid_dist();
            }
            const std::size_t tok_u = static_cast<std::size_t>(tok);
            const double q_c = static_cast<double>(input.child_draft_prob[c]);
            const double p_tok = p_res[tok_u];
            const double alpha = (p_tok > 0.0) ? (std::min)(1.0, p_tok / q_c) : 0.0;
            const double u_draw = static_cast<double>(input.child_uniform_draw[c]);

            if (u_draw < alpha) {
                accepted_child = c_i32;
                score_sum += p_tok;
                break;
            }

            // Reject sibling: update and renormalize residual distribution so multi-sibling
            // SpecInfer rejection preserves exact target distribution (Delta-KLD = 0).
            if (has_full_q) {
                if (!full_q_validated) {
                    double q_sum = 0.0;
                    for (float qv : input.draft_probs[u]) {
                        if (!std::isfinite(qv) || qv < 0.0f) {
                            return make_invalid_dist();
                        }
                        q_sum += static_cast<double>(qv);
                    }
                    if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
                        return make_invalid_dist();
                    }
                    inv_q_sum = 1.0 / q_sum;
                    full_q_validated = true;
                }
                const auto& q_u = input.draft_probs[u];
                double res_sum = 0.0;
                for (std::size_t v = 0; v < p_res.size(); ++v) {
                    const double q_norm = static_cast<double>(q_u[v]) * inv_q_sum;
                    p_res[v] = (std::max)(0.0, p_res[v] - q_norm);
                    res_sum += p_res[v];
                }
                if (res_sum > 1e-12) {
                    const double inv_res = 1.0 / res_sum;
                    for (double& pv : p_res) {
                        pv *= inv_res;
                    }
                }
            } else {
                p_res[tok_u] = (std::max)(0.0, p_res[tok_u] - q_c);
            }
        }

        if (accepted_child >= 0) {
            res.accepted_draft_tokens.push_back(
                mask.token_id[static_cast<std::size_t>(accepted_child)]);
            curr = accepted_child;
        } else {
            // Sample bonus / fallback token from residual distribution.
            double exact_res_sum = 0.0;
            for (double w : p_res) {
                exact_res_sum += w;
            }
            if (exact_res_sum > 1e-12) {
                res.bonus_token = parallel_tree_detail::deterministic_sample_categorical(
                    p_res, exact_res_sum, static_cast<double>(input.fallback_uniform_draw[u]));
            } else {
                res.bonus_token = parallel_tree_detail::deterministic_argmax(p_raw);
            }
            break;
        }
    }

    res.committed_tokens = res.accepted_draft_tokens;
    if (res.bonus_token >= 0) {
        res.committed_tokens.push_back(res.bonus_token);
    }

    const std::uint64_t all_mask = parallel_tree_detail::bitmask_for_n_nodes(n);
    res.accepted_node_mask = acc_mask;
    res.rejected_node_mask = all_mask & ~acc_mask;
    res.accepted_draft_count = res.accepted_draft_tokens.size();
    res.total_emitted_tokens = res.committed_tokens.size();
    res.cumulative_path_score = score_sum;
    res.acceptance_rate = (mask.max_depth > 0u)
                              ? (static_cast<double>(res.accepted_draft_count) /
                                 static_cast<double>(mask.max_depth))
                              : 0.0;
    res.status = ParallelTreeStatus::Ok;
    return res;
}

// ============================================================================
// Wave32 (gfx1101) / Warp32 (sm_86) Verification Batch Packer
// ============================================================================

struct TreeVerifyBatchRequest {
    std::uint64_t request_id = 0;
    CompiledTreeAttentionMask compiled_mask;
};

struct PackedTreePlacement {
    std::uint64_t request_id = 0;
    std::size_t input_index = 0;
    std::uint32_t token_offset = 0;
    std::uint32_t num_tokens = 0;
    std::uint32_t wave_start = 0;
    std::uint32_t wave_span = 0;
};

struct PackedVerificationBatch {
    std::uint32_t batch_index = 0;
    ParallelTreeBackend backend = ParallelTreeBackend::Rdna3Gfx1101Wave32;
    std::uint32_t lane_width = kParallelTreeWave32Width;
    std::uint32_t used_tokens = 0;
    std::uint32_t padded_tokens = 0;
    std::uint32_t padding_tokens = 0;
    std::uint32_t num_waves = 0;
    double lane_utilization = 0.0;
    bool use_dpp_wave32_reduce = true;
    bool use_warp_shuffle_reduce = false;

    std::vector<PackedTreePlacement> placements;

    // When padded_tokens <= 64, holds the block-diagonal packed uint64_t ancestor
    // bitmask for all used_tokens in this batch (bit (j + tree.token_offset) set
    // iff node j is an ancestor of node i within the same tree).
    bool has_packed_u64_mask = false;
    std::vector<std::uint64_t> packed_ancestor_mask;
    std::vector<std::int32_t> packed_position_offset;
    std::vector<std::int32_t> packed_token_id;

    // Export block-diagonal uint64_t masks split into Wave32/Warp32 32-bit lane halves.
    void export_wave32_masks(std::vector<std::uint32_t>& lo_masks,
                             std::vector<std::uint32_t>& hi_masks) const {
        if (!has_packed_u64_mask) {
            lo_masks.clear();
            hi_masks.clear();
            return;
        }
        const std::size_t n = packed_ancestor_mask.size();
        lo_masks.resize(n);
        hi_masks.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            lo_masks[i] = static_cast<std::uint32_t>(packed_ancestor_mask[i] & 0xFFFFFFFFULL);
            hi_masks[i] = static_cast<std::uint32_t>(packed_ancestor_mask[i] >> 32u);
        }
    }
};

struct VerificationBatchPlan {
    ParallelTreeStatus status = ParallelTreeStatus::Ok;
    ParallelTreeBackend backend = ParallelTreeBackend::Rdna3Gfx1101Wave32;
    ParallelTreeRuntimeInvariants invariants{};
    std::uint32_t lane_width = kParallelTreeWave32Width;
    std::uint32_t max_tokens_per_batch = kParallelTreeDefaultMaxBatchTokens;
    std::uint32_t total_trees = 0;
    std::uint32_t total_used_tokens = 0;
    std::uint32_t total_padded_tokens = 0;
    std::uint32_t total_waves = 0;
    double aggregate_lane_utilization = 0.0;
    std::vector<PackedVerificationBatch> batches;

    bool ok() const noexcept {
        return status == ParallelTreeStatus::Ok;
    }
};

// Packs multiple compiled speculative draft trees into Wave32 (gfx1101) or
// Warp32 (sm_86) aligned verification batches using deterministic First-Fit
// Decreasing (largest tree first; ties broken by ascending request_id, then
// ascending input index).
inline VerificationBatchPlan pack_verification_batches(
    const std::vector<TreeVerifyBatchRequest>& requests,
    const ParallelTreeVerifyConfig& config = {}) {
    VerificationBatchPlan plan{};
    plan.backend = config.backend;
    plan.lane_width = parallel_tree_backend_lane_width(config.backend);
    plan.max_tokens_per_batch = config.max_tokens_per_batch;
    plan.invariants = check_parallel_tree_invariants();

    if (!config.config_invariants_ok() ||
        (config.enforce_runtime_invariants && !plan.invariants.ok())) {
        plan.status = ParallelTreeStatus::InvariantViolation;
        return plan;
    }

    if (!is_valid_parallel_tree_backend(config.backend) ||
        !is_valid_parallel_tree_spec_mode(config.spec_mode) ||
        plan.lane_width == 0u || config.max_tokens_per_batch == 0u ||
        (config.max_tokens_per_batch % plan.lane_width) != 0u) {
        plan.status = ParallelTreeStatus::InvalidBatchConfig;
        return plan;
    }

    if (requests.empty()) {
        plan.status = ParallelTreeStatus::Ok;
        return plan;
    }

    // Validate every request before packing.
    std::vector<std::size_t> order;
    order.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& m = requests[i].compiled_mask;
        if (!m.ok()) {
            plan.status = m.status == ParallelTreeStatus::Ok
                              ? ParallelTreeStatus::EmptyTree
                              : m.status;
            return plan;
        }
        if (m.num_nodes > config.max_tokens_per_batch) {
            plan.status = ParallelTreeStatus::InvalidBatchConfig;
            return plan;
        }
        order.push_back(i);
    }

    // Deterministic First-Fit Decreasing ordering:
    // 1. Descending num_nodes
    // 2. Ascending request_id
    // 3. Ascending original input index
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const std::size_t na = requests[a].compiled_mask.num_nodes;
        const std::size_t nb = requests[b].compiled_mask.num_nodes;
        if (na != nb) {
            return na > nb;
        }
        if (requests[a].request_id != requests[b].request_id) {
            return requests[a].request_id < requests[b].request_id;
        }
        return a < b;
    });

    const bool is_rdna3 = (config.backend == ParallelTreeBackend::Rdna3Gfx1101Wave32);

    for (std::size_t req_idx : order) {
        const auto& req = requests[req_idx];
        const std::uint32_t tree_tokens = static_cast<std::uint32_t>(req.compiled_mask.num_nodes);

        // Find first existing batch with sufficient remaining token capacity.
        std::size_t target_batch = plan.batches.size();
        for (std::size_t b = 0; b < plan.batches.size(); ++b) {
            if (tree_tokens <= config.max_tokens_per_batch - plan.batches[b].used_tokens) {
                target_batch = b;
                break;
            }
        }

        if (target_batch == plan.batches.size()) {
            PackedVerificationBatch nb{};
            nb.batch_index = static_cast<std::uint32_t>(plan.batches.size());
            nb.backend = config.backend;
            nb.lane_width = plan.lane_width;
            nb.use_dpp_wave32_reduce = is_rdna3;
            nb.use_warp_shuffle_reduce = !is_rdna3;
            plan.batches.push_back(std::move(nb));
        }

        auto& batch = plan.batches[target_batch];
        const std::uint32_t offset = batch.used_tokens;
        const std::uint32_t wave_start = offset / plan.lane_width;
        const std::uint32_t wave_end = (offset + tree_tokens - 1u) / plan.lane_width;

        PackedTreePlacement placement{};
        placement.request_id = req.request_id;
        placement.input_index = req_idx;
        placement.token_offset = offset;
        placement.num_tokens = tree_tokens;
        placement.wave_start = wave_start;
        placement.wave_span = (wave_end - wave_start) + 1u;

        batch.placements.push_back(placement);
        batch.used_tokens += tree_tokens;
    }

    // Finalize wave alignment, utilization, and block-diagonal uint64_t masks.
    std::uint32_t total_used = 0u;
    std::uint32_t total_padded = 0u;
    std::uint32_t total_waves = 0u;

    for (auto& batch : plan.batches) {
        batch.padded_tokens =
            parallel_tree_detail::round_up_multiple(batch.used_tokens, plan.lane_width);
        if (batch.used_tokens > 0u && batch.padded_tokens == 0u) {
            plan.status = ParallelTreeStatus::InvalidBatchConfig;
            plan.batches.clear();
            return plan;
        }
        batch.padding_tokens = batch.padded_tokens - batch.used_tokens;
        batch.num_waves = batch.padded_tokens / plan.lane_width;
        batch.lane_utilization = (batch.padded_tokens > 0u)
                                     ? (static_cast<double>(batch.used_tokens) /
                                        static_cast<double>(batch.padded_tokens))
                                     : 0.0;

        batch.packed_position_offset.resize(batch.used_tokens, 0);
        batch.packed_token_id.resize(batch.used_tokens, -1);

        const bool can_pack_u64 = (batch.used_tokens <= kParallelTreeMaxNodes);
        batch.has_packed_u64_mask = can_pack_u64;
        if (can_pack_u64) {
            batch.packed_ancestor_mask.assign(batch.used_tokens, 0ULL);
        }

        for (const auto& pl : batch.placements) {
            const auto& m = requests[pl.input_index].compiled_mask;
            for (std::uint32_t i = 0; i < pl.num_tokens; ++i) {
                const std::uint32_t dst = pl.token_offset + i;
                batch.packed_position_offset[dst] = m.position_offset[i];
                batch.packed_token_id[dst] = m.token_id[i];
                if (can_pack_u64 && pl.token_offset < kParallelTreeMaxNodes) {
                    batch.packed_ancestor_mask[dst] = (m.ancestor_mask[i] << pl.token_offset);
                }
            }
        }

        if (!parallel_tree_detail::checked_add_u32(total_used, batch.used_tokens, total_used) ||
            !parallel_tree_detail::checked_add_u32(total_padded, batch.padded_tokens, total_padded) ||
            !parallel_tree_detail::checked_add_u32(total_waves, batch.num_waves, total_waves)) {
            plan.status = ParallelTreeStatus::InvalidBatchConfig;
            plan.batches.clear();
            return plan;
        }
    }

    plan.total_trees = static_cast<std::uint32_t>(requests.size());
    plan.total_used_tokens = total_used;
    plan.total_padded_tokens = total_padded;
    plan.total_waves = total_waves;
    plan.aggregate_lane_utilization = (total_padded > 0u)
                                          ? (static_cast<double>(total_used) /
                                             static_cast<double>(total_padded))
                                          : 0.0;
    plan.status = ParallelTreeStatus::Ok;
    return plan;
}

// ============================================================================
// High-Level Planner Orchestrator & Telemetry
// ============================================================================

struct ParallelTreeVerifyStats {
    std::uint64_t trees_compiled = 0;
    std::uint64_t compile_failures = 0;
    std::uint64_t greedy_solves = 0;
    std::uint64_t stochastic_solves = 0;
    std::uint64_t total_draft_tokens_accepted = 0;
    std::uint64_t total_bonus_tokens_emitted = 0;
    std::uint64_t total_batches_packed = 0;
    std::uint64_t total_waves_dispatched = 0;
    std::uint64_t invariant_violations = 0;
};

class ParallelTreeVerifyPlanner {
public:
    explicit ParallelTreeVerifyPlanner(ParallelTreeVerifyConfig config = {}) noexcept
        : config_(config) {}

    const ParallelTreeVerifyConfig& config() const noexcept { return config_; }
    const ParallelTreeVerifyStats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept { stats_ = {}; }

    // Wave s11p76: Multi-CTA verify config, post-verify pool presize & shift barrier guard.
    [[nodiscard]] static constexpr ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig
    multi_cta_verify_config(
        std::uint32_t batch_size,
        std::uint32_t draft_tokens,
        std::uint32_t vocab_size,
        std::uint32_t tree_threads = ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads) noexcept {
        return ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::compute(
            batch_size, draft_tokens, vocab_size, tree_threads);
    }

    [[nodiscard]] static constexpr std::uint64_t post_verify_presize_bytes(
        const ::strata::gfx1101::ext_wave5::PostVerifyPresizeInput& in) noexcept {
        return ::strata::gfx1101::ext_wave5::post_verify_pool_presize_bytes(in);
    }

    [[nodiscard]] static constexpr bool shift_requires_wg_barrier(
        std::uint32_t seq_len,
        std::uint32_t wave_size = ::strata::gfx1101::ext_wave5::kWaveSize) noexcept {
        return ::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(seq_len, wave_size);
    }

    bool validate_invariants() noexcept {
        const bool ok = config_.config_invariants_ok() &&
                        (!config_.enforce_runtime_invariants || parallel_tree_invariants_ok());
        if (!ok) {
            ++stats_.invariant_violations;
        }
        return ok;
    }

    CompiledTreeAttentionMask compile_mask(const std::vector<ParallelTreeNodeInput>& nodes) {
        if (!validate_invariants()) {
            CompiledTreeAttentionMask err{};
            err.status = ParallelTreeStatus::InvariantViolation;
            ++stats_.compile_failures;
            return err;
        }
        auto compiled = compile_tree_attention_mask(nodes, config_.max_nodes);
        if (compiled.ok()) {
            ++stats_.trees_compiled;
        } else {
            ++stats_.compile_failures;
        }
        return compiled;
    }

    ParallelTreeVerifyResult solve_greedy(const CompiledTreeAttentionMask& mask,
                                          const std::vector<std::int32_t>& target_argmax_tokens) {
        if (!validate_invariants()) {
            ParallelTreeVerifyResult err{};
            err.mode = ParallelTreeVerifyMode::Greedy;
            err.status = ParallelTreeStatus::InvariantViolation;
            return err;
        }
        auto res = solve_greedy_longest_path(mask, target_argmax_tokens);
        if (res.ok()) {
            ++stats_.greedy_solves;
            stats_.total_draft_tokens_accepted += res.accepted_draft_count;
            if (res.bonus_token >= 0) {
                ++stats_.total_bonus_tokens_emitted;
            }
        }
        return res;
    }

    ParallelTreeVerifyResult solve_stochastic_longest(
        const CompiledTreeAttentionMask& mask,
        const StochasticBranchScalarInput& input) {
        if (!validate_invariants()) {
            ParallelTreeVerifyResult err{};
            err.mode = ParallelTreeVerifyMode::StochasticRejection;
            err.status = ParallelTreeStatus::InvariantViolation;
            return err;
        }
        auto res = solve_stochastic_longest_path(mask, input);
        if (res.ok()) {
            ++stats_.stochastic_solves;
            stats_.total_draft_tokens_accepted += res.accepted_draft_count;
            if (res.bonus_token >= 0) {
                ++stats_.total_bonus_tokens_emitted;
            }
        }
        return res;
    }

    ParallelTreeVerifyResult solve_specinfer_rejection(
        const CompiledTreeAttentionMask& mask,
        const SpecInferTreeVerifyInput& input) {
        if (!validate_invariants()) {
            ParallelTreeVerifyResult err{};
            err.mode = ParallelTreeVerifyMode::StochasticRejection;
            err.status = ParallelTreeStatus::InvariantViolation;
            return err;
        }
        auto res = solve_specinfer_tree_rejection(mask, input);
        if (res.ok()) {
            ++stats_.stochastic_solves;
            stats_.total_draft_tokens_accepted += res.accepted_draft_count;
            if (res.bonus_token >= 0) {
                ++stats_.total_bonus_tokens_emitted;
            }
        }
        return res;
    }

    VerificationBatchPlan pack_batches(const std::vector<TreeVerifyBatchRequest>& requests) {
        auto plan = pack_verification_batches(requests, config_);
        if (plan.status == ParallelTreeStatus::InvariantViolation) {
            ++stats_.invariant_violations;
        } else if (plan.ok()) {
            stats_.total_batches_packed += plan.batches.size();
            stats_.total_waves_dispatched += plan.total_waves;
        }
        return plan;
    }

private:
    ParallelTreeVerifyConfig config_{};
    ParallelTreeVerifyStats stats_{};
};

}  // namespace strata::core
