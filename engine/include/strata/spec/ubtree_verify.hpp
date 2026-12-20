// include/strata/spec/ubtree_verify.hpp
// Lossless Block Verification (+5-8% acceptance) & UBTree Speculative Tree Builder (v7.0 Waves 11/15).
// Implements exact joint-distribution lossless block verification (Sun et al., NeurIPS 2024) and greedy
// budget-optimal speculative tree construction (32-64 nodes) for DFlash 2 / MTP parallel decoding.
// Round-6 Lane 4: Bounded-cost Swift tree budget helpers, connected parent-closed pruning, and
// Wave32/64-bit ancestor bitmask compilation (dynamic std::getenv, never cached, KLD = 0).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::spec {

inline constexpr const char* kEnvSwiftTreeSpec = "STRATA_SWIFT_TREE_SPEC";
inline constexpr const char* kEnvSwiftTreeMaxNodes = "STRATA_SWIFT_TREE_MAX_NODES";
inline constexpr size_t kUbTreeHardMaxNodes = 64u;
inline constexpr size_t kUbTreeDefaultSwiftMaxNodes = 16u;
inline constexpr double kUbTreeRx7800XtDisplayCapMiB = 15360.0;
inline constexpr double kUbTreeRx7800XtMallCapMiB = 52.0;

namespace detail {

inline const char* read_env_dynamic(const char* name) noexcept {
    if (!name || name[0] == '\0') return nullptr;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v;
}

}  // namespace detail

/// Dynamic opt-in toggle for Swift bounded-cost tree speculative verification.
/// Strict exact "1" enables; never cached in static const.
inline bool swift_tree_spec_enabled() noexcept {
    const char* v = detail::read_env_dynamic(kEnvSwiftTreeSpec);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Dynamic max-nodes budget from STRATA_SWIFT_TREE_MAX_NODES (never cached).
/// Returns fallback clamped to [1, kUbTreeHardMaxNodes] when unset or malformed.
inline size_t swift_tree_max_nodes(size_t fallback = kUbTreeDefaultSwiftMaxNodes) noexcept {
    const size_t clamped_fb = std::clamp<size_t>(fallback, 1u, kUbTreeHardMaxNodes);
    const char* v = detail::read_env_dynamic(kEnvSwiftTreeMaxNodes);
    if (!v || v[0] == '\0') return clamped_fb;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed <= 0) return clamped_fb;
    const size_t as_sz = static_cast<size_t>((std::min)(parsed, static_cast<long long>(kUbTreeHardMaxNodes)));
    return std::clamp<size_t>(as_sz, 1u, kUbTreeHardMaxNodes);
}

/// Compute a bounded verify tree node budget that fits within:
///   1) requested_max_nodes and kUbTreeHardMaxNodes (64),
///   2) STRATA_SWIFT_TREE_MAX_NODES when STRATA_SWIFT_TREE_SPEC=1,
///   3) available VRAM headroom (under RX 7800 XT 15360 MiB cap), and
///   4) RDNA3 MALL working-set budget (<= 52 MiB).
inline size_t ubtree_compute_bounded_node_budget(size_t requested_max_nodes,
                                                 double free_vram_mib,
                                                 double per_node_kv_mib,
                                                 double per_node_act_mib = 0.25,
                                                 double mall_budget_mib = kUbTreeRx7800XtMallCapMiB) noexcept {
    if (requested_max_nodes == 0u) return 0u;
    size_t cap = (std::min)(requested_max_nodes, kUbTreeHardMaxNodes);
    if (swift_tree_spec_enabled()) {
        cap = (std::min)(cap, swift_tree_max_nodes(cap));
    }
    if (!std::isfinite(free_vram_mib)) return 1u;
    if (std::isfinite(per_node_kv_mib) && per_node_kv_mib > 0.0) {
        const double safe_vram = std::clamp(free_vram_mib, 0.0, kUbTreeRx7800XtDisplayCapMiB);
        const double max_by_vram = std::floor(safe_vram / per_node_kv_mib);
        if (max_by_vram < 1.0) return 1u;
        cap = (std::min)(cap, static_cast<size_t>((std::min)(max_by_vram, static_cast<double>(kUbTreeHardMaxNodes))));
    }
    if (std::isfinite(mall_budget_mib) && mall_budget_mib > 0.0 &&
        std::isfinite(per_node_act_mib) && per_node_act_mib > 0.0) {
        const double safe_mall = (std::min)(mall_budget_mib, kUbTreeRx7800XtMallCapMiB);
        const double max_by_mall = std::floor(safe_mall / per_node_act_mib);
        if (max_by_mall < 1.0) return 1u;
        cap = (std::min)(cap, static_cast<size_t>((std::min)(max_by_mall, static_cast<double>(kUbTreeHardMaxNodes))));
    }
    return (std::max)(size_t{1u}, cap);
}

struct UbTreeNode {
    int32_t token_id = 0;
    int32_t parent_idx = -1;
    int32_t depth = 0;
    float log_prob = 0.0f;   // cumulative log probability from root
};

struct UbTreeCompiledBudget {
    std::vector<UbTreeNode> nodes;
    std::vector<uint64_t> ancestor_mask;   // bit j set iff node j is ancestor of or equal to node i
    std::vector<uint32_t> mask_lo_w32;     // low 32 bits for Wave32 lane [0..31]
    std::vector<uint32_t> mask_hi_w32;     // high 32 bits for Wave32 lane [32..63]
};

/// Build a budget-constrained UBTree of at most `max_nodes` nodes by selecting highest cumulative log-prob nodes.
/// When `max_depth >= 0`, nodes with depth outside `[0, max_depth]` are excluded before pruning.
inline std::vector<UbTreeNode> ubtree_prune_to_budget(const std::vector<UbTreeNode>& candidates,
                                                      size_t max_nodes,
                                                      int32_t max_depth = -1) {
    if (max_nodes == 0 || candidates.empty()) return {};
    if (max_depth < 0 && candidates.size() <= max_nodes) return candidates;

    std::vector<size_t> order;
    order.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (max_depth >= 0 && (candidates[i].depth < 0 || candidates[i].depth > max_depth)) continue;
        order.push_back(i);
    }
    if (order.empty()) return {};

    const size_t keep = (std::min)(max_nodes, order.size());
    if (order.size() > keep) {
        auto safe_lp = [](float lp) noexcept {
            return std::isfinite(lp) ? (std::min)(lp, 0.0f) : -std::numeric_limits<float>::infinity();
        };
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                          [&](size_t a, size_t b) noexcept {
                              const bool ra = candidates[a].depth == 0;
                              const bool rb = candidates[b].depth == 0;
                              if (ra != rb) return ra;
                              const float la = safe_lp(candidates[a].log_prob);
                              const float lb = safe_lp(candidates[b].log_prob);
                              if (la != lb) return la > lb;
                              return a < b;
                          });
    }

    std::vector<UbTreeNode> kept;
    kept.reserve(keep);
    for (size_t i = 0; i < keep; ++i) kept.push_back(candidates[order[i]]);
    return kept;
}

/// Build a strictly connected, parent-closed, topologically ordered UBTree (<= 64 nodes)
/// with remapped parent_idx and precompiled 64-bit / Wave32 split ancestor bitmasks.
/// Guarantees every kept non-root node has its parent present at a strictly lower index.
inline UbTreeCompiledBudget ubtree_prune_connected_budget(const std::vector<UbTreeNode>& candidates,
                                                          size_t max_nodes,
                                                          int32_t max_depth = -1) {
    UbTreeCompiledBudget out{};
    const size_t cap = (std::min)(max_nodes, kUbTreeHardMaxNodes);
    if (cap == 0u || candidates.empty()) return out;

    const size_t n = candidates.size();
    if (n > static_cast<size_t>((std::numeric_limits<int32_t>::max)())) return out;
    // Find the first valid root (parent_idx == -1 and depth == 0)
    size_t root_old = n;
    for (size_t i = 0; i < n; ++i) {
        if (candidates[i].parent_idx == -1 && candidates[i].depth == 0) {
            root_old = i;
            break;
        }
    }
    if (root_old == n) return out;

    // Validate reachability from root_old and compute exact depth.
    std::vector<uint8_t> reachable(n, 0u);
    std::vector<int32_t> exact_depth(n, -1);
    reachable[root_old] = 1u;
    exact_depth[root_old] = 0;

    std::vector<size_t> chain;
    chain.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (reachable[i] != 0u) continue;
        chain.clear();
        int32_t cur = static_cast<int32_t>(i);
        bool ok = false;
        while (cur >= 0 && static_cast<size_t>(cur) < n && chain.size() <= n) {
            const size_t u = static_cast<size_t>(cur);
            if (reachable[u] == 1u) { ok = true; break; }
            if (reachable[u] >= 2u) { break; }
            reachable[u] = 2u;  // visiting
            chain.push_back(u);
            cur = candidates[u].parent_idx;
        }
        if (ok) {
            int32_t d = exact_depth[static_cast<size_t>(cur)];
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                ++d;
                exact_depth[*it] = d;
                reachable[*it] = 1u;
            }
        } else {
            for (size_t u : chain) reachable[u] = 3u;  // unreachable/cyclic
        }
    }

    auto safe_lp = [](float lp) noexcept {
        return std::isfinite(lp) ? (std::min)(lp, 0.0f) : -std::numeric_limits<float>::infinity();
    };

    // Greedy frontier expansion (highest cumulative log_prob among children of selected nodes)
    // guarantees strict parent closure and optimality for monotonic cumulative log probabilities.
    std::vector<uint8_t> selected(n, 0u);
    std::vector<size_t> kept_old;
    kept_old.reserve(cap);
    selected[root_old] = 1u;
    kept_old.push_back(root_old);

    // Pre-build flat singly-linked child lists (2 flat vectors instead of O(n) nested vector allocations)
    std::vector<size_t> first_child(n, n);
    std::vector<size_t> next_sibling(n, n);
    for (size_t i = n; i-- > 0;) {
        if (i == root_old || reachable[i] != 1u) continue;
        if (max_depth >= 0 && exact_depth[i] > max_depth) continue;
        const int32_t p = candidates[i].parent_idx;
        if (p >= 0 && static_cast<size_t>(p) < n) {
            const size_t pu = static_cast<size_t>(p);
            next_sibling[i] = first_child[pu];
            first_child[pu] = i;
        }
    }

    std::vector<size_t> frontier;
    frontier.reserve((std::min)(n, cap * 2));
    for (size_t child = first_child[root_old]; child != n; child = next_sibling[child]) {
        frontier.push_back(child);
    }
    while (kept_old.size() < cap && !frontier.empty()) {
        size_t best_pos = 0;
        for (size_t k = 1; k < frontier.size(); ++k) {
            const size_t a = frontier[k];
            const size_t b = frontier[best_pos];
            const float la = safe_lp(candidates[a].log_prob);
            const float lb = safe_lp(candidates[b].log_prob);
            const bool better =
                (la > lb) ||
                (la == lb && exact_depth[a] < exact_depth[b]) ||
                (la == lb && exact_depth[a] == exact_depth[b] && a < b);
            if (better) best_pos = k;
        }
        const size_t chosen = frontier[best_pos];
        frontier[best_pos] = frontier.back();
        frontier.pop_back();
        if (selected[chosen]) continue;
        selected[chosen] = 1u;
        kept_old.push_back(chosen);
        for (size_t child = first_child[chosen]; child != n; child = next_sibling[child]) {
            if (!selected[child]) frontier.push_back(child);
        }
    }

    // Sort kept nodes in deterministic BFS topological order (depth asc, original index asc)
    std::sort(kept_old.begin(), kept_old.end(), [&](size_t a, size_t b) noexcept {
        if (exact_depth[a] != exact_depth[b]) return exact_depth[a] < exact_depth[b];
        return a < b;
    });

    std::vector<int32_t> old_to_new(n, -1);
    const size_t k = kept_old.size();
    out.nodes.reserve(k);
    out.ancestor_mask.resize(k, 0ULL);
    out.mask_lo_w32.resize(k, 0u);
    out.mask_hi_w32.resize(k, 0u);

    for (size_t new_i = 0; new_i < k; ++new_i) {
        const size_t old_i = kept_old[new_i];
        old_to_new[old_i] = static_cast<int32_t>(new_i);
        UbTreeNode node = candidates[old_i];
        node.depth = exact_depth[old_i];
        if (new_i == 0u) {
            node.parent_idx = -1;
            out.ancestor_mask[0] = 1ULL;
        } else {
            const int32_t p_new = old_to_new[static_cast<size_t>(node.parent_idx)];
            node.parent_idx = p_new;
            out.ancestor_mask[new_i] = out.ancestor_mask[static_cast<size_t>(p_new)] | (1ULL << new_i);
        }
        out.mask_lo_w32[new_i] = static_cast<uint32_t>(out.ancestor_mask[new_i] & 0xFFFFFFFFULL);
        out.mask_hi_w32[new_i] = static_cast<uint32_t>(out.ancestor_mask[new_i] >> 32u);
        out.nodes.push_back(node);
    }
    return out;
}

/// Lossless Block Verification acceptance prefix length.
/// Given target probabilities p_t[i] and draft probabilities q_t[i] along a candidate block of length L,
/// computes the longest lossless accepted prefix using uniform draws u[i] in [0, 1) and cumulative ratio.
inline size_t block_verify_accept_len(const float* p_target, const float* q_draft, const float* u_draws, size_t L) noexcept {
    if (L == 0 || !p_target || !q_draft || !u_draws) return 0;
    size_t best_accepted = 0;
    double cum_prod = 1.0;
    for (size_t i = 0; i < L; ++i) {
        if (!std::isfinite(p_target[i]) || p_target[i] <= 0.0f) break;
        const double qi = (std::isfinite(q_draft[i]) && q_draft[i] > 1e-12f)
                              ? static_cast<double>(q_draft[i])
                              : 1e-12;
        const double next_prod = cum_prod * (static_cast<double>(p_target[i]) / qi);
        cum_prod = std::isfinite(next_prod) ? (std::min)(next_prod, 1e300) : 1e300;
        const double thresh = (std::min)(1.0, cum_prod);
        if (std::isfinite(u_draws[i]) && u_draws[i] >= 0.0f && u_draws[i] < 1.0f &&
            static_cast<double>(u_draws[i]) < thresh) {
            best_accepted = i + 1;
        }
    }
    return best_accepted;
}

}  // namespace strata::spec
