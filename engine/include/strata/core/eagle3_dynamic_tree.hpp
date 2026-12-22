#pragma once
// EAGLE-2 / EAGLE-3 Dynamic Confidence-Pruned Draft Tree, 64-bit Tree-Attention Topology,
// and Lossless Speculative Tree Verification (Delta-KLD = 0.000).
// Dynamic env toggle: STRATA_EAGLE3_DYNAMIC_TREE (default OFF; exact "1" enables; never cached).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvEagle3DynamicTree = "STRATA_EAGLE3_DYNAMIC_TREE";

inline constexpr std::size_t kEagle3MaxTreeNodes = 64u;
inline constexpr std::size_t kEagle3DefaultMaxNodes = 16u;
inline constexpr std::size_t kEagle3DefaultMaxDepth = 5u;
inline constexpr std::size_t kEagle3DefaultTopBPerLevel = 4u;
inline constexpr float kEagle3DefaultMinCumProb = 0.01f;

inline bool eagle3_dynamic_tree_enabled() noexcept {
    return env_flag_enabled(kEnvEagle3DynamicTree);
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

struct Eagle3TreeConfig {
    std::size_t max_depth = kEagle3DefaultMaxDepth;
    std::size_t max_nodes = kEagle3DefaultMaxNodes;
    std::size_t top_b_per_level = kEagle3DefaultTopBPerLevel;
    float min_cum_prob = kEagle3DefaultMinCumProb;

    static Eagle3TreeConfig from_swift_env(Eagle3TreeConfig base) noexcept {
        if (swift_tree_spec_enabled()) {
            const std::size_t cap = swift_tree_max_nodes(base.max_nodes);
            base.max_nodes = std::min(base.max_nodes, cap);
        }
        if (base.max_nodes == 0u) base.max_nodes = 1u;
        if (base.max_nodes > kEagle3MaxTreeNodes) base.max_nodes = kEagle3MaxTreeNodes;
        return base;
    }

    static Eagle3TreeConfig from_swift_env() noexcept {
        return from_swift_env(Eagle3TreeConfig{});
    }
};

struct DraftCandidate {
    std::int32_t token_id = -1;
    float log_prob = -std::numeric_limits<float>::infinity();
};

struct DraftTreeNode {
    std::int32_t token_id = -1;
    std::int32_t parent_idx = -1;
    std::uint32_t depth = 0;
    std::int32_t position_offset = 0;
    float token_log_prob = 0.0f;
    float cum_log_prob = 0.0f;
    float cum_prob = 1.0f;
};

struct DraftTreeBuildStats {
    std::size_t candidates_evaluated = 0;
    std::size_t pruned_invalid_logprob = 0;
    std::size_t pruned_low_confidence = 0;
    std::size_t pruned_level_beam = 0;
    std::size_t pruned_node_budget = 0;
    std::uint32_t max_reached_depth = 0;
};

struct DraftTree {
    std::vector<DraftTreeNode> nodes;
    DraftTreeBuildStats stats{};

    std::size_t num_nodes() const noexcept { return nodes.size(); }
    bool empty() const noexcept { return nodes.empty(); }
};

struct TreeAttentionTopology {
    std::vector<std::int32_t> parent_idx;
    std::vector<std::uint32_t> depth;
    std::vector<std::int32_t> position_offset;
    std::vector<std::uint64_t> ancestor_mask;
    std::vector<std::vector<std::int32_t>> children;

    std::size_t num_nodes() const noexcept { return parent_idx.size(); }
    bool empty() const noexcept { return parent_idx.empty(); }

    bool can_attend(std::size_t query_node, std::size_t key_node) const noexcept {
        if (query_node >= ancestor_mask.size() || key_node >= ancestor_mask.size() ||
            key_node >= kEagle3MaxTreeNodes) {
            return false;
        }
        return ((ancestor_mask[query_node] >> key_node) & 1ULL) != 0ULL;
    }

    std::uint64_t children_bitmask(std::size_t node_idx) const noexcept {
        if (node_idx >= children.size()) return 0ULL;
        std::uint64_t m = 0ULL;
        for (const std::int32_t c : children[node_idx]) {
            if (c > 0 && static_cast<std::size_t>(c) < kEagle3MaxTreeNodes) {
                m |= (1ULL << static_cast<std::size_t>(c));
            }
        }
        return m;
    }

    // Export 64-bit ancestor masks split into low/high 32-bit halves for gfx1101 Wave32 kernels.
    void build_wave32_split_masks(std::vector<std::uint32_t>& lo,
                                  std::vector<std::uint32_t>& hi) const {
        const std::size_t n = ancestor_mask.size();
        lo.resize(n);
        hi.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            lo[i] = static_cast<std::uint32_t>(ancestor_mask[i] & 0xFFFFFFFFULL);
            hi[i] = static_cast<std::uint32_t>(ancestor_mask[i] >> 32u);
        }
    }

    std::vector<std::uint8_t> build_dense_mask() const {
        const std::size_t n = num_nodes();
        if (n == 0 || n > kEagle3MaxTreeNodes || ancestor_mask.size() != n) return {};
        std::vector<std::uint8_t> mask(n * n, 0u);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row_bits = ancestor_mask[i];
            for (std::size_t j = 0; j < n; ++j) {
                mask[i * n + j] = static_cast<std::uint8_t>((row_bits >> j) & 1ULL);
            }
        }
        return mask;
    }

    std::vector<std::int32_t> path_to_root(std::size_t node_idx) const {
        std::vector<std::int32_t> path;
        if (node_idx >= parent_idx.size() ||
            node_idx > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) return path;
        std::int32_t curr = static_cast<std::int32_t>(node_idx);
        for (std::size_t guard = 0;
             curr >= 0 && static_cast<std::size_t>(curr) < parent_idx.size() && guard <= parent_idx.size();
             ++guard) {
            path.push_back(curr);
            if (curr == 0) break;
            curr = parent_idx[static_cast<std::size_t>(curr)];
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    bool is_valid() const noexcept {
        const std::size_t n = parent_idx.size();
        if (n > kEagle3MaxTreeNodes || depth.size() != n || position_offset.size() != n ||
            ancestor_mask.size() != n || children.size() != n) {
            return false;
        }
        if (n == 0) return true;
        if (parent_idx[0] != -1 || depth[0] != 0 || position_offset[0] != 0 || ancestor_mask[0] != 1ULL) {
            return false;
        }
        for (std::size_t i = 1; i < n; ++i) {
            const std::int32_t p = parent_idx[i];
            if (p < 0 || static_cast<std::size_t>(p) >= i) return false;
            const std::size_t pu = static_cast<std::size_t>(p);
            if (depth[i] != depth[pu] + 1u ||
                position_offset[i] != static_cast<std::int32_t>(depth[i]) ||
                ancestor_mask[i] != (ancestor_mask[pu] | (1ULL << i))) {
                return false;
            }
        }
        std::uint64_t seen_children_mask = 1ULL;
        std::size_t total_children = 0u;
        for (std::size_t p = 0; p < n; ++p) {
            for (const std::int32_t c : children[p]) {
                if (c <= 0 || static_cast<std::size_t>(c) >= n) return false;
                const std::size_t cu = static_cast<std::size_t>(c);
                const std::uint64_t bit = 1ULL << cu;
                if (parent_idx[cu] != static_cast<std::int32_t>(p) || (seen_children_mask & bit) != 0ULL) {
                    return false;
                }
                seen_children_mask |= bit;
                ++total_children;
            }
        }
        return total_children == n - 1u;
    }

    static TreeAttentionTopology build(const DraftTree& tree) {
        TreeAttentionTopology topo;
        const std::size_t n = std::min(tree.nodes.size(), kEagle3MaxTreeNodes);
        if (n == 0) return topo;

        topo.parent_idx.assign(n, -1);
        topo.depth.assign(n, 0u);
        topo.position_offset.assign(n, 0);
        topo.ancestor_mask.assign(n, 0ULL);
        topo.children.resize(n);
        topo.ancestor_mask[0] = 1ULL;

        for (std::size_t i = 1; i < n; ++i) {
            std::int32_t p = tree.nodes[i].parent_idx;
            if (p < 0 || static_cast<std::size_t>(p) >= i) p = 0;
            const std::size_t pu = static_cast<std::size_t>(p);
            topo.parent_idx[i] = p;
            topo.depth[i] = topo.depth[pu] + 1u;
            topo.position_offset[i] = static_cast<std::int32_t>(topo.depth[i]);
            topo.ancestor_mask[i] = topo.ancestor_mask[pu] | (1ULL << i);
            topo.children[pu].push_back(static_cast<std::int32_t>(i));
        }
        return topo;
    }
};

class DynamicDraftTreeBuilder {
public:
    explicit DynamicDraftTreeBuilder(Eagle3TreeConfig config = {}) noexcept
        : config_(sanitize_config(config)) {}

    const Eagle3TreeConfig& config() const noexcept { return config_; }

    template <typename ProposerFn>
    DraftTree build(std::int32_t root_token_id, ProposerFn&& proposer) const {
        DraftTree result;
        if (config_.max_nodes == 0) return result;

        const std::size_t max_non_root = config_.max_nodes - 1u;
        const std::size_t effective_max_depth = std::min(config_.max_depth, max_non_root);
        const std::size_t effective_top_b = std::min(config_.top_b_per_level, max_non_root);

        std::vector<DraftTreeNode> all_nodes;
        all_nodes.reserve(std::min<std::size_t>(
            kEagle3MaxTreeNodes * 2u,
            1u + effective_max_depth * std::max<std::size_t>(1u, effective_top_b)));

        all_nodes.push_back(DraftTreeNode{root_token_id, -1, 0u, 0, 0.0f, 0.0f, 1.0f});
        if (config_.max_nodes == 1u || effective_max_depth == 0u || effective_top_b == 0u) {
            result.nodes = std::move(all_nodes);
            return result;
        }

        const float min_prob = config_.min_cum_prob;
        const float min_log_prob = (min_prob > 0.0f) ? std::log(min_prob) : -std::numeric_limits<float>::infinity();
        std::vector<std::int32_t> frontier = {0};
        std::vector<std::int32_t> next_frontier;
        std::vector<DraftTreeNode> level_candidates;
        std::vector<DraftCandidate> valid_dedup;
        frontier.reserve(effective_top_b);
        next_frontier.reserve(effective_top_b);
        level_candidates.reserve(effective_top_b * 2u);
        valid_dedup.reserve(effective_top_b);

        for (std::uint32_t next_depth = 1u; next_depth <= static_cast<std::uint32_t>(effective_max_depth); ++next_depth) {
            if (frontier.empty()) break;

            level_candidates.clear();
            for (const std::int32_t p_idx : frontier) {
                const DraftTreeNode parent_copy = all_nodes[static_cast<std::size_t>(p_idx)];
                std::vector<DraftCandidate> raw = proposer(parent_copy, next_depth);
                if (raw.empty()) continue;

                valid_dedup.clear();
                for (const DraftCandidate& cand : raw) {
                    ++result.stats.candidates_evaluated;
                    if (cand.token_id < 0 || !std::isfinite(cand.log_prob)) {
                        ++result.stats.pruned_invalid_logprob;
                        continue;
                    }
                    const float clamped_lp = std::min(cand.log_prob, 0.0f);
                    bool merged = false;
                    for (DraftCandidate& existing : valid_dedup) {
                        if (existing.token_id == cand.token_id) {
                            existing.log_prob = std::max(existing.log_prob, clamped_lp);
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) valid_dedup.push_back(DraftCandidate{cand.token_id, clamped_lp});
                }

                for (const DraftCandidate& cand : valid_dedup) {
                    const float cum_lp = parent_copy.cum_log_prob + cand.log_prob;
                    if (!std::isfinite(cum_lp) || cum_lp < min_log_prob) {
                        ++result.stats.pruned_low_confidence;
                        continue;
                    }
                    const float cum_p = std::exp(cum_lp);
                    if (!std::isfinite(cum_p) || cum_p < min_prob) {
                        ++result.stats.pruned_low_confidence;
                        continue;
                    }
                    level_candidates.push_back(DraftTreeNode{
                        cand.token_id, p_idx, next_depth, static_cast<std::int32_t>(next_depth),
                        cand.log_prob, cum_lp, cum_p});
                }
            }

            if (level_candidates.empty()) break;

            auto level_cmp = [](const DraftTreeNode& a, const DraftTreeNode& b) noexcept {
                if (a.cum_log_prob != b.cum_log_prob) return a.cum_log_prob > b.cum_log_prob;
                if (a.parent_idx != b.parent_idx) return a.parent_idx < b.parent_idx;
                return a.token_id < b.token_id;
            };
            if (level_candidates.size() > effective_top_b) {
                std::partial_sort(level_candidates.begin(),
                                  level_candidates.begin() + static_cast<std::ptrdiff_t>(effective_top_b),
                                  level_candidates.end(), level_cmp);
                result.stats.pruned_level_beam += (level_candidates.size() - effective_top_b);
                level_candidates.resize(effective_top_b);
            } else {
                std::sort(level_candidates.begin(), level_candidates.end(), level_cmp);
            }

            next_frontier.clear();
            for (const DraftTreeNode& child : level_candidates) {
                next_frontier.push_back(static_cast<std::int32_t>(all_nodes.size()));
                all_nodes.push_back(child);
            }
            frontier.swap(next_frontier);
        }

        if (all_nodes.size() <= config_.max_nodes) {
            for (const DraftTreeNode& node : all_nodes) {
                result.stats.max_reached_depth = std::max(result.stats.max_reached_depth, node.depth);
            }
            result.nodes = std::move(all_nodes);
            return result;
        }

        result.stats.pruned_node_budget = all_nodes.size() - config_.max_nodes;
        std::vector<std::size_t> non_root_indices(all_nodes.size() - 1u);
        for (std::size_t i = 1u; i < all_nodes.size(); ++i) non_root_indices[i - 1u] = i;

        const std::size_t keep_non_root = config_.max_nodes - 1u;
        auto budget_cmp = [&all_nodes](std::size_t a, std::size_t b) noexcept {
            const DraftTreeNode& na = all_nodes[a];
            const DraftTreeNode& nb = all_nodes[b];
            if (na.cum_log_prob != nb.cum_log_prob) return na.cum_log_prob > nb.cum_log_prob;
            if (na.depth != nb.depth) return na.depth < nb.depth;
            if (na.parent_idx != nb.parent_idx) return na.parent_idx < nb.parent_idx;
            return na.token_id < nb.token_id;
        };
        std::partial_sort(non_root_indices.begin(),
                          non_root_indices.begin() + static_cast<std::ptrdiff_t>(keep_non_root),
                          non_root_indices.end(), budget_cmp);
        non_root_indices.resize(keep_non_root);

        std::vector<std::size_t> kept_indices;
        kept_indices.reserve(config_.max_nodes);
        kept_indices.push_back(0u);
        kept_indices.insert(kept_indices.end(), non_root_indices.begin(), non_root_indices.end());

        std::sort(kept_indices.begin(), kept_indices.end(),
                  [&all_nodes](std::size_t a, std::size_t b) {
                      return (all_nodes[a].depth != all_nodes[b].depth)
                                 ? (all_nodes[a].depth < all_nodes[b].depth)
                                 : (a < b);
                  });

        std::vector<std::int32_t> old_to_new(all_nodes.size(), -1);
        result.nodes.reserve(kept_indices.size());
        for (std::size_t new_i = 0; new_i < kept_indices.size(); ++new_i) {
            const std::size_t old_i = kept_indices[new_i];
            old_to_new[old_i] = static_cast<std::int32_t>(new_i);
            DraftTreeNode node = all_nodes[old_i];
            if (new_i == 0) {
                node.parent_idx = -1;
            } else {
                const std::int32_t mapped =
                    (node.parent_idx >= 0 && static_cast<std::size_t>(node.parent_idx) < old_to_new.size())
                        ? old_to_new[static_cast<std::size_t>(node.parent_idx)]
                        : -1;
                node.parent_idx = mapped;
            }
            result.stats.max_reached_depth = std::max(result.stats.max_reached_depth, node.depth);
            result.nodes.push_back(node);
        }
        return result;
    }

private:
    static Eagle3TreeConfig sanitize_config(Eagle3TreeConfig cfg) noexcept {
        if (cfg.max_nodes > kEagle3MaxTreeNodes) cfg.max_nodes = kEagle3MaxTreeNodes;
        cfg.min_cum_prob = sota_common::clamp_finite_f32(cfg.min_cum_prob, 0.0f, 1.0f, 0.0f);
        return cfg;
    }

    Eagle3TreeConfig config_{};
};

class Eagle3TreeRng {
public:
    explicit Eagle3TreeRng(std::uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept : state_(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    double next_uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    }

private:
    std::uint64_t state_;
};

struct TreeVerifyResult {
    std::vector<std::int32_t> accepted_tokens;
    std::vector<std::int32_t> accepted_node_indices;
    std::int32_t bonus_token = -1;
    bool has_bonus_token = false;

    std::size_t accepted_draft_count() const noexcept { return accepted_tokens.size(); }
    std::size_t total_emitted_tokens() const noexcept {
        return accepted_tokens.size() + (has_bonus_token ? 1u : 0u);
    }
};

inline TreeVerifyResult verify_tree_greedy(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::int32_t>& target_argmax_tokens) {
    TreeVerifyResult result;
    const std::size_t n = tree.num_nodes();
    if (n == 0 || topology.num_nodes() != n || topology.children.size() != n ||
        target_argmax_tokens.empty()) {
        return result;
    }

    std::size_t curr = 0;
    result.accepted_node_indices.push_back(0);
    for (std::size_t guard = 0; curr < n && curr < target_argmax_tokens.size() && guard <= n; ++guard) {
        const std::int32_t target_tok = target_argmax_tokens[curr];
        std::int32_t matched_child = -1;
        for (const std::int32_t child_idx : topology.children[curr]) {
            if (child_idx > 0 && static_cast<std::size_t>(child_idx) < n &&
                tree.nodes[static_cast<std::size_t>(child_idx)].token_id == target_tok) {
                matched_child = child_idx;
                break;
            }
        }
        if (matched_child < 0 || static_cast<std::size_t>(matched_child) >= target_argmax_tokens.size()) {
            result.bonus_token = target_tok;
            result.has_bonus_token = true;
            break;
        }
        result.accepted_tokens.push_back(target_tok);
        result.accepted_node_indices.push_back(matched_child);
        curr = static_cast<std::size_t>(matched_child);
    }
    return result;
}

inline TreeVerifyResult verify_tree_greedy_from_scores(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_scores) {
    const std::size_t count = std::min(tree.num_nodes(), target_scores.size());
    std::vector<std::int32_t> argmax_tokens;
    argmax_tokens.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        const auto& scores = target_scores[i];
        std::int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t v = 0; v < scores.size(); ++v) {
            if (v <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) &&
                std::isfinite(scores[v]) && (best_id < 0 || scores[v] > best_val)) {
                best_val = scores[v];
                best_id = static_cast<std::int32_t>(v);
            }
        }
        if (best_id < 0 && !scores.empty()) best_id = 0;
        argmax_tokens.push_back(best_id);
    }
    return verify_tree_greedy(tree, topology, argmax_tokens);
}

inline TreeVerifyResult verify_tree_lossless(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_probs,
    Eagle3TreeRng& rng) {
    TreeVerifyResult result;
    const std::size_t n = tree.num_nodes();
    if (n == 0 || topology.num_nodes() != n || topology.children.size() != n || target_probs.empty()) {
        return result;
    }

    std::size_t curr = 0;
    result.accepted_node_indices.reserve(std::min<std::size_t>(n, 16u));
    result.accepted_tokens.reserve(std::min<std::size_t>(n, 16u));
    result.accepted_node_indices.push_back(0);
    std::vector<double> residual;
    std::vector<std::pair<std::size_t, double>> saved_deltas;
    std::vector<std::pair<std::int32_t, double>> child_alphas;

    for (std::size_t guard = 0; curr < n && curr < target_probs.size() && guard <= n; ++guard) {
        const std::vector<float>& raw_p = target_probs[curr];
        const std::size_t vocab_size = raw_p.size();
        if (vocab_size == 0) break;

        residual.assign(vocab_size, 0.0);
        double p_sum = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            if (std::isfinite(raw_p[v]) && raw_p[v] > 0.0f) {
                residual[v] = static_cast<double>(raw_p[v]);
                p_sum += residual[v];
            }
        }
        if (!(p_sum > 0.0) || !std::isfinite(p_sum)) {
            std::fill(residual.begin(), residual.end(), 1.0 / static_cast<double>(vocab_size));
        } else {
            const double inv_sum = 1.0 / p_sum;
            for (double& p : residual) p *= inv_sum;
        }

        saved_deltas.clear();
        child_alphas.clear();
        double total_alpha = 0.0;

        for (const std::int32_t child_idx : topology.children[curr]) {
            if (child_idx <= 0 || static_cast<std::size_t>(child_idx) >= n) continue;
            const std::size_t cu = static_cast<std::size_t>(child_idx);
            if (cu >= target_probs.size() || target_probs[cu].empty()) continue;
            const DraftTreeNode& child_node = tree.nodes[cu];
            if (child_node.token_id < 0 || static_cast<std::size_t>(child_node.token_id) >= vocab_size) continue;
            const std::size_t tok = static_cast<std::size_t>(child_node.token_id);
            const double q_k = std::isfinite(child_node.token_log_prob)
                                   ? std::exp(static_cast<double>(std::min(child_node.token_log_prob, 0.0f)))
                                   : 0.0;
            const double prev_p = residual[tok];
            const double alpha_k = std::min(prev_p, q_k);
            if (alpha_k > 0.0) {
                saved_deltas.emplace_back(tok, prev_p);
                residual[tok] = std::max(0.0, prev_p - alpha_k);
                total_alpha += alpha_k;
                child_alphas.emplace_back(child_idx, alpha_k);
            }
        }

        const double u = rng.next_uniform01();
        if (u < total_alpha && !child_alphas.empty()) {
            double accum = 0.0;
            std::int32_t chosen_child = child_alphas.back().first;
            for (const auto& [child_idx, alpha_k] : child_alphas) {
                accum += alpha_k;
                if (u < accum) {
                    chosen_child = child_idx;
                    break;
                }
            }
            const std::size_t next = static_cast<std::size_t>(chosen_child);
            result.accepted_tokens.push_back(tree.nodes[next].token_id);
            result.accepted_node_indices.push_back(chosen_child);
            curr = next;
            continue;
        }

        double res_sum = 0.0;
        for (const double r : residual) res_sum += r;
        const bool use_res = (res_sum > 0.0 && std::isfinite(res_sum));
        if (!use_res) {
            // Restore original p_norm in reverse order (exact fallback without full-vocab copy)
            for (auto it = saved_deltas.rbegin(); it != saved_deltas.rend(); ++it) {
                residual[it->first] = it->second;
            }
        }
        const std::vector<double>& dist = residual;
        const double u_res = rng.next_uniform01() * (use_res ? res_sum : 1.0);
        double cdf = 0.0;
        std::int32_t last_positive_v = 0;
        std::int32_t sampled_tok = -1;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            if (v > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) break;
            if (dist[v] > 0.0) last_positive_v = static_cast<std::int32_t>(v);
            cdf += dist[v];
            if (u_res < cdf) {
                sampled_tok = static_cast<std::int32_t>(v);
                break;
            }
        }
        if (sampled_tok < 0) sampled_tok = last_positive_v;
        result.bonus_token = sampled_tok;
        result.has_bonus_token = true;
        break;
    }
    return result;
}

inline TreeVerifyResult verify_tree_lossless(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_probs,
    std::uint64_t seed) {
    Eagle3TreeRng rng(seed);
    return verify_tree_lossless(tree, topology, target_probs, rng);
}


// Wave s11p76: EAGLE-3 multi-CTA verify, post-verify presize & in-place shift barrier helpers.
[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig
eagle3_multi_cta_verify_config(
    std::uint32_t batch_size,
    std::uint32_t draft_tokens,
    std::uint32_t vocab_size,
    std::uint32_t tree_threads = ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads) noexcept {
    return ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::compute(
        batch_size, draft_tokens, vocab_size, tree_threads);
}

[[nodiscard]] constexpr std::uint64_t eagle3_post_verify_presize_bytes(
    const ::strata::gfx1101::ext_wave5::PostVerifyPresizeInput& in) noexcept {
    return ::strata::gfx1101::ext_wave5::post_verify_pool_presize_bytes(in);
}

[[nodiscard]] constexpr bool eagle3_in_place_shift_requires_wg_barrier(
    std::uint32_t seq_len,
    std::uint32_t wave_size = ::strata::gfx1101::ext_wave5::kWaveSize) noexcept {
    return ::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(seq_len, wave_size);
}

}  // namespace strata::core
