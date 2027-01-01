#pragma once

#include "../glimmer/glimmer_dflash2_zero_entropy_tree.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace strata::kfd {

// Only tree mode stages KV separately and commits just the live rows.
// Linear writes need a complete block inside the first SWA window.
constexpr int prefill_rows(int remaining, int pos, int window, bool staged) noexcept {
    if (staged) return std::min(16, remaining);
    return remaining >= 16 && pos <= window - 16 ? 16 : 1;
}

constexpr int prompt_kv_capacity(int window, int context) noexcept {
    return window + (context > window ? 16 : 0);
}

constexpr int prompt_tile_width(int live) noexcept {
    return live <= 8 ? 8 : 16;
}

// Keep 1..3 tokens scalar. Padding must fit the global KV allocation.
// Only the tree draft path can inject a partial block into its history.
constexpr int parallel_prompt_rows(int remaining, int capacity, bool tree) noexcept {
    if (remaining >= 16 && capacity >= 16) return 16;
    return tree && capacity >= prompt_tile_width(remaining) && remaining >= 4 ? remaining : 1;
}

// ============================================================================
// Wave C: Liquid AI Style Full-Path Probability Adaptive Tree Builder (16/32)
// ============================================================================
template <uint32_t MaxNodes>
    requires (MaxNodes == 16u || MaxNodes == 32u)
struct AdaptiveTreeSpec {
    using MaskT = std::conditional_t<MaxNodes <= 16u, uint16_t, uint32_t>;
    static constexpr uint32_t kMaxNodes = MaxNodes;
    static constexpr uint32_t kDraftPositions = MaxNodes - 1u;

    uint32_t num_nodes{0};
    uint8_t  max_depth{0};
    uint8_t  max_width_at_depth{0};
    std::array<int32_t, MaxNodes> tokens{};
    std::array<uint8_t, MaxNodes> parent{};
    std::array<uint8_t, MaxNodes> depth{};
    std::array<MaskT, MaxNodes>   ancestor_mask{};
    std::array<float, MaxNodes>   path_logp{};
    std::array<uint8_t, MaxNodes> is_copy_branch{}; // 1 if injected from HistoryCopy
};

using AdaptiveTreeSpec16 = AdaptiveTreeSpec<16u>;
using AdaptiveTreeSpec32 = AdaptiveTreeSpec<32u>;

struct AdaptiveTreeConfig {
    uint32_t node_budget{16u};
    uint32_t max_candidates_per_pos{4u};
    uint32_t max_children_per_node{4u};
    float    ema_sharpness_min{0.75f};
    float    ema_sharpness_max{2.0f};
    float    min_branch_logp_rel{-2.5f};
    float    early_fork_margin{1.25f};
    float    depth_decay_logp{0.0f};
    float    copy_branch_logp_bonus{0.15f};
    bool     allow_chain_fast_path{true};
    float    chain_ema_threshold{6.0f};
};

struct AdaptiveTreeStats {
    uint32_t num_nodes{0};
    uint8_t  max_depth{0};
    uint8_t  max_width{0};
    uint8_t  branch_nodes{0};
    uint8_t  copy_nodes{0};
    float    mean_top1_margin{0.0f};
    float    expected_accept_len{1.0f};
};

template <uint32_t MaxNodes>
[[nodiscard]] constexpr bool validate_adaptive_tree(
    const AdaptiveTreeSpec<MaxNodes>& t) noexcept {
    using MaskT = typename AdaptiveTreeSpec<MaxNodes>::MaskT;
    if (t.num_nodes == 0u || t.num_nodes > MaxNodes) return false;
    if (t.parent[0] != 0u || t.depth[0] != 0u || t.ancestor_mask[0] != MaskT{1}) return false;
    for (uint32_t n = 1u; n < t.num_nodes; ++n) {
        const uint8_t p = t.parent[n];
        if (p >= n || t.depth[n] != static_cast<uint8_t>(t.depth[p] + 1u)) return false;
        const MaskT exp_mask = static_cast<MaskT>(t.ancestor_mask[p] | (MaskT{1} << n));
        if (t.ancestor_mask[n] != exp_mask) return false;
    }
    return true;
}

[[nodiscard]] inline glimmer::df2_tree::TreeSpec16 to_legacy_tree16(
    const AdaptiveTreeSpec<16u>& src) noexcept {
    glimmer::df2_tree::TreeSpec16 dst{};
    dst.num_nodes = src.num_nodes;
    dst.tokens = src.tokens;
    dst.parent = src.parent;
    dst.depth = src.depth;
    dst.ancestor_mask = src.ancestor_mask;
    return dst;
}

template <uint32_t MaxNodes>
    requires (MaxNodes == 16u || MaxNodes == 32u)
[[nodiscard]] inline AdaptiveTreeSpec<MaxNodes> build_adaptive_tree(
    int32_t anchor,
    std::span<const int32_t> primary,
    const int32_t (*ids)[16],
    const float (*scores)[16],
    uint32_t num_positions,
    float ema_accept,
    const AdaptiveTreeConfig& cfg = {},
    std::span<const int32_t> copy_suffix = {},
    AdaptiveTreeStats* out_stats = nullptr) noexcept {
    using MaskT = typename AdaptiveTreeSpec<MaxNodes>::MaskT;
    AdaptiveTreeSpec<MaxNodes> tree{};
    const uint32_t budget = std::clamp(cfg.node_budget, 1u, MaxNodes);
    const uint32_t max_pos = std::min<uint32_t>(num_positions, static_cast<uint32_t>(primary.size()));
    tree.tokens[0] = anchor;
    tree.parent[0] = 0u;
    tree.depth[0] = 0u;
    tree.ancestor_mask[0] = MaskT{1};
    tree.path_logp[0] = 0.0f;
    tree.num_nodes = 1u;
    tree.max_width_at_depth = 1u;

    // Early-fork margin check prevents premature collapse to a linear chain.
    bool high_early_margins = true;
    float margin_sum = 0.0f;
    uint32_t margin_cnt = 0u;
    const bool chain_ok=cfg.allow_chain_fast_path && copy_suffix.empty() && ema_accept>=cfg.chain_ema_threshold;
    if ((chain_ok || out_stats) && ids && scores) {
        for (uint32_t d = 0u; d < std::min(3u, max_pos); ++d) {
            if (std::isfinite(scores[d][0]) && std::isfinite(scores[d][1])) {
                const float m = scores[d][0] - scores[d][1];
                margin_sum += m;
                ++margin_cnt;
                if (m < cfg.early_fork_margin) high_early_margins = false;
            }
        }
    }

    if (chain_ok && high_early_margins) {
        const uint32_t chain_n = std::min(budget, max_pos + 1u);
        tree.num_nodes = chain_n;
        for (uint32_t n = 1u; n < chain_n; ++n) {
            tree.tokens[n] = primary[n - 1u];
            tree.parent[n] = static_cast<uint8_t>(n - 1u);
            tree.depth[n] = static_cast<uint8_t>(n);
            tree.ancestor_mask[n] = static_cast<MaskT>(tree.ancestor_mask[n - 1u] | (MaskT{1} << n));
            tree.path_logp[n] = -static_cast<float>(n) * cfg.depth_decay_logp;
        }
        tree.max_depth = static_cast<uint8_t>(chain_n - 1u);
        tree.max_width_at_depth = 1u;
        if (out_stats) {
            out_stats->num_nodes = chain_n;
            out_stats->max_depth = tree.max_depth;
            out_stats->max_width = 1u;
            out_stats->branch_nodes = 0u;
            out_stats->copy_nodes = 0u;
            out_stats->mean_top1_margin = margin_cnt ? (margin_sum / static_cast<float>(margin_cnt)) : 0.0f;
            out_stats->expected_accept_len = static_cast<float>(chain_n);
        }
        return tree;
    }

    struct Choice {
        int32_t token{0};
        float   logp{0.0f};
        uint8_t from_copy{0};
    };
    constexpr uint32_t kMaxChoices = 6u;
    std::array<std::array<Choice, kMaxChoices>, MaxNodes> choices{};
    std::array<uint32_t, MaxNodes> count{};
    std::array<uint32_t, MaxNodes> next_child{};
    // A parent's next candidate changes only when that parent expands.
    // Cache its computed score, retaining the original ascending-parent
    // scan and exact tie/non-finite behavior.
    std::array<float, MaxNodes> next_score{};
    std::array<bool, MaxNodes> score_ready{};
    std::array<uint8_t, MaxNodes>  depth_width{};
    depth_width[0] = 1u;

    const float sharpness = std::clamp(ema_accept / 3.0f, cfg.ema_sharpness_min, cfg.ema_sharpness_max);
    const uint32_t max_cands = std::clamp(cfg.max_candidates_per_pos, 1u, 4u);
    const uint32_t max_ch = std::clamp(cfg.max_children_per_node, 1u, kMaxChoices);

    uint32_t frontier = max_pos?1u:0u; // ascending live parents; exact original tie order
    for (uint32_t n = 1u; n < budget && frontier; ++n) {
        uint32_t winner = 0u;
        float best = -INFINITY;
        bool found = false;
        for (auto live=frontier;live;live&=live-1u) {
            const uint32_t p=std::countr_zero(live);
            const uint32_t d = tree.depth[p];
            if (count[d] == 0u) {
                auto& row = choices[d];
                row[0] = {primary[d], 0.0f, 0u};
                count[d] = 1u;
                float max_lp = 0.0f;
                if (ids && scores) {
                    for (uint32_t j = 0u; j < 4u && count[d] < max_cands; ++j) {
                        const int32_t tok = ids[d][j];
                        if (tok < 0 || !std::isfinite(scores[d][j])) continue;
                        bool seen = false;
                        for (uint32_t i = 0u; i < count[d]; ++i) seen |= (row[i].token == tok);
                        if (seen) continue;
                        const float delta = (scores[d][j] - scores[d][0]) * sharpness;
                        if (!std::isfinite(delta) || delta < cfg.min_branch_logp_rel) continue;
                        row[count[d]++] = {tok, delta, 0u};
                        max_lp = std::max(max_lp, delta);
                    }
                }
                // Optional competing HistoryCopy branch injection inside the same node budget
                if (d < copy_suffix.size() && copy_suffix[d] >= 0 && count[d] < kMaxChoices) {
                    const int32_t ctok = copy_suffix[d];
                    bool seen = false;
                    for (uint32_t i = 0u; i < count[d]; ++i) {
                        if (row[i].token == ctok) {
                            row[i].from_copy = 1u;
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        const float cdelta = std::isfinite(cfg.copy_branch_logp_bonus)
                                                 ? cfg.copy_branch_logp_bonus : 0.0f;
                        row[count[d]++] = {ctok, cdelta, 1u};
                        max_lp = std::max(max_lp, cdelta);
                    }
                }
                if(count[d]>1u) { // singleton softmax is exactly log(1)=0
                float sum = 0.0f;
                for (uint32_t i = 0u; i < count[d]; ++i) sum += std::exp(row[i].logp - max_lp);
                const float z = max_lp + std::log(sum);
                for (uint32_t i = 0u; i < count[d]; ++i) row[i].logp -= z;
                // At most six choices: insertion sort is stable on ties
                // and never allocates (unlike std::stable_sort).
                for(uint32_t i=1;i<count[d];++i) {
                    const Choice v=row[i];
                    uint32_t j=i;
                    while(j && v.logp>row[j-1].logp){row[j]=row[j-1];--j;}
                    row[j]=v;
                }
                }
            }
            if(!score_ready[p]) {
                next_score[p]=tree.path_logp[p] + choices[d][next_child[p]].logp - cfg.depth_decay_logp;
                score_ready[p]=true;
            }
            const float sc=next_score[p];
            if (!found || sc > best) {
                best = sc;
                winner = p;
                found = true;
            }
        }
        if (!found) break;
        const uint32_t d = tree.depth[winner];
        const Choice ch = choices[d][next_child[winner]++];
        if(next_child[winner]>=std::min(count[d],max_ch))frontier&=~(1u<<winner);
        if(d+1u<max_pos)frontier|=(1u<<n);
        score_ready[winner]=false;
        tree.tokens[n] = ch.token;
        tree.parent[n] = static_cast<uint8_t>(winner);
        tree.depth[n] = static_cast<uint8_t>(d + 1u);
        tree.ancestor_mask[n] = static_cast<MaskT>(tree.ancestor_mask[winner] | (MaskT{1} << n));
        tree.path_logp[n] = best;
        tree.is_copy_branch[n] = ch.from_copy;
        tree.num_nodes = n + 1u;
        ++depth_width[d + 1u];
        if (tree.depth[n] > tree.max_depth) tree.max_depth = tree.depth[n];
        if (depth_width[d + 1u] > tree.max_width_at_depth) {
            tree.max_width_at_depth = depth_width[d + 1u];
        }
    }

    if (out_stats) {
        out_stats->num_nodes = tree.num_nodes;
        out_stats->max_depth = tree.max_depth;
        out_stats->max_width = tree.max_width_at_depth;
        uint8_t branches = 0u, copies = 0u;
        float exp_acc = 1.0f;
        for (uint32_t n = 1u; n < tree.num_nodes; ++n) {
            if (tree.depth[n] != n) ++branches;
            if (tree.is_copy_branch[n]) ++copies;
            exp_acc += std::exp(tree.path_logp[n]);
        }
        out_stats->branch_nodes = branches;
        out_stats->copy_nodes = copies;
        out_stats->mean_top1_margin = margin_cnt ? (margin_sum / static_cast<float>(margin_cnt)) : 0.0f;
        out_stats->expected_accept_len = exp_acc;
    }
    return tree;
}

// Backward-compatible wrapper preserving exact 16-node signature for existing callers.
inline glimmer::df2_tree::TreeSpec16 build_draft_tree(
    int32_t anchor, const int32_t* primary, const int32_t (&ids)[15][16],
    const float (&scores)[15][16], float ema,
    std::span<const int32_t> copy_suffix = {},
    AdaptiveTreeStats* out_stats = nullptr) noexcept {
    AdaptiveTreeConfig cfg{};
    cfg.node_budget = glimmer::df2_tree::kMaxTreeNodes;
    cfg.chain_ema_threshold = 5.0f;
    cfg.early_fork_margin = 0.0f;
    const auto primary_span = primary ? std::span<const int32_t>(primary, 15u) : std::span<const int32_t>{};
    return to_legacy_tree16(build_adaptive_tree<16u>(
        anchor, primary_span, ids, scores, primary ? 15u : 0u, ema, cfg, copy_suffix, out_stats));
}

struct alignas(8) TreeNormArgs {
    uint64_t q, k, v, q_norm, k_norm, tree_k, tree_v, depth;
    int32_t base, heads, kv_heads, offset, rope, neox;
    float theta, eps;
    uint64_t pos, k_part, v_part;
    int32_t stride;
};
struct alignas(8) TreeAttentionArgs {
    uint64_t q, gate, k, v, tree_k, tree_v, depth, masks, out32, out16;
    int32_t m, base, swa, window, cap, offset;
    uint64_t pos, out_i8, scales;
    int32_t vec4;
};
struct alignas(8) TreeCompactArgs {
    uint64_t k, v, tree_k, tree_v, nodes;
    int32_t count, base, heads, swa, cap, offset;
    uint64_t pos, length;
};
static_assert(offsetof(TreeNormArgs, stride) + 4 == 124);
static_assert(offsetof(TreeAttentionArgs, vec4) + 4 == 132 && sizeof(TreeCompactArgs) == 80);

// ============================================================================
// Wave C: 32-node Adaptive Tree GTT Control, gfx1101 Kernarg ABI & Verifier
// ============================================================================

struct alignas(64) GttTreeControl32 {
    static constexpr uint32_t kMaxNodes       = 32u;
    static constexpr uint32_t kDraftPositions = 31u;

    uint32_t num_nodes{0};
    uint32_t flags{0};              // bit0=tree32_active, bit1=has_copy_branch
    uint32_t seq_tree_in{0};
    uint32_t seq_tree_done{0};
    int32_t  accepted_len{0};       // in [1, num_nodes]
    int32_t  bonus_token{0};
    uint8_t  max_depth{0};
    uint8_t  max_width{0};
    uint8_t  last_accepted_node{0};
    uint8_t  pad0{0};
    uint32_t pad1{0};
    uint32_t reserved[8]{};

    alignas(64) int32_t  btoks[kMaxNodes]{};
    alignas(64) int32_t  argmax[kMaxNodes]{};
    alignas(64) int32_t  depth[kMaxNodes]{};
    alignas(64) uint32_t masks[kMaxNodes]{};
    alignas(64) uint8_t  parent[kMaxNodes]{};
    uint8_t              is_copy_branch[kMaxNodes]{};
    alignas(64) int32_t  accepted[kMaxNodes]{};
    alignas(64) uint8_t  accepted_node_indices[kMaxNodes]{};
    uint8_t              pad2[32]{};
};
static_assert(alignof(GttTreeControl32) == 64);
static_assert(sizeof(GttTreeControl32) == 832);
static_assert(sizeof(GttTreeControl32) % 64 == 0);
static_assert(offsetof(GttTreeControl32, masks) % 64 == 0);

struct alignas(8) TreeNorm32Args {
    uint64_t q, k, v, q_norm, k_norm, tree_k, tree_v, depth;
    int32_t  base, heads, kv_heads, offset, rope, neox;
    float    theta, eps;
    uint64_t pos, k_part, v_part;
    int32_t  stride;
    int32_t  num_nodes;
};
static_assert(alignof(TreeNorm32Args) == 8);
static_assert(offsetof(TreeNorm32Args, stride) == 120);
static_assert(offsetof(TreeNorm32Args, num_nodes) == 124);
static_assert(sizeof(TreeNorm32Args) == 128);

struct alignas(8) TreeAttention32Args {
    uint64_t q, gate, k, v, tree_k, tree_v, depth, masks, out32, out16;
    int32_t  m, base, swa, window, cap, offset;
    uint64_t pos, out_i8, scales;
    int32_t  vec4;
    int32_t  mask_bits;
};
static_assert(alignof(TreeAttention32Args) == 8);
static_assert(offsetof(TreeAttention32Args, masks) == 56);
static_assert(offsetof(TreeAttention32Args, vec4) == 128);
static_assert(offsetof(TreeAttention32Args, mask_bits) == 132);
static_assert(sizeof(TreeAttention32Args) == 136);

struct alignas(8) TreeCompact32Args {
    uint64_t k, v, tree_k, tree_v, nodes;
    int32_t  count, base, heads, swa, cap, offset;
    uint64_t pos, length;
    int32_t  max_nodes;
    int32_t  pad0;
};
static_assert(alignof(TreeCompact32Args) == 8);
static_assert(offsetof(TreeCompact32Args, max_nodes) == 80);
static_assert(sizeof(TreeCompact32Args) == 88);

struct AdaptiveTreeVerifyResult32 {
    uint32_t accepted_len{0};
    int32_t  bonus_token{0};
    uint8_t  last_accepted_node{0};
    std::array<int32_t, 32u> accepted_tokens{};
    std::array<uint8_t, 32u> accepted_node_indices{};
};

[[nodiscard]] inline AdaptiveTreeVerifyResult32 verify_adaptive_tree32_greedy(
    const AdaptiveTreeSpec32& tree,
    std::span<const int32_t> target_argmax) noexcept {
    AdaptiveTreeVerifyResult32 res{};
    if (tree.num_nodes == 0u || tree.num_nodes > AdaptiveTreeSpec32::kMaxNodes ||
        target_argmax.size() < tree.num_nodes) {
        return res;
    }

    uint32_t cur = 0u;
    res.accepted_node_indices[0] = 0u;
    res.accepted_len = 1u;

    while (res.accepted_len < tree.num_nodes) {
        const int32_t wanted = target_argmax[cur];
        uint32_t matched_child = AdaptiveTreeSpec32::kMaxNodes;
        for (uint32_t c = cur + 1u; c < tree.num_nodes; ++c) {
            if (tree.parent[c] == static_cast<uint8_t>(cur) &&
                tree.tokens[c] == wanted) {
                matched_child = c;
                break;
            }
        }
        if (matched_child == AdaptiveTreeSpec32::kMaxNodes) {
            break;
        }
        res.accepted_tokens[res.accepted_len - 1u] = wanted;
        res.accepted_node_indices[res.accepted_len] = static_cast<uint8_t>(matched_child);
        ++res.accepted_len;
        cur = matched_child;
    }

    res.last_accepted_node = static_cast<uint8_t>(cur);
    res.bonus_token = target_argmax[cur];
    res.accepted_tokens[res.accepted_len - 1u] = res.bonus_token;
    return res;
}

} // namespace strata::kfd
