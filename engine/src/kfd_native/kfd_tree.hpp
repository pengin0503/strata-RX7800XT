#pragma once

#include "../glimmer/glimmer_dflash2_zero_entropy_tree.hpp"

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
    if (remaining >= 16) return 16;
    return tree && capacity >= prompt_tile_width(remaining) && remaining >= 4 ? remaining : 1;
}

// One frontier entry per parent. Only its best unused child can win the
// next expansion. At most 15 entries are live, so scan instead of allocating.
inline glimmer::df2_tree::TreeSpec16 build_draft_tree(
    int32_t anchor, const int32_t* primary, const int32_t (&ids)[15][16],
    const float (&scores)[15][16], float ema) noexcept {
    using namespace glimmer::df2_tree;
    if (ema >= 5.f) return build_chain_tree16(anchor, primary);
    TreeSpec16 tree{};
    tree.tokens[0] = anchor;
    tree.ancestor_mask[0] = 1;
    tree.num_nodes = kMaxTreeNodes;
    struct Choice { int32_t token; float logp; };
    Choice choices[15][4]{};
    unsigned count[15]{}, next[16]{};
    float path[16]{};
    // Preserve the selector's first choice. Sharper probabilities concentrate
    // the fixed 16-node budget on depth after long accepted runs.
    const float sharpness = std::clamp(ema / 3.f, 0.75f, 2.f);
    for (unsigned n = 1; n < kMaxTreeNodes; ++n) {
        unsigned winner = 0;
        float best = -INFINITY;
        for (unsigned p = 0; p < n; ++p) {
            const unsigned d = tree.depth[p];
            if (!count[d]) {
                auto& row = choices[d];
                row[0] = {primary[d], 0.f};
                count[d] = 1;
                float sum = 1.f;
                for (unsigned j = 0; j < 4 && count[d] < 4; ++j) {
                    const int32_t tok = ids[d][j];
                    if (tok < 0 || !std::isfinite(scores[d][j])) continue;
                    bool seen = false;
                    for (unsigned i = 0; i < count[d]; ++i) seen |= row[i].token == tok;
                    if (seen) continue;
                    const float delta = (scores[d][j] - scores[d][0]) * sharpness;
                    if (!std::isfinite(delta)) continue;
                    row[count[d]++] = {tok, delta};
                    sum += std::exp(delta);
                }
                const float z = std::log(sum);
                for (unsigned i = 0; i < count[d]; ++i) row[i].logp -= z;
            }
            if (next[p] == count[d]) continue;
            const float score = path[p] + choices[d][next[p]].logp;
            if (score > best) {
                best = score;
                winner = p;
            }
        }
        const auto depth = tree.depth[winner];
        tree.tokens[n] = choices[depth][next[winner]++].token;
        tree.parent[n] = static_cast<uint8_t>(winner);
        tree.depth[n] = static_cast<uint8_t>(depth + 1);
        tree.ancestor_mask[n] = static_cast<uint16_t>(tree.ancestor_mask[winner] | (1u << n));
        path[n] = best;
    }
    return tree;
}

struct TreeNormArgs {
    uint64_t q, k, v, q_norm, k_norm, tree_k, tree_v, depth;
    int32_t base, heads, kv_heads, offset, rope, neox;
    float theta, eps;
    uint64_t pos, k_part, v_part;
    int32_t stride;
};
struct TreeAttentionArgs {
    uint64_t q, gate, k, v, tree_k, tree_v, depth, masks, out32, out16;
    int32_t m, base, swa, window, cap, offset;
    uint64_t pos, out_i8, scales;
    int32_t vec4;
};
struct TreeCompactArgs {
    uint64_t k, v, tree_k, tree_v, nodes;
    int32_t count, base, heads, swa, cap, offset;
    uint64_t pos, length;
};
static_assert(offsetof(TreeNormArgs, stride) + 4 == 124);
static_assert(offsetof(TreeAttentionArgs, vec4) + 4 == 132 && sizeof(TreeCompactArgs) == 80);

} // namespace strata::kfd
