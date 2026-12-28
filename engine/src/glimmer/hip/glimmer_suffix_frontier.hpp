#pragma once

#include <cstdint>

#ifdef __HIPCC__
#define STRATA_SUFFIX_HD __host__ __device__
#else
#define STRATA_SUFFIX_HD
#endif

namespace strata::glimmer::df2_hip {

// Each lane computes its position independently. Earlier columns win
// exact ties, including the invalid (-infinity) tail.
STRATA_SUFFIX_HD inline unsigned draft_rank16(const float* scores, unsigned lane) noexcept {
    unsigned rank = 0;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 16; ++i)
        rank += scores[i] > scores[lane] || (scores[i] == scores[lane] && i < lane);
    return rank;
}

// A suffix of length L has only one possible successor at each depth.
// Keep that candidate outside the neural pool so it cannot overflow it.
struct SuffixProposal {
    uint32_t length;
    float score;
    float decay;
    int32_t tokens[15];
};
static_assert(sizeof(SuffixProposal) == 72);

// Tree16 assigns four consecutive, probability-ordered slots per parent.
// A history match may consume any sibling, so keep the holes in a bitset.
struct DraftFrontier {
    static constexpr uint32_t capacity = 64;
    uint64_t live = 0;

    STRATA_SUFFIX_HD void add(uint32_t parent, uint32_t count) noexcept {
        live |= ((uint64_t{1} << count) - 1) << (4 * parent);
    }
    STRATA_SUFFIX_HD void take(uint32_t slot) noexcept {
        live &= ~(uint64_t{1} << slot);
    }
    STRATA_SUFFIX_HD static bool primary(uint32_t slot, const uint8_t* main) noexcept {
        return slot % 4 == 0 && main[slot / 4];
    }
    STRATA_SUFFIX_HD uint32_t best(const float* scores, const uint8_t* main,
                                   const uint8_t* depth) const noexcept {
        // Keep only the first live sibling. A lower rank cannot beat it,
        // even when products round to the same score. Visit parents in
        // discovery order to preserve the final tie-break.
        const uint64_t later = ((live & 0x7777777777777777ull) << 1)
                             | ((live & 0x3333333333333333ull) << 2)
                             | ((live & 0x1111111111111111ull) << 3);
        uint32_t winner = capacity;
        float reach = -1.0f;
        for (uint64_t heads = live & ~later; heads; heads &= heads - 1) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctzll(heads));
            const float score = scores[i];
            bool better = winner == capacity || score > reach;
            if (!better && score == reach) {
                const bool a = primary(i, main), b = primary(winner, main);
                better = a != b ? a : depth[i / 4] < depth[winner / 4];
            }
            if (better) {
                winner = i;
                reach = score;
            }
        }
        return winner;
    }
};

struct SuffixFrontier {
    static constexpr uint32_t inject = UINT32_MAX;
    uint32_t length;
    float score;
    float decay;
    uint32_t depth = 0;
    uint32_t parent = 0;

    STRATA_SUFFIX_HD uint32_t pick(uint32_t best, float reach, DraftFrontier pool,
                                   const int32_t* tokens, const int32_t* suffix) const noexcept {
        if (depth >= length || score <= reach) return best;
        const uint32_t start = 4 * parent;
        for (uint32_t i = start; i < start + 4; ++i) {
            if ((pool.live & (uint64_t{1} << i)) && tokens[i] == suffix[depth]) return i;
        }
        return inject;
    }

    STRATA_SUFFIX_HD bool accept(uint32_t node, uint32_t from, int32_t tok,
                                 const int32_t* suffix,
                                 bool neural_agreed = false) noexcept {
        if (depth >= length || parent != from || suffix[depth] != tok) return false;
        ++depth;
        parent = node;
        // When the neural drafter independently agrees with the history continuation,
        // apply a gentler decay 0.5*(1 + decay) < 1 so post-agreement divergence keeps
        // enough reach to graft onto spare tail nodes without overriding strong neural peaks.
        score *= neural_agreed ? (0.5f * (1.0f + decay)) : decay;
        return true;
    }
};

struct SuffixLayout { uint32_t primary, injected; };

// Stable partition preserves parent order. Every primary ancestor is primary.
// Translate the provenance mask into the same order as the KV commit indices.
STRATA_SUFFIX_HD inline SuffixLayout suffix_layout(
    uint32_t n, const uint8_t* parents, const uint8_t* primary, uint32_t injected,
    uint8_t* order, uint8_t* inverse, uint16_t* masks) noexcept {
    uint32_t cursor = 0;
    for (uint32_t u = 0; u < n; ++u) {
        if (primary[u]) {
            order[cursor] = static_cast<uint8_t>(u);
            inverse[u] = static_cast<uint8_t>(cursor++);
        }
    }
    const uint32_t length = cursor - 1u; // exclude the anchor
    for (uint32_t u = 0; u < n; ++u) {
        if (!primary[u]) {
            order[cursor] = static_cast<uint8_t>(u);
            inverse[u] = static_cast<uint8_t>(cursor++);
        }
    }
    uint32_t mask = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t u = order[i];
        mask |= ((injected >> u) & 1u) << i;
        masks[i] = i == 0 ? 1u : static_cast<uint16_t>(masks[inverse[parents[u]]] | (1u << i));
    }
    return {length, mask};
}

} // namespace strata::glimmer::df2_hip
#undef STRATA_SUFFIX_HD
