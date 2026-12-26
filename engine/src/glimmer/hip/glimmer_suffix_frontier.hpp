#pragma once

#include <cstdint>

#ifdef __HIPCC__
#define STRATA_SUFFIX_HD __host__ __device__
#else
#define STRATA_SUFFIX_HD
#endif

namespace strata::glimmer::df2_hip {

// A suffix of length L has only one possible successor at each depth.
// Keep that candidate outside the neural pool so it cannot overflow it.
struct SuffixProposal {
    uint32_t length;
    float score;
    float decay;
    int32_t tokens[15];
};
static_assert(sizeof(SuffixProposal) == 72);

struct SuffixFrontier {
    static constexpr uint32_t inject = UINT32_MAX;
    uint32_t length;
    float score;
    float decay;
    uint32_t depth = 0;
    uint32_t parent = 0;

    STRATA_SUFFIX_HD uint32_t pick(uint32_t best, float reach, uint32_t size,
                                   const uint8_t* parents, const int32_t* tokens,
                                   const uint8_t* used, const int32_t* suffix) const noexcept {
        if (depth >= length || score <= reach) return best;
        for (uint32_t i = 0; i < size; ++i) {
            if (!used[i] && parents[i] == parent && tokens[i] == suffix[depth]) return i;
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
