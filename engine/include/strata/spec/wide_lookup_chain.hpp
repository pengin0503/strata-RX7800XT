// The neural prefix and its witnessed lookup continuation share verifier
// cells, not the neural drafter's narrower graph and probability buffers.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::spec {

inline constexpr int kLegacyLookupChain = 7;

inline constexpr int lookup_chain_budget(int requested, int prefix, int room, bool wide) noexcept {
    if (requested <= 0 || prefix < 1 || room <= prefix) return 0;
    return std::min(wide ? requested : std::min(requested, kLegacyLookupChain), room - prefix);
}

struct WideLookupChainUse {
    int64_t windows = 0;
    int64_t offered_beyond_legacy = 0;
    int64_t committed_beyond_legacy = 0;
    int max_width = 0;
    bool requires_final_upkeep(bool reusable) const noexcept { return reusable && windows > 0; }

    // This records actual rows after graph fallback, and only the target's
    // committed prefix. A wider graph, a filler, or a rejected tail is not
    // evidence that any extra token was accepted.
    void record(int prefix, int continuation, int kept) noexcept {
        if (continuation <= kLegacyLookupChain) return;
        ++windows;
        max_width = std::max(max_width, prefix + continuation);
        offered_beyond_legacy += continuation - kLegacyLookupChain;
        committed_beyond_legacy += std::clamp(kept - prefix - kLegacyLookupChain, 0, continuation - kLegacyLookupChain);
    }
};

}  // namespace strata::spec
