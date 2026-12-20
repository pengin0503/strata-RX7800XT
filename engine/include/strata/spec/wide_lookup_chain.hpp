// The neural prefix and its witnessed lookup continuation share verifier
// cells, not the neural drafter's narrower graph and probability buffers.
#pragma once

#include <algorithm>
#include <limits>
#include <cstdint>

namespace strata::spec {

inline constexpr int kLegacyLookupChain = 7;

inline constexpr int lookup_chain_budget(int requested, int prefix, int room, bool wide) noexcept {
    if (requested <= 0 || prefix < 1 || room <= prefix) return 0;
    return (std::min)(wide ? requested : (std::min)(requested, kLegacyLookupChain), room - prefix);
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
        if (prefix < 0 || continuation <= kLegacyLookupChain) return;
        ++windows;
        const int64_t width64 = static_cast<int64_t>(prefix) + static_cast<int64_t>(continuation);
        const int clamped_width = static_cast<int>(
            (std::min)(width64, static_cast<int64_t>((std::numeric_limits<int>::max)())));
        max_width = (std::max)(max_width, clamped_width);
        const int64_t extra = static_cast<int64_t>(continuation) - kLegacyLookupChain;
        offered_beyond_legacy += extra;
        const int64_t kept_extra = static_cast<int64_t>(kept) - static_cast<int64_t>(prefix) - kLegacyLookupChain;
        committed_beyond_legacy += std::clamp(kept_extra, int64_t{0}, extra);
    }
};

}  // namespace strata::spec
