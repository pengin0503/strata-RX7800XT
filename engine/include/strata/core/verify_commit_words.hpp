#pragma once
#include <algorithm>
#include <cstdint>

namespace strata::core {
// A self-committing window has no commit graph and no consumer of these
// mapped words. All other windows retain the full captured buffer layout.
inline bool prepare_verify_commit_words(int32_t* dst, int cap, int keep, int64_t pos, bool self) {
    if (self) return false;
    dst[0] = keep;
    dst[1] = keep - 1;
    for (int i = 0; i < keep; ++i) dst[2 + i] = static_cast<int32_t>(pos + i);
    std::fill(dst + 2 + keep, dst + 2 + cap, -1);
    return true;
}

// Only the last two committed tokens survive. Callers validate keep >= 1.
inline void advance_verify_ple_history(int32_t* prev, const int32_t* tokens, int keep) {
    prev[0] = keep == 1 ? prev[1] : tokens[keep - 2];
    prev[1] = tokens[keep - 1];
}
} // namespace strata::core
