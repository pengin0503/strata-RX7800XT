#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::core {
// Single-slot commit ABI; batched per-slot descriptors retain their original layout.
constexpr int verify_commit_window_index(int cap) { return 2 + cap; }
constexpr int verify_commit_word_count(int cap, bool history_log) {
    return verify_commit_window_index(cap) + int(history_log);
}

// A self-committing window has no commit graph and no consumer of these
// mapped words. All other windows retain the full captured buffer layout.
inline bool prepare_verify_commit_words(int32_t* dst, int cap, int keep, int window, int64_t pos, bool self, bool history_log) {
    if (self || dst == nullptr || cap < 0 || keep < 0 || keep > cap) return false;
    if (keep > 0 && (pos < static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) ||
                     pos > static_cast<int64_t>((std::numeric_limits<int32_t>::max)()) - (keep - 1))) {
        return false;
    }
    dst[0] = keep;
    dst[1] = keep - 1;
    for (int i = 0; i < keep; ++i) dst[2 + i] = static_cast<int32_t>(pos + i);
    const int window_index = verify_commit_window_index(cap);
    std::fill(dst + 2 + keep, dst + window_index, -1);
    if (history_log) dst[window_index] = window;
    return true;
}

// Only the last two committed tokens survive. Callers validate keep >= 1.
inline void advance_verify_ple_history(int32_t* prev, const int32_t* tokens, int keep) {
    if (prev == nullptr || tokens == nullptr || keep < 1) return;
    const int32_t last = tokens[keep - 1];
    const int32_t penult = (keep == 1) ? prev[1] : tokens[keep - 2];
    prev[0] = penult;
    prev[1] = last;
}
} // namespace strata::core
