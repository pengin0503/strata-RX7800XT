#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::prefill {

constexpr int swift_lm_router_mode(const char* s) {
    return s && s[0] >= '0' && s[0] <= '2' && !s[1] ? s[0] - '0' : -1;
}

struct SwiftLmRouterHandoff {
    size_t entries = 0;
    bool mapped_ids = false;
    bool mapped_weights = false;

    // Keep the stock host layout even when IDs are bytes: a fixed
    // full int32 plane precedes the FP32 weights for this super-chunk.
    constexpr size_t weights_word_offset() const { return entries; }
};

constexpr SwiftLmRouterHandoff swift_lm_router_handoff(int mode, int64_t rows, int64_t arena_rows,
                                                       size_t host_words, bool alias, bool weights_on_gpu) {
    if (rows <= 0 || rows > arena_rows || rows > std::numeric_limits<int32_t>::max() / 8) return {};
    const size_t n = size_t(rows) * 8;
    if (n > host_words / 2 || !alias || (mode != 1 && mode != 2)) return {n};
    return {n, true, mode == 2 && !weights_on_gpu};
}

} // namespace strata::prefill
