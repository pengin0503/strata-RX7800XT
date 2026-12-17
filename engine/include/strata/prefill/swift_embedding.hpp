#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace strata::prefill {

constexpr int64_t kSwiftEmbedCols = 2048, kSwiftEmbedStreams = 4;
constexpr int64_t kSwiftEmbedMaxRows = 32768;

constexpr int swift_embed_mode(const char* s) {
    return s && s[0] >= '0' && s[0] <= '2' && s[1] == '\0' ? s[0] - '0' : -1;
}

constexpr bool swift_embed_token(int64_t token, int64_t vocab) {
    return token >= 0 && token < vocab && token <= std::numeric_limits<int32_t>::max();
}

constexpr bool swift_embed_use_dedup(int64_t rows, size_t unique, bool mapped) {
    return mapped && rows >= 512 && rows <= kSwiftEmbedMaxRows && unique > 0 && unique <= size_t(rows) / 2;
}

// One int32 per input row; nonnegative = decode that model row. A
// negative is the bitwise complement of a strictly earlier *anchor*
// row index (never another negative). No device sort, scan or inverse
// table. The re-used open-address scratch is at most 256 KiB, host only.
inline size_t swift_embed_plan(std::vector<int32_t>& ids, int64_t rows, std::vector<int32_t>& hash) {
    if (rows <= 0 || rows > kSwiftEmbedMaxRows || size_t(rows) > ids.size() ||
        std::any_of(ids.begin(), ids.begin() + rows, [](int32_t id) { return id < 0; })) return 0;
    const size_t slots = std::bit_ceil(2 * size_t(rows));
    try {
        hash.assign(slots, -1);
    } catch (const std::bad_alloc&) {
        return 0;  // no IDs were mutated; direct fused route still fits
    }
    size_t unique = 0;
    for (int32_t i = 0; i < rows; ++i) {
        const int32_t id = ids[size_t(i)];
        uint32_t h = uint32_t(id) * 0x9e3779b1u;
        h ^= h >> 16;
        size_t at = h & (slots - 1);
        while (hash[at] >= 0 && ids[size_t(hash[at])] != id) at = (at + 1) & (slots - 1);
        if (hash[at] >= 0) ids[size_t(i)] = ~hash[at];
        else {
            hash[at] = i;
            ++unique;
        }
    }
    return unique;
}

} // namespace strata::prefill
