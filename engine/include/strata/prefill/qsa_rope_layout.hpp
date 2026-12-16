// Pointer-hull proof for the optional pair-local RMS/RoPE implementation.
// A conservative refusal takes the staged route, not a copied or truncated row.
#pragma once
#include <cstdint>
#include <limits>

namespace strata::prefill {

inline constexpr int kQsaRopePairs = 32;
inline constexpr int64_t kQsaRopeChunkMax = 65536;
struct alignas(8) QsaRopePair { float c, s; };

inline bool qsa_rope_chunk_fits(int64_t p0, int64_t rows) {
    return p0 >= 0 && p0 <= INT32_MAX && rows > 0 && rows <= kQsaRopeChunkMax && rows - 1 <= INT32_MAX - p0;
}

// A stream-local chunk of coefficients, not the session's FP64 reference
// table. Suffix consumers (index-Q) use absolute positions to find the slice.
struct QsaRopeChunk {
    const QsaRopePair* pairs = nullptr;
    int64_t origin = 0, rows = 0;
    const QsaRopePair* at(int64_t pos, int64_t count) const {
        if (!pairs || !qsa_rope_chunk_fits(origin, rows) || pos < origin ||
            count <= 0 || count > rows || pos - origin > rows - count) return nullptr;
        return pairs + (pos - origin) * kQsaRopePairs;
    }
};


inline bool qsa_pair_reload_layout(uintptr_t in, uintptr_t out, int64_t rows, int64_t heads,
                                   int64_t in_ts, int64_t in_hs, int64_t out_ts, int64_t dim) {
    if (!in || !out || rows < 1 || heads < 1 || dim < 1 || in_hs < dim || in_ts < 1 || out_ts < 1)
        return false;
    constexpr uint64_t max = std::numeric_limits<uintptr_t>::max();
    const auto end_of = [&](uintptr_t start, uint64_t token, uint64_t head, uintptr_t& end) {
        const uint64_t last = uint64_t(heads - 1), d = uint64_t(dim);
        if (last > (max - d) / head) return false;
        const uint64_t row = last * head + d;
        if (row > token || uint64_t(rows - 1) > (max - row) / token) return false;
        const uint64_t elements = uint64_t(rows - 1) * token + row;
        if (elements > (max - start) / sizeof(float)) return false;
        end = start + elements * sizeof(float);
        return true;
    };
    uintptr_t end_in = 0, end_out = 0;
    if (!end_of(in, uint64_t(in_ts), uint64_t(in_hs), end_in) ||
        !end_of(out, uint64_t(out_ts), uint64_t(dim), end_out)) return false;
    if (in == out) return in_ts == out_ts && in_hs == dim;
    return end_in <= out || end_out <= in;
}

}  // namespace strata::prefill
