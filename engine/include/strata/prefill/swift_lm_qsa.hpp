#pragma once

#include <cstdint>

#include "strata/prefill/qsa_rope_layout.hpp"
#include "strata/prefill/qsa_score_slab.hpp"

namespace strata::prefill {

struct SwiftLmDensePlan {
    int64_t dense = 0, deferred = 0;
    constexpr int64_t before() const { return dense - deferred; }
    constexpr int64_t rebuild(bool wave_ran) const { return wave_ran ? 0 : deferred; }
    constexpr int64_t omitted(bool wave_ran) const { return wave_ran ? deferred : 0; }
};

// Mode 0 feeds the materialized IDs to the matched comparison. A
// failed mode 1 launch must rebuild its omitted prefix before fallback.
constexpr SwiftLmDensePlan swift_lm_dense_plan(int mode, int64_t rows, int64_t dense, bool eligible) {
    if (rows <= 0 || dense < 0 || dense > rows) return {};
    return {dense, eligible && mode == 1 && rows >= 256 && rows <= 65535 ? dense : 0};
}

inline int64_t swift_lm_query_skip(int mode, int64_t rows, int64_t dense, bool eligible) {
    return eligible && mode == 1 ? qsa_query_dead_rows(rows, dense) : 0;
}

// Scratch is optional AFTER selecting the base geometry and HC scratch.
// A cap failure may only decline reuse; it must not shrink the run.
constexpr uint64_t swift_lm_rope_room(int mode, int64_t super, uint64_t stock, uint64_t existing, uint64_t room) {
    if (mode != 1 || super < 256 || super > kQsaRopeChunkMax ||
        stock > room || existing > room - stock) return 0;
    const uint64_t bytes = uint64_t(super) * kQsaRopePairs * sizeof(QsaRopePair);
    return bytes <= room - stock - existing ? bytes : 0;
}

// Sole sequence, exact same contiguous positions and super-chunk row
// partition as the consumers. Proof does not depend on a diagnostic flag.
template<class Subs>
bool swift_lm_rope_covers(const Subs& subs, int64_t seg_pos, int64_t seg_rows, int64_t rows) {
    if (subs.empty() || seg_pos < 0 || seg_pos > INT32_MAX || rows <= 0) return false;
    const int64_t first = subs[0].c0;
    if (first < 0 || first > INT32_MAX - seg_pos || first > seg_rows || rows > seg_rows - first ||
        !qsa_rope_chunk_fits(seg_pos + first, rows)) return false;
    int64_t seen = 0;
    for (const auto& sb : subs) {
        if (sb.seg != 0 || sb.c0 != first + seen || sb.t0 != seen || sb.T <= 0 || sb.T > rows - seen)
            return false;
        seen += sb.T;
    }
    return seen == rows;
}

} // namespace strata::prefill
