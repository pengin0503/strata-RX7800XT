#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "strata/kernels/qsa.hpp"

namespace strata::prefill {
// Pass both addresses explicitly through every prefiller helper that reads
// the records. The original chunk scratch may be stale in the shared lane.
struct PrefillQsaStepView {
    const int32_t* host;
    const int32_t* device;
};

// One LM layer walk, one stream, one full-size identity KV stage.
// After staging [0,pos) (or reusing it), append fills [pos,pos+rows).
// Never carry ownership across a new walk, gap, segment or packed pool.
struct LmKvPrefix {
    int64_t segment = -1, end = -1;
    bool advance(int64_t seg, int64_t pos, int64_t rows, bool eligible) {
        if (!eligible || seg < 0 || pos < 0 || rows <= 0 || pos > INT32_MAX - rows) {
            *this = {};
            return false;
        }
        const bool reuse = segment == seg && end == pos;
        segment = seg;
        end = pos + rows;
        return reuse;
    }
};

struct LmQsaStepSpan {
    int64_t row0; // physical super-chunk offset
    int64_t pos0; // absolute position in this sub-chunk's own sequence
    int64_t rows;
};

// A shared immutable image must cover the exact consumer spans: do not
// publish partially-filled, overlapping, or reordered data on bad input.
template<class Spans, class Fill>
bool write_lm_qsa_steps(int32_t* dst, int64_t capacity_rows, const Spans& spans,
                        int64_t rows, Fill fill) {
    constexpr int words = strata::kernels::kStepCount;
    if (!dst || rows <= 0 || rows > capacity_rows ||
        uint64_t(rows) > std::numeric_limits<size_t>::max() / (words * sizeof(int32_t))) return false;
    int64_t at = 0;
    for (const auto& s : spans) {
        if (s.row0 != at || s.rows <= 0 || s.rows > rows - at ||
            s.pos0 < 0 || s.pos0 > std::numeric_limits<int32_t>::max() - s.rows) return false;
        at += s.rows;
    }
    if (at != rows) return false;
    for (const auto& s : spans)
        for (int64_t r = 0; r < s.rows; ++r)
            fill(dst + size_t(s.row0 + r) * words, s.pos0 + r);
    return true;
}
} // namespace strata::prefill
