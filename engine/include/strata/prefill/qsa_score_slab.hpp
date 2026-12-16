// Bounded materialization of QSA scores during prompt attention. Each score
// row needs all live keys and the incomplete-tail key, not all reserved keys.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

struct QsaScoreSlab {
    int64_t pitch_max = 0;
    int64_t rows_max = 0;
    int64_t cells = 0;
    bool compact = false;
};

inline QsaScoreSlab qsa_score_slab(int64_t max_blocks, int64_t rows, bool compact) {
    // A QSA step count and launches are bounded by the engine's int32 indices.
    if (max_blocks <= 0 || max_blocks > INT32_MAX || rows <= 0 || rows > 256) return {};
    return {max_blocks, rows, max_blocks * (compact ? std::min<int64_t>(rows, 64) : rows), compact};
}

struct QsaScoreBatch {
    int64_t rows = 0;
    int64_t pitch = 0;    // score stride; not the indexer state capacity
};

// The source is the request's own qsa_step_fill array, in nondecreasing
// position order. No caller supplied selection, cache row, or query is omitted.
inline QsaScoreBatch qsa_score_batch(const QsaScoreSlab& p, const int32_t* steps, int64_t total, int64_t begin) {
    using namespace strata::kernels;
    if (!steps || begin < 0 || total <= begin || total > INT32_MAX || !p.cells) return {};
    const auto live = [&](int64_t end) { return int64_t(steps[(end - 1) * kStepCount + kStepNBid]) + 1; };
    const int64_t limit = std::min(p.rows_max, total - begin);
    if (!p.compact) return {limit, p.pitch_max};
    const int64_t earliest = live(begin + 1);
    const int64_t latest = live(begin + limit);
    if (earliest <= 0 || latest < earliest || latest > p.pitch_max) return {};
    const auto pitch = [&](int64_t n) { return std::min(p.pitch_max, (live(begin + n) + 31) & ~int64_t{31}); };
    // Monotone search: rows × rounded live pitch cannot decrease.
    int64_t lo = 1, hi = limit;
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (mid * pitch(mid) <= p.cells) lo = mid;
        else hi = mid - 1;
    }
    return {lo, pitch(lo)};
}

// Mixed chunks: only whole batches bypass the scorer, and a partial
// 64-row projection tile must not move any live row to a different lane.
// Consume the original slab plan rather than assuming a fixed batch size.
inline int64_t qsa_query_dead_rows(const QsaScoreSlab& p, const int32_t* steps, int64_t total, int64_t dense) {
    if (!steps || dense <= 0 || dense >= total || total > INT32_MAX) return 0;
    int64_t done = 0;
    while (done < dense) {
        const auto tile = qsa_score_batch(p, steps, total, done);
        if (tile.rows <= 0) return 0;
        if (tile.rows > dense - done) break;
        done += tile.rows;
    }
    if (total - done < 64) return 0;
    return done - done % 64;
}

struct QsaQuerySpan {
    int64_t x0, q0;  // element offsets; the consumer retains the full chunk stride
    int64_t pos, rows;
};
inline QsaQuerySpan qsa_query_span(int64_t pos, int64_t rows, int64_t skip, int64_t x_width, int64_t q_width) {
    return {skip * x_width, skip * q_width, pos + skip, rows - skip};
}

}  // namespace strata::prefill
