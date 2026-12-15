// Capacity proof for exact prompt attention over the existing streamed decode cache.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

struct PagedKvAppendSpan { int64_t left = 0, body = 0, right = 0; };

inline PagedKvAppendSpan paged_kv_append_span(int64_t pos, int64_t rows, int64_t page) {
    if (pos < 0 || rows <= 0 || page <= 0) return {};
    const int64_t left = std::min(rows, (page - pos % page) % page);
    const int64_t body = (rows - left) / page * page;
    return {left, body, rows - left - body};
}

struct PagedKvSpan {
    int64_t rows = 0;          // consume these initial attention rows before another resolve
    int64_t resolve_first = 0; // offsets relative to the first of those rows
    int64_t resolve_rows = 0;
};

inline int64_t paged_kv_pages_per_sparse_row(int64_t cap, int64_t page_size) {
    // Whole aligned index blocks, plus the possibly partial boundary block.
    return (cap - 1) / page_size + 2;
}

inline bool paged_kv_supported(int64_t slots, int64_t cap, int64_t page_size, int64_t idx_block) {
    // The current resolver uses a 1024-thread block and int32 slot/count indices.
    return page_size == 4 && idx_block == page_size && cap > 0 && cap <= INT32_MAX &&
           slots >= 1024 && slots <= INT32_MAX / 3 &&
           slots >= paged_kv_pages_per_sparse_row(cap, page_size);
}

inline PagedKvSpan paged_kv_span(const int32_t* steps, int64_t rows, int64_t slots, int64_t cap, int64_t page_size,
                                  bool causal_domain = false) {
    using namespace strata::kernels;
    if (steps == nullptr || rows <= 0 || rows > INT32_MAX || !paged_kv_supported(slots, cap, page_size, page_size))
        return {};
    const auto valid = [cap](const int32_t* row) {
        return row[kStepNKv] > 0 && row[kStepWidth] > 0 &&
               row[kStepWidth] <= row[kStepNKv] && row[kStepWidth] <= cap;
    };
    if (!valid(steps)) return {};
    // For dense rows the selection is the identity [0, n_kv), so the largest
    // row covers them all. Resolve just that row, not each member of the prefix.
    if (steps[kStepNKv] == steps[kStepWidth]) {
        int64_t live = steps[kStepNKv], take = 1;
        for (; take < rows; ++take) {
            const auto* row = steps + take * kStepCount;
            if (!valid(row) || row[kStepNKv] != row[kStepWidth] || row[kStepNKv] != live + 1 ||
                (row[kStepNKv] - 1) / page_size + 1 > slots)
                break;
            live = row[kStepNKv];
        }
        if ((live - 1) / page_size + 1 > slots) return {};
        return {take, take - 1, 1};
    }
    // The disjoint proof applies even beyond the resident causal domain.
    int64_t take = std::min(rows, slots / paged_kv_pages_per_sparse_row(cap, page_size));
    for (int64_t i = 1; i < take; ++i)
        if (!valid(steps + i * kStepCount)) return {};
    // Where even the whole candidate domain fits, adjacent sparse rows can
    // share one resolve. Still resolve only the pages actually selected.
    // Bound the in-CTA walk; don't turn a whole chunk into one serial scan.
    constexpr int64_t kMaxCausalRows = 32;
    if (causal_domain && take < std::min(rows, kMaxCausalRows)) {
        int64_t live = steps[kStepNKv];
        bool contiguous = true;
        for (int64_t i = 1; i < take; ++i) {
            const auto* row = steps + i * kStepCount;
            if (row[kStepNKv] != live + 1) { contiguous = false; break; }
            live = row[kStepNKv];
        }
        if (contiguous) {
            for (; take < std::min(rows, kMaxCausalRows); ++take) {
                const auto* row = steps + take * kStepCount;
                if (!valid(row) || row[kStepNKv] != live + 1 || (row[kStepNKv] - 1) / page_size + 1 > slots)
                    break;
                live = row[kStepNKv];
            }
        }
    }
    return {take, 0, take};
}

}  // namespace strata::prefill
