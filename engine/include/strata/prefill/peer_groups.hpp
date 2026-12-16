#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::prefill {

// A group that reads in-place or gathers at its end holds every streamed slot
// until its final launch. Unrouted entries still occupy positions in the copy
// sequence: [0, 4] cannot share a group on a four-slot ring, even if entries
// 1..3 have no rows. Resident experts take no slots. Preserve expert row order.
template<class Order, class Counts, class Kinds, class Entries>
bool peer_group_plan(std::vector<std::pair<size_t, size_t>>& groups, const Order& order,
                     const Counts& counts, const Kinds& kinds, int64_t max_rows,
                     size_t max_experts, const Entries& entries, size_t at, int64_t layer,
                     size_t ring, bool hold) {
    groups.clear();
    if (max_experts == 0 || max_rows <= 0) return false;
    size_t start = 0, first = 0;
    int64_t rows = 0;
    bool held = false;
    for (size_t j = 0; j < order.size(); ++j) {
        const size_t e = size_t(order[j]);
        if (e >= counts.size() || e >= kinds.size()) return false;
        const int64_t nr = counts[e];
        if (nr < 1 || nr > max_rows) return false;
        const bool stream = hold && kinds[e] == 2;
        if (stream) {
            while (at < entries.size() && entries[at].l == layer && entries[at].e < order[j]) ++at;
            if (!ring || at >= entries.size() || entries[at].l != layer || entries[at].e != order[j]) return false;
        }
        if (j > start && (j - start == max_experts || rows > max_rows - nr ||
                          (stream && held && at - first >= ring))) {
            groups.emplace_back(start, j);
            start = j;
            rows = 0;
            held = false;
        }
        if (stream) {
            if (!held) first = at;
            held = true;
            ++at;
        }
        rows += nr;
    }
    if (start < order.size()) groups.emplace_back(start, order.size());
    return true;
}

} // namespace strata::prefill
