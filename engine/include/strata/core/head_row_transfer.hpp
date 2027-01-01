#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {
// Return the nearest feasible cut to the baseline half split, not a guess at
// device throughput. Free memory and each device's actual scratch differ.
inline int head_capacity_cut(int rows, uint64_t wire_row, uint64_t peer_logits_row,
                             uint64_t fixed0, uint64_t fixed1, uint64_t free0, uint64_t free1) noexcept {
    if (rows < 2 || !wire_row || wire_row > UINT64_MAX-peer_logits_row ||
        fixed0 > free0 || fixed1 > free1) return 0;
    const uint64_t last = uint64_t(rows)-1;
    const int hi = static_cast<int>(std::min(last,(free0-fixed0)/wire_row));
    const int lo = rows-static_cast<int>(std::min(last,(free1-fixed1)/(wire_row+peer_logits_row)));
    return lo <= hi ? std::clamp(rows/2,lo,hi) : 0;
}
// Track output positions, not source order: duplicates or shuffled token IDs
// remain valid and can still be written directly to a contiguous destination.
struct HeadOwnerRuns {
    size_t counts[2]{}, first[2]{}, last[2]{};
    void add(bool peer, size_t pos) noexcept {
        const auto side = size_t(peer);
        if (!counts[side]++) first[side] = pos;
        last[side] = pos;
    }
    bool contiguous(bool peer) const noexcept {
        const auto side = size_t(peer);
        return !counts[side] || last[side]-first[side]+1 == counts[side];
    }
};
// A contiguous interval of *logical* token IDs never requires a gather kernel,
// ID upload or host bounce. The physical owner boundary may split it into two.
struct HeadRowInterval {
    size_t first{}, count{}, local_rows{};
    static bool plan(const int32_t* ids, size_t n, int split, int vocab, HeadRowInterval& out) noexcept {
        if (!ids || !n || split <= 0 || split >= vocab || ids[0] < 0 || ids[0] >= vocab ||
            n > size_t(vocab-ids[0])) return false;
        for (size_t i=1;i<n;++i)
            if (ids[i] != ids[0]+static_cast<int>(i)) return false;
        out = {size_t(ids[0]), n, ids[0] < split ? std::min(n,size_t(split-ids[0])) : size_t(0)};
        return true;
    }
    template<class Copy>
    bool submit(int split, Copy copy) const {
        if (local_rows && !copy(false, first, size_t(0), local_rows)) return false;
        return local_rows == count || copy(true, first+local_rows-size_t(split), local_rows, count-local_rows);
    }
};
} // namespace strata::core
