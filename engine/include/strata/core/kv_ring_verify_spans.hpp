#pragma once
#include <algorithm>
#include <cstdint>

namespace strata::core {

// The final at most 'slots' logical pages occupy no more than two
// physically contiguous intervals. Emit in logical order.
template <typename Visit>
bool kv_ring_verify_spans(int64_t end, int64_t slots, Visit visit) {
    if (end < 0 || slots <= 0) return false;
    const int64_t begin = end > slots ? end - slots : 0;
    if (begin == end) return true;
    const int64_t physical = begin % slots;
    const int64_t count = std::min(end - begin, slots - physical);
    if (!visit(begin, physical, count)) return false;
    const int64_t next = begin + count;
    return next == end || visit(next, 0, end - next);
}

} // namespace strata::core
