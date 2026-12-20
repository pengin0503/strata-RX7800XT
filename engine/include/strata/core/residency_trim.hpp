#pragma once
// After the segmented expert cache gave its tail back (ExpertCache::shrink, --vram-elastic), the residency table may still
// point experts at slots that are no longer mapped.  That holds after a full shrink and also after one the driver refused
// part way: the segments released before the refusal are gone either way.  This brings the table in line with what is
// still mapped.  A pure function, no GPU: the engine's VRAM command calls it after every shrink, and tests call it directly.

#include "strata/core/expert_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

/// The same over a layer range: only entries whose expert sits on a layer in `[lo_layer, hi_layer)` (a card's own layers
/// under a layer split) are checked against `live` (that cache's slots still mapped).  Slot numbers are per-card-local and
/// overlap across cards, so with a split each cache must trim only its own experts; with one GPU the range covers every
/// layer.  Returns how many entries it took, appended to `evicted` in table order (a later grow puts those back).
inline int64_t evict_slots_past(std::vector<int32_t>& res, int64_t live, int64_t lo_layer, int64_t hi_layer,
                                int64_t n_expert, std::vector<std::pair<int32_t, int32_t>>& evicted) {
    if (n_expert <= 0 || hi_layer <= lo_layer) return 0;
    const uint64_t ne = static_cast<uint64_t>(n_expert);
    const uint64_t total = static_cast<uint64_t>(res.size());
    const uint64_t max_layers = total / ne + (total % ne != 0 ? 1ull : 0ull);
    const uint64_t lo = (lo_layer <= 0) ? 0ull : static_cast<uint64_t>(lo_layer);
    const uint64_t hi = (hi_layer <= 0) ? 0ull : static_cast<uint64_t>(hi_layer);
    const size_t begin = (lo >= max_layers) ? res.size() : static_cast<size_t>(lo * ne);
    const size_t cap = (hi >= max_layers) ? res.size() : static_cast<size_t>(hi * ne);
    const size_t max_i32 = static_cast<size_t>((std::numeric_limits<int32_t>::max)());
    int64_t n = 0;
    for (size_t i = begin; i < res.size() && i < cap && i <= max_i32; ++i)
        if (res[i] != kNotResident && res[i] >= live) {
            evicted.emplace_back(static_cast<int32_t>(i), res[i]);
            res[i] = kNotResident;
            ++n;
        }
    return n;
}

/// Every entry of `res` (residency index -> slot) whose slot is at or past `live` (the slots still mapped) becomes
/// kNotResident, and (index, slot) is appended to `evicted` in table order (a later grow puts those experts back).
/// Returns how many entries it took.  One GPU: the whole table belongs to that one cache.
inline int64_t evict_slots_past(std::vector<int32_t>& res, int64_t live, std::vector<std::pair<int32_t, int32_t>>& evicted) {
    return evict_slots_past(res, live, 0, INT64_MAX, 1, evicted);
}

}  // namespace strata::core
