#pragma once
// Which single-request window graph to free when the next one cannot be instantiated for lack of VRAM (#3702).
// Header-only so a CPU test can run it (src/core/window_evict_test.cpp).

#if __cplusplus >= 202002L
#include <cstdint>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#endif

namespace strata::core {

/// The size T (1..max_t) whose captured graph is freed first: the largest size other than `keep` (the one being
/// captured) and `pinned` (a window of that size was prelaunched and must stay), among those with a graph (`have[t]`).
/// The larger sizes cost the most VRAM and are asked for least often, and a freed size is captured again when it is
/// next needed.  0: nothing to free.
inline int pick_window_victim(const bool* have, int max_t, int keep, int pinned) {
    if (have == nullptr || max_t < 1) return 0;
    for (int t = max_t; t >= 1; --t) {
        if (t == keep || t == pinned || !have[t]) continue;
        return t;
    }
    return 0;
}

#if __cplusplus >= 202002L
// Wave s11p76: Reclaim-before-alloc window gate & state-cost policy alias.
using WindowStateCostPolicy = ::strata::gfx1101::ext_wave5::StateCostPolicy;

[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::ReclaimBeforeSlotAllocResult
try_reclaim_before_window_alloc(
    std::uint32_t need_window_pages,
    std::uint32_t avail_window_pages,
    std::uint32_t need_full_pages,
    std::uint32_t avail_full_pages) noexcept {
    return ::strata::gfx1101::ext_wave5::ReclaimBeforeSlotAllocResult::try_admit(
        need_window_pages, avail_window_pages, need_full_pages, avail_full_pages);
}
#endif

}  // namespace strata::core
