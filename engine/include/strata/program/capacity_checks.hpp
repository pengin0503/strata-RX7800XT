// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
namespace strata::program::capacity {
inline constexpr uint64_t add(uint64_t a,uint64_t b) { return b>UINT64_MAX-a ? UINT64_MAX : a+b; }
inline constexpr uint64_t mul(uint64_t a,uint64_t b) { return b && a>UINT64_MAX/b ? UINT64_MAX : a*b; }
inline constexpr uint64_t page_ceil(uint64_t raw) {
    return raw > UINT64_MAX-4095 ? UINT64_MAX : (raw+4095) & ~uint64_t{4095};
}
// #12089: a cache which parks within the remaining RAM can shrink, but a
// mandatory anonymous arena cannot. A file-backed arena is not pinned twice.
inline constexpr uint64_t remaining_after_reserve(uint64_t available, uint64_t arena, uint64_t cache, uint64_t keep) {
    if (keep >= available) return 0;
    const uint64_t room = available-keep;
    if (arena >= room) return 0;
    return cache <= room-arena ? room-arena-cache : room-arena;
}
template<class Read>
bool confirm_low_vram(std::size_t& current, Read read) {
    for (int pause_ms : {50,100,200}) {
        if (current >= (16u<<20)) break;
        if (!read(pause_ms,current)) return false;
    }
    return true;
}
// #11906: retain the normal fine stepped edge, then converge on a working
// smaller cache. Explicit sizes are never retried by the caller.
inline constexpr int64_t retry_cache_bytes(int64_t current, int failures, bool stepped) {
    if (current <= 1 || failures < 0 || failures >= (stepped ? 32 : 8)) return 0;
    if (!stepped || failures >= 16) return current/4*3;
    return std::max<int64_t>(0,current-std::min<int64_t>(current-1,std::max<int64_t>(current/16, 128ll<<20)));
}
}
