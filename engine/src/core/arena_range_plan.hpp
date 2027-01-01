#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace strata::core::arena_detail {

inline bool rounded_extent(uint64_t n,uint64_t page,uint64_t& out) noexcept {
    if (!n || !page) return false;
    const uint64_t rem=n%page, pad=rem ? page-rem : 0;
    if (pad>std::numeric_limits<size_t>::max() || n>std::numeric_limits<size_t>::max()-pad) return false;
    out=n+pad;
    return true;
}

// Priority determines which complete requests fit the cap. Each request may
// cover many islands from earlier requests: charge only the new page union.
inline std::map<uint64_t,uint64_t> select_pin_ranges(
    const std::vector<std::pair<uint64_t,uint64_t>>& requests,
    uint64_t bytes,uint64_t cap,uint64_t page,bool& capped) {
    std::map<uint64_t,uint64_t> chosen;
    uint64_t total=0;
    capped=false;
    if (!page) return chosen;
    for (const auto& r:requests) {
        if (!r.second || r.first>=bytes) continue;
        uint64_t a=r.first;
        if (a && !rounded_extent(a,page,a)) continue;
        const uint64_t end=r.first+std::min(r.second,bytes-r.first);
        uint64_t b=end-end%page;
        if (a>=b) continue;
        auto lo=chosen.upper_bound(a);
        if (lo!=chosen.begin() && std::prev(lo)->second>=a) --lo;
        auto hi=lo;
        uint64_t added=b-a;
        for (;hi!=chosen.end() && hi->first<=b;++hi) {
            const uint64_t l=std::max(a,hi->first), h=std::min(b,hi->second);
            if (l<h) added-=h-l;
        }
        if (!added) continue;
        if (cap && added>cap-total) { capped=true; break; }
        total+=added;
        if (lo!=hi) {
            a=std::min(a,lo->first); b=std::max(b,std::prev(hi)->second);
            if (a==lo->first) {
                lo->second=b;
                chosen.erase(std::next(lo),hi);
                continue;
            }
            lo=chosen.erase(lo,hi);
        }
        chosen.emplace_hint(lo,a,b);
    }
    return chosen;
}

// Is there a whole strided expert in this registered interval? Only the first
// row starting at/after its lower edge can be the first valid one.
inline bool contains_expert(uint64_t lo,uint64_t hi,uint64_t start,uint64_t stride,
                            uint64_t count,uint64_t blob) noexcept {
    if (!count || !stride || !blob || hi<=start || hi<=lo || hi-start<blob) return false;
    const uint64_t delta=lo>start?lo-start:0;
    const uint64_t i=delta/stride+(delta%stride!=0);
    return i<count && i<=(hi-start-blob)/stride;
}

inline bool padded_span(uint64_t at,uint64_t blob,uint64_t stride,uint64_t payload,
                        uint64_t capacity,uint64_t& end) noexcept {
    if (!payload) {end=at;return true;}
    if (!blob || at>capacity) return false;
    const uint64_t last=(payload-1)/blob;
    const uint64_t tail=1+(payload-1)%blob;
    const uint64_t room=capacity-at;
    if (tail>room || (last && (stride<blob || stride>(room-tail)/last))) return false;
    end=at+stride*last+tail;
    return end<=std::numeric_limits<size_t>::max();
}
}
