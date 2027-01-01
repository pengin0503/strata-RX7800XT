// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::kfd::cuda_ffn {

// Allocation payload, not an allocator reservation, GPU-wide usage or RSS.
// Peak starts at the previous phase's live count. Events record confirmed
// driver operations, so transient upload scratch is visible even if gone
// before the snapshot. Subviews/borrowed leases have no owner slot.
struct RelayOwnerReading {
    uint64_t live{}, peak{}, acquired{}, retired{};
    bool known{true};
};
struct RelayOwnerPhase {
    RelayOwnerReading device, pinned, host;
};
struct RelayOwnerSlot {
    uint64_t bytes{};
    bool uncertain_free{};
};

class RelayOwnerCounter {
    RelayOwnerReading r_{};
    uint64_t uncertain_{};
    bool consistent_{true}, phase_certain_{true};
    static constexpr bool fits(uint64_t a,uint64_t b) noexcept {
        return b <= std::numeric_limits<uint64_t>::max()-a;
    }
public:
    [[nodiscard]] uint64_t live_bytes() const noexcept {return r_.live;}
    void acquired(RelayOwnerSlot& slot,uint64_t n) noexcept {
        if(!n || slot.bytes || !fits(r_.live,n)) {consistent_=false;return;}
        slot={n,false};
        r_.live+=n; r_.peak=std::max(r_.peak,r_.live);
        if(fits(r_.acquired,n))r_.acquired+=n;else phase_certain_=false;
    }
    // A failed release may surface an earlier async error. Never report
    // those bytes retired or publish a confirmed phase from that interval.
    void pending(RelayOwnerSlot& slot) noexcept {
        phase_certain_=false;
        if(!slot.bytes){consistent_=false;return;}
        if(!slot.uncertain_free){++uncertain_;slot.uncertain_free=true;}
    }
    void retired(RelayOwnerSlot& slot) noexcept {
        if(!slot.bytes||slot.bytes>r_.live){consistent_=false;slot={};return;}
        r_.live-=slot.bytes;
        if(fits(r_.retired,slot.bytes))r_.retired+=slot.bytes;else phase_certain_=false;
        if(slot.uncertain_free){
            if(uncertain_)--uncertain_;else consistent_=false;
        }
        slot={};
    }
    [[nodiscard]] RelayOwnerReading finish() noexcept {
        auto out=r_;out.known=consistent_ && phase_certain_ && !uncertain_;
        r_.peak=r_.live;r_.acquired=r_.retired=0;
        phase_certain_=!uncertain_;
        return out;
    }
};

// Do not discard a pointer on an unconfirmed free. This helper is shared by
// LM replacement, interrupted startup, scratch growth and final teardown.
template<class T,class Release>
auto retire_relay_owner(T*& p,RelayOwnerSlot& slot,RelayOwnerCounter& counter,
                        Release release) noexcept -> decltype(release(p)) {
    using Error=decltype(release(p));
    if(!p)return Error{};
    const Error status=release(p);
    if(status==Error{}){counter.retired(slot);p=nullptr;}
    else counter.pending(slot);
    return status;
}

} // namespace strata::kfd::cuda_ffn
