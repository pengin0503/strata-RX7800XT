#pragma once
#include <array>
#include <cstdint>
// A source buffer is recyclable only after a positive completion receipt.
// Runtime error codes, including query/synchronization errors, are not proof
// that a DMA read stopped. Keep the lifetime state unchanged on failure.
namespace strata::core {
template<class Status, class Query, class Wait>
Status complete_stage_read(char& live, bool has_event, Status success, Status not_ready, Status invalid,
                           Query&& query, Wait&& wait) {
    if (!live) return success;
    if (!has_event) return invalid;
    auto result = query();
    if (result == not_ready) result = wait();
    if (result == success) live = 0;
    return result;
}
} // namespace strata::core

namespace strata::core {

// Every outstanding DMA keeps its own completion receipt. ROCm explicitly
// leaves the result undefined if an event is re-recorded while still
// recording, even on the same stream. Keep a small bounded receipt bank:
// normal decode retains one event; overlapping reads get another one.
struct StageReadEvent {
    void* event=nullptr;
    int device=-1;
    char live=0;
};
struct StageReadEvents {
    std::array<StageReadEvent,4> slots{};
    uint32_t next=0;
};

template<class Status, class Query, class Complete, class Retire, class Create, class Record, class Sync>
Status record_stage_read(StageReadEvents& bank,int device,void* stream,Status success,Status not_ready,Status invalid,
                         Query&& query,Complete&& complete,Retire&& retire,Create&& create,Record&& record,Sync&& sync,bool prefer_owner=false) {
    StageReadEvent* target=nullptr;
    // Reuse a completed event from the same runtime device, or query a
    // pending one exactly once. Never query/re-record a foreign-device
    // handle just because two default-stream pointers compare equal.
    for(auto& s:bank.slots) {
        if(!s.event || s.device!=device) continue;
        if(s.live) {
            const auto q=query(s);
            if(q==not_ready) continue;
            if(q!=success) return q;
            s.live=0;
        }
        target=&s;
        break;
    }
    if(!target)
        for(auto& s:bank.slots) if(!s.event) { target=&s; break; }
    if(!target && prefer_owner) {
        // A completed foreign-device receipt is cheaper than waiting for
        // an in-flight one, and same-owner pending receipts avoid device
        // switch if every slot is live.
        for(auto& s:bank.slots)if(!s.live){target=&s;break;}
    }
    if(!target) {
        // Bounded memory under arbitrary concurrent callers. Only when all
        // receipts are occupied do we wait; do not serialize ordinary reads.
        if(prefer_owner) for(size_t i=0;i<bank.slots.size();++i){
            auto& s=bank.slots[(bank.next+i)%bank.slots.size()];
            if(s.device==device){target=&s;bank.next+=static_cast<uint32_t>(i+1);break;}
        }
        if(!target)target=&bank.slots[bank.next++ % bank.slots.size()];
    }
    if(target->event) {
        if(target->device!=device) {
            const auto r=retire(*target);
            if(r!=success) return r;
            *target=StageReadEvent{};
        } else if(target->live) {
            const auto r=complete(*target);
            if(r!=success) return r;
        }
    }
    if(!target->event) {
        void* event=nullptr;
        const auto r=create(event);
        if(r!=success || !event) return sync(stream); // previous receipts remain live
        target->event=event;
        target->device=device;
    }
    if(target->live) return invalid; // never overwrite an incomplete receipt
    target->live=1; // submission failure may still have queued work
    const auto r=record(target->event,stream);
    if(r!=success) {
        const auto done=sync(stream);
        if(done==success) target->live=0;
        return done;
    }
    return success;
}

} // namespace strata::core
