#pragma once
#include <array>
#include <algorithm>
#include <cstddef>

namespace ink2::schedule {
// capacities are token counts to the next semantic checkpoint (or prompt
// end) in each slot. A cap smaller than the number of ready slots is a real
// cap, not permission to exceed it by giving every slot one row.
template<size_t Slots>
std::array<int,Slots> prefill(const std::array<int,Slots>& capacities,
                            int budget, bool sequential, bool fill, size_t& cursor) {
    std::array<int,Slots> take{};
    if(budget<=0) return take;
    int eligible=0;
    for(int cap:capacities) if(cap>0) ++eligible;
    if(!eligible) return take;
    if(sequential) {
        for(size_t s=0;s<Slots;++s) if(capacities[s]>0) {
            take[s]=std::min(budget,capacities[s]); break;
        }
        return take;
    }
    cursor%=Slots;
    if(budget<eligible) {
        for(size_t j=0;j<Slots && budget>0;++j) {
            const size_t s=(cursor+j)%Slots;
            if(capacities[s]>0) {take[s]=1; --budget;}
            if(!budget) {cursor=(s+1)%Slots; break;}
        }
        return take;
    }
    const int per=budget/eligible;
    for(size_t s=0;s<Slots;++s) if(capacities[s]>0) {
        take[s]=std::min(per,capacities[s]);
        budget-=take[s];
    }
    if(!fill) return take;
    // Optional work-conserving redistribution without crossing boundaries.
    // Each round either distributes the remainder or saturates a slot.
    while(budget>0) {
        int left=0;
        for(size_t s=0;s<Slots;++s) left+=take[s]<capacities[s];
        if(left==0) break;
        const int share=std::max(1,budget/left);
        const size_t start=cursor;
        for(size_t j=0;j<Slots && budget>0;++j) {
            const size_t s=(start+j)%Slots;
            const int n=std::max(0,std::min({share,budget,capacities[s]-take[s]}));
            if(n>0) {take[s]+=n;budget-=n;cursor=(s+1)%Slots;}
        }
    }
    return take;
}
} // namespace ink2::schedule
