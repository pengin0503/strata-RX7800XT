// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {
// Float elements, not bytes; 4-float alignment for vectorized consumers.
// Each interval includes the consuming launch. Only block-stream temporaries
// participate: K/V rings, forked context, selector and cross-layer residual
// storage can outlive these intervals and are deliberately not in the arena.
struct Df2BlockArena {
    enum Slot {Q,K,V,QN,KBLK,O,GATE,UP,MLP,Count};
    struct View {size_t offset{},count{};};
    std::array<View,Count> views{};
    size_t total{},separate{};
    static constexpr Df2BlockArena make(size_t rows,size_t hidden,size_t q,size_t kv,size_t inter) noexcept {
        const size_t widths[Count]={q,kv,kv,q,kv,hidden,inter,inter,hidden};
        const int start[Count]={0,0,0,1,1,3,5,5,7},end[Count]={1,1,2,2,2,4,6,6,8};
        Df2BlockArena a{};
        for(int i=0;i<Count;++i){
            if(!rows||!widths[i]||rows>SIZE_MAX/sizeof(float)/widths[i])return {};
            const auto n=rows*widths[i];
            if(n%4 || n>SIZE_MAX/sizeof(float)-a.separate)return {};
            a.separate+=n;
            size_t base=0;
            // Bump to the end of conflicting *live* spans, not dead ones.
            for(bool changed=true;changed;){
                changed=false;
                for(int j=0;j<i;++j){
                    if(end[j]<start[i])continue;
                    auto v=a.views[j];
                    if(base<v.offset+v.count && base+n>v.offset){
                        base=v.offset+v.count;changed=true;
                    }
                }
            }
            a.views[i]={base,n};a.total=std::max(a.total,base+n);
        }
        return a;
    }
};
}
