#pragma once
// One immutable helper-cache blob can serve many host staging destinations.
// Prove destination non-overlap before replacing repeated D2H with CPU copies.
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace strata::core {
struct HelperReadSpan {
    const uint8_t* source=nullptr;
    uint8_t* dest=nullptr;
    size_t bytes=0;
};
struct HelperReadDedup {
    std::vector<size_t> source_order, destination_order, first;
    bool prepare(const std::vector<HelperReadSpan>& spans) {
        const size_t n=spans.size();
        try {
            source_order.clear();destination_order.clear();first.resize(n);
            source_order.reserve(n);destination_order.reserve(n);
            for(size_t i=0;i<n;++i){
                first[i]=i;
                const auto& s=spans[i];
                if(!s.bytes)continue;
                const uintptr_t d=reinterpret_cast<uintptr_t>(s.dest);
                if(!s.source || !s.dest || s.bytes>UINTPTR_MAX-d)return false;
                source_order.push_back(i);destination_order.push_back(i);
            }
            std::sort(destination_order.begin(),destination_order.end(),[&](size_t a,size_t b){
                return reinterpret_cast<uintptr_t>(spans[a].dest)<reinterpret_cast<uintptr_t>(spans[b].dest);
            });
            for(size_t j=1;j<destination_order.size();++j){
                const auto& a=spans[destination_order[j-1]];
                const auto& b=spans[destination_order[j]];
                if(reinterpret_cast<uintptr_t>(b.dest)<reinterpret_cast<uintptr_t>(a.dest)+a.bytes)
                    return false; // preserve original ordered writes on overlapping destinations
            }
            std::sort(source_order.begin(),source_order.end(),[&](size_t a,size_t b){
                // Integer comparisons are defined for distinct allocations.
                const auto& x=spans[a];const auto& y=spans[b];
                if(x.source!=y.source)return reinterpret_cast<uintptr_t>(x.source)<reinterpret_cast<uintptr_t>(y.source);
                if(x.bytes!=y.bytes)return x.bytes<y.bytes;
                return a<b;
            });
            size_t leader=0;
            bool duplicate=false;
            for(size_t j=0;j<source_order.size();++j){
                const size_t i=source_order[j];
                if(j==0 || spans[i].source!=spans[leader].source || spans[i].bytes!=spans[leader].bytes)
                    leader=i;
                first[i]=leader;duplicate|=i!=leader;
            }
            return duplicate;
        }catch(const std::bad_alloc&){return false;}
         catch(const std::length_error&){return false;}
    }
    // The caller has already fenced the submitted DMA. Never claim a
    // duplicate of an unsuccessful or unsubmitted source.
    void land(const std::vector<HelperReadSpan>& spans,uint8_t* hit) const {
        for(size_t i=0;i<spans.size();++i)if(first[i]!=i && hit[first[i]]){
            std::memcpy(spans[i].dest,spans[first[i]].dest,spans[i].bytes);
            hit[i]=1;
        }
    }
};

inline size_t helper_active_reduce_bytes(size_t tokens,size_t topk) noexcept {
    if(topk && tokens>SIZE_MAX/topk)return 0;
    const size_t entries=tokens*topk;
    if(entries>SIZE_MAX/(sizeof(int32_t)+sizeof(float)))return 0;
    return entries*(sizeof(int32_t)+sizeof(float));
}
} // namespace strata::core
