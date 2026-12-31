// Shared host-only planner: same stable rank order, no model-name decisions.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {
struct HelperRankSelection {
    std::vector<std::pair<int32_t,int32_t>> experts;
    std::vector<int64_t> native_sizes;
    uint64_t bytes=0;
};

template<class PrimaryHolds,class LayerBytes>
HelperRankSelection select_helper_experts(
    const std::vector<std::pair<int32_t,int32_t>>& ranked,
    int64_t layers,int64_t experts,int64_t max_slots,uint64_t budget,bool capacity_limited,
    bool native,uint64_t uniform_slot_bytes,const std::vector<uint8_t>* claimed,
    PrimaryHolds&& primary_holds,LayerBytes&& layer_bytes) {
    HelperRankSelection r;
    if(layers<=0||experts<=0||uint64_t(layers)>SIZE_MAX/uint64_t(experts))return r;
    const size_t pairs=size_t(layers)*size_t(experts);
    if(claimed&&claimed->size()!=pairs)return r;
    size_t reserve=std::min(pairs,ranked.size());
    if(max_slots>0)reserve=std::min(reserve,size_t(max_slots));
    r.experts.reserve(reserve);
    if(native)r.native_sizes.reserve(reserve);
    // Lazy per-layer byte lookup: every selected expert in this layer
    // owns the same physical descriptor. Duplicate ranks cost no
    // primary cache touch and never influence admission temperature.
    std::vector<uint64_t> raw(size_t(layers),0), stride(size_t(layers),0);
    std::vector<uint8_t> known(size_t(layers),0),picked(pairs,0);
    for(const auto& pair:ranked) {
        const auto l=pair.first,e=pair.second;
        if(l<0||l>=layers||e<0||e>=experts)continue;
        if(max_slots>0&&r.experts.size()>=size_t(max_slots))break;
        const size_t at=size_t(l)*size_t(experts)+size_t(e);
        if(picked[at]||(claimed&&(*claimed)[at])||primary_holds(l,e))continue;
        if(!known[size_t(l)]) {
            const auto b=native?uint64_t(layer_bytes(l)):uniform_slot_bytes;
            if(!b||b>uint64_t(INT64_MAX)-255)continue;
            raw[size_t(l)]=b;
            stride[size_t(l)]=native?((b+255)&~uint64_t{255}):b;
            known[size_t(l)]=1;
        }
        const uint64_t b=stride[size_t(l)];
        if(b>UINT64_MAX-r.bytes)break;
        if(capacity_limited&&(r.bytes>budget||b>budget-r.bytes))continue;
        picked[at]=1;r.bytes+=b;r.experts.push_back(pair);
        if(native)r.native_sizes.push_back(int64_t(raw[size_t(l)]));
    }
    return r;
}

// Common staging partition: each requested item is classified once into
// its first eligible helper, in original order. Reuse storage per helper
// across windows; fallback is later built only from genuinely unserved rows.
struct HelperReadBatch {
    std::vector<int32_t> layers,experts;
    std::vector<uint8_t*> dst;
    std::vector<size_t> original;
    void clear() { layers.clear();experts.clear();dst.clear();original.clear(); }
    void append(int32_t l,int32_t e,uint8_t* d,size_t i) {
        layers.push_back(l);experts.push_back(e);dst.push_back(d);original.push_back(i);
    }
};
template<class Owner>
bool group_helper_reads(const int32_t* layers,const int32_t* experts,uint8_t* const* dst,
                        size_t n,size_t helpers,Owner&& owner,std::vector<HelperReadBatch>& batches) {
    batches.resize(helpers);
    for(auto& b:batches)b.clear();
    bool any=false;
    for(size_t i=0;i<n;++i) {
        if(!dst[i])continue;
        const size_t k=owner(layers[i],experts[i]);
        if(k>=helpers)continue;
        batches[k].append(layers[i],experts[i],dst[i],i);any=true;
    }
    return any;
}
} // namespace strata::core
