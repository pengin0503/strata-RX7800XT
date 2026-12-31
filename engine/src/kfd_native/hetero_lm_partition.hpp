#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "kfd_hetero_2gpu.hpp"

namespace strata::kfd::hetero {

// Capacity-first, whole tile vocabulary parallel Q6_K LM head. This plan
// owns no weights and does not infer architecture or numerical compatibility.
// A caller must establish the actual native Q6_K/argmax-only route first.
struct GenericLmPartition {
    HeteroSplitPlan ffn{};
    int32_t amd_rows{}, nv_rows{};
    uint64_t nv_reserve{}, host_bytes{};
    double estimated_seconds{}; // nominal serial wire + weight bandwidth, not measured speed

    static constexpr double unsplit_seconds(int32_t vocab,uint64_t row) noexcept {
        return double(vocab)*double(row)/624e9;
    }
    static constexpr double split_seconds(int32_t amd,int32_t nv,uint64_t row,uint32_t hidden) noexcept {
        const double a=double(amd)*double(row)/624e9;
        const double n=double(nv)*double(row)/360e9+(2.0*hidden+8.0)/3.19e9;
        return std::max(a,n);
    }
    static constexpr double unsplit_seconds(int32_t vocab,uint64_t row,HeteroExecutionShape shape) noexcept {
        return double(vocab)*double(row)/shape.amd_weight_bw();
    }
    static constexpr double split_seconds(int32_t amd,int32_t nv,uint64_t row,HeteroExecutionShape shape) noexcept {
        const double a=double(amd)*double(row)/shape.amd_weight_bw();
        const double n=double(nv)*double(row)/shape.nv_weight_bw()+shape.lm_wire_seconds();
        return std::max(a,n);
    }
    static constexpr uint64_t reserve_nv(HeteroExecutionShape shape,uint32_t nv,uint64_t row) noexcept {
        return HeteroExecutionShape::sat_add(HeteroExecutionShape::sat_mul(nv,row),
            std::max<uint64_t>(32ull<<20,shape.lm_device_extra_bytes(nv,row)));
    }
    static constexpr uint32_t distance(uint32_t a,uint32_t b) noexcept {return a>b?a-b:b-a;}

    [[nodiscard]] static constexpr GenericLmPartition compute(
        int32_t intermediate,uint32_t requested_blocks,int32_t requested_amd_rows,
        uint64_t ffn_bytes,uint64_t amd_base_without_lm,uint64_t amd_cap,uint64_t nv_free,
        uint64_t lm_host_budget,int32_t vocab,uint64_t row_bytes,bool fp16_return,
        HeteroExecutionShape shape,HeteroSplitPlan baseline) noexcept {
        GenericLmPartition best{};
        constexpr uint64_t amd_safety=192ull<<20;
        if(!shape.valid() || intermediate<=0 || intermediate%256 || intermediate/256<8 ||
           vocab<=128 || vocab%32 || !row_bytes || uint64_t(vocab)>UINT64_MAX/row_bytes ||
           !ffn_bytes || amd_cap<amd_safety || amd_base_without_lm>amd_cap-amd_safety ||
           requested_amd_rows<0 || (requested_amd_rows &&
             (requested_amd_rows%128 || requested_amd_rows>=vocab)))return best;
        const uint32_t total=static_cast<uint32_t>(intermediate/256);
        const uint32_t kernel_cap=std::min(total-4u,shape.max_nv_blocks());
        if(!kernel_cap||requested_blocks>kernel_cap)return best;
        const uint64_t per=ffn_bytes/total+(ffn_bytes%total!=0);
        const auto preferred_plan=HeteroSplitPlan::compute(intermediate,requested_blocks,false,
            ffn_bytes,0,UINT64_MAX,UINT64_MAX,fp16_return,shape);
        if(!preferred_plan.enabled)return best;
        const uint32_t preferred=preferred_plan.split_blocks;
        const uint32_t base_distance=baseline.enabled?distance(baseline.split_blocks,preferred):UINT32_MAX;
        uint32_t best_distance=UINT32_MAX;
        const uint32_t first=requested_blocks?requested_blocks:1u;
        const uint32_t last=requested_blocks?requested_blocks:kernel_cap;
        // For any fixed FFN k, feasible prefixes are an interval: moving a
        // vocabulary row to AMD consumes AMD headroom but monotonically
        // frees CUDA weight, partials and pinned input/upload reservation.
        // Probe the best distance first, then its two nearest neighbours.
        // Once an aligned FFN block distance is feasible all farther options
        // lose the existing lexicographic objective, no extra search needed.
        const uint32_t max_distance=std::max(distance(first,preferred),distance(last,preferred));
        const uint32_t search_limit=(!requested_amd_rows && baseline.enabled)
            ? std::min(max_distance,base_distance):max_distance;
        for(uint32_t kd=0;kd<=search_limit;++kd) {
          const uint32_t choices[2]={preferred>=kd?preferred-kd:0, preferred+kd};
          for(uint32_t side=0;side<(kd?2u:1u);++side) {
            const uint32_t k=choices[side];
            if(k<first||k>last)continue;
            const uint64_t aw=HeteroExecutionShape::sat_mul(total-k,per);
            const uint64_t nw=HeteroExecutionShape::sat_mul(k,per);
            const uint64_t nr=shape.cuda_reserve(k*kQkBlockSize);
            const uint64_t av=amd_cap-amd_safety-amd_base_without_lm;
            if(aw>av || nr>nv_free || nw>nv_free-nr)continue;
            const uint64_t nv_budget=nv_free-nr-nw;
            const int32_t high=static_cast<int32_t>(std::min<uint64_t>((vocab-32)/128,(av-aw)/row_bytes/128));
            if(high<1)continue;
            auto fits_nv=[&](int32_t units) constexpr {
                const auto v=static_cast<uint32_t>(vocab-units*128);
                return shape.lm_host_bytes(v,row_bytes)<=lm_host_budget && reserve_nv(shape,v,row_bytes)<=nv_budget;
            };
            if(!fits_nv(high))continue;
            int32_t low=1,hi=high;
            while(low<hi) {
                const int32_t m=low+(hi-low)/2;
                if(fits_nv(m))hi=m; else low=m+1;
            }
            // Balance nominal bandwidth plus one PCIe activation and result.
            // At most the adjacent two aligned rows can minimize max() on
            // this feasible interval; no sampling/rounding gaps.
            const double wire=shape.lm_wire_seconds();
            const double ideal=(double(vocab)*double(row_bytes)/shape.nv_weight_bw()+wire)/(double(row_bytes)*(1.0/shape.amd_weight_bw()+1.0/shape.nv_weight_bw()))/128.0;
            const int32_t floor=ideal<=low?low:ideal>=high?high:static_cast<int32_t>(ideal);
            const int32_t candidates[2]={requested_amd_rows?requested_amd_rows/128:floor,
                                        requested_amd_rows?requested_amd_rows/128:std::min(high,floor+1)};
            for(int32_t unit:candidates) {
                if(unit<low || unit>high)continue;
                const int32_t a=unit*128,n=vocab-a;
                const double estimate=split_seconds(a,n,row_bytes,shape);
                if(!requested_amd_rows && baseline.enabled && estimate>=unsplit_seconds(vocab,row_bytes,shape))continue;
                const uint64_t reserve=reserve_nv(shape,static_cast<uint32_t>(n),row_bytes);
                const auto ffn=HeteroSplitPlan::compute(intermediate,k,false,ffn_bytes,
                    amd_base_without_lm+uint64_t(a)*row_bytes,amd_cap,nv_free-reserve,fp16_return,shape);
                if(!ffn.enabled)continue;
                if(!best.ffn.enabled || kd<best_distance || (kd==best_distance && estimate<best.estimated_seconds)) {
                    best={ffn,a,n,reserve,shape.lm_host_bytes(static_cast<uint32_t>(n),row_bytes),estimate};
                    best_distance=kd;
                }
            }
          }
          if(best.ffn.enabled)break;
        }
        return best;
    }
};

} // namespace strata::kfd::hetero
