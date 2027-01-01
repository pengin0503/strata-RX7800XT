#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "kfd_hetero_2gpu.hpp"
#include "ffn_execution_plan.hpp"
#include <array>

namespace strata::kfd::hetero {

// Physical byte slopes for k CUDA blocks. Down contributes packed bytes, not the
// stride between source rows. A missing role leaves the optional estimate unknown.
struct NativeFfnLayerCosts {
    std::array<uint64_t,kMaxHeteroLayers> per_block{};
    uint32_t count{},blocks{},hidden{};
    uint64_t largest_role{},sum_per_block{};
    bool incomplete{};
    constexpr void add(uint32_t gate,uint32_t up,uint32_t down,int32_t h,int32_t intermediate) noexcept {
        if(count>=per_block.size() || h<=0 || intermediate<=256 || intermediate%256 ||
           (count && (hidden!=uint32_t(h)||blocks!=uint32_t(intermediate/256)))) {incomplete=true;return;}
        const auto physical=ffn_plan::split_ffn(gate,up,down,h,intermediate,intermediate-256);
        if(!physical){incomplete=true;return;}
        const auto& one=physical->cuda;
        const auto total=HeteroExecutionShape::sat_add(sum_per_block,one.bytes);
        if(total==UINT64_MAX){incomplete=true;return;}
        blocks=uint32_t(intermediate/256);hidden=uint32_t(h);sum_per_block=total;
        per_block[count++]=one.bytes;
        largest_role=std::max({largest_role,one.gate.projection.bytes,one.up.projection.bytes,one.down.projection.bytes});
    }
    constexpr bool complete(HeteroExecutionShape s,uint64_t ffn) const noexcept {
        return !incomplete && count && count==s.layers && hidden==s.hidden &&
            sum_per_block && blocks && sum_per_block<=UINT64_MAX/blocks && sum_per_block*blocks==ffn;
    }
    // M=1 AR only. Each layer rejoins before the next layer starts.
    constexpr double ar_seconds(uint32_t k,HeteroExecutionShape s) const noexcept {
        if(!k||k>=blocks||!count||incomplete||count!=s.layers||hidden!=s.hidden||!s.valid())
            return std::numeric_limits<double>::infinity();
        s.layers=1;
        const double wire=s.relay_ms(1,false)*1e-3;
        double result=0;
        for(uint32_t l=0;l<count;++l)result+=std::max(
            double(blocks-k)*double(per_block[l])/s.amd_weight_bw(),
            double(k)*double(per_block[l])/s.nv_weight_bw()+wire);
        return result;
    }
};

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
    static constexpr uint64_t reserve_nv(HeteroExecutionShape shape,uint32_t nv,uint64_t row,uint32_t k=0) noexcept {
        return HeteroExecutionShape::sat_add(HeteroExecutionShape::sat_mul(nv,row),
            std::max<uint64_t>(32ull<<20,shape.lm_device_extra_bytes(nv,row,k)));
    }
    // AR stages are sequential: LM cannot start until the last FFN finishes.
    // Within each stage AMD compute may overlap the CUDA branch. An estimate
    // for ranking compatible routes, not an overlap or throughput guarantee.
    static constexpr double ffn_seconds(uint32_t k,uint32_t total,uint64_t per,
                                        HeteroExecutionShape shape) noexcept {
        return std::max(double(total-k)*double(per)/shape.amd_weight_bw(),
            double(k)*double(per)/shape.nv_weight_bw()+shape.relay_ms(1,false)*1e-3);
    }
    static constexpr uint32_t distance(uint32_t a,uint32_t b) noexcept {return a>b?a-b:b-a;}

    [[nodiscard]] static constexpr GenericLmPartition compute(
        int32_t intermediate,uint32_t requested_blocks,int32_t requested_amd_rows,
        uint64_t ffn_bytes,uint64_t amd_base_without_lm,uint64_t amd_cap,uint64_t nv_free,
        uint64_t lm_host_budget,int32_t vocab,uint64_t row_bytes,bool fp16_return,
        HeteroExecutionShape shape,HeteroSplitPlan baseline,bool joint_cost=false,const NativeFfnLayerCosts* costs=nullptr) noexcept {
        GenericLmPartition best{};
        constexpr uint64_t amd_safety=192ull<<20;
        if(!shape.valid() || intermediate<=0 || intermediate%256 || !max_split_blocks(uint32_t(intermediate/256),shape.max_nv_blocks()) ||
           vocab<=128 || vocab%32 || !row_bytes || uint64_t(vocab)>UINT64_MAX/row_bytes ||
           !ffn_bytes || amd_cap<amd_safety || amd_base_without_lm>amd_cap-amd_safety ||
           requested_amd_rows<0 || (requested_amd_rows &&
             (requested_amd_rows%128 || requested_amd_rows>=vocab)))return best;
        const uint32_t total=static_cast<uint32_t>(intermediate/256);
        const uint32_t kernel_cap=max_split_blocks(total,shape.max_nv_blocks());
        if(!kernel_cap||requested_blocks>kernel_cap)return best;
        const uint64_t per=ffn_bytes/total+(ffn_bytes%total!=0);
        const auto preferred_plan=HeteroSplitPlan::compute(intermediate,requested_blocks,false,
            ffn_bytes,0,UINT64_MAX,UINT64_MAX,fp16_return,shape);
        if(!preferred_plan.enabled)return best;
        const uint32_t preferred=preferred_plan.split_blocks;
        const uint32_t base_distance=baseline.enabled?distance(baseline.split_blocks,preferred):UINT32_MAX;
        uint32_t best_distance=UINT32_MAX;
        double best_step=std::numeric_limits<double>::infinity();
        const bool layer_cost=joint_cost && costs && costs->complete(shape,ffn_bytes) && costs->blocks==total;
        const auto ar_cost=[&](uint32_t k){return layer_cost?costs->ar_seconds(k,shape):ffn_seconds(k,total,per,shape);};
        const double unsplit_step=(baseline.enabled?
            ar_cost(baseline.split_blocks):0.0)+unsplit_seconds(vocab,row_bytes,shape);
        const uint32_t first=requested_blocks?requested_blocks:1u;
        const uint32_t last=requested_blocks?requested_blocks:kernel_cap;
        // For any fixed FFN k, feasible prefixes are an interval: moving a
        // vocabulary row to AMD consumes AMD headroom but monotonically
        // frees CUDA weight, partials and pinned input/upload reservation.
        // Probe the best distance first, then its two nearest neighbours.
        // Once an aligned FFN block distance is feasible all farther options
        // lose the existing lexicographic objective, no extra search needed.
        const uint32_t max_distance=std::max(distance(first,preferred),distance(last,preferred));
        const uint32_t search_limit=(!joint_cost && !requested_amd_rows && baseline.enabled)
            ? std::min(max_distance,base_distance):max_distance;
        for(uint32_t kd=0;kd<=search_limit;++kd) {
          const uint32_t choices[2]={preferred>=kd?preferred-kd:0, preferred+kd};
          for(uint32_t side=0;side<(kd?2u:1u);++side) {
            const uint32_t k=choices[side];
            if(k<first||k>last)continue;
            const double ffn_time=joint_cost?ar_cost(k):0.0;
            // LM time is nonnegative: this k cannot beat the current pair.
            if(joint_cost && ffn_time>=best_step)continue;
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
                return shape.lm_host_bytes(v,row_bytes,k)<=lm_host_budget && reserve_nv(shape,v,row_bytes,k)<=nv_budget;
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
            for(unsigned ci=0;ci<(candidates[0]==candidates[1]?1u:2u);++ci) {
                int32_t unit=candidates[ci];
                if(unit<low || unit>high)continue;
                const int32_t a=unit*128,n=vocab-a;
                const double estimate=split_seconds(a,n,row_bytes,shape);
                const double step=estimate+ffn_time;
                if(!requested_amd_rows && baseline.enabled && (joint_cost?step>=unsplit_step:
                        estimate>=unsplit_seconds(vocab,row_bytes,shape)))continue;
                const uint64_t reserve=reserve_nv(shape,static_cast<uint32_t>(n),row_bytes,k);
                const auto ffn=HeteroSplitPlan::compute(intermediate,k,false,ffn_bytes,
                    amd_base_without_lm+uint64_t(a)*row_bytes,amd_cap,nv_free-reserve,fp16_return,shape);
                if(!ffn.enabled)continue;
                if(!best.ffn.enabled || (joint_cost?step<best_step:
                    (kd<best_distance || (kd==best_distance && estimate<best.estimated_seconds)))) {
                    best={ffn,a,n,reserve,shape.lm_host_bytes(static_cast<uint32_t>(n),row_bytes,k),estimate};
                    best_distance=kd; best_step=step;
                }
            }
          }
          if(best.ffn.enabled&&!joint_cost)break;
        }
        return best;
    }
};

// All byte budgets are snapshots in bytes, not interchangeable capacities:
// free CUDA VRAM, AMD budget including its static allocations, and *additional*
// pin-safe host budget remaining after the mandatory CUDA and GTT relay.
struct NativeLmResources {
    uint64_t ffn_bytes{}, amd_without_lm{}, amd_cap{}, nv_free{}, lm_pin_free{}, lm_bytes{};
};
struct NativeLmDecision {
    HeteroSplitPlan ffn{};
    int32_t amd_rows{}, nv_rows{};
    uint64_t lm_pin{}, lm_cuda{};
    bool head_screen{}, legacy_geometry{};
    double lm_seconds{};
};
[[nodiscard]] constexpr NativeLmDecision native_lm_decision(
    int32_t intermediate,uint32_t blocks,bool dflash,bool fp16,HeteroExecutionShape shape,
    NativeLmResources b,int32_t vocab,int32_t legacy_rows,
    bool allow_screen,uint64_t screen_bytes,bool generic,int32_t requested_rows,bool joint,const NativeFfnLayerCosts* costs=nullptr) noexcept {
    using S=HeteroExecutionShape;
    if(vocab<=0 || !b.lm_bytes || !shape.valid())return {};
    const auto row=b.lm_bytes/static_cast<uint64_t>(vocab);
    const bool whole_rows=row && b.lm_bytes%static_cast<uint64_t>(vocab)==0;
    // Preserve a qualified historical split before comparing roofline estimates.
    // An explicit cut is not a hint. Never silently substitute the measured
    // split or an all-AMD head if the requested route cannot be instantiated.
    const bool explicit_cut=requested_rows!=0;
    if(explicit_cut)legacy_rows=requested_rows;
    if(whole_rows && legacy_rows>0 && legacy_rows<vocab && legacy_rows%128==0 && (vocab-legacy_rows)%32==0) {
        const auto n=static_cast<uint32_t>(vocab-legacy_rows);
        const uint64_t static_amd=S::sat_add(b.amd_without_lm,uint64_t(legacy_rows)*row);
        auto choose=[&](uint32_t k) constexpr -> NativeLmDecision {
            const auto reserve=GenericLmPartition::reserve_nv(shape,n,row,k);
            const auto pin=shape.lm_host_bytes(n,row,k);
            if((!joint&&!explicit_cut&&b.nv_free<=S::sat_add(uint64_t(n)*row,2048ull<<20)) ||
               pin>b.lm_pin_free || reserve>b.nv_free)return {};
            const auto ffn=HeteroSplitPlan::compute(intermediate,k?k:blocks,dflash,b.ffn_bytes,
                static_amd,b.amd_cap,b.nv_free-reserve,fp16,shape);
            if(!ffn.enabled)return {};
            // If a conservative unknown-k pass fits, report its actual lease.
            const auto final_k=ffn.split_blocks;
            return {ffn,legacy_rows,vocab-legacy_rows,shape.lm_host_bytes(n,row,final_k),
                GenericLmPartition::reserve_nv(shape,n,row,final_k),false,!explicit_cut,
                GenericLmPartition::split_seconds(legacy_rows,vocab-legacy_rows,row,shape)};
        };
        if(blocks || !shape.borrow_lm_stage || !shape.max_role_bytes_per_block) {
            if(auto x=choose(blocks);x.ffn.enabled)return x;
        } else {
            const auto pref=HeteroSplitPlan::compute(intermediate,0,dflash,b.ffn_bytes,0,UINT64_MAX,UINT64_MAX,fp16,shape);
            const auto hi=intermediate>0?max_split_blocks(uint32_t(intermediate/256),shape.max_nv_blocks()):0;
            for(uint32_t d=0;pref.enabled&&d<=hi;++d){
                const uint32_t k=pref.split_blocks;
                if(k>d)if(auto x=choose(k-d);x.ffn.enabled)return x;
                if(d && k+d<=hi)if(auto x=choose(k+d);x.ffn.enabled)return x;
            }
        }
    }
    if(explicit_cut)return {};
    // No LM pin or CUDA storage in the FFN-only alternative. Its optional
    // screen is re-evaluated; a rejected LM route cannot disable it globally.
    auto base=compute_hetero_split_with_optional_head_screen(intermediate,blocks,dflash,b.ffn_bytes,
        S::sat_add(b.amd_without_lm,b.lm_bytes),screen_bytes,allow_screen,b.amd_cap,b.nv_free,fp16,shape);
    if(whole_rows && generic && !dflash) {
        // A joint LM candidate must beat the best feasible FFN-only cut
        // under the *same* layer-join estimate, not a different roofline.
        if(joint && !blocks && base.plan.enabled && costs && costs->complete(shape,b.ffn_bytes) &&
           intermediate>0 && uint32_t(intermediate/256)==costs->blocks) {
            const uint32_t hi=max_split_blocks(costs->blocks,shape.max_nv_blocks());
            double best=costs->ar_seconds(base.plan.split_blocks,shape);
            for(uint32_t k=1;k<=hi;++k) {
                const double t=costs->ar_seconds(k,shape);
                if(!(t<best))continue;
                auto before=compute_hetero_split_with_optional_head_screen(intermediate,k,dflash,b.ffn_bytes,
                    S::sat_add(b.amd_without_lm,b.lm_bytes),screen_bytes,allow_screen,b.amd_cap,b.nv_free,fp16,shape);
                if(before.plan.enabled){best=t;base=before;}
            }
        }
        const auto lm=GenericLmPartition::compute(intermediate,blocks,requested_rows,b.ffn_bytes,b.amd_without_lm,
            b.amd_cap,b.nv_free,b.lm_pin_free,vocab,row,fp16,shape,base.plan,joint,costs);
        if(lm.ffn.enabled)return {lm.ffn,lm.amd_rows,lm.nv_rows,lm.host_bytes,lm.nv_reserve,false,false,lm.estimated_seconds};
    }
    return {base.plan,vocab,0,0,0,base.use_head_screen,false,double(b.lm_bytes)/shape.amd_weight_bw()};
}
} // namespace strata::kfd::hetero
