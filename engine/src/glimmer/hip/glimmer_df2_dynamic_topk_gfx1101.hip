// Separate native gfx1101 module: full-vocab exact partition top16.
// No changes to the historically measured 64-part kernels.
#include <hip/hip_runtime.h>
#include "glimmer_df2_topk.hpp"
#include <cstdint>

using strata::glimmer::draft_topk::Candidate;
using strata::glimmer::draft_topk::better;

namespace {
__device__ __forceinline__ Candidate wave_best(Candidate c) {
#pragma unroll
    for(int d=16;d>0;d>>=1) {
        Candidate other{__shfl_xor(c.value,d,32),__shfl_xor(c.index,d,32)};
        if(better(other,c))c=other;
    }
    return c;
}
__device__ __forceinline__ Candidate block_best(Candidate c,int rank,int wave,int lane,
        float (&sv)[2][8],int (&si)[2][8]) {
    c=wave_best(c);
    const int bank=rank&1;
    if(lane==0){sv[bank][wave]=c.value;si[bank][wave]=c.index;}
    __syncthreads();
    c=lane<8?Candidate{sv[bank][lane],si[bank][lane]}:Candidate{-INFINITY,-1};
    c=wave_best(c);
    return {__shfl(c.value,0,32),__shfl(c.index,0,32)};
}
}

// Each partition has <=4096 logits, aligned vector loads, full register
// coverage. The host passes an aligned chunk size independent of gridDim
// so the exact same layout is checked in host tests.
extern "C" __global__ __launch_bounds__(256)
void glimmer_df2_dynamic_topk_part_kernel(const float* logits,uint32_t vocab,uint32_t chunk,
        float* part_val,int32_t* part_idx) {
    const uint32_t part=blockIdx.y,slot=blockIdx.x;
    const uint32_t begin=part*chunk;
    const uint32_t n=begin<vocab?min(vocab-begin,chunk):0u;
    const uint32_t tid=threadIdx.x;
    const int wave=tid>>5,lane=tid&31;
    const auto* row=reinterpret_cast<const float4*>(logits+uint64_t(slot)*vocab+begin);
    __shared__ __align__(16) float sv[2][8];
    __shared__ __align__(16) int si[2][8];
    float reg[16];
    Candidate local{-INFINITY,-1};
#pragma unroll
    for(uint32_t g=0;g<4;++g){
        const uint32_t idx=g*256+tid;
        const float4 values=idx*4<n?row[idx]:make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY);
        const float vv[4]={values.x,values.y,values.z,values.w};
#pragma unroll
        for(uint32_t j=0;j<4;++j){
            const int id=static_cast<int>(idx*4+j);
            reg[g*4+j]=vv[j];
            const Candidate c{vv[j],id};
            if(c.value!=-INFINITY&&better(c,local))local=c;
        }
    }
    Candidate selected{-INFINITY,-1};
#pragma unroll 1
    for(int k=0;k<16;++k){
        const Candidate winner=block_best(local,k,wave,lane,sv,si);
        if(tid==static_cast<uint32_t>(k))selected=winner;
        if(k==15||winner.index<0)continue;
        const uint32_t pos=static_cast<uint32_t>(winner.index);
        if(((pos>>2)&255u)==tid){
            const uint32_t r=((pos>>10)<<2)|(pos&3u);
            reg[r]=-INFINITY;
            local={-INFINITY,-1};
#pragma unroll
            for(uint32_t g=0;g<4;++g)
#pragma unroll
                for(uint32_t j=0;j<4;++j){
                    const Candidate c{reg[g*4+j],static_cast<int>((g*256+tid)*4+j)};
                    if(c.value!=-INFINITY&&better(c,local))local=c;
                }
        }
    }
    if(tid<16){
        const uint64_t dst=(uint64_t(slot)*gridDim.y+part)*16u+tid;
        part_val[dst]=selected.value;
        part_idx[dst]=selected.index<0?-1:static_cast<int32_t>(begin+selected.index);
    }
}

// Sorted disjoint lists, one cursor per partition in dynamically sized LDS.
// A rank scans only heads, advances the winner and preserves token-ID tie
// order. Unlike the fixed 64-run kernel, every provided run participates.
extern "C" __global__ __launch_bounds__(32)
void glimmer_df2_dynamic_topk_merge_kernel(const float* part_val,const int32_t* part_idx,
        float* top_val,int32_t* top_idx,const int32_t* tiles,uint32_t parts) {
    extern __shared__ uint32_t cursors[];
    const uint32_t lane=threadIdx.x;
    const uint64_t base=uint64_t(blockIdx.x)*parts*16u;
    for(uint32_t p=lane;p<parts;p+=32u)cursors[p]=0;
    __syncthreads();
    Candidate selected{-INFINITY,-1};
#pragma unroll 1
    for(uint32_t rank=0;rank<16;++rank){
        Candidate local{-INFINITY,-1};
        uint32_t owner=0;
        for(uint32_t p=lane;p<parts;p+=32u){
            const uint32_t r=cursors[p];
            if(r>=16)continue;
            const uint64_t i=base+uint64_t(p)*16u+r;
            const Candidate c{part_val[i],part_idx[i]};
            if(better(c,local)){local=c;owner=p;}
        }
#pragma unroll
        for(int d=16;d>0;d>>=1){
            const Candidate c{__shfl_xor(local.value,d,32),__shfl_xor(local.index,d,32)};
            const uint32_t p=__shfl_xor(owner,d,32);
            if(better(c,local)){local=c;owner=p;}
        }
        if(lane==rank)selected=local;
        if(lane==0&&local.index>=0)++cursors[owner];
        __syncthreads();
    }
    if(lane<16){
        const uint64_t out=uint64_t(blockIdx.x)*16u+lane;
        top_val[out]=selected.value;
        top_idx[out]=selected.index<0||!tiles?selected.index:
            tiles[selected.index>>4]*16+(selected.index&15);
    }
}
