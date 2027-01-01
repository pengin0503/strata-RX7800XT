#pragma once
// SPDX-License-Identifier: MIT
#include "strata/kernels/df2_sm86_work_plan.hpp"
#include <cfloat>

namespace strata::kernels {
// Q/K/V and gate/up are independent projections of the same activation.
// Preserve the exact old group (including segment order) on the common path.
// On mixed wires partition by codec, never by model/filename. Each matrix
// retains its own rows, weight and output address; no output copy is needed.
template<class Submit>
inline void df2_dispatch_wire_groups(const Df2Mat* mats,int n,Submit submit) {
    if(n<1 || n>3) return;
    if(n==1 || (mats[0].q4==mats[1].q4 && (n==2 || mats[1].q4==mats[2].q4))) {
        submit(mats,n);
        return;
    }
    Df2Mat grouped[3];
    int count=0;
    for(int i=0;i<n;++i)if(mats[i].q4==mats[0].q4)grouped[count++]=mats[i];
    const int second=count;
    for(int i=1;i<n;++i)if(mats[i].q4!=mats[0].q4)grouped[count++]=mats[i];
    submit(grouped,second);
    submit(grouped+second,n-second);
}

// Keep only the first 16 winners in each thread's disjoint source stripe.
// By monotonicity a discarded item cannot enter the global first 16.
// Never admit NaN or -infinity: the legacy merge encodes missing IDs as -1.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DF2_STRIPE_HD __host__ __device__ __forceinline__
#else
#define STRATA_DF2_STRIPE_HD inline
#endif
struct Df2WideStripe {
    float score[kDf2TopK]{};
    int id[kDf2TopK]{};
    int size{};
    STRATA_DF2_STRIPE_HD void offer(float v,int i) {
        if(!(v >= -FLT_MAX))return;
        int j=size;
        if(j==kDf2TopK) {
            --j;
            if(v<score[j] || (v==score[j] && i>=id[j]))return;
        } else ++size;
        while(j>0 && (v>score[j-1] || (v==score[j-1] && i<id[j-1]))) {
            score[j]=score[j-1]; id[j]=id[j-1]; --j;
        }
        score[j]=v; id[j]=i;
    }
};
#undef STRATA_DF2_STRIPE_HD

// SkipEmpty merges ignore unused tiles. Skip launching CTAs at positions
// unreachable for this window, without truncating the runtime context.
constexpr int df2_part_chunks(int window,bool skip_empty,bool tight) noexcept {
    return skip_empty && tight ? df2_live_attention_chunks(window,window) : kDf2MaxChunks;
}
constexpr size_t df2_part_elems(int nh,int window,bool skip_empty,bool tight) noexcept {
    return size_t(df2_part_chunks(window,skip_empty,tight))*(tight || nh/4>8?nh/4:8)*32*130;
}

} // namespace strata::kernels
