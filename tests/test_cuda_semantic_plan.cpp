// SPDX-License-Identifier: MIT
#include "../engine/src/kfd_native/cuda_lm_execution.hpp"
#include "strata/kernels/df2_block_arena.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <array>
#include <vector>
using namespace strata::kfd::cuda_ffn;
using strata::kernels::Df2BlockArena;
static void check_mask_prefix();
int main(){
    check_mask_prefix();
    auto s=CudaLmSlice::make(6656,60512,100000);
    assert(s.valid() && s.tiles==1891 && s.row_bytes==5460);
    assert(!CudaLmSlice::make(6657,60512,0).valid());
    assert(!CudaLmSlice::make(6656,31,0).valid());
    assert(!CudaLmSlice::make(6656,32,INT32_MAX-30).valid());
    assert(CudaLmSlice::make(256,32,INT32_MAX-31).valid());
    for (int i=0;i<=33;++i) {
        auto r=s.run(i);
        assert(r.valid()==(i>=1&&i<=32));
        if(!r.valid()) continue;
        assert(r.h2d==uint64_t(i)*6656*2 && r.d2h==uint64_t(i)*8);
        assert(r.grid_y==uint32_t((i+15)/16) && r.scalar==(i==1));
    }
    // Every live operand must survive every operation unchanged through
    // its last read; new writes at the same step cannot overlap it.
    size_t old=0,pooled=0;
    for(size_t q:{1024u,2048u,4096u}) for(size_t kv:{128u,512u,1024u})
    for(size_t h:{1024u,2048u,2560u}) for(size_t f:{512u,4096u,9984u}){
        auto p=Df2BlockArena::make(8,h,q,kv,f);
        assert(p.total && p.total<=p.separate);
        std::vector<int> memory(p.total,-1);
        // Oracle written independently from planner: write/read order in block_forward.
        auto wr=[&](int i){auto v=p.views[i]; assert(!(v.offset%4));
          std::fill_n(memory.begin()+v.offset,v.count,i);};
        auto rd=[&](int i){auto v=p.views[i]; assert(std::all_of(memory.begin()+v.offset,memory.begin()+v.offset+v.count,[&](int x){return x==i;}));};
        wr(0);wr(1);wr(2);wr(3);wr(4);rd(0);rd(1);rd(3);rd(4);rd(2);
        wr(5);rd(5);wr(6);wr(7);rd(6);rd(7);wr(8);rd(8);
        old=p.separate;pooled=p.total;
    }
    assert(!Df2BlockArena::make(SIZE_MAX,256,512,128,1024).total);
    std::printf("LM + 81 block-lifetime replays pass; last isolated=%zu pooled=%zu bytes\n",old*4,pooled*4);
}

#include "strata/kernels/df2_graph_slots.hpp"
static_assert([]{
    strata::kernels::Df2GraphSlots x{};
    if(x.ready(2,5)||x.ready(-1,7)||x.ready(8,0))return false;
    x.publish(2,5);x.publish(1,3);
    if(!x.ready(2,5)||x.ready(2,3)||!x.ready(1,3))return false;
    x.publish(2,4);
    if(x.ready(2,5)||!x.ready(1,3))return false;
    x={};return !x.ready(1,3);
}());

// Position zero, first mask after anchor, and all later masks must remain
// distinguishable under the existing two-tap *causal convolution*.
#include "strata/kernels/df2_mask_prefix.hpp"
static void check_mask_prefix(){
    using strata::kernels::Df2MaskPrefix;
    auto run=[](int anchor,int mask,int w0,int w1){
      std::array<int,8> full{},copy{},dyn{};
      for(int k=0;k<8;++k){
        const int x=k?mask:anchor;dyn[k]=3*x-5;
        full[k]=(dyn[k]+w0)*x+(k?(dyn[k]+w1)*(k>1?mask:anchor):0);
      }
      for(int k=0;k<8;++k)copy[k]=full[Df2MaskPrefix::representative(k)];
      assert(copy==full);
    };
    for(int a=-4;a<5;++a)for(int m=-4;m<5;++m)run(a,m,2,-7);
}

static_assert([]{
    constexpr auto layout=strata::kfd::hetero::CudaLmUploadLayout::make(70720,3360,true);
    constexpr auto both=CudaLmStageLease::make(layout,true,8u<<20,4u<<20);
    constexpr auto host=CudaLmStageLease::make(layout,true,8u<<20,0);
    constexpr auto tiny=CudaLmStageLease::make(layout,true,layout.host_bytes()-1,layout.device_bytes()-1);
    constexpr auto off=CudaLmStageLease::make(layout,false,8u<<20,4u<<20);
    return both.pin_borrowed&&both.device_borrowed&&!both.extra_pin&&!both.extra_device&&
           host.pin_borrowed&&!host.device_borrowed&&host.extra_device==layout.device_bytes()&&
           !tiny.pin_borrowed&&!tiny.device_borrowed&&off.extra_pin==layout.host_bytes();
}());
