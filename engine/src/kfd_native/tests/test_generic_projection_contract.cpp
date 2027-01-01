#include "kfd_df2_wave_bc.hpp"
#include "../../glimmer/hip/glimmer_df2_topk.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "kfd_pf64_prefill.hpp"
#include <iostream>
#include "../../glimmer/glimmer_runtime_gguf_map.hpp"
#include <fstream>
#include <filesystem>
#include "../../glimmer/glimmer_quant_dequant.hpp"
// No GPU/weights: compare actual command geometry against the historical five kernel ABIs.
#include "strata/common/gfx1101_projection.hpp"
#include "strata/common/gfx1101_tile16_block32.hpp"
#include "strata/quant/iq4nl_codebook.h"
#include "kfd_prefill_receipt.hpp"
#include "kfd_native_layer_preflight.hpp"
#include "kfd_model_contract.hpp"
#include "kfd_attention_plan.hpp"
#include <array>
#include <map>
#include <set>
#include <vector>
#include "strata/gfx1101/rdna_fast_mmvq_rows.hpp"
#include <cassert>
#include <climits>
#include <initializer_list>
#include <cstdio>
#include <type_traits>

using namespace strata::gfx1101;
// Reproduce the historical dispatch's priority (wide-only IQ fallbacks
// differ from K-quants). IDs 1/2/3/4 represent distinct resolved symbols.
static int legacy_pf(unsigned t,unsigned m,int n,bool base,bool narrow,bool wide,bool xor256) {
 const bool bn128=m>=256 || (n>=16384&&m>=128);
 if(t==21) {
   if(m>=128&&m%128==0&&n>=4096) {if(bn128&&wide)return 3;if(narrow)return 2;}
 } else if(t==18) {
   if(m>=256&&m%128==0&&n>=4096&&(bn128?wide:narrow))return bn128&&wide?3:2;
 } else {
   if(m>=128&&m%128==0&&n>=4096&&(wide||narrow)) {
      if(bn128&&wide)return 3;
      if(narrow)return 2;
      return 3;
   }
   if(t==12&&bn128&&n>=4096&&xor256)return 4;
 }
 return base?1:0;
}
static void test_bound_row_args() {
    constexpr KernelBank<int> bank{1,2,3,4,5,6,7,8,9};
    constexpr KernelBank<int> direct{0,0,0,0,0,16,17,18,19};
    constexpr NativeBlock32Caps caps{true,true,true,true};
    for(uint32_t wire:{2u,3u,8u,12u,13u,14u,18u,20u,21u})
        for(uint32_t m:{1u,8u,16u,32u,64u}) {
            const auto p=bind_row_projection(wire,WeightLayout::Tile16,4096,6656,m,caps,bank,direct,true,0x1000,0x2000,0x5000);
            const auto oracle=row_projection(wire,WeightLayout::Tile16,4096,6656,m,caps);
            assert(p&&oracle);
            const bool use_direct=m==1&&is_block32(oracle->slot);
            assert(p->kernel==(use_direct?direct.get(oracle->slot):bank.get(oracle->slot)));
            assert(p->route==(use_direct?RowRoute::DirectBlock32M1:RowRoute::Baseline));
            assert(p->dispatch.gx==oracle->gx&&p->dispatch.gy==oracle->gy&&p->dispatch.threads==oracle->threads);
            int calls=0;
            const auto emit=[&](const auto& a) {
                ++calls;
                using A=std::decay_t<decltype(a)>;
                assert(a.N==4096&&a.K==6656);
                if constexpr(std::is_same_v<A,GemvTile16Iq3I8Args>) {
                    assert(oracle->family==RowFamily::IQ3I8&&a.W0==0x1000&&a.W1==0&&a.Xq==0x3000&&a.Xs==0x4000&&a.Y0==0x5000&&a.Y1==0);
                }else {
                    assert(a.d_w==0x1000&&a.d_x_f16==0x2000&&a.d_y_f32==0x5000);
                    if constexpr(std::is_same_v<A,GemmWmmaTile16Args>)assert(a.M==int32_t(m)&&oracle->family==RowFamily::Q6Wmma);
                    else if constexpr(std::is_same_v<A,GemmWmmaQ4kArgs>)assert(a.M==int32_t(m)&&a.output_mult==1&&a.softcap==0&&oracle->family==RowFamily::Block32Wmma);
                    else assert(a.output_mult==1&&a.softcap==0&&oracle->family==RowFamily::KQuantF16);
                }
                return true;
            };
            assert(emit_row_arguments(*p,0x1000,0x2000,0x3000,0x4000,0x5000,emit)&&calls==1);
            assert(!emit_row_arguments(*p,0,0x2000,0x3000,0x4000,0x5000,emit)&&calls==1);
            const bool iq=p->dispatch.family==RowFamily::IQ3I8;
            assert(!emit_row_arguments(*p,0x1000,iq?0x2000:0,iq?0:0x3000,0x4000,0x5000,emit)&&calls==1);
        }
    assert(!bind_row_projection(8,WeightLayout::Tile16,4096,6656,1,caps,KernelBank<int>{},direct,true,0x1000,0x2000,0x5000));
    const auto unaligned=bind_row_projection(8,WeightLayout::Tile16,4096,6656,1,caps,bank,direct,true,0x1001,0x2000,0x5000);
    assert(unaligned&&unaligned->route==RowRoute::Baseline&&unaligned->kernel==6);
    assert(!bind_row_projection(8,WeightLayout::RawGguf,4096,6656,1,caps,bank,direct,true,0x1000,0x2000,0x5000));
}
static void test_wmma() {
 unsigned pf_cases=0,verify_cases=0;
 for(unsigned t:{12u,13u,14u,18u,21u}) for(unsigned m:{64u,128u,256u,384u,512u})
 for(int n:{16,256,4080,4096,6656,16368,16384,19968,32768})
 for(int k:{256,1024,2048,6656,19968})
 for(unsigned mask=0;mask<16;mask++){
   bool base=mask&1,narrow=mask&2,wide=mask&4,xor256=mask&8;
   WmmaPrefillBank<int> kernels{base?1:0,narrow?2:0,wide?3:0,xor256?4:0};
   const auto p=prefill_projection(t,WeightLayout::Tile16,InputPrecision::F16,n,k,m,kernels);
   const int want=legacy_pf(t,m,n,base,narrow,wide,xor256);
   assert(bool(p)==bool(want));
   if(p){
      assert(p->kernel==want);
      const bool w=want>=3, iq=t==18||t==21;
      const unsigned tile=want==2||want==3?128:iq?64:32;
      assert(p->gx==static_cast<uint32_t>((n+(w?127:63))/(w?128:64))&&p->gy==(m+tile-1)/tile);
      assert(p->threads==(w?256u:128u)&&p->gz==1&&p->dynamic_lds==0);
      assert(p->abi==(t==12&&want!=2&&want!=3?WmmaAbi::Q4F16:WmmaAbi::F16));
   }
   ++pf_cases;
 }
 constexpr KernelBank<int> kernels{1,2,3,4,5,6};
 for(unsigned t:{12u,13u,14u,18u,21u}) for(unsigned m:{16u,32u})
 for(unsigned sk:{1u,2u,4u}) for(int n:{256,4096,6656,19968}) for(int k:{256,2048,6656,19968}){
   const auto p=verify_projection(t,WeightLayout::Tile16,t==18||t==21?InputPrecision::I8BlockScale:InputPrecision::F16,n,k,m,sk,kernels);
   assert(p && p->kernel==kernels.get(quant_op(t).slot));
   assert(p->gx==(n+63u)/64&&p->gy==m/16&&p->gz==sk&&p->threads==128);
   assert(p->dynamic_lds==(t==18?16384:0));
   assert(p->abi==(t==18?WmmaAbi::IQ3XXSI8:t==21?WmmaAbi::IQ3SI8:t==12?WmmaAbi::Q4F16:WmmaAbi::F16));
   ++verify_cases;
 }
 assert(!prefill_projection(8,WeightLayout::Tile16,InputPrecision::F16,256,256,64,WmmaPrefillBank<int>{1,2,3,4}));
 assert(!prefill_projection(18,WeightLayout::RawGguf,InputPrecision::F16,256,256,64,WmmaPrefillBank<int>{1,2,3,4}));
 assert(!prefill_projection(18,WeightLayout::Tile16,InputPrecision::I8BlockScale,256,256,64,WmmaPrefillBank<int>{1,2,3,4}));
 assert(!prefill_projection(18,WeightLayout::Tile16,InputPrecision::F16,256,256,65,WmmaPrefillBank<int>{1,2,3,4}));
 assert(!verify_projection(18,WeightLayout::Tile16,InputPrecision::F16,256,256,16,1,kernels));
 assert(!verify_projection(8,WeightLayout::Tile16,InputPrecision::F16,256,256,16,1,kernels));
 assert(!verify_projection(12,WeightLayout::Tile16,InputPrecision::F16,256,256,16,3,kernels));
 assert(!verify_projection(12,WeightLayout::Tile16,InputPrecision::F16,1<<28,256,32,4,kernels));
 assert(!verify_projection(12,WeightLayout::Tile16,InputPrecision::F16,256,256,16,1,KernelBank<int>{}));
 std::printf("WMMA prefill %u legacy route comparisons, verify %u ABI/grid comparisons\n",pf_cases,verify_cases);
}

static void test_wmma_wire_args() {
 constexpr KernelBank<int> kernels{1,2,3,4,5,6};
 for(unsigned wire:{12u,13u,14u,18u,21u}) {
   const bool iq=wire==18||wire==21;
   const auto p=verify_projection(wire,WeightLayout::Tile16,iq?InputPrecision::I8BlockScale:InputPrecision::F16,4096,2048,32,4,kernels);
   assert(p);
   int calls=0;
   auto emit=[&]<class Args>(const Args& a) {
      ++calls;
      assert(a.d_w==100 && a.M==32 && a.N==4096 && a.K==2048);
      if constexpr(std::is_same_v<Args,WmmaIq3xxsI8Args>) {
          assert(wire==18 && a.d_grid==0 && a.d_xq8==300 && a.d_xscale==400 && a.d_y==500);
      } else if constexpr(std::is_same_v<Args,WmmaIq3sI8Args>) {
          assert(wire==21 && a.d_xq8==300 && a.d_xscale==400 && a.d_y==500);
      } else if constexpr(std::is_same_v<Args,GemmWmmaQ4kArgs>) {
          assert(wire==12 && a.output_mult==1.f && a.softcap==0.f && a.d_x_f16==200 && a.d_y_f32==500);
      } else {
          assert((wire==13||wire==14) && a.d_x_f16==200 && a.d_y_f32==500);
      }
      return true;
   };
   assert(emit_wmma_arguments(*p,100,200,300,400,500,emit) && calls==1);
   assert(!emit_wmma_arguments(*p,0,200,300,400,500,emit) && calls==1);
   assert(!emit_wmma_arguments(*p,100,iq?200:0,iq?0:300,400,500,emit) && calls==1);
   assert(!emit_wmma_arguments(*p,100,200,300,400,0,emit) && calls==1);
 }
}
static void test_rdna_cu_tail() {
    constexpr WmmaPrefillBank<int> b{1,2,3,4};
    const auto old=prefill_projection(12,WeightLayout::Tile16,InputPrecision::F16,16384,2048,128,b);
    assert(old && old->kernel==3);
    const auto a=tune_prefill_cu_tail(*old,b,60,true,true);
    assert(a.kernel==2 && a.threads==128 && a.gx==256 && a.gy==1);
    // One-wave-per-CU model shows 24 -> 20 wave work, never a speed claim.
    assert(cu_tail_wave_work(*old,60)==24 && cu_tail_wave_work(a,60)==20);
    assert(tune_prefill_cu_tail(*old,b,0,true,true).kernel==3);
    assert(tune_prefill_cu_tail(*old,b,60,false,true).kernel==3);
    assert(tune_prefill_cu_tail(*old,b,60,true,false).kernel==3);
    for(int n=256;n<=32768;n+=256)for(unsigned m:{64u,128u,256u,384u,512u}){
        const auto base=prefill_projection(21,WeightLayout::Tile16,InputPrecision::F16,n,2048,m,b);
        assert(base);
        auto p=tune_prefill_cu_tail(*base,b,60,true,true);
        assert(cu_tail_wave_work(p,60)<=cu_tail_wave_work(*base,60)&&p.gy==base->gy&&p.abi==base->abi);
        if(p.kernel!=base->kernel)assert(p.kernel==2||p.kernel==3);
    }
}
static void test_external_mmvq_rows() {
    for(int type=0;type<32;type++) for(int cols=1;cols<=16;cols++) {
        const bool expected=(type==8 && cols>=2 && cols<=4)||
            ((type==2||type==6||type==20||type==23) && cols>=2 && cols<=3);
        assert(rdna_fast_trial_rows1(true,true,type,cols)==expected);
        assert(!rdna_fast_trial_rows1(false,true,type,cols));
        assert(!rdna_fast_trial_rows1(true,false,type,cols));
    }
}
static void test_completed_projection_receipt() {
 using Receipt=strata::kfd::PrefillSelectionReceipt;
 Receipt r;
 r.record(0x1000,16,32,true); r.record(0x1000,64,96,true);
 r.record(0x2000,16,32,false);
 assert(r.count().eligible==0); // construction proves no execution
 r.complete(0x1000,48,{}); // KV prefix excludes final projection
 const Receipt::Range omitted[]{ {16,32} };
 r.complete(0x1000,128,omitted); // actual omitted packet span
 r.complete(0x1000,128,omitted); // repeated replay uses same shape
 r.complete(0x2000,32,{}); // baseline route
 assert(r.valid() && r.count().selected==3 && r.count().eligible==4);
 const Receipt::Range partial[]{ {24,40} };
 r.complete(0x1000,128,partial);
 assert(!r.valid() && r.count().eligible==4);
 Receipt cut;
 cut.record(0x1000,16,32,true); cut.complete(0x1000,24,{});
 assert(!cut.valid());
}

static void test_q8_native_projection() {
    constexpr uint64_t dims[]{6656,4096};
    assert(!repack_for_row(8,dims,4096,6656));
    assert(repack_for_row(8,dims,4096,6656,true));
    assert(!repack_for_row(8,dims,6656,4096,true));
    for(uint32_t m:{1u,8u,16u,32u,64u}) {
        auto row=row_projection(8,WeightLayout::Tile16,4096,6656,m,true);
        assert(row&&row->slot==KernelSlot::Q8&&row->family==RowFamily::Q8Wmma);
        assert(row->gx==64&&row->gy==(m<=16?1u:(m+31)/32)&&row->threads==128);
    }
    constexpr KernelBank<int> bank{1,2,3,4,5,6};
    constexpr WmmaPrefillBank<int> pf{6,0,0,0};
    for(uint32_t m:{16u,32u})for(uint32_t sk:{1u,2u,4u}) {
        auto v=verify_projection(8,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,bank,true);
        assert(v&&v->kernel==6&&v->abi==WmmaAbi::Q8F16&&v->gx==64&&v->gy==1&&v->gz==sk);
        assert(!verify_projection(8,WeightLayout::Tile16,InputPrecision::I8BlockScale,4096,6656,m,sk,bank,true));
        assert(!verify_projection(8,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,bank));
    }
    for(uint32_t m:{64u,128u,256u,384u,512u}) {
        auto p=prefill_projection(8,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,pf,true);
        assert(p&&p->kernel==6&&p->abi==WmmaAbi::Q8F16&&p->gx==64&&p->gy==m/32);
        bool scaled=false;
        assert(emit_wmma_arguments(*p,0x1000,0x2000,0,0,0x3000,[&](const auto& a){
            if constexpr(std::is_same_v<std::decay_t<decltype(a)>,GemmWmmaQ4kArgs>) {
                scaled=a.d_w==0x1000&&a.d_x_f16==0x2000&&a.d_y_f32==0x3000&&
                    a.M==int32_t(m)&&a.N==4096&&a.K==6656&&a.output_mult==1.f&&a.softcap==0.f;
            }
            return scaled;
        }));
        assert(scaled);
    }
    assert(!prefill_projection(8,WeightLayout::Tile16,InputPrecision::F16,4096,6656,64,WmmaPrefillBank<int>{},true));
    assert(!row_projection(8,WeightLayout::RawGguf,4096,6656,1,true));
    assert(!row_projection(8,WeightLayout::Tile16,4096,6657,1,true));
    assert(!row_projection(8,WeightLayout::Tile16,4095,6656,1,true));
}
static void test_q4_0_native_projection() {
    constexpr uint64_t dims[]{6656,4096};
    constexpr NativeBlock32Caps q4_only{false,true},q8_only{true,false},both{true,true};
    assert(!repack_for_row(2,dims,4096,6656));
    assert(!repack_for_row(2,dims,4096,6656,q8_only));
    assert(repack_for_row(2,dims,4096,6656,q4_only));
    assert(!repack_for_row(8,dims,4096,6656,q4_only));
    assert(repack_for_row(8,dims,4096,6656,both));
    assert(!repack_for_row(2,dims,6656,4096,both));
    for(uint32_t m:{1u,8u,16u,32u,64u}){
      auto p=row_projection(2,WeightLayout::Tile16,4096,6656,m,q4_only);
      assert(p&&p->slot==KernelSlot::Q4_0&&p->family==RowFamily::Block32Wmma);
      assert(p->gx==64&&p->gy==(m<=16?1u:(m+31u)/32u)&&p->threads==128);
      assert(!row_projection(2,WeightLayout::RawGguf,4096,6656,m,both));
    }
    constexpr KernelBank<int> b{1,2,3,4,5,6,7},missing{1,2,3,4,5,6};
    constexpr WmmaPrefillBank<int> pf{7,0,0,0};
    for(uint32_t m:{16u,32u})for(uint32_t sk:{1u,2u,4u}){
      auto p=verify_projection(2,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,b,both);
      assert(p&&p->kernel==7&&p->abi==WmmaAbi::Block32F16&&p->gx==64&&p->gy==1&&p->gz==sk);
      assert(!verify_projection(2,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,missing,both));
      assert(!verify_projection(2,WeightLayout::Tile16,InputPrecision::I8BlockScale,4096,6656,m,sk,b,both));
    }
    for(uint32_t m:{64u,128u,256u,384u,512u}){
      auto p=prefill_projection(2,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,pf,q4_only);
      assert(p&&p->kernel==7&&p->gy==m/32&&p->abi==WmmaAbi::Block32F16);
    }
    assert(!row_projection(2,WeightLayout::Tile16,4095,6656,1,both));
    assert(!row_projection(2,WeightLayout::Tile16,4096,6657,1,both));
}
static void test_all_layer_projection_preflight() {
    using namespace strata::kfd;
    struct View {uint32_t ggml_type;std::vector<uint64_t> dims;uint64_t byte_size;const uint8_t* host_ptr;};
    uint8_t payload=0;
    constexpr int H=1024,Q=512,KV=256,I=2048,D=128;
    constexpr auto specs=native_layer_role_specs(H,Q,KV,I,D);
    std::map<std::string,View> map;
    for(uint32_t l=0;l<3;++l)for(const auto& r:specs){
        const std::string key="blk."+std::to_string(l)+"."+r.suffix;
        if(r.k)map.emplace(key,View{12,{uint64_t(r.k),uint64_t(r.n)},
            ffn_quant::matrix_bytes(12,r.n,r.k),&payload});
        else map.emplace(key,View{0,{uint64_t(r.n)},uint64_t(r.n)*4,&payload});
    }
    auto lookup=[&](const std::string& n)->const View*{
        auto it=map.find(n);return it==map.end()?nullptr:&it->second;
    };
    std::string error;
    auto bind=[&](NativeBlock32Caps caps){return bind_native_layer_views<View>(3,specs,caps,lookup,error);};
    // Raw norm/embedding interpretation is independent. The first target
    // matrix would be sent as raw GGUF even though this codec has a Tile16
    // reader. Refuse that edge, not the quantization or source file.
    assert(!bind_native_layer_views<View>(3,specs,{},lookup,error,WeightLayout::RawGguf));
    assert(error.find("blk.0.attn_q.weight")!=std::string::npos && error.find("raw GGUF")!=std::string::npos);
    const auto ok=bind({});
    assert(ok&&ok->size()==3&&error.empty()&&(*ok)[2][kLayerFfnDown]==lookup("blk.2.ffn_down.weight"));
    auto& last=map.at("blk.2.ffn_down.weight");
    const View saved=last;
    last.dims={H,I};assert(!bind({})&&error.find("blk.2.ffn_down.weight")!=std::string::npos);
    last=saved;last.byte_size--;assert(!bind({}));
    last=saved;last.ggml_type=2;last.byte_size=ffn_quant::matrix_bytes(2,H,I);
    assert(!bind(NativeBlock32Caps{true,false}));
    assert(bind(NativeBlock32Caps{false,true}));
    last=saved;last.host_ptr=nullptr;assert(!bind({}));last=saved;
    auto& norm=map.at("blk.2.attn_k_norm.weight");
    const View norm_saved=norm;norm.ggml_type=1;assert(!bind({}));
    norm=norm_saved;norm.dims={D,1};assert(bind({}));
    norm.dims={D,2};norm.byte_size=uint64_t(D)*8;assert(!bind({}));
    norm=norm_saved;map.erase("blk.2.post_ffw_norm.weight");assert(!bind({}));
}
static void test_block32_direct_m1_selection() {
    constexpr NativeBlock32Caps caps{true,true};
    for(uint32_t qt:{2u,8u,12u,13u,14u,18u,21u})for(uint32_t m:{1u,8u,16u,32u,64u}){
        const auto plan=row_projection(qt,WeightLayout::Tile16,4096,6656,m,caps);
        assert(plan);
        const bool optional=qt==2||qt==8;
        assert(select_block32_direct_m1(*plan,m,true,1,2,0x1000,0x2000,0x3000)==
            (optional&&m==1?2:1));
        assert(select_block32_direct_m1(*plan,m,false,1,2,0x1000,0x2000,0x3000)==1);
        assert(select_block32_direct_m1(*plan,m,true,1,0,0x1000,0x2000,0x3000)==1);
        assert(select_block32_direct_m1(*plan,m,true,0,2,0x1000,0x2000,0x3000)==0);
        assert(select_block32_direct_m1(*plan,m,true,1,2,0x1004,0x2000,0x3000)==1);
        assert(select_block32_direct_m1(*plan,m,true,1,2,0x1000,0x2002,0x3000)==1);
        assert(select_block32_direct_m1(*plan,m,true,1,2,0x1000,0x2000,0x3001)==1);
    }
}
static void test_extended_block32_native_projection() {
    using namespace strata::kfd;
    constexpr uint64_t dims[]{6656,4096};
    constexpr NativeBlock32Caps iq_only{false,false,true,false},q41_only{false,false,false,true},
        both{true,true,true,true};
    constexpr KernelBank<int> full{1,2,3,4,5,6,7,8,9};
    constexpr KernelBank<int> old{1,2,3,4,5,6,7};
    constexpr WmmaPrefillBank<int> pf{9,0,0,0};
    static_assert(Tile16IQ4NL::raw_block_bytes==18&&Tile16IQ4NL::supertile_bytes==2304);
    static_assert(Tile16Q4_1::raw_block_bytes==20&&Tile16Q4_1::scale_plane_bytes==64&&
         Tile16Q4_1::supertile_bytes==2560&&Tile16Q4_1::codes_per_row_bytes==16);
    static_assert(ffn_quant::format(ffn_quant::kGgmlIq4Nl).bytes==144);
    static_assert(ffn_quant::format(ffn_quant::kGgmlQ4_1).bytes==160);
    constexpr int8_t iq[]={STRATA_IQ4NL_CODEBOOK_VALUES};
    static_assert(sizeof(iq)==16&&iq[0]==-127&&iq[7]==-10&&iq[8]==1&&iq[15]==113);
    // Independent CPU emulation of the RDNA3 three-v_perm byte lookup:
    // v_perm(a,b,sel) selects byte 0..3 from b and 4..7 from a.
    const auto perm=[](uint32_t a,uint32_t b,uint32_t sel){
        uint32_t out=0;
        for(uint32_t j=0;j<4;++j){
            auto c=(sel>>(8*j))&255u;
            assert(c<8);
            auto word=c<4?b:a;out|=((word>>(8*(c&3u)))&255u)<<(8*j);
        }
        return out;
    };
    uint32_t words[4]{};
    for(uint32_t i=0;i<16;++i)words[i/4]|=uint32_t(uint8_t(iq[i]))<<(8*(i%4));
    for(uint32_t v=0;v<65536u;++v){
        uint32_t bytes=0;
        for(uint32_t i=0;i<4;++i)bytes|=((v>>(4*i))&15u)<<(8*i);
        const uint32_t low=perm(words[1],words[0],bytes&0x07070707u);
        const uint32_t high=perm(words[3],words[2],bytes&0x07070707u);
        const auto codes=perm(high,low,0x03020100u|((bytes&0x08080808u)>>1));
        for(uint32_t i=0;i<4;++i)
            assert(static_cast<int8_t>(codes>>(8*i))==iq[(v>>(4*i))&15u]);
    }
    for(uint32_t wire:{3u,20u}){
        assert(!repack_for_row(wire,dims,4096,6656));
        assert(repack_for_row(wire,dims,4096,6656,both));
        const auto wrong=wire==3u?iq_only:q41_only;
        assert(!repack_for_row(wire,dims,4096,6656,wrong));
        assert(!repack_for_row(wire,dims,6656,4096,both));
        for(uint32_t m:{1u,8u,16u,32u,64u}){
            auto p=row_projection(wire,WeightLayout::Tile16,4096,6656,m,both);
            assert(p&&p->family==RowFamily::Block32Wmma&&p->gx==64&&p->threads==128&&
                p->gy==(m<=16?1u:(m+31)/32));
            assert(!row_projection(wire,WeightLayout::RawGguf,4096,6656,m,both));
        }
        for(uint32_t m:{16u,32u})for(uint32_t sk:{1u,2u,4u}){
            auto v=verify_projection(wire,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,full,both);
            assert(v&&v->kernel==(wire==3u?9:8)&&v->abi==WmmaAbi::Block32F16&&v->gy==1&&v->gz==sk);
            assert(!verify_projection(wire,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,sk,old,both));
            assert(!verify_projection(wire,WeightLayout::Tile16,InputPrecision::I8BlockScale,4096,6656,m,sk,full,both));
        }
        for(uint32_t m:{64u,128u,256u,384u,512u}){
            auto p=prefill_projection(wire,WeightLayout::Tile16,InputPrecision::F16,4096,6656,m,pf,both);
            assert(p&&p->abi==WmmaAbi::Block32F16&&p->gy==m/32);
        }
    }
}
static void test_block32_gu_plan() {
    using namespace strata::kfd;
    constexpr NativeBlock32Caps caps{true,true,true,true};
    constexpr Block32GuKernels<int> ks{1,2,3};
    constexpr PackedEpilogueView x{0x100000,16ull<<20},out{0x2000000,32ull<<20};
    for(uint32_t qt:{2u,3u,8u,20u})for(uint32_t m:{1u,8u,16u,32u,64u,128u,256u,384u,512u}){
        auto p=block32_gu_plan(true,caps,qt,qt,m,19968,6656,true,false,ks,x,out,0x1000,0x2000);
        assert(p&&p->kernel==(m<=16?1:2)&&p->gx==(19968+63)/64&&
            p->gy==(m<=16?1u:(m+31)/32)&&p->out==out.va);
        assert(!block32_gu_plan(false,caps,qt,qt,m,19968,6656,true,false,ks,x,out,0x1000,0x2000));
        assert(!block32_gu_plan(true,caps,qt,qt,m,19968,6656,false,false,ks,x,out,0x1000,0x2000));
        assert(!block32_gu_plan(true,caps,qt,qt,m,19968,6656,true,false,ks,x,x,0x1000,0x2000));
    }
    auto direct=block32_gu_plan(true,caps,2,2,1,19968,6656,true,true,ks,x,out,0x1000,0x2000);
    assert(direct&&direct->kernel==3&&direct->gy==1);
    assert(!block32_gu_plan(true,caps,2,2,1,19968,6656,true,true,Block32GuKernels<int>{1,2,0},x,out,0x1000,0x2000));
    assert(!block32_gu_plan(true,caps,2,8,1,19968,6656,true,false,ks,x,out,0x1000,0x2000));
    assert(!block32_gu_plan(true,NativeBlock32Caps{},2,2,1,19968,6656,true,false,ks,x,out,0x1000,0x2000));
    assert(!block32_gu_plan(true,caps,20,20,17,19968,6656,true,false,ks,x,out,0x1000,0x2000));
    assert(!block32_gu_plan(true,caps,3,3,1,19967,6656,true,false,ks,x,out,0x1000,0x2000));
    assert(!block32_gu_plan(true,caps,3,3,1,19968,6656,true,false,ks,{x.va,1},out,0x1000,0x2000));
    assert(!block32_gu_plan(true,caps,3,3,1,19968,6656,true,false,ks,x,{out.va,1},0x1000,0x2000));
}
static void test_native_wire_admission_and_cpu_reference() {
 using namespace strata::glimmer;
 for (const auto [type, bytes] : {std::pair{3u,20u},{6u,22u},{7u,24u},{20u,18u}}) {
   loader::TensorExtent ext;
   const uint64_t dims[]{64,3};
   assert(loader::compute_tensor_extent(type,dims,ext));
   assert(ext.byte_size==6*bytes && ext.qk==32 && ext.block_bytes==bytes);
   std::array<uint8_t,48> payload{};
   // Two blocks, finite FP16 scale 1, minimum 0.5 for affine.
   for (size_t b=0;b<2;++b) {
     payload[b*bytes+1]=0x3c;
     if(type==3 || type==7)payload[b*bytes+3]=0x38;
     for(size_t j=0;j<16;++j)payload[b*bytes+bytes-16+j]=(j<<4)|(15-j);
   }
   std::array<float,64> out{};
   assert(quant::dequantize_row(static_cast<mckp::GgmlType>(type),payload.data(),2*bytes,out.data(),64));
   for(int i=0;i<16;++i)for(int b=0;b<2;++b) {
     const float lo=type==3?15-i+0.5f:type==6?15-i-16:type==7?15-i+0.5f:float(strata::kvalues_iq4nl[15-i]);
     const float hi=type==3?i+0.5f:type==6?i-16:type==7?i+0.5f:float(strata::kvalues_iq4nl[i]);
     assert(out[32*b+i]==lo && out[32*b+16+i]==hi);
   }
   assert(!quant::dequantize_row(static_cast<mckp::GgmlType>(type),payload.data(),2*bytes-1,out.data(),64));
 }
 const auto l=classify_glimmer_tensor("blk.107.ffn_up.weight");
 assert(l.layer_idx==107 && l.role==GlimmerTensorRole::kFfnUp);
 assert(classify_glimmer_tensor("blk.2147483648.ffn_up.weight").layer_idx==-1);
}
static void test_embedding_wire_routes() {
 using namespace strata::kfd;
 // New representation is admitted only with the installed matching ABI.
 for(uint32_t wire:{12u,21u,14u,8u,30u}) {
   auto f=native_embedding_format(wire,6656);
   assert(f && f->symbol && f->row_bytes>0);
   assert(f->row_bytes==(wire==12?3744u:wire==21?2860u:wire==14?5460u:wire==8?7072u:13312u));
   struct Descriptor {uint64_t entry_va;bool wave32;uint32_t private_segment_fixed_size,kernarg_size;};
   Descriptor k{0x1000,true,0,wire==21?304u:296u};
   assert(native_embedding_kernel_compatible(*f,&k));
   k.kernarg_size=8;
   assert(!native_embedding_kernel_compatible(*f,&k));
   k.kernarg_size=512;
   assert(!native_embedding_kernel_compatible(*f,&k));
   for(bool norm:{false,true}) {
     bool called=false;
     assert(with_native_embedding_args(*f,100,200,300,16,6656,norm,1e-5f,[&](const auto& args){
       called=true;
       assert(args.weight==100&&args.tokens==200&&args.out==300&&args.h==6656&&args.normalize==norm&&args.eps==1e-5f);
       if constexpr(requires{args.m;})assert(args.m==16);
       if constexpr(requires{args.single_tok;})assert(args.single_tok==0&&args.pad==0);
       assert(sizeof(args)==(wire==21?48u:40u));
       return true;
     }));
     assert(called);
   }
 }
 assert(!native_embedding_format(14,257));
 assert(!native_embedding_format(8,33));
 assert(!native_embedding_format(30,0));
 assert(!native_embedding_format(3,6656));
}
static void test_hip_runtime_physical_map() {
 using namespace strata::glimmer;
 const std::string path=(std::filesystem::temp_directory_path()/("strata-r17-map-"+std::to_string(::getpid())+".gguf")).string();
 auto write=[&](const auto& bytes) {std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());};
 loader::SyntheticGgufBuilder b;
 b.add_kv_u32("general.alignment",32);
 b.add_tensor("q4_1",static_cast<mckp::GgmlType>(3),{32,2},std::vector<uint8_t>(40,17));
 b.add_tensor("iq4_nl",static_cast<mckp::GgmlType>(20),{32,2},std::vector<uint8_t>(36,111));
 b.add_tensor("q2_0",static_cast<mckp::GgmlType>(42),{64,3},std::vector<uint8_t>(54,42));
 b.add_kv_string("general.name","one");
 write(b.build());
 e2e::GgufParsedFile f;std::string err;
 assert(f.open(path,err));
 assert(f.tensors.at("q4_1").n_bytes==40);
 assert(f.tensors.at("iq4_nl").n_bytes==36);
 assert(f.tensor_host_ptr(f.tensors.at("iq4_nl"))[35]==111);
 assert(f.tensors.at("q2_0").n_bytes==54);
 assert(f.tensor_host_ptr(f.tensors.at("q2_0"))[53]==42);
 uint64_t q2_size=0;
 assert(e2e::GgufParsedFile::tensor_nbytes_checked(42,192,64,q2_size)&&q2_size==54);
 assert(!e2e::GgufParsedFile::tensor_nbytes_checked(42,64,32,q2_size));
 loader::SyntheticGgufBuilder fresh;
 fresh.add_tensor("tiny",mckp::GgmlType::kF32,{1},std::vector<uint8_t>(4));
 // Replace directory while the previous mmap still exists: close releases
 // the old mapping before opening the new one, clearing all metadata.
 const std::string replacement=path+".new";
 {std::ofstream o(replacement,std::ios::binary);const auto bytes=fresh.build();o.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());}
 assert(::rename(replacement.c_str(),path.c_str())==0);
 assert(f.open(path,err));
 assert(!f.kv_str.contains("general.name"));
 assert(f.tensors.size()==1);
 loader::SyntheticGgufBuilder malformed;
 malformed.add_tensor("bad",static_cast<mckp::GgmlType>(3),{16,2},std::vector<uint8_t>(40));
 f.close();write(malformed.build());
 assert(!f.open(path,err));
 assert(f.mmap_base==nullptr&&f.tensors.empty()&&f.file_size==0);
 std::filesystem::remove(path);
}
static void test_runtime_upload_ranges() {
 using namespace strata::glimmer::e2e;
 for(uint32_t q:{3u,6u,7u,20u,43u,145u})
   assert(!legacy_hip_projection_wire(q)&&!legacy_hip_head_wire(q));
 for(uint32_t q:{8u,12u,18u,21u,13u,14u,42u,10u,16u,17u,22u,19u,29u,23u,11u})
   assert(legacy_hip_projection_wire(q));
 std::unordered_map<std::string,GgufTensorEntry> tensors;
 for(unsigned i=0;i<4;++i){
   const std::string name="w"+std::to_string(i);
   GgufTensorEntry t{};t.name=name;t.offset=i*256;t.n_bytes=256;
   tensors.emplace(name,std::move(t));
 }
 auto p=plan_runtime_upload(tensors,true,[](const auto& t){return t.name!="w2";});
 assert(p && p->bytes==768 && p->entries.size()==3 && p->copies.size()==2);
 assert(p->copies[0].source==0 && p->copies[0].destination==0 && p->copies[0].bytes==512);
 assert(p->copies[1].source==768 && p->copies[1].destination==512 && p->copies[1].bytes==256);
 auto legacy=plan_runtime_upload(tensors,false,[](const auto&){return true;});
 assert(legacy && legacy->copies.size()==4 && legacy->bytes==1024);
 // Representative contiguous 52-layer Glimmer-shaped raw geometry:
 // no model weights are allocated and every source payload is a multiple
 // of the actual 256-byte GPU slab alignment.
 const auto specs=strata::kfd::native_layer_role_specs(6656,4096,256,19968,128);
 std::unordered_map<std::string,GgufTensorEntry> target;
 uint64_t offset=0;
 for(unsigned l=0;l<52;++l)for(const auto& r:specs){
   GgufTensorEntry t{};t.name="blk."+std::to_string(l)+"."+r.suffix;t.offset=offset;
   t.n_bytes=r.k?strata::kfd::ffn_quant::matrix_bytes(21,r.n,r.k):uint64_t(r.n)*4;
   assert(t.n_bytes&&!(t.n_bytes%256));
   offset+=t.n_bytes;target.emplace(t.name,std::move(t));
 }
 const auto c=plan_runtime_upload(target,true,[](const auto&){return true;});
 const auto u=plan_runtime_upload(target,false,[](const auto&){return true;});
 assert(c&&u&&c->copies.size()==1&&u->copies.size()==728&&c->bytes==u->bytes&&c->bytes==offset);
 std::cout<<"[PASS] contiguous raw upload plan: 728 -> 1 copies, unchanged "<<offset<<" bytes (host fixture only)\n";
 tensors.at("w2").n_bytes=UINT64_MAX;
 assert(!plan_runtime_upload(tensors,true,[](const auto&){return true;}));
}
static void test_live_verify_resources() {
 using namespace strata::kfd;
 for(bool spec:{false,true})for(bool bench:{false,true})for(bool staged:{false,true})
 for(bool cold:{false,true})for(bool tree32:{false,true})for(bool pair:{false,true}) {
   auto old=plan_live_verify_resources(false,spec,bench,staged,cold,tree32,pair,true);
   assert(old.build_verify && old.capture_taps && old.split_k && old.pre_bytes==1048576 && old.post_bytes==262144);
   auto p=plan_live_verify_resources(true,spec,bench,staged,cold,tree32,pair,true);
   const bool need=spec||bench||staged;
   assert(p.build_verify==need && p.capture_taps==spec);
   assert(p.split_k==(need&&!tree32&&pair));
   assert(p.pre_bytes==(need?1048576u:0u));
   assert(p.post_bytes==(need?262144u:cold?9728u:0u));
   assert(p.repack_bytes==(need?262144u:4096u));
   auto skip=plan_live_verify_resources(true,spec,bench,staged,cold,tree32,pair,false);
   assert(skip.repack_bytes==(need?262144u:0u));
   assert(scalar_only_scratch(true,false,p)==!need);
   assert(!scalar_only_scratch(true,true,p));
   assert(!scalar_only_scratch(false,false,p));
 }
 struct Descriptor{uint64_t entry_va;bool wave32;uint32_t private_segment_fixed_size,kernarg_size;};
 Descriptor d{0x1000,true,0,24};
 assert(native_repacker_compatible(&d,24));
 // Last explicit i32 may end at byte 52; full implicit records start at
 // offset 56, while descriptors for explicit-only operators may end at 52.
 d.kernarg_size=312;assert(native_repacker_compatible(&d,52));
 d.kernarg_size=313;assert(!native_repacker_compatible(&d,52));
 d.kernarg_size=52;assert(native_repacker_compatible(&d,52));
 d.kernarg_size=51;assert(!native_repacker_compatible(&d,52));
 d.kernarg_size=16;assert(!native_repacker_compatible(&d,24));
 d.kernarg_size=280;assert(native_repacker_compatible(&d,24));
 d.private_segment_fixed_size=1;assert(!native_repacker_compatible(&d,24));
 const auto a=prefill_scratch_rows(16,16,true,true,false);
 const auto b=prefill_scratch_rows(1,1,true,true,false);
 const auto la=layer_scratch_layout(a,4096,256,6656,ffn_scratch_bytes(a.activation,19968,false),0);
 const auto lb=layer_scratch_layout(b,4096,256,6656,ffn_scratch_bytes(b.activation,19968,false),0,1);
 assert(a.activation==16&&b.activation==1&&b.projection==4&&la.total>lb.total);
 assert(lb.partial>=2u*4096*4&&lb.required>=lb.proj+b.projection*6656*4);
 std::cout<<"[PASS] scalar-only layer scratch "<<la.total<<" -> "<<lb.total<<" bytes (host plan)\n";
}
static void test_generic_kv_and_head_bounds() {
 using namespace strata::kfd;
 assert(head_screen_layout(0,16,8).bytes==0);
 assert(head_screen_layout(INT32_MAX,INT32_MAX,INT32_MAX).bytes==0);
 assert(bounded_fp16_rows(UINT64_MAX,4096)==4096);
 assert(plan_window_kv(UINT32_MAX,2048,128).capacity==0);
 assert(prompt_kv_capacity_for_tile(INT32_MAX-1,INT32_MAX,16)==0);
 using namespace kv2bit;
 assert(fits_live_kv_budget(10ull<<30,15ull<<30,512ull<<20,3ull<<30));
 assert(!fits_live_kv_budget(13ull<<30,15ull<<30,512ull<<20,3ull<<30));
 assert(!fits_live_kv_budget(4096,12287,1,1));
 assert(fits_live_kv_budget(4096,12288,1,1));
 assert(!init_global_kv_2bit_layout(UINT64_MAX-255,8192).slab_bytes);
 assert(!init_global_kv_rotg4_layout(0x1001,8192).slab_bytes);
 assert(init_global_kv_2bit_layout(0x1000,8192).slab_bytes==GlobalKvPool2BitLayout::bytes_for(8192));
}
#include "../../glimmer/hip/glimmer_df2_topk.hpp"
static void test_df2_dynamic_topk_geometry() {
 using namespace strata::kfd;
 for(uint32_t width:{16u,1024u,49152u,202048u,262080u,262144u,262160u,524288u,2097152u}) {
   const auto p=draft_dynamic_topk_plan(width,false);
   assert(p&&p->dynamic==(width>262144||width<64||width==262080));
   auto q=draft_dynamic_topk_plan(width,true);
   assert(q&&q->dynamic&&q->parts>0&&q->chunk<=4096&&q->chunk%16==0);
   uint64_t covered=0;
   for(uint32_t part=0;part<q->parts;++part){
     auto [beg,end]=draft_dynamic_topk_range(width,*q,part);
     assert(beg==covered&&end>beg&&end-beg<=4096);
     covered=end;
   }
   assert(covered==width);
   assert(q->merge_lds_bytes==q->parts*sizeof(uint32_t));
   // Sorted per-part top16 then merge heads vs a complete vocabulary oracle.
   // High-ID winner, ties, NaNs, +/- infinity, and entirely empty tails.
   using strata::glimmer::draft_topk::Candidate;
   using strata::glimmer::draft_topk::better;
   std::vector<Candidate> all;
   all.reserve(width);
   std::vector<std::vector<Candidate>> runs(q->parts);
   for(uint32_t part=0;part<q->parts;++part) {
     auto [beg,end]=draft_dynamic_topk_range(width,*q,part);
     auto& run=runs[part];
     for(uint32_t i=beg;i<end;++i) {
       float v=i==width-1?INFINITY:(i%97==0?NAN:i%103==0?-INFINITY:float(i%31));
       if(std::isnan(v)||v==-INFINITY)continue;
       const Candidate c{v,static_cast<int32_t>(i)};
       all.push_back(c);run.push_back(c);
     }
     std::partial_sort(run.begin(),run.begin()+std::min<size_t>(16,run.size()),run.end(),better);
     run.resize(std::min<size_t>(16,run.size()));
   }
   std::partial_sort(all.begin(),all.begin()+std::min<size_t>(16,all.size()),all.end(),better);
   std::vector<size_t> cursors(q->parts);
   for(size_t k=0;k<std::min<size_t>(16,all.size());++k) {
     Candidate best{-INFINITY,-1};size_t owner=0;
     for(size_t p=0;p<runs.size();++p)
       if(cursors[p]<runs[p].size()&&better(runs[p][cursors[p]],best)) {
          best=runs[p][cursors[p]];owner=p;
       }
     assert(best.index==all[k].index&&best.value==all[k].value);
     ++cursors[owner];
   }

 }
 assert(!draft_dynamic_topk_plan(0,false));
 assert(!draft_dynamic_topk_plan(31,false));
 for(bool c:{false,true})for(bool o:{false,true})for(bool d:{false,true}) {
   Df2TransientPlan p(16,6656,19968,c,o,d);
   assert(p.proj_bytes>=p.dyn_part&&p.proj_bytes>=p.proj);
   assert(p.phase_bytes>=p.attention_phase&&p.phase_bytes>=p.ffn);
   assert(p.phase_bytes+p.proj_bytes < 4ull*16*1664*4+4ull*16*6656*4+p.attention_phase+p.ffn);
 }
 assert(!Df2DraftWorkspace::after_verify(UINT64_MAX-1,2*Df2DraftWorkspace::verify_bytes).base);
 assert((!Df2DraftWorkspace{0,65536,0}.take(4096)));
 assert((!Df2DraftWorkspace{4096,0,1}.take(4096)));
 for(auto qt:{0u,1u,8u,12u}) {
   const auto wire=df2_bf16_wire(qt);
   assert(wire&&wire->expanded(wire->input_bytes*100)==wire->output_bytes()*100);
   if(wire->input_bytes>1)assert(!wire->expanded(wire->input_bytes-1));
 }
 assert(!df2_bf16_wire(14));

}

static void test_terminal_lm_plan() {
 using namespace strata::kfd;
 for (const int tile:{8,16,32,64,128,256,384,512}) for (int live=1;live<=tile;++live) {
    const bool short_tile=tile<=16;
    const auto compact=terminal_prefill_lm(tile,live,true,true);
    assert(compact.rows==1 && compact.input_first==live-1 && compact.result_row==0);
    const auto ordinary=terminal_prefill_lm(tile,live,false,false);
    assert(ordinary.rows==(short_tile?tile:1));
    assert(ordinary.input_first==(short_tile?0:tile-1));
    assert(ordinary.result_row==(short_tile?live-1:0));
 }
 // A non-terminal 8-row checkpoint tile must use its OWN 8-row KV prefix,
 // not the next wider 16-row IB (which would write eight future KV rows).
 const auto stream=[](int tile,bool hot) {return prompt_ib_slot(tile,hot);};
 assert(stream(8,false)!=stream(16,false) && stream(64,true)!=stream(64,false));
 for(const int t:{1,8,16,32,64,128,256,384,512})for(const int u:{1,8,16,32,64,128,256,384,512})
    assert((stream(t,false)==stream(u,false))==(t==u));
}


static void test_df2_shortlist_and_history_bulk() {
 using namespace strata::kfd;
 // Independent slow set oracle: most recent distinct tiles after the fixed
 // prefix; lowest missing IDs fill holes. BOS is not evidence.
 std::uint32_t seed=28291;
 auto rnd=[&]() {return seed=seed*1664525u+1013904223u;};
 DraftTileWorkspace ws;
 for(int i=0;i<700;++i) {
   const int groups=int(rnd()%1500)+2,k=int(rnd()%(groups-1))+1;
   std::vector<int32_t> prompt{int(rnd())};
   for(unsigned j=0,n=rnd()%330;j<n;++j)prompt.push_back(int(rnd()%(16*groups+100))-50);
   build_draft_tiles(16*groups,16*k,prompt,ws);
   std::set<int> oracle;
   const int fixed=k-k/3;
   for(int j=0;j<fixed;++j)oracle.insert(j);
   for(size_t j=prompt.size();j-- >1 && oracle.size()<size_t(k);)
     if(prompt[j]>=0&&prompt[j]<16*groups)oracle.insert(prompt[j]/16);
   for(int j=0;oracle.size()<size_t(k);++j)oracle.insert(j);
   std::vector<int> expected(oracle.begin(),oracle.end());
   if(expected.back()==k-1)expected.clear();
   assert(ws.tiles==expected);
 }
 // Resident GTT only needs the changed interval. Empty maps are identities.
 const std::vector<int32_t> x{0,1,5,7,9},y{0,1,6,7,9},v{0,1,2,3,4};
 assert((DraftTilePublication::dirty_span(x,y,5)==std::pair<size_t,size_t>{2,3}));
 assert((DraftTilePublication::dirty_span({},v,5)==std::pair<size_t,size_t>{5,5}));
 assert((DraftTilePublication::dirty_span(x,{},5)==std::pair<size_t,size_t>{2,5}));
 assert((DraftTilePublication::dirty_span({},x,5)==std::pair<size_t,size_t>{2,5}));
 std::vector<int> prompt(3700);
 for(auto& tok:prompt)tok=int(rnd()%15);
 OnlineSuffixIndex scalar,bulk;
 for(size_t n=0;n<prompt.size();) {
   const size_t step=std::min<size_t>((rnd()%1500)+1,prompt.size()-n);
   for(auto tok:std::span(prompt).subspan(n,step))scalar.append(tok);
   bulk.append_tokens(std::span(prompt).subspan(n,step));
   const auto a=scalar.find({}), b=bulk.find({});
   assert(a.found==b.found && a.match_len==b.match_len && a.common_len==b.common_len &&
          a.recency_dist==b.recency_dist && std::ranges::equal(a.block,b.block));
   n+=step;
 }
 const auto tail=std::span(prompt).last(300);
 bulk.append_tokens(tail);
 for(auto t:tail)scalar.append(t);
 assert(bulk.find({}).recency_dist==scalar.find({}).recency_dist);
}

static void projected_rows_match_wire_oracle() {
 using namespace strata::kfd::attention_plan;
 using strata::glimmer::quant::dequantize_row_q4_0;
 using strata::glimmer::quant::dequantize_row_q8_0;
 // Mixed wire roles, deliberately asymmetric H/Q/KV. With Q4_0, low
 // nibbles occupy the first 16 columns and high nibbles the next 16.
 const KernelBank<int> bank{.q8=8,.q4_0=2};
 constexpr int h=256,q=512,kv=32;
 for(const auto [wire,n,k,tag]:std::array<std::array<int,4>,5>{{
         {2,q,h,1},{8,kv,h,2},{2,kv,h,3},{8,q,h,4},{8,h,q,5}}}){
     const size_t block=wire==2?18u:34u;
     const size_t stride=size_t(k/32)*block;
     std::vector<uint8_t> raw(size_t(n)*stride);
     std::vector<float> decoded(k);
     auto code=[&](int row,int col){return (row*5+col*7+(row*col)%17+tag*11)%(wire==2?16:251)-(wire==2?8:125);};
     for(int row=0;row<n;++row)for(int b=0;b<k/32;++b){
         auto* dst=raw.data()+size_t(row)*stride+size_t(b)*block;
         dst[0]=0;dst[1]=0x3c; // exact binary16 unity
         for(int i=0;i<32;++i){
             const auto x=code(row,b*32+i);
             if(wire==8)dst[2+i]=static_cast<uint8_t>(x);
             else dst[2+i%16]|=uint8_t((x+8)<<(i>=16?4:0));
         }
     }
     const auto w=matrix(uint32_t(wire),n,k,raw.size(),reinterpret_cast<uintptr_t>(raw.data()));
     assert(w);
     const auto route=bind_row_projection(w->wire,WeightLayout::Tile16,w->n,w->k,1,{true,true},bank);
     assert(route&&route->kernel==wire);
     // The fixture checks physical input geometry + actual emitted ABI, not
     // the device Tile16 repack or WMMA arithmetic.
     assert(emit_row_arguments(*route,w->va,0x1000,0,0,0x2000,[&](const auto& args){
         using A=std::remove_cvref_t<decltype(args)>;
         if constexpr(std::is_same_v<A,GemmWmmaQ4kArgs>){
             assert(args.N==n&&args.K==k&&args.M==1&&args.d_w==w->va);
             for(int row=0;row<args.N;++row){
                 const auto* src=reinterpret_cast<const uint8_t*>(args.d_w)+size_t(row)*stride;
                 assert((wire==2?dequantize_row_q4_0:dequantize_row_q8_0)(src,decoded.data(),k));
                 int actual=0,expected=0;
                 for(int j=0;j<args.K;++j){const int x=(j*3+tag)%13-6;
                     actual+=int(decoded[j])*x;expected+=code(row,j)*x;}
                 assert(actual==expected);
             }
             return true;
         }else return false;
     }));
 }
}
static void physical_attention_and_vocab() {
 using namespace strata::kfd::attention_plan;
 // Native GEMV axes are N x K; GGUF wire dimensions are the reverse.
 const auto m=matrix(12,128,256,128*144,0x1000);
 assert(m && m->va==0x1000 && m->n==128 && m->k==256);
 assert(!matrix(12,128,256,128*144-1,0x1000));
 assert(!matrix(12,128,256,128*144,UINT64_MAX-128));
 assert(!matrix(12,128,256,128*144,0));
 auto u=matrix(18,128,256,128*98,0x8000);
 assert(u && !can_pair(*m,*u,18,true) && !can_pair(*u,*u,18,false));
 assert(can_pair(*u,*u,18,true));
 auto differently_shaped=*u; differently_shaped.k*=2;
 assert(!can_pair(*u,differently_shaped,18,true));
 auto cut=lm_slice(14,256,176,128,176*210);
 assert(cut && cut->amd_bytes==128*210 && cut->cuda_offset==cut->amd_bytes &&
        cut->cuda_rows==48 && cut->row_bytes==210 && cut->amd_rows==128);
 assert(!lm_slice(14,256,176,127,176*210));
 assert(!lm_slice(14,256,176,192,176*210));
 assert(!lm_slice(14,256,176,176,176*210+1));
 assert(!lm_slice(13,256,176,176,176*210));
 assert(lm_slice(14,256,176,176,176*210)->cuda_rows==0);
 auto wide=lm_slice(14,256,202048,202048,202048ull*210);
 assert(wide && wide->partial_plane_bytes(false,false,32)==32ull*3157*4);
 assert(wide->partial_plane_bytes(true,false,16)==16ull*6314*4);
 assert(wide->partial_plane_bytes(true,true,0)==6314ull*4);
 assert(wide->partial_plane_bytes(true,true,16)==16ull*3157*4);
 assert(!drop_entry_plane(false,true,false));
 assert(!drop_entry_plane(true,false,false));
 assert(!drop_entry_plane(true,true,true));
 assert(drop_entry_plane(true,true,false));
 // Read the actual raw Q6_K slice data on each side of the proposed cut.
 // Contract row order and independent CPU decoding (no GPU parity claim).
 std::vector<uint8_t> raw(176u*210);std::array<float,256> decoded{};
 for(size_t row=0;row<176;++row){
     auto* block=raw.data()+row*210;
     for(int i=0;i<208;++i)block[i]=static_cast<uint8_t>((i*71u+row*131u+7u)%251);
     block[208]=0;block[209]=0x38;
 }
 auto value=[&](const uint8_t* base,size_t row){
     assert(strata::glimmer::quant::dequantize_row_q6_k(base+row*cut->row_bytes,decoded.data(),decoded.size()));
     double score=0; for(size_t i=0;i<decoded.size();++i)score+=decoded[i]*double(int(i%7)-3);
     return score;
 };
 std::vector<double> full(176),joined;
 for(size_t i=0;i<full.size();++i)full[i]=value(raw.data(),i);
 for(int i=0;i<cut->amd_rows;++i)joined.push_back(value(raw.data(),i));
 for(int i=0;i<cut->cuda_rows;++i)joined.push_back(value(raw.data()+cut->cuda_offset,i));
 assert(full==joined && !std::all_of(full.begin()+1,full.end(),[&](double x){return x==full[0];}));
 uint64_t cursor=11;
 assert(reserve_aligned(cursor,257)==256 && cursor==513);
 assert(reserve_aligned(cursor,1)==768 && cursor==769);
 cursor=UINT64_MAX-5;assert(!reserve_aligned(cursor,16) && cursor==UINT64_MAX-5);
 cursor=256;assert(!reserve_aligned(cursor,UINT64_MAX) && cursor==256);
}
int main() {
 physical_attention_and_vocab();
 projected_rows_match_wire_oracle();
 test_df2_shortlist_and_history_bulk();
 test_terminal_lm_plan();
 test_df2_dynamic_topk_geometry();
 test_generic_kv_and_head_bounds();
 test_live_verify_resources();
 test_runtime_upload_ranges();
 test_hip_runtime_physical_map();
 test_embedding_wire_routes();
 test_native_wire_admission_and_cpu_reference();
 test_block32_gu_plan();
 test_extended_block32_native_projection();
 test_block32_direct_m1_selection();
 test_all_layer_projection_preflight();
 test_q4_0_native_projection();
 test_q8_native_projection();
 test_completed_projection_receipt();
 test_external_mmvq_rows();
 test_rdna_cu_tail();
 test_bound_row_args();
 test_wmma();
 test_wmma_wire_args();
 constexpr KernelBank<int> handles{1,2,3,4,5,6};
 static_assert(handles.get(quant_op(8).slot)==6 && handles.get(quant_op(21).slot)==5 &&
               handles.get(quant_op(13).slot)==2 && handles.get(quant_op(145).slot)==0);
 static_assert(KernelBank<int>{}.get(quant_op(18).slot)==0);
 for (unsigned m:{1u,8u,16u,32u,64u}) for(int k:{256,2048,6656,19968})
 for(int n:{256,4096,6656,19968}) for(unsigned t:{12u,13u,14u,18u,21u}) {
   auto p=row_projection(t,WeightLayout::Tile16,n,k,m);
   assert(p && p->family!=RowFamily::None);
   const bool iq=t==18||t==21;
   assert((p->family==RowFamily::IQ3I8)==iq);
   assert((p->family==RowFamily::Q6Wmma)==(t==14));
   assert(p->gx==(t==14?(n+63u)/64:(n+31u)/32*(iq?(m+7u)/8:m)));
   assert(p->gy==(t==14?(m+15u)/16:1u) && p->threads==(t==14?128u:64u));
 }
 constexpr uint64_t good[]{256,512},transposed[]{512,256},batched[]{256,512,1};
 static_assert(repack_for_row(12,good,512,256) && !repack_for_row(12,transposed,512,256));
 static_assert(!repack_for_row(8,good,512,256) && !repack_for_row(21,batched,512,256));
 for(unsigned q:{0u,8u,11u,143u,UINT_MAX})assert(!row_projection(q,WeightLayout::Tile16,256,256,1));
 assert(quant_op(8).repack && quant_op(8).row==RowFamily::None);
 assert(!quant_op(143).repack);
 assert(!row_projection(12,WeightLayout::RawGguf,256,256,1));
 assert(!row_projection(12,WeightLayout::Tile16,255,256,1));
 assert(!row_projection(21,WeightLayout::Tile16,256,257,1));
 assert(!row_projection(14,WeightLayout::Tile16,256,256,17));
 assert(!row_projection(12,WeightLayout::Tile16,1<<30,256,64));
 assert(!row_projection(18,WeightLayout::Tile16,256,1<<30,64));
}
