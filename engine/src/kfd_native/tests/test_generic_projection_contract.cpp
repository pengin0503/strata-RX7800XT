// No GPU/weights: compare actual command geometry against the historical five kernel ABIs.
#include "strata/common/gfx1101_projection.hpp"
#include "strata/common/gfx1101_tile16_block32.hpp"
#include "strata/quant/iq4nl_codebook.h"
#include "kfd_prefill_receipt.hpp"
#include "kfd_native_layer_preflight.hpp"
#include "kfd_model_contract.hpp"
#include <array>
#include <map>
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
int main() {
 test_block32_gu_plan();
 test_extended_block32_native_projection();
 test_block32_direct_m1_selection();
 test_all_layer_projection_preflight();
 test_q4_0_native_projection();
 test_q8_native_projection();
 test_completed_projection_receipt();
 test_external_mmvq_rows();
 test_rdna_cu_tail();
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
