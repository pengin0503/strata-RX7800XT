#include "../../glimmer/hip/glimmer_shared_row_split.hpp"
#include "../kfd_shared_row_attn.hpp"
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
using namespace strata::glimmer::df2_hip::shared_row;
int main(){
 using strata::kfd::shared_row_output_plan;
 using namespace strata::kfd;
 SharedRowGeometry geo{32,2,128,SharedRowPrecision::F32QF16KV,SharedRowGate::Sigmoid};
 SharedRowAttnSplitArgs a{};a.q=1;a.k_cache_f16=2;a.v_cache_f16=3;a.part_o=4;a.part_m=5;a.part_l=6;
 for(int m:{1,8,16})for(int ns:{16,64}){
    a.m=m;a.num_splits=ns;
    SharedRowAttnCombineI8Args b{7,4,5,6,8,9,m,ns};
    auto p=shared_row_attention_plan(geo,a,b,true);
    assert(p&&p->combine_threads==32);
    assert(!shared_row_attention_plan(geo,a,b,false));
    b.out_scale=0;assert(!shared_row_attention_plan(geo,a,b,true));
    b.out_scale=8;assert(!shared_row_attention_plan(geo,a,b,true));
 }
 for(int row=0;row<16;row++)for(int qh=0;qh<32;qh++)for(int lane=0;lane<32;lane++){
    const auto index=packed_scale_index(qh,lane,row,16);
    assert(index==size_t((qh*128+lane*4)/32)*16+row);
 }
 std::mt19937 packed_rng(91);
 uint64_t packed_cases=0;
 for(int t=0;t<8192;t++){
    float v[32], local[8];
    for(int j=0;j<32;j++){
        // Quantizer compares values after the exact same half rounding.
        if(t<2048) {
            uint16_t h=static_cast<uint16_t>(t*32+j);
            // F32 y is finite before conversion; only overflow to signed
            // infinity, not a half NaN, is reachable from that conversion.
            if((h&0x7fffu)>0x7c00u) h&=0x8000u;
            v[j]=float(std::bit_cast<_Float16>(h));
        } else {
            v[j]=float(_Float16(t%17==0?0.f:float(int(packed_rng()%200001)-100000)/8));
        }
    }
    float base=0;for(float y:v)base=fmaxf(base,fabsf(y));
    for(int g=0;g<8;g++)local[g]=packed_absmax4(v+4*g);
    for(int shift:{4,2,1}){
        float prev[8];for(int g=0;g<8;g++)prev[g]=local[g];
        for(int g=0;g<8;g++)local[g]=fmaxf(prev[g],prev[g^shift]);
    }
    for(int j=0;j<32;j++){
        assert(std::bit_cast<uint32_t>(local[j/4])==std::bit_cast<uint32_t>(base));
        const float id=base>0?127.f/base:0.f;
        const float trial_id=local[j/4]>0?127.f/local[j/4]:0.f;
        const float a=v[j]*id,b=v[j]*trial_id;
        assert(std::bit_cast<uint32_t>(id)==std::bit_cast<uint32_t>(trial_id));
        assert(std::bit_cast<uint32_t>(base>0?base/127.f:0.f)==
               std::bit_cast<uint32_t>(local[j/4]>0?local[j/4]/127.f:0.f));
        // Infinite half * zero has the same NaN classification in both
        // GPU paths; the identical device float2int_rn handles it.
        assert((std::isnan(a)&&std::isnan(b)) || std::nearbyint(a)==std::nearbyint(b));
        packed_cases++;
    }
 }
 std::printf("shared-row packed: %llu values, max and rounding exact\n",(unsigned long long)packed_cases);

 unsigned output_cases=0;
 for(bool requested:{false,true})for(bool shared:{false,true})
 for(bool compatible:{false,true})for(uint64_t half:{0ull,16ull}){
    const auto p=shared_row_output_plan(requested,shared,compatible,8,half);
    const bool direct=requested&&shared&&compatible&&half;
    assert(p.out_f32==(direct?0ull:8ull));
    assert(p.out_f16==(direct?half:0ull));
    assert(p.separate_conversion==!direct);
    output_cases++;
 }
 assert(shared_row_output_plan(true,true,true,8,8).separate_conversion);
 std::printf("shared-row output: %u command contracts\n",output_cases);

 std::mt19937 rng(1337);
 uint64_t matches=0;
 for(int ns:{16,64})for(int run=0;run<1024;run++){
    std::array<float,64> pm{},pl{};
    std::array<float,64*128> po{};
    for(int s=0;s<ns;s++){
       pm[s]=float(int(rng()%2001)-1000)/2;
       pl[s]=(run%11==0||rng()%5==0)?0.0f:float(rng()%100+1)/4;
       for(int d=0;d<128;d++)po[s*128+d]=pl[s]==0?NAN:float(int(rng()%10001)-5000)/16;
    }
    for(int lane=0;lane<32;lane++){
       float o[4]={};const float den=merge_ordered_partial4(po.data()+4*lane,pm.data(),pl.data(),ns,128,o);
       for(int d=0;d<4;d++){
          float m=-1e30f,l=0,acc=0;
          for(int s=0;s<ns;s++){
             if(pl[s]==0)continue;
             float mn=fmaxf(m,pm[s]);
             float a0e=(m-mn)*1.44269504088896340736f;
             float a1e=(pm[s]-mn)*1.44269504088896340736f;
             float a0=(l==0||a0e< -126.9f)?0:exp2f(a0e);
             float a1=a1e< -126.9f?0:exp2f(a1e);
             acc=acc*a0+po[s*128+4*lane+d]*a1;l=l*a0+pl[s]*a1;m=mn;
          }
          assert(std::bit_cast<uint32_t>(acc)==std::bit_cast<uint32_t>(o[d]));
          assert(std::bit_cast<uint32_t>(l)==std::bit_cast<uint32_t>(den));
          matches++;
       }
    }
 }
 std::printf("shared-row combine: %llu scalar outputs and denominators bit-identical\n",(unsigned long long)matches);
}
