// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Model-free SM86 block32 FFN qualification. No GGUF download or AMD card required.
#include "cuda_ffn_sm86.hpp"
#include "strata/quant/iq4nl_codebook.h"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

using namespace strata::kfd::cuda_ffn;
using strata::quant::fp16_to_fp32;
using strata::quant::fp32_to_fp16;

namespace {
constexpr int H=512,I=256,MaxRows=129;
constexpr std::array<int,11> kRows{{1,2,16,17,32,33,48,49,64,65,129}};
constexpr std::array<int,15> kRelayRows{{1,2,16,17,32,33,48,64,65,96,128,129,192,256,257}};
struct FixtureInputs {
    std::vector<int8_t> q;
    std::vector<float> scales;
    std::vector<uint16_t> x;
    explicit FixtureInputs(int max_rows=MaxRows):q(size_t(max_rows)*H),scales(size_t(max_rows)*(H/32)),x(q.size()) {
        for(int r=0;r<max_rows;++r)for(int b=0;b<H/32;++b) {
            const float scale=float(1+(r+b)%7)/1024.0f;
            scales[size_t(r)*(H/32)+b]=scale;
            for(int k=b*32;k<(b+1)*32;++k) {
                const size_t at=size_t(r)*H+k;
                q[at]=static_cast<int8_t>((r*17+k*31)%255-127);
                x[at]=fp32_to_fp16(float(q[at])*scale);
            }
        }
    }
};
static float half_round(float a) { return fp16_to_fp32(fp32_to_fp16(a)); }
constexpr std::array<uint32_t,4> block32_types{{kGgmlQ4_0,kGgmlQ8_0,kGgmlIq4Nl,kGgmlQ4_1}};
constexpr std::array<const char*,4> block32_flags{{"STRATA_CUDA_SM86_Q4_0_FFN",
    "STRATA_CUDA_SM86_Q8_FFN","STRATA_CUDA_SM86_IQ4_NL_FFN","STRATA_CUDA_SM86_Q4_1_FFN"}};
constexpr int8_t iq4nl_values[16]={STRATA_IQ4NL_CODEBOOK_VALUES};
static float finite_half(uint16_t bits) {
    return (bits&0x7c00u)==0x7c00u?0.f:fp16_to_fp32(bits);
}
static int physical_bytes(uint32_t qt) {return qt==kGgmlQ8_0?34:qt==kGgmlQ4_1?20:18;}
static std::vector<uint8_t> weights(int rows,int k,int seed,uint32_t qt) {
    const bool short_code=qt==kGgmlQ4_0||qt==kGgmlQ4_1,affine=qt==kGgmlQ4_1;
    const int bytes=physical_bytes(qt),prefix=affine?4:2;
    std::vector<uint8_t> raw(static_cast<size_t>(rows)*k/32*bytes);
    uint32_t state=static_cast<uint32_t>(seed);
    for(size_t b=0;b<raw.size()/bytes;++b) {
        // Ordinary, negative, subnormal, zero and nonfinite scales.
        const uint16_t scale=b%43==0?0x7c00:b%47==0?0x7e01:b%53==0?0xfc00:
            b%17==0?0:b%19==0?0x03ff:b%11==0?(short_code?0xa000:0x9000):
            static_cast<uint16_t>((short_code?0x2000:0x1000)+(b%19)*31);
        std::memcpy(raw.data()+bytes*b,&scale,2);
        if(affine) {
            // Exercise scale and minimum sanitization independently. Only the
            // first block has both nonfinite, preserving the zero fixture.
            const uint16_t min_bits=b%43==0?0xfc00:b%47==0?0x2000:b%53==0?0xa000:
                b%29==0?0x7e00:b%31==0?0x7c00:b%37==0?0x0001:
                fp32_to_fp16(-7.5f*finite_half(scale));
            std::memcpy(raw.data()+bytes*b+2,&min_bits,2);
        }
        for(int j=0;j<bytes-prefix;++j) {
            state=1664525u*state+1013904223u;
            raw[bytes*b+prefix+j]=static_cast<uint8_t>(state>>24);
        }
    }
    return raw;
}
static std::vector<float> decode(const std::vector<uint8_t>& raw,int k,uint32_t qt) {
    const bool q8=qt==kGgmlQ8_0,affine=qt==kGgmlQ4_1;
    const int bytes=physical_bytes(qt),prefix=affine?4:2;
    std::vector<float> out(raw.size()/bytes*32);
    for(size_t b=0;b<raw.size()/bytes;++b) {
        uint16_t bits;std::memcpy(&bits,raw.data()+b*bytes,2);
        const float d=finite_half(bits);
        float min=0;
        if(affine){std::memcpy(&bits,raw.data()+b*bytes+2,2);min=finite_half(bits);}
        for(int j=0;j<32;++j) {
            const int q=raw[b*bytes+prefix+(q8?j:j%16)];
            const int nib=(q>>(j/16*4))&15;
            const int signed_q=q8?(q<128?q:q-256):affine?nib:qt==kGgmlIq4Nl?iq4nl_values[nib]:nib-8;
            out[b*32+j]=half_round(affine?std::fma(d,float(signed_q),min):d*float(signed_q));
        }
    }
    if(out.size()%k)std::abort();
    return out;
}
template<bool CacheInput=true>
static std::vector<float> ref(const std::vector<float>& g,const std::vector<float>& u,
    const std::vector<float>& d,const std::vector<uint16_t>& x,int m) {
    std::vector<float> y(static_cast<size_t>(m)*H);
    std::vector<float> h(I);
    std::array<float,H> input;
    for(int row=0;row<m;++row) {
        const auto* xx=x.data()+static_cast<size_t>(row)*H;
        if constexpr(CacheInput)
            for(int k=0;k<H;++k)input[k]=fp16_to_fp32(xx[k]);
        for(int n=0;n<I;++n) {
            double a=0,b=0;
            for(int k=0;k<H;++k) {
                const float xxk=CacheInput?input[k]:fp16_to_fp32(xx[k]);
                a+=static_cast<double>(g[n*H+k])*xxk;b+=static_cast<double>(u[n*H+k])*xxk;
            }
            const float af=static_cast<float>(a),bf=static_cast<float>(b);
            h[n]=half_round((af/(1.0f+std::exp(-af)))*bf);
        }
        for(int n=0;n<H;++n) {
            double z=0;for(int k=0;k<I;++k)z+=static_cast<double>(d[n*I+k])*h[k];
            y[static_cast<size_t>(row)*H+n]=static_cast<float>(z);
        }
    }
    return y;
}
static bool check(const std::vector<float>& got,const std::vector<float>& target,const char* lane,int m) {
    if(got.size()!=size_t(m)*H||target.size()<got.size())return false;
    double denom=0,err2=0;float maxv=0,errmax=0;
    for(size_t j=0;j<got.size();++j) {
        if(!std::isfinite(got[j])||!std::isfinite(target[j]))return false;
        const float diff=got[j]-target[j];
        denom+=double(target[j])*target[j];err2+=double(diff)*diff;
        maxv=std::max(maxv,std::abs(target[j]));errmax=std::max(errmax,std::abs(diff));
    }
    const auto rel=std::sqrt(err2/std::max(denom,1e-30));
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10)<<lane<<" M="<<m<<" relative_l2="<<rel<<" max_abs_error="<<errmax<<" max_ref="<<maxv<<"\n";
    // FP32 accumulation orders are different (CPU double reference vs MMA/reduction),
    // plus one half-rounded SiLU intermediate. Tight relative and absolute bounds.
    return rel<=0.003 && errmax<=0.0005f+0.005f*maxv;
}
}

static int run_fixture(bool host_only,bool share_x,bool reference_check,int relay_batch,bool compact_wide,const DeviceInfo& gpu,
                       uint32_t qg,uint32_t qu,uint32_t qd) {
    const bool wide=relay_batch>64;
    const std::vector<int> rows=wide?std::vector<int>(kRelayRows.begin(),kRelayRows.end()):
        std::vector<int>(kRows.begin(),kRows.end());
    const int max_rows=rows.back();
    const auto wg=weights(I,H,7,qg),wu=weights(I,H,11,qu),wd=weights(H,I,13,qd);
    const auto g=decode(wg,H,qg),u=decode(wu,H,qu),d=decode(wd,I,qd);
    for(const auto* w:{&g,&u,&d}) {
        if(w->size()!=size_t(I)*H||
           !std::all_of(w->begin(),w->end(),[](float v){return std::isfinite(v);})||
           !std::all_of(w->begin(),w->begin()+32,[](float v){return v==0;}))return 1;
    }
    std::cout<<"[BLOCK32 FIXTURE] gate="<<qg<<" up="<<qu<<" down="<<qd<<"\n";
    if(host_only && reference_check) {
        const FixtureInputs input(max_rows);
        const auto start=std::chrono::steady_clock::now();
        const auto target=ref(g,u,d,input.x,max_rows);
        const auto ready=std::chrono::steady_clock::now();
        size_t compared=0;
        for(int m:rows) {
            const auto old=ref<false>(g,u,d,input.x,m);
            if(std::memcmp(old.data(),target.data(),old.size()*sizeof(float))!=0) {
                std::cerr<<"[FAIL] CPU reference prefix M="<<m<<"\n";return 1;
            }
            compared+=old.size();
        }
        const auto done=std::chrono::steady_clock::now();
        std::cout<<"[PASS] independent CPU reference prefix values="<<compared
                 <<" precompute_ms="<<std::chrono::duration<double,std::milli>(ready-start).count()
                 <<" legacy_ms="<<std::chrono::duration<double,std::milli>(done-ready).count()<<"\n";
        return 0;
    }
    if(host_only) {
        std::vector<uint16_t> x(2*H,fp32_to_fp16(0.125f));
        const auto y=ref(g,u,d,x,2);
        if(!std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);})||
           !std::any_of(y.begin(),y.end(),[](float v){return v!=0;}))return 1;
        std::cout<<"[PASS] synthetic block32 CPU fixture\n";return 0;
    }
    // M changes only the input prefix and block-major metadata stride.
    // The CPU result depends on rows independently, so compute it once before
    // device work. Keep the original accumulation/half-rounding order.
    const FixtureInputs input(max_rows);
    const auto target=ref(g,u,d,input.x,max_rows);
    std::array<bool,4> need{};
    for(size_t i=0;i<block32_types.size();++i)
        need[i]=qg==block32_types[i]||qu==block32_types[i]||qd==block32_types[i];
    LayerUploadDesc desc{0,qg,qu,qd,wg.data(),wg.size(),wu.data(),wu.size(),wd.data(),wd.size(),0};
    std::string error;
    auto set_candidate_flags=[&](size_t disabled) {
        for(size_t i=0;i<block32_flags.size();++i) {
            if(i==disabled)unsetenv(block32_flags[i]);
            else setenv(block32_flags[i],need[i]?"1":"0",1);
        }
    };
    // Drop each individually required capability, leaving every other
    // required device format enabled. This proves actual upload admission.
    for(size_t disabled=0;disabled<need.size();++disabled)if(need[disabled]) {
        set_candidate_flags(disabled);
        CudaFfnEngine off;
        if(!off.init(gpu.device_index,1,H,I,64,true,&error))return 1;
        if(off.upload_layer(desc,&error)){std::cerr<<"[FAIL] unqualified block32 admission\n";return 1;}
    }
    set_candidate_flags(need.size());
    setenv("STRATA_CUDA_SM86_CP_ASYNC_MT1","1",1);
    setenv("STRATA_CUDA_SM86_DUAL_SHAPE_GRAPH","1",1);
    setenv("STRATA_CUDA_SM86_TAIL48","1",1);
    // Tiny second engine retains the exact OFF reference for the optional
    // shared X experiment. No model-sized duplicate is involved.
    if(compact_wide) {
        setenv("STRATA_CUDA_SM86_COMPACT_SCRATCH","1",1);
        setenv("STRATA_CUDA_SM86_COMPACT_WIDE_SCRATCH","0",1);
    }
    CudaFfnEngine off_engine;
    if(share_x||wide) {
        if(share_x) {
            setenv("STRATA_CUDA_SM86_BLOCK32_M1_SHARE_X","0",1);
            setenv("STRATA_CUDA_SM86_BLOCK32_MMA_SHARE_X","0",1);
        }
        if(!off_engine.init(gpu.device_index,1,H,I,64,true,&error)||
           !off_engine.upload_layer(desc,&error)||!off_engine.finalize_uploads(&error,16))return 1;
        if(share_x) {
            setenv("STRATA_CUDA_SM86_BLOCK32_M1_SHARE_X","1",1);
            setenv("STRATA_CUDA_SM86_BLOCK32_MMA_SHARE_X","1",1);
        }
    }
    // Exact same wide batch with distinct FP16/I8/GU scratch as the
    // baseline; only the wide compact flag changes for the second engine.
    CudaFfnEngine wide_reference;
    if(compact_wide) {
        if(!wide_reference.init(gpu.device_index,1,H,I,relay_batch,true,&error,true)||
           !wide_reference.upload_layer(desc,&error)||!wide_reference.finalize_uploads(&error,16))return 1;
        setenv("STRATA_CUDA_SM86_COMPACT_WIDE_SCRATCH","1",1);
    }
    CudaFfnEngine eng;
    if(!eng.init(gpu.device_index,1,H,I,relay_batch,true,&error,wide)||!eng.upload_layer(desc,&error)||
       !eng.finalize_uploads(&error,16)) {
        std::cerr<<"[FAIL] block32 startup: "<<error<<"\n";return 1;
    }
    if(compact_wide) {
        const uint64_t e=uint64_t(relay_batch)*I,expected=9*e+e/8;
        const uint64_t before=wide_reference.vram_used_bytes(),after=eng.vram_used_bytes();
        if(before<after||before-after!=expected) {
            std::cerr<<"[FAIL] wide compact scratch bytes before="<<before<<" after="<<after<<" expected="<<expected<<"\n";
            return 1;
        }
        std::cout<<"[BLOCK32 SCRATCH] compact wide saved_bytes="<<expected<<"\n";
    }
    for(int m:rows) {
        const auto& q=input.q;
        const auto& scales=input.scales;
        const auto& x=input.x;
        const size_t count=size_t(m)*H;
        std::vector<float> block(size_t(m)*(H/32));
        for(int r=0;r<m;++r)for(int b=0;b<H/32;++b)
            block[size_t(b)*m+r]=scales[size_t(r)*(H/32)+b];
        std::vector<uint16_t> y16(count),replay16(count);
        std::vector<float> y(count),yr(count),yf(count),yw(count),replay32(count);
        using Launch=CudaFfnEngine::Launch;
        if(!eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,false,y.data(),nullptr,Launch::Direct)||
           !eng.run_layer_i8_batched(0,m,q.data(),block.data(),false,false,yr.data(),nullptr,Launch::Direct)||
           !eng.run_layer_f16(0,m,x.data(),yf.data())||
           !eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,true,y16.data(),nullptr,Launch::Direct)||
           y!=yr||!check(y,target,"block32 i8",m)||!check(yf,target,"block32 f16",m))return 1;
        for(size_t j=0;j<y16.size();++j)yw[j]=fp16_to_fp32(y16[j]);
        if(!check(yw,target,"block32 out-f16",m))return 1;
        if(share_x||wide) {
            if(!off_engine.run_layer_i8_batched(0,m,q.data(),scales.data(),true,false,
                    replay32.data(),nullptr,Launch::Direct)||
               !off_engine.run_layer_i8_batched(0,m,q.data(),scales.data(),true,true,
                    replay16.data(),nullptr,Launch::Direct)||
               std::memcmp(y.data(),replay32.data(),y.size()*sizeof(float))!=0||
               y16!=replay16) {
                std::cerr<<"[FAIL] block32 exact OFF/ON parity M="<<m<<"\n";return 1;
            }
            if(wide&&(!off_engine.run_layer_f16(0,m,x.data(),replay32.data())||
                std::memcmp(yf.data(),replay32.data(),yf.size()*sizeof(float))!=0)) {
                std::cerr<<"[FAIL] relay batch f16 input parity M="<<m<<"\n";return 1;
            }
        }
        if(compact_wide) {
            if(!wide_reference.run_layer_i8_batched(0,m,q.data(),scales.data(),true,false,
                    replay32.data(),nullptr,Launch::Direct)||
               !wide_reference.run_layer_i8_batched(0,m,q.data(),scales.data(),true,true,
                    replay16.data(),nullptr,Launch::Direct)||
               std::memcmp(y.data(),replay32.data(),y.size()*sizeof(float))!=0||replay16!=y16||
               !wide_reference.run_layer_f16(0,m,x.data(),replay32.data())||
               std::memcmp(yf.data(),replay32.data(),yf.size()*sizeof(float))!=0) {
                std::cerr<<"[FAIL] wide compact exact OFF/ON parity M="<<m<<"\n";return 1;
            }
        }
        if(m==1||m==16) {
            const bool fp16=m==16;
            void* pin=fp16?static_cast<void*>(replay16.data()):replay32.data();
            if(!eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,fp16,pin,nullptr,Launch::RequireReplay))return 1;
            if(fp16?replay16!=y16:replay32!=y)return 1;
            if(!check(fp16?yw:y,target,"block32 graph",m))return 1;
        }
    }
    std::cout<<"[PASS] SM86 synthetic block32 FFN\n";return 0;
}

int main(int argc,char** argv) {
    bool host_only=false,share_x=false,reference_check=false;
    uint32_t preset=kGgmlQ8_0;
    bool preset_explicit=false;
    int relay_batch=64;
    bool compact_wide=false;
    std::vector<std::array<uint32_t,3>> triplets;
    auto parse_type=[](const char* arg,uint32_t& q) {
        const char* end=arg+std::strlen(arg);
        const auto r=std::from_chars(arg,end,q);
        return r.ec==std::errc{}&&r.ptr==end&&
            std::find(block32_types.begin(),block32_types.end(),q)!=block32_types.end();
    };
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--host-only")host_only=true;
        else if(arg=="--q4"||arg=="--iq4-nl"||arg=="--q4-1") {
            if(preset_explicit||!triplets.empty())return 2;
            preset_explicit=true;
            preset=arg=="--q4"?kGgmlQ4_0:arg=="--iq4-nl"?kGgmlIq4Nl:kGgmlQ4_1;
        } else if(arg=="--triplet") {
            if(preset_explicit||i+3>=argc||triplets.size()>=8)return 2;
            std::array<uint32_t,3> q{};
            for(auto& t:q)if(!parse_type(argv[++i],t))return 2;
            if(std::find(triplets.begin(),triplets.end(),q)!=triplets.end())return 2;
            triplets.push_back(q);
        } else if(arg=="--relay-batch") {
            if(i+1>=argc || relay_batch!=64)return 2;
            const std::string n=argv[++i];
            if(n=="128")relay_batch=128;
            else if(n=="256")relay_batch=256;
            else return 2;
        } else if(arg=="--compact-wide")compact_wide=true;
        else if(arg=="--share-x")share_x=true;
        else if(arg=="--reference-check")reference_check=true;
        else {std::cerr<<"usage: bench_cuda_q8_ffn_sm86 [--q4 | --iq4-nl | --q4-1 | --triplet G U D (repeat <=8)] [--share-x] [--relay-batch 128|256 [--compact-wide]] [--host-only [--reference-check]]\n";return 2;}
    }
    if(compact_wide&&relay_batch==64){std::cerr<<"--compact-wide requires --relay-batch 128|256\n";return 2;}
    if(reference_check&&!host_only){std::cerr<<"--reference-check requires --host-only\n";return 2;}
    const auto gpu=host_only?DeviceInfo{}:CudaFfnEngine::probe_best();
    if(!host_only && !gpu.supports_native_ffn()){
        std::cout<<"[SKIP] no SM86 device\n";return 77;
    }
    if(!host_only && gpu.uuid.empty()){
        std::cerr<<"[FAIL] missing actual CUDA device UUID\n";return 1;
    }
    const bool exact=!triplets.empty();
    if(!exact) {
        if(preset==kGgmlQ8_0)triplets={{kGgmlQ8_0,kGgmlQ8_0,kGgmlQ8_0}};
        else if(preset==kGgmlQ4_0)triplets={{kGgmlQ4_0,kGgmlQ4_0,kGgmlQ4_0},
            {kGgmlQ4_0,kGgmlQ8_0,kGgmlQ8_0},{kGgmlQ8_0,kGgmlQ4_0,kGgmlQ4_0}};
        else if(preset==kGgmlIq4Nl)triplets={{kGgmlIq4Nl,kGgmlIq4Nl,kGgmlIq4Nl},
            {kGgmlIq4Nl,kGgmlQ8_0,kGgmlQ4_0},{kGgmlQ8_0,kGgmlIq4Nl,kGgmlIq4Nl}};
        else triplets={{kGgmlQ4_1,kGgmlQ4_1,kGgmlQ4_1},
            {kGgmlQ4_1,kGgmlIq4Nl,kGgmlQ8_0},{kGgmlIq4Nl,kGgmlQ4_1,kGgmlQ4_0}};
    }
    for(const auto& q:triplets) {
        const int rc=run_fixture(host_only,share_x,reference_check,relay_batch,compact_wide,gpu,q[0],q[1],q[2]);
        if(rc)return rc;
        if(exact&&!host_only)std::cout<<"[STRATA FIXTURE] native-sm86-block32-triplet-v1 gate="
            <<q[0]<<" up="<<q[1]<<" down="<<q[2]<<" uuid="<<gpu.uuid<<"\n";
    }
    if(!host_only) {
        if(exact)std::cout<<"[STRATA FIXTURE] native-sm86-block32-triplet-batch-v1 count="
                           <<triplets.size()<<" uuid="<<gpu.uuid<<"\n";
        else std::cout<<"[STRATA FIXTURE] native-sm86-block32-v1 format="
            <<(preset==kGgmlQ4_0?"Q4_0":preset==kGgmlIq4Nl?"IQ4_NL":preset==kGgmlQ4_1?"Q4_1":"Q8_0")
            <<" uuid="<<gpu.uuid<<"\n";
        if(relay_batch>64)std::cout<<"[STRATA FIXTURE] native-sm86-relay-batch-v1 batch="
                                  <<relay_batch<<" uuid="<<gpu.uuid<<"\n";
        if(compact_wide)std::cout<<"[STRATA FIXTURE] native-sm86-wide-compact-v1 batch="
                                  <<relay_batch<<" uuid="<<gpu.uuid<<"\n";
    }
    return 0;
}
