// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Model-free SM86 Q8 FFN qualification. No GGUF download or AMD card required.
#include "cuda_ffn_sm86.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::kfd::cuda_ffn;
using strata::quant::fp16_to_fp32;
using strata::quant::fp32_to_fp16;

namespace {
constexpr int H=512,I=256;
static float half_round(float a) { return fp16_to_fp32(fp32_to_fp16(a)); }
static std::vector<uint8_t> weights(int rows,int k,int seed) {
    std::vector<uint8_t> raw(static_cast<size_t>(rows)*k/32*34);
    uint32_t state=static_cast<uint32_t>(seed);
    for(size_t b=0;b<raw.size()/34;++b) {
        // Exercise ordinary, negative, subnormal, zero and nonfinite scales.
        const uint16_t scale=b%43==0?0x7c00:b%47==0?0x7e01:b%53==0?0xfc00:
            b%17==0?0:b%19==0?0x03ff:b%11==0?0x9000:static_cast<uint16_t>(0x1000+(b%19)*31);
        std::memcpy(raw.data()+34*b,&scale,2);
        for(int j=0;j<32;++j) {
            state=1664525u*state+1013904223u;
            raw[34*b+2+j]=static_cast<uint8_t>(state>>24);
        }
    }
    return raw;
}
static std::vector<float> decode(const std::vector<uint8_t>& raw,int k) {
    std::vector<float> out(raw.size()/34*32);
    for(size_t b=0;b<raw.size()/34;++b) {
        uint16_t bits;std::memcpy(&bits,raw.data()+b*34,2);
        const float d=std::isfinite(fp16_to_fp32(bits))?fp16_to_fp32(bits):0.0f;
        for(int j=0;j<32;++j) {
            const int q=static_cast<int>(raw[b*34+2+j]);
            out[b*32+j]=half_round(d*static_cast<float>(q<128?q:q-256));
        }
    }
    if(out.size()%k)std::abort();
    return out;
}
static std::vector<float> ref(const std::vector<float>& g,const std::vector<float>& u,
    const std::vector<float>& d,const std::vector<uint16_t>& x,int m) {
    std::vector<float> y(static_cast<size_t>(m)*H);
    std::vector<float> h(I);
    for(int row=0;row<m;++row) {
        const auto* xx=x.data()+static_cast<size_t>(row)*H;
        for(int n=0;n<I;++n) {
            double a=0,b=0;
            for(int k=0;k<H;++k) {
                const float xxk=fp16_to_fp32(xx[k]);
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
    if(got.size()!=target.size())return false;
    double denom=0,err2=0;float maxv=0,errmax=0;
    for(size_t j=0;j<got.size();++j) {
        if(!std::isfinite(got[j])||!std::isfinite(target[j]))return false;
        const float diff=got[j]-target[j];
        denom+=double(target[j])*target[j];err2+=double(diff)*diff;
        maxv=std::max(maxv,std::abs(target[j]));errmax=std::max(errmax,std::abs(diff));
    }
    const auto rel=std::sqrt(err2/std::max(denom,1e-30));
    std::cout<<lane<<" M="<<m<<" relative_l2="<<rel<<" max_abs_error="<<errmax<<" max_ref="<<maxv<<"\n";
    // FP32 accumulation orders are different (CPU double reference vs MMA/reduction),
    // plus one half-rounded SiLU intermediate. Tight relative and absolute bounds.
    return rel<=0.003 && errmax<=0.0005f+0.005f*maxv;
}
}

int main(int argc,char** argv) {
    const bool host_only=argc==2 && std::string(argv[1])=="--host-only";
    if(argc!=1&&!host_only){std::cerr<<"usage: bench_cuda_q8_ffn_sm86 [--host-only]\n";return 2;}
    const auto wg=weights(I,H,7),wu=weights(I,H,11),wd=weights(H,I,13);
    const auto g=decode(wg,H),u=decode(wu,H),d=decode(wd,I);
    if(g.size()!=size_t(I)*H||u.size()!=g.size()||d.size()!=g.size()||
       !std::all_of(g.begin(),g.end(),[](float v){return std::isfinite(v);})||
       !std::all_of(g.begin(),g.begin()+32,[](float v){return v==0;}))return 1;
    if(host_only){std::cout<<"[PASS] synthetic Q8_0 CPU fixture\n";return 0;}
    const auto gpu=CudaFfnEngine::probe_best();
    if(!gpu.supports_native_ffn()){std::cout<<"[SKIP] no SM86 device\n";return 77;}
    LayerUploadDesc desc{0,kGgmlQ8_0,kGgmlQ8_0,kGgmlQ8_0,
        wg.data(),wg.size(),wu.data(),wu.size(),wd.data(),wd.size(),0};
    std::string error;
    unsetenv("STRATA_CUDA_SM86_Q8_FFN");
    {
        CudaFfnEngine off;
        if(!off.init(gpu.device_index,1,H,I,64,true,&error))return 1;
        if(off.upload_layer(desc,&error)){std::cerr<<"[FAIL] unqualified Q8 admission\n";return 1;}
    }
    setenv("STRATA_CUDA_SM86_Q8_FFN","1",1);
    setenv("STRATA_CUDA_SM86_CP_ASYNC_MT1","1",1);
    setenv("STRATA_CUDA_SM86_DUAL_SHAPE_GRAPH","1",1);
    setenv("STRATA_CUDA_SM86_TAIL48","1",1);
    CudaFfnEngine eng;
    if(!eng.init(gpu.device_index,1,H,I,64,true,&error)||!eng.upload_layer(desc,&error)||
       !eng.finalize_uploads(&error,16)) {
        std::cerr<<"[FAIL] Q8 startup: "<<error<<"\n";return 1;
    }
    for(int m:{1,2,16,17,32,33,48,49,64,65,129}) {
        std::vector<int8_t> q(static_cast<size_t>(m)*H);
        std::vector<float> scales(static_cast<size_t>(m)*(H/32)),block(scales.size());
        std::vector<uint16_t> x(q.size()),y16(q.size());
        std::vector<float> y(q.size()),yr(q.size()),yf(q.size()),yw(q.size());
        for(int r=0;r<m;++r)for(int b=0;b<H/32;++b) {
            const float scale=float(1+(r+b)%7)/1024.0f;
            scales[static_cast<size_t>(r)*(H/32)+b]=block[static_cast<size_t>(b)*m+r]=scale;
            for(int k=b*32;k<(b+1)*32;++k) {
                const size_t at=static_cast<size_t>(r)*H+k;
                q[at]=static_cast<int8_t>((r*17+k*31)%255-127);
                x[at]=fp32_to_fp16(float(q[at])*scale);
            }
        }
        const auto target=ref(g,u,d,x,m);
        using Launch=CudaFfnEngine::Launch;
        if(!eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,false,y.data(),nullptr,Launch::Direct)||
           !eng.run_layer_i8_batched(0,m,q.data(),block.data(),false,false,yr.data(),nullptr,Launch::Direct)||
           !eng.run_layer_f16(0,m,x.data(),yf.data())||
           !eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,true,y16.data())||
           y!=yr||!check(y,target,"Q8 i8",m)||!check(yf,target,"Q8 f16",m))return 1;
        for(size_t j=0;j<y16.size();++j)yw[j]=fp16_to_fp32(y16[j]);
        if(!check(yw,target,"Q8 out-f16",m))return 1;
        if(m==1||m==16) {
            const bool fp16=m==16;
            void* pin=fp16?static_cast<void*>(y16.data()):y.data();
            if(!eng.run_layer_i8_batched(0,m,q.data(),scales.data(),true,fp16,pin,nullptr,Launch::RequireReplay))return 1;
            if(fp16)for(size_t j=0;j<y16.size();++j)yw[j]=fp16_to_fp32(y16[j]);
            if(!check(fp16?yw:y,target,"Q8 graph",m))return 1;
        }
    }
    std::cout<<"[PASS] SM86 synthetic Q8_0 FFN\n";return 0;
}
