// Model-free exact row operator parity. Run --bench for paired before/after measurements.
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace sq=strata::quant;
int main(int argc,char**) {
    const bool bench=argc>1;
    int failures=0;
    uint32_t rng=185293;
    for (int id : {6,7,12,13,41,35,34,19,29}) {
        auto type=static_cast<sq::Type>(id);
        const auto* t=sq::type_info(type);
        const int blocks=bench ? (1<<20)/t->blck : 127;
        const int n=t->blck*blocks;
        const auto dec=sq::prepare_f32_row_decoder(type,n);
        if (!dec) return 1;
        std::vector<uint8_t> raw(1+dec.row_bytes());
        for (auto& b:raw) {rng=rng*1664525+1013904223;b=uint8_t(rng>>24);}
        constexpr uint16_t scales[]={0x3c00,0x8000,1,0x7bff,0xb7bb,0xfc00,0x7e9a,0x7c00,0xfe3a};
        for(int b=0;b<blocks;++b) {
            auto* block=raw.data()+1+b*t->bytes;
            if(id==29) continue; // IQ1_M's split scale is distributed over four words.
            const uint16_t d=bench ? 0xb7bb:scales[b%9], m=bench ? 0x42ab:scales[(b/9)%9];
            std::memcpy(block+(id==35?64:id==34?52:0),&d,2);
            if(id==7 || id==12 || id==13) std::memcpy(block+2,&m,2);
        }
        std::vector<float> oracle(n), out(n+2,-52.f);
        if(!sq::dequant_row(type,raw.data()+1,oracle.data(),n) || !dec.decode(raw.data()+1,out.data()+1) ||
            std::memcmp(out.data()+1,oracle.data(),size_t(n)*4) || out.front()!=-52.f || out.back()!=-52.f) {
            std::printf("wire %d parity failed\n",id); ++failures;
        }
        if (bench) {
            std::array<double,9> times{};
            // Timed input is a normally aligned tensor (the parity pass intentionally is not).
            std::vector<uint8_t> aligned(raw.begin()+1,raw.end());
            for(auto& us:times) {
                const auto start=std::chrono::steady_clock::now();
                for(int k=0;k<24;++k) dec.decode(aligned.data(),out.data()+1);
                us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/24;
            }
            if(std::memcmp(out.data()+1,oracle.data(),size_t(n)*4)) ++failures;
            std::sort(times.begin(),times.end()); std::printf("%s %.2f us\n",t->name,times[4]);
        }
    }

    {
        constexpr size_t rows=7,cols=64;
        auto q=sq::prepare_f32_row_decoder(sq::Type::Q5_0,cols);
        const auto wb=q.row_bytes(), ss=wb+3, ds=cols+5;
        std::vector<uint8_t> b(ss*(rows-1)+wb);
        for(auto& v:b){rng=rng*1664525+1013904223;v=uint8_t(rng>>24);}
        std::vector<float> wanted(ds*(rows-1)+cols,-89),out=wanted;
        for(size_t r=0;r<rows;++r) q.decode(b.data()+r*ss,wanted.data()+r*ds);
        for(int fail=0;fail<5;++fail) {
            if(q.decode_strided(b.data(),b.size()-(fail==0),fail==2?wb-1:ss,out.data(),
                  out.size()-(fail==1),fail==3?cols-1:ds,fail==4?SIZE_MAX:rows) ||
               !std::all_of(out.begin(),out.end(),[](float v){return v==-89;})) ++failures;
        }
        if(!q.decode_strided(b.data(),b.size(),ss,out.data(),out.size(),ds,rows) ||
           std::memcmp(out.data(),wanted.data(),out.size()*4)) ++failures;
    }

    // Frozen wire values shared with the independent Python conversion path.
    for(int id:{9,15,41}) {
        const int n=id==9?32:id==15?256:128;
        const auto dec=sq::prepare_f32_row_decoder(static_cast<sq::Type>(id),n);
        if(!dec) return 1;
        std::vector<uint8_t> payload(1+dec.row_bytes());
        auto* b=payload.data()+1;
        std::vector<float> y(n);
        if(id==41) {
            b[1]=0x3c;b[2]=0x81;
            dec.decode(b,y.data());
            for(int j=0;j<n;++j) failures+=(y[j]!=(j==0||j==7?1.f:-1.f));
        } else {
            if(id==9){b[1]=0x40;b[2]=b[3]=0xff;}
            else {b[3]=0x40;std::memset(b+260,0xff,32);}
            b[4]=0x80;b[5]=0x7f;
            dec.decode(b,y.data());
            for(int j=0;j<n;++j) failures+=(y[j]!=(j==0?-256.f:j==1?254.f:0.f));
        }
    }

    // Every signed 16-bit pattern and the entire I8 domain convert exactly,
    // even on an odd byte boundary. No quantized dot/activation capability implied.
    for (int id : {24,25}) {
        const size_t w=id-23, n=65536;
        std::vector<uint8_t> b(1+w*n);
        std::vector<float> wanted(n),got(n);
        for(size_t i=0;i<n;++i) {
            if(w==1) {int8_t v=static_cast<int8_t>(i); std::memcpy(b.data()+1+i,&v,1); wanted[i]=v;}
            else {int16_t v=static_cast<int16_t>(i); std::memcpy(b.data()+1+2*i,&v,2); wanted[i]=v;}
        }
        const auto dec=sq::prepare_f32_row_decoder(static_cast<sq::Type>(id),n);
        if(!dec || dec.row_bytes()!=n*w || !dec.decode(b.data()+1,got.data()) ||
           std::memcmp(got.data(),wanted.data(),n*4)) {std::printf("integer decode %d failed\n",id); ++failures;}
    }
    std::printf("prepared wire operators: %d failures\n",failures);
    return failures!=0;
}
