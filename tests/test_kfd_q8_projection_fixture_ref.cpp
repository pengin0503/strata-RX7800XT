#include "../engine/src/kfd_native/bench/q8_projection_fixture_ref.hpp"
#include <chrono>
#include <iostream>
#include <vector>
using namespace strata::kfd::fixture;
int check(bool q4){
    const size_t block_bytes=q4?18:34;
    std::vector<uint8_t>w(size_t(q8_n)*q8_k/32*block_bytes);
    std::vector<uint16_t>a(size_t(q8_max_m)*q8_k);
    for(int n=0;n<q8_n;++n)for(int b=0;b<q8_k/32;++b){
        auto* block=w.data()+(size_t(n)*(q8_k/32)+b)*block_bytes;
        uint16_t scale=(n+b)%31==0?0x7e00:((n+b)%2?0x3400:0xb000);
        std::memcpy(block,&scale,2);
        if(q4)for(int j=0;j<16;++j)block[2+j]=uint8_t(
            ((n*19+b*31+j*11)&15)|(((n*23+b*5+j*7)&15)<<4));
        else for(int j=0;j<32;++j)block[2+j]=uint8_t((n*19+b*31+j*11)&255);
    }
    for(int m=0;m<q8_max_m;++m)for(int k=0;k<q8_k;++k)
        a[size_t(m)*q8_k+k]=std::bit_cast<uint16_t>(static_cast<_Float16>(float((m*11+k*5)%9-4)*.125f));
    const auto start=std::chrono::steady_clock::now();
    auto ref=Block32ProjectionReference::build(w.data(),a.data(),q4);
    const auto ready=std::chrono::steady_clock::now();
    if(!ref)return 1;
    uint64_t comparisons=0;
    for(int m:{1,8,16,17,31,32,64,128,512})for(int s:{1,2,4}){
        if(m>64&&s>1)continue;
        for(int row=0;row<m;++row)for(int sk=0;sk<s;++sk)for(int n=0;n<q8_n;++n){
            float expected=0.f;
            for(int k=(q8_k/256*sk/s)*256;k<(q8_k/256*(sk+1)/s)*256;++k){
                auto* block=w.data()+(size_t(n)*(q8_k/32)+k/32)*block_bytes;
                uint16_t bits;std::memcpy(&bits,block,2);
                const float scale=static_cast<float>(std::bit_cast<_Float16>(bits));
                const int d=q4?int((block[2+k%16]>>((k%32>=16)?4:0))&15u)-8:
                                   int(static_cast<int8_t>(block[2+k%32]));
                const float weight=std::isfinite(scale)?scale*float(d):0.f;
                expected+=weight*static_cast<float>(std::bit_cast<_Float16>(a[size_t(row)*q8_k+k]));
            }
            if(ref->at(row,n,s,sk)!=expected)return 2;
            ++comparisons;
        }
    }
    const auto done=std::chrono::steady_clock::now();
    // Nonfixture finite scale and nonfixture activation must refuse the exact-int shortcut.
    const uint16_t bad=0x3c00;
    auto first=w[0],second=w[1];
    std::memcpy(w.data(),&bad,2);
    if(Block32ProjectionReference::build(w.data(),a.data(),q4))return 3;
    w[0]=first;w[1]=second;a[0]=0x3c00;
    if(Block32ProjectionReference::build(w.data(),a.data(),q4))return 4;
    std::cout<<(q4?"Q4":"Q8")<<" ref "<<comparisons<<" exact comparisons; precompute_ms="
             <<std::chrono::duration<double,std::milli>(ready-start).count()<<" legacy_ms="
             <<std::chrono::duration<double,std::milli>(done-ready).count()<<"\n";
    return 0;
}
int main(){const int q8=check(false);return q8?q8:check(true);}
