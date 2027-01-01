#include "../engine/src/kfd_native/bench/q8_projection_fixture_ref.hpp"
#include <chrono>
#include <iostream>
#include <vector>
using namespace strata::kfd::fixture;
int check(Block32Format fmt){
    const size_t block_bytes=raw_bytes(fmt);
    std::vector<uint8_t>w(size_t(q8_n)*q8_k/32*block_bytes);
    std::vector<uint16_t>a(size_t(q8_max_m)*q8_k);
    fill_fixture_inputs(w.data(),a.data(),fmt);
    const auto start=std::chrono::steady_clock::now();
    auto ref=Block32ProjectionReference::build(w.data(),a.data(),fmt);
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
                // Independent float decode; reconstruct both affine
                // components and round exactly where the GPU WMMA operand does.
                const bool affine=fmt==Block32Format::Q4_1;
                const int q=block[(affine?4:2)+(fmt==Block32Format::Q8_0?k%32:k%16)];
                const int nibble=(q>>((k%32>=16)?4:0))&15u;
                const int d=fmt==Block32Format::Q8_0?(q<128?q:q-256):
                    fmt==Block32Format::IQ4_NL?iq4_values[nibble]:fmt==Block32Format::Q4_0?nibble-8:nibble;
                float min=0.f;
                if(affine){
                    uint16_t min_bits;std::memcpy(&min_bits,block+2,2);
                    min=static_cast<float>(std::bit_cast<_Float16>(min_bits));
                }
                const float weight=static_cast<float>(static_cast<_Float16>(
                    (std::isfinite(scale)?scale:0.f)*float(d)+(std::isfinite(min)?min:0.f)));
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
    if(Block32ProjectionReference::build(w.data(),a.data(),fmt))return 3;
    w[0]=first;w[1]=second;a[0]=0x3c00;
    if(Block32ProjectionReference::build(w.data(),a.data(),fmt))return 4;
    std::cout<<format_name(fmt)<<" ref "<<comparisons<<" exact comparisons; precompute_ms="
             <<std::chrono::duration<double,std::milli>(ready-start).count()<<" legacy_ms="
             <<std::chrono::duration<double,std::milli>(done-ready).count()<<"\n";
    return 0;
}
int main(){
    {
        std::vector<uint8_t>w(size_t(q8_n)*q8_k/32*18);
        std::vector<uint16_t>a(size_t(q8_max_m)*q8_k);
        for(int flip:{0,1,2,15,16}){
            signed_zero_q4_inputs(w.data(),a.data(),flip);
            if(a[0]!=0xb800||a[1]!=(flip==1?0x8000:0)||a[2]!=(flip==2?0x8000:0))return 5;
            auto ref=Block32ProjectionReference::build(w.data(),a.data(),Block32Format::Q4_0);
            if(!ref)return 6;
            for(int n=0;n<q8_n;++n)if(std::bit_cast<uint32_t>(ref->at(0,n,1,0))!=0x3e000000u)return 7;
        }
        ProjectionDiff d;d.add(-0.f,+0.f,0.f,0,0,0);
        if(d.passed()||d.bit_diff!=1||d.old_cpu||d.new_cpu)return 8;
        d.add(0.125f,std::bit_cast<float>(0x3dffffffu),0.125f,0,1,0);
        d.add(std::bit_cast<float>(old_poison),std::bit_cast<float>(new_poison),1.f,1,0,0);
        if(d.unwritten!=1||d.nonfinite!=1||d.old_cpu!=1||d.new_cpu!=2||d.first.col!=0)return 9;
        ProjectionDiff ok;ok.add(0.125f,0.125f,0.125f,0,0,0);if(!ok.passed())return 10;
    }

    for(auto fmt:{Block32Format::Q8_0,Block32Format::Q4_0,Block32Format::IQ4_NL,Block32Format::Q4_1}){
        const int rc=check(fmt);if(rc)return rc;
    }
    return 0;
}
