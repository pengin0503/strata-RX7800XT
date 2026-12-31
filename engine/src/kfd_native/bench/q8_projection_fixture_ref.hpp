// Model-free fixture reference only: the generated weights/activations are
// dyadic and fit the FP32 exact-integer range even for a full K=1024 dot.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <optional>
#include <vector>
#include <utility>

namespace strata::kfd::fixture {
inline constexpr int q8_n=80, q8_k=1024, q8_max_m=512, q8_quarters=4;
class Block32ProjectionReference {
    std::vector<int32_t> partials_;
    explicit Block32ProjectionReference(std::vector<int32_t>&& p):partials_(std::move(p)) {}
public:
    static std::optional<Block32ProjectionReference> build(const uint8_t* raw,const uint16_t* activations,bool q4=false) {
        std::vector<int16_t> w(q8_n*q8_k);
        std::vector<int8_t> a(q8_max_m*q8_k);
        const size_t block_bytes=q4?18:34;
        for(int n=0;n<q8_n;++n)for(int b=0;b<q8_k/32;++b){
            const auto* block=raw+(size_t(n)*(q8_k/32)+b)*block_bytes;
            uint16_t bits;std::memcpy(&bits,block,2);
            int scale8=0;
            if(bits==0x3400)scale8=2;
            else if(bits==0xb000)scale8=-1;
            else if((bits&0x7c00)!=0x7c00)return std::nullopt; // not the fixture's dyadic scale
            for(int j=0;j<32;++j){
                const int code=q4?int((block[2+j%16]>>(j>=16?4:0))&15u)-8:
                    int(block[2+j])- (block[2+j]>=128?256:0);
                w[size_t(n)*q8_k+b*32+j]=static_cast<int16_t>(scale8*code);
            }
        }
        for(size_t i=0;i<a.size();++i){
            const float x=static_cast<float>(std::bit_cast<_Float16>(activations[i]))*8.f;
            if(!std::isfinite(x)||x<-4.f||x>4.f||x!=std::trunc(x))return std::nullopt;
            a[i]=static_cast<int8_t>(x);
        }
        // Products are integer units of 1/64. Their absolute total is at
        // most 1024*256*4 < 2^24, so the original sequential float sum
        // and any sum of these quarter-dots are identically representable.
        std::vector<int32_t> sums(size_t(q8_max_m)*q8_n*q8_quarters);
        for(int m=0;m<q8_max_m;++m)for(int n=0;n<q8_n;++n){
            auto* partial=sums.data()+(size_t(m)*q8_n+n)*q8_quarters;
            const auto* row_w=w.data()+size_t(n)*q8_k;
            const auto* row_a=a.data()+size_t(m)*q8_k;
            for(int q=0;q<q8_quarters;++q){
                int32_t accum=0;
                for(int k=q*256;k<(q+1)*256;++k)accum+=int32_t(row_w[k])*row_a[k];
                partial[q]=accum;
            }
        }
        return Block32ProjectionReference(std::move(sums));
    }
    float at(int m,int n,int splits,int split) const noexcept {
        const auto* partial=partials_.data()+(size_t(m)*q8_n+n)*q8_quarters;
        int32_t sum=0;
        for(int q=q8_quarters*split/splits;q<q8_quarters*(split+1)/splits;++q)sum+=partial[q];
        return float(sum)*(1.f/64.f);
    }
};
}
