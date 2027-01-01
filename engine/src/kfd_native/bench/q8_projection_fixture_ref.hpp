// Model-free fixture reference only: the generated weights/activations are
// dyadic and fit the FP32 exact-integer range even for a full K=1024 dot.
#pragma once
#include "strata/quant/iq4nl_codebook.h"
#include <bit>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <optional>
#include <vector>
#include <utility>

namespace strata::kfd::fixture {
inline constexpr int q8_n=80, q8_k=1024, q8_max_m=512, q8_quarters=4;
enum class Block32Format : uint32_t { Q4_0=2,Q4_1=3,Q8_0=8,IQ4_NL=20 };
inline constexpr int8_t iq4_values[16]={STRATA_IQ4NL_CODEBOOK_VALUES};
inline constexpr size_t raw_bytes(Block32Format fmt) noexcept {
    return fmt==Block32Format::Q8_0?34:fmt==Block32Format::Q4_1?20:18;
}
inline constexpr size_t scale_bytes(Block32Format fmt) noexcept {
    return fmt==Block32Format::Q4_1?4:2;
}
inline constexpr const char* format_name(Block32Format fmt) noexcept {
    switch(fmt){
        case Block32Format::Q8_0:return "Q8_0";
        case Block32Format::Q4_0:return "Q4_0";
        case Block32Format::Q4_1:return "Q4_1";
        case Block32Format::IQ4_NL:return "IQ4_NL";
    }
    return "unknown";
}
inline constexpr int code(const uint8_t* block,int j,Block32Format fmt) noexcept {
    const size_t off=scale_bytes(fmt);
    if(fmt==Block32Format::Q8_0){
        const int b=block[off+size_t(j)];
        return b-(b>=128?256:0);
    }
    const int nibble=(block[off+size_t(j%16)]>>(j>=16?4:0))&15u;
    return fmt==Block32Format::IQ4_NL?iq4_values[nibble]:
           fmt==Block32Format::Q4_0?nibble-8:nibble;
}
inline void fill_fixture_inputs(uint8_t* raw,uint16_t* a,Block32Format fmt) {
    const size_t block_bytes=raw_bytes(fmt), off=scale_bytes(fmt);
    for(int n=0;n<q8_n;++n)for(int b=0;b<q8_k/32;++b){
        auto* block=raw+(size_t(n)*(q8_k/32)+b)*block_bytes;
        const uint16_t scale=(n+b)%31==0?0x7e00:((n+b)%2?0x3400:0xb000);
        std::memcpy(block,&scale,2);
        if(fmt==Block32Format::Q4_1){
            // Exercise independent nonfinite d/min sanitation, including
            // both nonfinite, and positive/negative affine minima.
            const uint16_t min=(n+b)%23==0?0x7c00:((n+b)%2?0xb400:0x3000);
            std::memcpy(block+2,&min,2);
        }
        if(fmt==Block32Format::Q8_0)
            for(int j=0;j<32;++j)block[off+size_t(j)]=uint8_t((n*19+b*31+j*11)&255);
        else
            for(int j=0;j<16;++j)block[off+size_t(j)]=uint8_t(
                ((n*19+b*31+j*11)&15)|(((n*23+b*5+j*7)&15)<<4));
    }
    for(int m=0;m<q8_max_m;++m)for(int k=0;k<q8_k;++k)
        a[size_t(m)*q8_k+k]=std::bit_cast<uint16_t>(static_cast<_Float16>(float((m*11+k*5)%9-4)*.125f));
}
// Board V1 repro without gdb or line-number breakpoints. Unit dot is
// exactly +0.125; only the bit sign of the selected zero input changes.
// All rows are initialized, so M/S/direct comparisons use the same data.
inline void signed_zero_q4_inputs(uint8_t* raw,uint16_t* a,int flip_k) {
    for(int n=0;n<q8_n;++n){
        const int i=n%16;
        auto negative=[&](int k){
            if(!k)return true;
            switch(n/16){
            case 0:return k<=i; case 1:return k>=16&&k<16+i;
            case 2:return k>=32&&k<32+i;case 3:return k>=q8_k-i;
            default:return k==i;
            }
        };
        for(int b=0;b<q8_k/32;++b){
            auto* block=raw+(size_t(n)*(q8_k/32)+b)*18;
            block[0]=0;block[1]=0x34;
            for(int j=0;j<16;++j)block[2+j]=uint8_t((negative(b*32+j)?7:8)|
                                                      ((negative(b*32+16+j)?7:8)<<4));
        }
    }
    for(int r=0;r<q8_max_m;++r){
        auto* row=a+size_t(r)*q8_k;
        std::fill_n(row,q8_k,uint16_t(0));
        row[0]=0xb800;
        if(flip_k>0&&flip_k<q8_k)row[flip_k]=0x8000;
    }
}

// Deliberately use a distinct sentinel per output. Never reinterpret an
// unwritten/nonfinite value as agreement. Numeric CPU and bitwise device
// comparisons are separate; a shared wrong result is not a passing fixture.
inline constexpr uint32_t old_poison=0x7fc0a16a,new_poison=0x7fc0a32a;
struct ProjectionDiff {
    struct Example {int row{-1},col{-1},split{-1};uint32_t old{},fresh{},cpu{};} first{};
    uint64_t compared{},bit_diff{},old_cpu{},new_cpu{},nonfinite{},unwritten{};
    long double e2{},r2{}; double max_abs{};
    void add(float old,float fresh,float cpu,int row,int col,int split) noexcept {
        auto ob=std::bit_cast<uint32_t>(old),nb=std::bit_cast<uint32_t>(fresh),cb=std::bit_cast<uint32_t>(cpu);
        const bool undef=ob==old_poison||nb==new_poison;
        const bool invalid=(ob&0x7fffffff)>=0x7f800000||(nb&0x7fffffff)>=0x7f800000;
        ++compared;bit_diff+=ob!=nb;unwritten+=undef;nonfinite+=invalid;
        old_cpu+=old!=cpu;new_cpu+=fresh!=cpu;
        if(!invalid){
            const double de=double(fresh)-cpu;max_abs=std::max(max_abs,std::abs(de));
            e2+=de*de;r2+=double(cpu)*cpu;
        }
        if(first.row<0&&(invalid||ob!=nb||old!=cpu||fresh!=cpu))first={row,col,split,ob,nb,cb};
    }
    bool passed() const noexcept {return compared && first.row<0;}
};
class Block32ProjectionReference {
    std::vector<int32_t> partials_;
    explicit Block32ProjectionReference(std::vector<int32_t>&& p):partials_(std::move(p)) {}
public:
    static std::optional<Block32ProjectionReference> build(const uint8_t* raw,const uint16_t* activations,Block32Format fmt=Block32Format::Q8_0) {
        std::vector<int16_t> w(q8_n*q8_k);
        std::vector<int8_t> a(q8_max_m*q8_k);
        const size_t block_bytes=raw_bytes(fmt);
        // All finite fixture scale/min values are multiples of 1/8
        // and any produced weight is exactly representable as FP16.
        auto unit8=[](uint16_t bits)->std::optional<int>{
            if(bits==0x3400)return 2;
            if(bits==0xb000)return -1;
            if(bits==0x3000)return 1;
            if(bits==0xb400)return -2;
            if((bits&0x7c00)==0x7c00)return 0;
            return std::nullopt;
        };
        for(int n=0;n<q8_n;++n)for(int b=0;b<q8_k/32;++b){
            const auto* block=raw+(size_t(n)*(q8_k/32)+b)*block_bytes;
            uint16_t bits;std::memcpy(&bits,block,2);
            const auto scale8=unit8(bits);
            if(!scale8)return std::nullopt;
            int min8=0;
            if(fmt==Block32Format::Q4_1){
                std::memcpy(&bits,block+2,2);
                const auto minimum=unit8(bits);
                if(!minimum)return std::nullopt;
                min8=*minimum;
            }
            for(int j=0;j<32;++j)
                w[size_t(n)*q8_k+b*32+j]=static_cast<int16_t>(*scale8*code(block,j,fmt)+min8);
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
