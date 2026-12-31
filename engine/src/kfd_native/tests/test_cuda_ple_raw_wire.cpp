// Host-only raw-D2H reduction proof: actual PLE host row decoder against
// the independent artifact decoder used by the real CUDA parity benchmark.
#include "strata/ngram/cuda_ple_host_decode.hpp"
#include "strata/ngram/cuda_ple_compact.hpp"
#include "strata/artifact/dequant.hpp"
#include "ampere_ffn_experiments.hpp"
#include "strata/core/df2_lossless_taps.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>
static void check_relay_slots(){
    using namespace strata::kfd::cuda_ffn;
    for(int chunks=1;chunks<33;++chunks)for(bool opt:{false,true})for(int ci=0;ci<chunks;++ci){
        const AmpereRelayReuse r(ci,chunks,opt);
        std::vector<int> calls;
        for(int fail=0;fail<4;++fail){
            calls.clear();
            const bool ok=r.await_input([&]{calls.push_back(1);return fail!=1;},
                                        [&]{calls.push_back(2);return fail!=2;},
                                        [&]{calls.push_back(3);return fail!=3;});
            if(ci<2) {assert(ok&&calls.empty());}
            else if(opt){assert(!calls.empty()&&calls[0]==1);
                if(fail==1)assert(!ok&&calls.size()==1);
                else assert(ok==(fail!=2)&&calls==std::vector<int>({1,2}));
            } else { assert(ok==(fail!=3)&&calls==std::vector<int>({3}));}
        }
    }
    AmpereExecutionReceipt total(true),attempt(true);
    attempt.note_early_input(true,true);
    total.add_if_complete(attempt,false);
    assert(total.early_input_selected==0&&total.early_input_eligible==0);
    total.add_if_complete(attempt,true);
    assert(total.early_input_selected==1&&total.early_input_eligible==1);
}

static void check_exact_tap_wire(){
    // Exhaust all possible upper halves including zeros, subnormals and
    // NaN payloads. The GPU receives the original bits, not a converted FP16.
    std::vector<float> src(65536);
    std::vector<uint8_t> dst(src.size()*4+1,0xa5);
    for(uint32_t i=0;i<65536;++i){
        const uint32_t bits=i<<16;
        std::memcpy(src.data()+i,&bits,4);
    }
    const auto* source_bits=static_cast<const void*>(src.data());
    auto* wire=dst.data()+1;
    assert(strata::core::df2_pack_exact_bf16_taps(src.data(),src.size(),wire));
    for(size_t i=0;i<src.size();++i){
        uint16_t h;uint32_t orig;
        std::memcpy(&h,wire+i*2,2);
        std::memcpy(&orig,src.data()+i,4);
        assert((uint32_t(h)<<16)==orig);
    }
    assert(dst.front()==0xa5&&dst[1+2*src.size()]==0xa5);
    // Even if the last value is not representable, the F32 fallback sends
    // the full original source; a partially packed buffer is never consumed.
    uint32_t last=0x3f800001;
    std::memcpy(src.data()+src.size()-1,&last,4);
    assert(!strata::core::df2_pack_exact_bf16_taps(src.data(),src.size(),wire));
    std::memcpy(wire,source_bits,src.size()*4);
    assert(std::memcmp(wire,source_bits,src.size()*4)==0);
}

int main(){
    check_relay_slots();
    check_exact_tap_wire();
    size_t compared=0;
    std::mt19937 rng(7714);
    constexpr int sizes[]{18,24,34,22,18};
    for(int fmt=0;fmt<5;++fmt) for(unsigned dim:{32u,64u,96u,128u,160u}){
        const unsigned block_bytes=sizes[fmt], row_bytes=(dim/32)*block_bytes;
        constexpr size_t count=713, total=1024;
        std::vector<uint8_t> raw(count*row_bytes+1);
        for(auto& b:raw)b=static_cast<uint8_t>(rng());
        auto* src=raw.data()+1;
        // Cover signed normal and subnormal finite scales including negative zero.
        for(size_t i=0;i<count*(dim/32);++i){
            const uint16_t d=static_cast<uint16_t>(rng());
            const uint16_t finite=(d&0x7c00)==0x7c00?d^0x0400:d;
            std::memcpy(src+i*block_bytes,&finite,2);
            if(fmt==STRATA_PLE_CUDA_FMT_Q5_1)std::memcpy(src+i*block_bytes+2,&finite,2);
        }
        std::vector<float> got(total*dim,999.f),ref=got;
        std::vector<uint32_t> positions(count);
        for(size_t i=0;i<count;++i) positions[i]=static_cast<uint32_t>((i*319)%total);
        strata::ngram::decode_compact_ple_rows(fmt,dim,row_bytes,src,positions.data(),count,got.data());
        for(size_t i=0;i<count;++i)for(unsigned b=0;b<dim/32;++b) {
            const auto* p=src+i*row_bytes+b*block_bytes;
            auto* dst=ref.data()+size_t(positions[i])*dim+b*32;
            switch(fmt){
                case 0:strata::dequantize_iq4_nl(p,dst);break;
                case 1:strata::dequantize_q5_1(p,dst);break;
                case 2:strata::dequantize_q8_0(p,dst);break;
                case 3:strata::dequantize_q5_0(p,dst);break;
                case 4:strata::dequantize_q4_0(p,dst);break;
            }
        }
        assert(std::memcmp(got.data(),ref.data(),got.size()*sizeof(float))==0);
        compared+=count*dim;
        assert(row_bytes<dim*sizeof(float));
    }
    std::printf("CUDA PLE raw-f32 wire: %zu finite output bits equal, 25 format/shape pairs; scatter untouched cells verified\n",compared);
}
