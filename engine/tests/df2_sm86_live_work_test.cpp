// Host oracle: exercise the exact grouping callback used by the CUDA runner.
#include "strata/kernels/df2_sm86_live_work.hpp"
#include <cassert>
#include <cstring>
#include <vector>
#include "strata/core/df2_lossless_taps.hpp"
#include "strata/core/cuda_dflash2_packet.hpp"
#include <cstdint>
#include <limits>
#include <algorithm>
#include <cmath>
#include <utility>

int main() {
    using namespace strata::kernels;
    float input[]{0.5f,-1.25f,2.f};
    for (int n=1;n<=3;++n) for(int mask=0;mask<(1<<n);++mask) {
        float scales[3]{1.f,2.f,4.f};
        float out[3][4]{};
        Df2Mat m[3]{};
        for(int i=0;i<n;++i)m[i]={&scales[i],out[i],i+1,bool(mask&(1<<i))};
        bool seen[3]{};
        int calls=0;
        df2_dispatch_wire_groups(m,n,[&](const Df2Mat* group,int count) {
            ++calls;
            assert(count>0);
            for(int j=0;j<count;++j) {
                assert(group[j].q4==group[0].q4);
                const int id=group[j].n_out-1;
                assert(!seen[id] && group[j].w==&scales[id]);
                seen[id]=true;
                for(int k=0;k<group[j].n_out;++k)
                    group[j].y[k]=input[k]*(*static_cast<const float*>(group[j].w))+(group[j].q4?4.f:8.f);
            }
        });
        assert(calls==((mask==0||mask==(1<<n)-1)?1:2));
        for(int i=0;i<n;++i) {
            assert(seen[i] && out[i][i+1]==0.f);
            for(int j=0;j<=i;++j)assert(out[i][j]==input[j]*scales[i]+((mask&(1<<i))?4.f:8.f));
        }
    }
    for(int nh:{12,16,32,36})for(int window:{1,64,128,129,1024,2048})
        for(bool skip:{false,true})for(bool tight:{false,true}) {
            const int chunks=df2_part_chunks(window,skip,tight);
            const auto count=df2_part_elems(nh,window,skip,tight);
            assert(chunks>=1 && chunks<=17);
            assert(count==size_t(chunks)*(tight || nh/4>8?nh/4:8)*32*130);
            for(int a:{0,15,window-1,2048,247999}) {
                const int live=skip?df2_live_attention_chunks(a,window):17;
                assert(live<=chunks && (size_t(live)*(nh/4)*32*130)<=count);
            }
        }
    int32_t ids[]{0,1,2,3}, remap[]{0,2,2,1}, bad[]{0,4};
    assert(df2_vocab_map(4,4,ids)==Df2VocabMap::identity);
    assert(df2_vocab_map(4,4,remap)==Df2VocabMap::explicit_ids);
    assert(df2_vocab_map(2,4,bad)==Df2VocabMap::invalid);
    assert(df2_vocab_map(4,4,nullptr)==Df2VocabMap::identity);
    assert(df2_vocab_map(5,4,nullptr)==Df2VocabMap::invalid);
    std::vector<float> words(65536+16);
    for(size_t i=0;i<words.size();++i){uint32_t v=uint32_t(i)<<16;std::memcpy(&words[i],&v,4);}
    std::vector<uint8_t> got(2*words.size()+16), expected=got;
    for(int shift=0;shift<8;++shift) for(size_t n: {0u,1u,7u,8u,31u,32u,33u,65536u}) {
        assert(strata::core::df2_pack_exact_bf16_taps_scalar(words.data()+shift,n,expected.data()+shift));
        assert(strata::core::df2_pack_exact_bf16_taps(words.data()+shift,n,got.data()+shift));
        assert(got==expected);
    }
    for(int i=0;i<72;++i){
        uint32_t v=(uint32_t(i)<<16)|1u;std::memcpy(&words[i],&v,4);
        assert(!strata::core::df2_pack_exact_bf16_taps(words.data(),72,got.data()));
        v&=~0xffffu;std::memcpy(&words[i],&v,4);
    }
    using Geo=strata::core::Df2CudaPackGeometry;
    assert(!Geo::make(1536,12,3,128,4096,16,5,2048,1000).valid());
    for(int h:{512,1024,1536,2048,2560,3072})
        assert(Geo::make(h,12,3,128,4096,16,5,2048,1000,true).valid());
    assert(Geo::make(3072,36,3,128,4096,16,5,2048,1000,true).valid());
    assert(!Geo::make(1536,12,2,128,4096,16,5,2048,1000,true).valid());
    assert(!Geo::make(3584,12,3,128,4096,16,5,2048,1000,true).valid());
    assert(!Geo::make(1536,65532,16383,128,4096,16,5,2048,1000,true).valid());
    // Replay all physical stripes; compare against a single independent global sort.
    for(size_t n:{262143u,262145u,1048593u}) {
        std::vector<std::pair<float,int>> reference,merged;
        for(int block=0;block<64;++block){
            const int begin=int(n*block/64),end=int(n*(block+1)/64);
            for(int lane=0;lane<256;++lane){
                Df2WideStripe stripe;
                for(int i=begin+lane;i<end;i+=256) {
                    const float v=i%127==9?std::numeric_limits<float>::quiet_NaN():
                        i%19==0?-std::numeric_limits<float>::infinity():
                        i%317==3?std::numeric_limits<float>::infinity():float(i%997);
                    stripe.offer(v,i);
                    if(v> -std::numeric_limits<float>::infinity())reference.emplace_back(v,i);
                }
                for(int j=0;j<stripe.size;++j)merged.emplace_back(stripe.score[j],stripe.id[j]);
            }
        }
        auto cmp=[](const auto& a,const auto& b){return a.first>b.first || (a.first==b.first && a.second<b.second);};
        std::partial_sort(reference.begin(),reference.begin()+16,reference.end(),cmp);
        std::partial_sort(merged.begin(),merged.begin()+16,merged.end(),cmp);
        assert(std::equal(reference.begin(),reference.begin()+16,merged.begin()));
    }
}
