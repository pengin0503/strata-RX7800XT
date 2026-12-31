// Exercise production batching with a mocked registration lifetime and counters.
#include "strata/core/dma_batch.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"DMA batch line %d: %s\n",__LINE__,#x);std::abort();}}while(false)
int main(){
    using namespace strata::core;using namespace batch_mock;
    constexpr int n=513;
    std::array<uint8_t,n> source{},out{};
    std::array<const uint8_t*,n> src{};
    for(int i=0;i<n;++i){source[i]=static_cast<uint8_t>((i*31)%251);src[i]=&source[(i*37)%n];}
    auto same=[&](int a=0,int b=513){for(int i=a;i<b;++i)CHECK(out[i]==*src[i]);};
    for(int mode=0;mode<=2;++mode){
        reset();out.fill(0);
        CHECK(copy_expert_blobs(out.data(),src.data(),n,1,nullptr,mode)==cudaSuccess);
        same();CHECK(batch_calls==(mode?4:0) && single_calls==(mode?1:n));
        if(mode)CHECK((groups==std::vector<size_t>{128,128,128,128}));
    }
    reset();out.fill(0);fail_batch=2;
    CHECK(copy_expert_blobs(out.data(),src.data(),n,1,nullptr,1)==cudaSuccess);
    same();CHECK(batch_calls==4 && single_calls==129);
    reset();out.fill(0);fail_alias=src[129];
    CHECK(copy_expert_blobs(out.data(),src.data(),n,1,nullptr,1)==cudaSuccess);
    same();CHECK(batch_calls==3 && single_calls==129);
    reset();out.fill(0);fail_batch=2;fail_single=8;
    CHECK(copy_expert_blobs(out.data(),src.data(),n,1,nullptr,1)!=cudaSuccess);
    same(0,135);CHECK(batch_calls==2 && single_calls==8);
    // Same numeric host pointer remapped by another session; per-submission
    // lookup must not reuse a stale registration alias.
    const uint8_t a=5,b=13,c=21;
    const uint8_t* repeat[2]={&a,&a};
    uint8_t two[2]={};
    reset();aliases[&a]=&b;
    CHECK(copy_expert_blobs(two,repeat,2,1,nullptr,1)==0 && two[0]==b && two[1]==b && alias_calls==1);
    aliases[&a]=&c;
    CHECK(copy_expert_blobs(two,repeat,2,1,nullptr,1)==0 && two[0]==c && two[1]==c && alias_calls==2);
    // Empty descriptors consume no driver call or alias and leave holes alone.
    void* ds[4]={nullptr,two,nullptr,two+1};
    const void* ss[4]={nullptr,&a,nullptr,&b};
    size_t sz[4]={0,1,0,1};
    reset();CHECK(copy_blobs(ds,ss,sz,4,nullptr,1)==0 && batch_calls==1 && alias_calls==2 && !single_calls);
    CHECK(two[0]==a && two[1]==b);
    reset();CHECK(copy_blobs(ds,ss,sz,4,nullptr,0)==0 && single_calls==2 && !alias_calls);
    sz[3]=0;reset();CHECK(copy_blobs(ds,ss,sz,4,nullptr,1)==0 && single_calls==1 && !alias_calls);
    std::puts("DMA batch: 513 individual calls -> 4 batches + 1 call; alias lifetime, sparse descriptors, partial failures exact");
}
