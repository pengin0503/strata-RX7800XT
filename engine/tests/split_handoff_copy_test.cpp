#include "strata/core/split_handoff_copy.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
using strata::kernels::MappedCopy;
namespace {
int launches=0, words=0, stream_id=0;
void transfer(void* dst,const void* src,int64_t n,void* stream) {
    assert(stream==&stream_id);
    assert(n>0);
    words+=static_cast<int>(n);
    std::memcpy(dst,src,static_cast<size_t>(n)*sizeof(float));
}
}
namespace strata::kernels {
void copy_from_mapped(float* dst,const float* src,int64_t n,void* stream) {
    ++launches; transfer(dst,src,n,stream);
}
void copy_from_mapped_multi(const MappedCopy* copies,int n,void* stream) {
    ++launches; assert(n==3);
    for(int i=0;i<n;++i) transfer(copies[i].dst,copies[i].src,copies[i].words,stream);
}
}
int main() {
    using namespace strata::core;
    for (int t : {1,3,8,32}) for(int n : {128,4096}) for (int hc : {4,8}) {
        const int a=t*hc*n,b=t*n,c=t*hc,total=a+b+c;
        std::vector<float> r(a),bo(b),inj(c),packed(total+8,-1),unr(a,-1),unb(b,-1),uni(c,-1);
        for(int i=0;i<a;++i) r[i]=float(i%211-105);
        for(int i=0;i<b;++i) bo[i]=float(i%71-35);
        for(int i=0;i<c;++i) inj[i]=float(i%31-15);
        for(bool multi : {false,true}) {
            launches=words=0;
            MappedCopy out[3]={{packed.data()+4,r.data(),a},{packed.data()+4+a,bo.data(),b},{packed.data()+4+a+b,inj.data(),c}};
            copy_split_handoff(out,&stream_id,multi);
            assert(launches==(multi?1:3) && words==total);
            assert(std::all_of(packed.begin(),packed.begin()+4,[](float v){return v==-1;}));
            assert(std::all_of(packed.end()-4,packed.end(),[](float v){return v==-1;}));
            launches=words=0;
            MappedCopy in[3]={{unr.data(),packed.data()+4,a},{unb.data(),packed.data()+4+a,b},{uni.data(),packed.data()+4+a+b,c}};
            copy_split_handoff(in,&stream_id,multi);
            assert(launches==(multi?1:3) && words==total);
            assert(unr==r && unb==bo && uni==inj);
        }
    }
    alignas(16) float x[32]={},y[32]={};
    for(int i=0;i<32;++i) x[i]=float(i+1);
    // Unsupported alignment must stay on the original three-launch path.
    MappedCopy ranges[3]={{y+1,x+1,4},{y+8,x+8,4},{y+16,x+16,4}};
    launches=words=0; copy_split_handoff(ranges,&stream_id,true);
    assert(launches==3 && words==12 && y[1]==x[1] && y[8]==x[8] && y[16]==x[16]);
    std::puts("PASS: 16 split shapes, both directions and policies, alignment fallback");
}
