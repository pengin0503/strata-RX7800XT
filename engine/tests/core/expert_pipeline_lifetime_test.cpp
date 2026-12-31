// Compile the actual pipeline methods with delayed DMA and injected driver
// failures. This fixture needs neither a GPU nor a HIP SDK.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#define STRATA_USE_HIP 1
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaStreamNonBlocking=1,cudaEventDisableTiming=1,
              cudaHostAllocDefault=0,cudaMemcpyHostToDevice=1;
struct Op { void* dst; const void* src; size_t n; };
struct MockStream { int dev; std::vector<Op> pending; };
struct MockEvent { MockStream* stream=nullptr; };
using cudaStream_t=MockStream*;
using cudaEvent_t=MockEvent*;
static int device=0, copies=0, allocs=0, frees=0, checks=0;
static bool fail_sync=false, fail_record=false, fail_copy=false, fail_device=false;
static int fail_alloc_at=-1;
static size_t pinned_bytes=0;
static MockStream* current_stream=nullptr;
static void check(bool v,const char* what){++checks;if(!v){std::fprintf(stderr,"FAIL: %s\n",what);std::exit(1);}}
static const char* cudaGetErrorString(int){return "injected";}
static int cudaGetDevice(int* d){*d=device;return 0;}
static int cudaStreamCreateWithFlags(cudaStream_t* s,int){*s=new MockStream{device,{}};current_stream=*s;return 0;}
static int cudaStreamSynchronize(cudaStream_t s){
    check(s&&s->dev==device,"sync on stream owner");
    if(fail_sync)return 2;
    for(auto& x:s->pending){if(x.src)std::memcpy(x.dst,x.src,x.n);else std::memset(x.dst,0,x.n);}
    s->pending.clear();return 0;
}
static int cudaStreamDestroy(cudaStream_t s){check(s->pending.empty()&&s->dev==device,"destroy after receipt");delete s;current_stream=nullptr;return 0;}
static int cudaEventCreateWithFlags(cudaEvent_t* e,int){*e=new MockEvent();return 0;}
static int cudaEventDestroy(cudaEvent_t e){delete e;return 0;}
static int cudaEventRecord(cudaEvent_t e,cudaStream_t s){if(fail_record)return 2;e->stream=s;return 0;}
static int cudaEventSynchronize(cudaEvent_t e){return cudaStreamSynchronize(e->stream);}
static int cudaHostAlloc(void** p,size_t n,int){
    if(allocs==fail_alloc_at)return 2;
    auto* sz=static_cast<size_t*>(std::malloc(n+sizeof(size_t)));*sz=n;*p=sz+1;
    ++allocs;pinned_bytes+=n;return 0;
}
static int cudaFreeHost(void* p){
    check(!current_stream||current_stream->pending.empty(),"free after receipt");
    auto* sz=static_cast<size_t*>(p)-1;pinned_bytes-=*sz;++frees;std::free(sz);return 0;
}
static int cudaMemcpyAsync(void* d,const void* p,size_t n,int,cudaStream_t s){
    check(s->dev==device,"submit on owner");s->pending.push_back({d,p,n});++copies;return fail_copy?2:0;
}
static int cudaMemsetAsync(void* d,int v,size_t n,cudaStream_t s){check(v==0,"tail zero");s->pending.push_back({d,nullptr,n});return 0;}
namespace strata::core {
struct OnDevice {
    int previous=device;
    bool good=true;
    explicit OnDevice(int d){if(d>=0&&d!=device){if(fail_device)good=false;else device=d;}}
    ~OnDevice(){device=previous;}
    bool ok()const{return good;}
};
struct BlobPart {const uint8_t* p;uint64_t n,at;};
static bool resolve_slot(uint8_t* base,int64_t live,int64_t blob,const std::vector<uint64_t>&,int32_t slot,uint8_t*& dst,size_t& cap){
    if(slot<0||slot>=live)return false;dst=base+blob*slot;cap=(size_t)blob;return true;
}
static bool validate_slot_fill(uint8_t* dst,size_t cap,int32_t,int64_t,const uint8_t* src,int64_t bytes,const char*,size_t& n,std::string&){
    if(!dst||!src||bytes>(int64_t)cap)return false;n=bytes>0?(size_t)bytes:cap;return true;
}
struct VmmRange {};
static bool backed_parts(const VmmRange* vmm,const uint8_t*,const BlobPart*,int,size_t,size_t,std::string&){
    check(vmm==nullptr,"ordinary arena fixture (no VMM)");
    return true;
}
struct ExpertCache {
    std::unique_ptr<VmmRange> vmm_;
    static constexpr int kPipeRing=8;
    void* pipe_stream_=nullptr;
    void* pipe_ev_[kPipeRing]={};
    uint8_t* pipe_buf_[kPipeRing]={};
    size_t pipe_buf_bytes_=0;
    int pipe_idx_=0,pipe_device_=-1;
    bool pipe_needs_drain_=false,pipe_armed_[kPipeRing]={};
    bool sealed_=false;
    uint8_t* base_;
    int64_t live_slots_=1,slots_=1,blob_;
    std::vector<uint64_t> off_;
    int64_t fills_=0;
    ExpertCache(uint8_t* p,size_t n):base_(p),blob_(n){}
    static void sealed_write(const char*,int32_t){std::abort();}
    bool prepare_pipelined_fill(size_t,std::string&);
    bool submit_pipelined_fill(uint8_t*,size_t,const BlobPart*,int,size_t,size_t,bool,std::string&);
    bool fill_slot_pipelined(int32_t,const uint8_t*,std::string&,int64_t);
    bool fill_slot_pipelined_parts(int32_t,const BlobPart*,int,std::string&);
    bool drain_pipelined_fills(std::string&);
    ~ExpertCache(){std::string e;check(drain_pipelined_fills(e),"fixture drain");}
};
#include "../../src/core/expert_pipelined_fill.inl"
}
int main(){
    using namespace strata::core;
    std::array<uint8_t,4096> dst;dst.fill(0xee);
    std::array<uint8_t,128> src;src.fill(0x34);
    std::string err;
    {
        ExpertCache cache(dst.data(),dst.size());
        check(cache.fill_slot_pipelined(0,src.data(),err,17),"small blob in large slot");
        check(pinned_bytes==8*64&&copies==1,"ring capacity follows payload not maximum slot");
        check(cache.drain_pipelined_fills(err)&&!pinned_bytes,"drain exact");
        for(int i=0;i<17;++i)check(dst[i]==0x34,"payload preserved");
        check(dst[17]==0&&dst[528]==0&&dst[529]==0xee,"same bounded tail clear");
        dst.fill(0xee);
        const BlobPart parts[]={{src.data(),5,100},{nullptr,0,0},{src.data()+5,5,5},{src.data()+10,5,103}};
        const int before=copies;
        check(cache.fill_slot_pipelined_parts(0,parts,4,err)&&copies==before+3,"noncontiguous and overlap copied in order");
        check(cache.drain_pipelined_fills(err),"part drain");
        auto expected=dst;expected.fill(0xee);
        for(const auto& p:parts)if(p.n)std::memcpy(expected.data()+p.at,p.p,(size_t)p.n);
        std::memset(expected.data()+108,0,512);
        check(dst==expected,"untouched holes remain untouched");
        dst.fill(0xee);
        const BlobPart runs[]={{src.data(),7,100},{nullptr,0,~uint64_t{0}},
                               {src.data()+9,13,107},{src.data()+25,3,300},
                               {src.data()+29,9,303}};
        const int before_runs=copies;
        check(cache.fill_slot_pipelined_parts(0,runs,5,err)&&copies==before_runs+2,
              "packed staging coalesces adjacent destination ranges even after a hole");
        check(cache.drain_pipelined_fills(err),"coalesced parts drain");
        expected.fill(0xee);
        for(const auto& p:runs) if(p.n)std::memcpy(expected.data()+p.at,p.p,(size_t)p.n);
        std::memset(expected.data()+312,0,512);
        check(dst==expected,"coalesced runs exact extents");
    }
    {
        ExpertCache cache(dst.data(),dst.size());
        check(cache.fill_slot_pipelined(0,src.data(),err,64),"pending fill");
        const int before=frees;
        fail_sync=true;
        check(!cache.drain_pipelined_fills(err)&&frees==before&&pinned_bytes==512,"failed fence retains all storage");
        check(!cache.fill_slot_pipelined(0,src.data(),err,16)&&frees==before,"failed receipt blocks next submit");
        fail_sync=false;
        check(cache.fill_slot_pipelined(0,src.data(),err,16),"retry drains before reuse");
        fail_record=fail_sync=true;
        check(!cache.fill_slot_pipelined(0,src.data(),err,16)&&pinned_bytes==512,"failed recording retains possibly borrowed storage");
        fail_record=fail_sync=false;
        check(cache.fill_slot_pipelined(0,src.data(),err,16),"failed recording retry");
        fail_copy=fail_sync=true;
        check(!cache.fill_slot_pipelined(0,src.data(),err,16)&&pinned_bytes==512,"failed async submission retains possibly borrowed storage");
        fail_copy=fail_sync=false;
        device=1;fail_device=true;
        check(!cache.drain_pipelined_fills(err)&&pinned_bytes==512,"wrong owner cannot release buffers");
        fail_device=false;
        check(cache.drain_pipelined_fills(err)&&device==1&&!pinned_bytes,"owner drain restores caller device");
        device=0;
    }
    {
        ExpertCache cache(dst.data(),dst.size());
        fail_alloc_at=allocs+3;fail_sync=false;
        check(!cache.fill_slot_pipelined(0,src.data(),err,16)&&!pinned_bytes,"partial allocation cleaned");
        fail_alloc_at=-1;
        check(cache.fill_slot_pipelined(0,src.data(),err,16),"retry complete ring allocation");
        for(int i=0;i<40;++i)check(cache.fill_slot_pipelined(0,src.data(),err,16),"wrapped ring index");
        check(cache.pipe_idx_>=0&&cache.pipe_idx_<cache.kPipeRing,"bounded circular index");
    }
    check(!pinned_bytes,"all allocations released");
    std::printf("ExpertCache pipeline: %d checks passed\n",checks);
}
