// Exercise the production Foresight implementation with deliberately deferred
// copies: submitting an operation does NOT prove the borrowed bytes were read.
// No GPU or CUDA/ROCm SDK is needed for this fault-injection fixture.
#include "strata/core/foresight_swap.hpp"
#include "strata/core/device_error_exit.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>

using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorNotReady=1, cudaStreamNonBlocking=1,
              cudaEventDisableTiming=1,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
struct MockCopy { void* dst; const void* src; size_t size; };
struct MockStream { std::mutex mu; std::vector<MockCopy> pending; };
struct MockEvent { MockStream* stream=nullptr; };
using cudaStream_t=MockStream*;
using cudaEvent_t=MockEvent*;
static std::atomic<int> calls{0}, event_waits{0}, stream_waits{0}, allocs{0};
static std::atomic<bool> fail_record{false}, fail_copy{false}, fail_dev{false},
                         pause_worker{false}, worker_entered{false};
static thread_local int current_device=0;
static const char* cudaGetErrorString(int) {return "injected";}
static int cudaGetLastError(){return 0;}
static int cudaSetDevice(int dev){if(fail_dev)return 2; current_device=dev;return 0;}
static int cudaMalloc(void** p,size_t bytes){++allocs;*p=std::malloc(bytes);return *p?0:2;}
static int cudaFree(void* p){std::free(p);return 0;}
static int cudaStreamCreateWithFlags(cudaStream_t* s,int){*s=new MockStream();return 0;}
static int cudaStreamDestroy(cudaStream_t s){if(!s->pending.empty())std::abort();delete s;return 0;}
static int cudaEventCreateWithFlags(cudaEvent_t* e,int){*e=new MockEvent();return 0;}
static int cudaEventDestroy(cudaEvent_t e){delete e;return 0;}
static int cudaMemcpyAsync(void* dst,const void* src,size_t bytes,int,cudaStream_t s){
    std::lock_guard<std::mutex> lk(s->mu);s->pending.push_back({dst,src,bytes});
    ++calls;return fail_copy.exchange(false)?2:0;  // even an error may have borrowed bytes
}
static int cudaEventRecord(cudaEvent_t e,cudaStream_t s){if(fail_record.exchange(false))return 2;e->stream=s;return 0;}
static int cudaStreamQuery(cudaStream_t s){std::lock_guard<std::mutex> lk(s->mu);return s->pending.empty()?0:1;}
static int cudaEventQuery(cudaEvent_t e){return e->stream?cudaStreamQuery(e->stream):2;}
static int cudaStreamSynchronize(cudaStream_t s){
    ++stream_waits;std::lock_guard<std::mutex> lk(s->mu);
    for(const auto& c:s->pending)std::memcpy(c.dst,c.src,c.size);
    s->pending.clear();return 0;
}
static int cudaEventSynchronize(cudaEvent_t e){++event_waits;return cudaStreamSynchronize(e->stream);}
namespace strata::platform {
void name_this_thread(const char*) {worker_entered=true;while(pause_worker)std::this_thread::yield();}
}
namespace strata::kernels::cpu {
struct MockLayout {bool native=true;std::vector<uint64_t> bytes{4};uint64_t blob_bytes(int64_t l)const{return bytes[(size_t)l];}};
static MockLayout layout;
const MockLayout& expert_layout(){return layout;}
}
namespace strata::core {
struct OnDevice {
    int err=0, previous=current_device;
    explicit OnDevice(int d){if(d!=current_device)err=cudaSetDevice(d);}
    ~OnDevice(){current_device=previous;}
    bool ok()const{return !err;}
};
bool parse_env_long(const char* e,long& out){char* end=nullptr;out=std::strtol(e,&end,10);return end!=e&&!*end;}
bool expert_source_env_bool(const char*,bool b){return b;}
class ExpertSource {
public:
    std::array<std::array<uint8_t,4>,4> bytes{{{{1,2,3,4}},{{5,6,7,8}},{{9,10,11,12}},{{13,14,15,16}}}};
    bool pinned(int64_t,int32_t){return true;}
    const uint8_t* blob(int64_t,int32_t e){return bytes[(size_t)e].data();}
};
#include "../../src/core/expert_source_foresight.inl"
}
static int checks=0;
static void check(bool v,const char* what){++checks;if(!v){std::fprintf(stderr,"FAIL: %s\n",what);std::exit(1);}}
template<class F> static void wait_for(F f){
    using namespace std::chrono_literals;
    const auto until=std::chrono::steady_clock::now()+2s;
    while(!f()&&std::chrono::steady_clock::now()<until)std::this_thread::yield();
    check(f(),"worker progress");
}
int main(){
    using namespace strata::core;
    std::string err;
    {
        ExpertSource src;ForesightSwap fs;
        check(fs.init(1,1,4,{0},{0},err),"issue fixture init");
        const auto orig=src.bytes[0];fs.note_miss(&src,0,0);
        wait_for([&]{return fs.slot[0].issued.load();});
        check(cudaEventQuery((cudaEvent_t)fs.slot[0].ev)==cudaErrorNotReady,"DMA truly outstanding");
        int before=event_waits;fs.hold(0,0);
        src.bytes[0].fill(99); // the caller immediately rewrites this RAM place
        check(event_waits==before+1 && std::memcmp((void*)fs.slot[0].dptr,orig.data(),4)==0,"hold proves source read before RAM rewrite");
        unsigned long long ptr=0;check(!fs.take(0,0,ptr),"dropped device slot never served");
    }
    {
        pause_worker=true;worker_entered=false;
        ExpertSource src;ForesightSwap fs;
        check(fs.init(1,1,4,{0},{0},err),"queued fixture init");wait_for([&]{return worker_entered.load();});
        int before=calls;fs.note_miss(&src,0,0);fs.hold(0,0);fs.unhold(0,0);
        src.bytes[0].fill(99);pause_worker=false;
        fs.completed=8;fs.note_miss(&src,0,1);
        wait_for([&]{return fs.slot[0].issued.load();});
        check(calls==before+1,"queued dropped DMA canceled, only replacement submitted");
    }
    {
        ExpertSource src;ForesightSwap fs;
        check(fs.init(2,1,4,{0},{0},err),"verify fixture init");fs.verify=true;
        fs.note_miss(&src,0,0);wait_for([&]{return fs.slot[0].issued.load();});
        cudaStreamSynchronize((cudaStream_t)fs.card_stream[0]);
        fs.completed=8;fs.note_miss(&src,0,1); // scans first landed slot, chooses empty second
        wait_for([&]{return fs.slot[1].issued.load();});
        cudaStreamSynchronize((cudaStream_t)fs.card_stream[0]);
        unsigned long long ptr=0;check(fs.take(0,0,ptr)&&fs.verify_ok==1,"candidate scan cannot bypass read-back verification");
        cudaStreamSynchronize((cudaStream_t)fs.card_stream[0]);
        fail_copy=true;check(!fs.take(0,1,ptr)&&fs.verify_bad==1&&!fs.take(0,1,ptr),"failed read-back drains and never publishes ready");
        check(cudaStreamQuery((cudaStream_t)fs.card_stream[0])==cudaSuccess,"failed read-back leaves no borrowed storage");
    }
    for(bool record:{false,true}){
        ExpertSource src;ForesightSwap fs;check(fs.init(1,1,4,{0},{0},err),"failure fixture init");
        const auto orig=src.bytes[0];int before=stream_waits;
        if(record)fail_record=true;else fail_copy=true;
        fs.note_miss(&src,0,0);wait_for([&]{return fs.failed.load();});
        fs.hold(0,0);src.bytes[0].fill(99);
        check(stream_waits==before+1 && std::memcmp((void*)fs.slot[0].dptr,orig.data(),4)==0,"submission/record failure drains before disabling");
        unsigned long long ptr=0;check(!fs.take(0,0,ptr),"failed content never served");
    }
    {
        int before=allocs;
        strata::kernels::cpu::layout.bytes={UINT64_MAX};
        ForesightSwap fs;check(!fs.init(2,1,4,{0},{0},err)&&allocs==before,"invalid model byte geometry rejected before allocation");
        strata::kernels::cpu::layout.bytes={4};
        ForesightSwap bad;fail_dev=true;check(!bad.init(1,1,4,{0},{1},err)&&allocs==before,"owner selection failure allocates nothing");fail_dev=false;
    }
    std::printf("foresight DMA lifetime: %d checks passed\n",checks);
}
