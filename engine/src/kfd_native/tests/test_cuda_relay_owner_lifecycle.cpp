// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Linux CUDA 13 SDK fixture; intercept allocation and completion only. No numerical kernel oracle.
#include "cuda_ffn_sm86.hpp"
#include <cuda_runtime_api.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
using namespace strata::kfd::cuda_ffn;
struct Heap{
    std::map<void*,size_t> map;
    size_t live{},peak{},acquired{},retired{},attempt{};int failat{-1};bool failfree{};
    cudaError_t alloc(void** out,size_t n){if(++attempt==size_t(failat))return cudaErrorMemoryAllocation;auto* p=std::malloc(n);assert(p);map[p]=n;*out=p;live+=n;acquired+=n;peak=std::max(live,peak);return cudaSuccess;}
    cudaError_t release(void* p){if(failfree){failfree=false;return cudaErrorUnknown;}auto i=map.find(p);assert(i!=map.end());live-=i->second;retired+=i->second;map.erase(i);free(p);return cudaSuccess;}
    void verify(RelayOwnerReading r,bool known=true){assert(r.known==known&&r.live==live&&r.peak==peak&&r.acquired==acquired&&r.retired==retired); peak=live;acquired=retired=0;}
} device,pinned;
bool failed_fence=false;
size_t nextid=1,copies=0;
extern "C" {
cudaError_t cudaMalloc(void** p,size_t b){return device.alloc(p,b);}
cudaError_t cudaHostAlloc(void** p,size_t b,unsigned){return pinned.alloc(p,b);}
cudaError_t cudaFree(void* p){return device.release(p);}
cudaError_t cudaFreeHost(void* p){return pinned.release(p);}
cudaError_t cudaGetDevice(int* p){*p=0;return cudaSuccess;}
cudaError_t cudaSetDevice(int x){return x==0?cudaSuccess:cudaErrorInvalidDevice;}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p,int){*p={};p->major=8;p->minor=6;return cudaSuccess;}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* p,unsigned){*p=reinterpret_cast<cudaStream_t>(++nextid);return cudaSuccess;}
cudaError_t cudaStreamDestroy(cudaStream_t){return cudaSuccess;}
cudaError_t cudaEventCreate(cudaEvent_t* p){*p=reinterpret_cast<cudaEvent_t>(++nextid);return cudaSuccess;}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* p,unsigned){return cudaEventCreate(p);}
cudaError_t cudaEventDestroy(cudaEvent_t){return cudaSuccess;}
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t){return cudaSuccess;}
cudaError_t cudaEventSynchronize(cudaEvent_t){return cudaSuccess;}
cudaError_t cudaStreamSynchronize(cudaStream_t){return cudaSuccess;}
cudaError_t cudaDeviceSynchronize(){return failed_fence?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaFuncSetAttribute(const void*,cudaFuncAttribute,int){return cudaSuccess;}
cudaError_t cudaGetLastError(){return cudaSuccess;}
cudaError_t cudaStreamBeginCapture(cudaStream_t,cudaStreamCaptureMode){return cudaErrorStreamCaptureUnsupported;}
cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t bytes,cudaMemcpyKind,cudaStream_t){std::memcpy(dst,src,bytes);copies+=bytes;return cudaSuccess;}
// A host-only resource test: deliberately do not dispatch GPU kernels.
unsigned __cudaPushCallConfiguration(dim3,dim3,size_t,cudaStream_t){return 1;}
}
int main(){
    CudaFfnEngine e;
    auto check=[&](bool kd=true,bool kp=true){
       assert(e.vram_used_bytes()==device.live);
       const auto r=e.finish_owner_phase();device.verify(r.device,kd);pinned.verify(r.pinned,kp);
       assert(r.host.known);return r;
    };
    uint64_t table=0;
    constexpr int H=256,I=256;const size_t qb=256*144,lb=32*210;
    std::vector<uint8_t> weight(qb,42);LayerUploadDesc up{0,12,12,12,weight.data(),qb,weight.data(),qb,weight.data(),qb,0};
    for(bool compact:{false,true})for(bool pipeline:{false,true})for(bool borrow:{false,true}){
        setenv("STRATA_CUDA_SM86_COMPACT_SCRATCH",compact?"1":"0",1);
        setenv("STRATA_CUDA_SM86_LAYER_UPLOAD_PIPE",pipeline?"1":"0",1);
        setenv("STRATA_CUDA_SM86_LM_BORROW_STAGE",borrow?"1":"0",1);
        assert(e.init(0,2,H,I,1));auto start=check();table=start.host.live;assert(table>0);
        up.layer_idx=0;assert(e.upload_layer(up));auto w=check();
        const size_t wanted=borrow?8ull*1024*1024:qb*(pipeline?2:1);
        assert(w.pinned.acquired==wanted);
        up.layer_idx=1;assert(e.upload_layer(up));auto w2=check();assert(w2.pinned.acquired==0);
        assert(e.upload_lm_head_q6k(weight.data(),32,32,1.0));auto lm=check();
        assert(lm.pinned.retired==(borrow?0:lb));
        assert(lm.device.retired==(borrow?0:lb));
        assert(e.finalize_uploads());auto fin=check();assert(fin.pinned.retired==wanted);
        failed_fence=true;e.destroy();assert(!e.cleanup_complete()&&!e.initialized());auto blocked=check();assert(blocked.host.live==table && blocked.device.live>0);
        failed_fence=false;pinned.failfree=true;e.destroy();assert(!e.cleanup_complete());auto partial=check(true,false);assert(partial.pinned.live>0 && partial.host.live==table);
        e.destroy();assert(e.cleanup_complete());auto done=check(true,false);assert(done.pinned.live==0 && done.host.retired==table && done.host.live==0);
        assert(check().device.live==0);
    }
    // Partial init: every failed allocation index should clean up what actually succeeded.
    for(int failed=1;failed<=8;++failed){
        pinned.failat=int(pinned.attempt)+failed;assert(!e.init(0,1,H,I,1));auto p=check();
        assert(p.pinned.live==0 && p.device.live==0 && p.host.live==0);
    }
    // Pure vocabulary route allocates no FFN table, stream staging or device scratch.
    pinned.failat=-1;
    for(bool pipe:{false,true}) {
        setenv("STRATA_CUDA_SM86_LM_STAGE_PIPE",pipe?"1":"0",1);
        assert(e.init_lm_only(0,H));
        auto only=check();assert(!only.device.live && !only.pinned.live && !only.host.live);
        assert(e.upload_lm_head_q6k(weight.data(),32,0,1.0));
        auto uploaded=check();
        assert(uploaded.device.live==CudaLmSlice::make(H,32,0).device_bytes && !uploaded.host.live);
        assert(uploaded.pinned.peak==uploaded.pinned.live+lb);
        // A failed rebind free must not forget that pointer or publish a new slice.
        device.failfree=true;
        assert(!e.upload_lm_head_q6k(weight.data(),32,32,1.0) && !e.lm_head_ready());
        const auto prior=check(false);assert(prior.device.live==lb);
        e.destroy();const auto done=check(false);assert(done.device.live==0);
        assert(check().device.known);
    }
    setenv("STRATA_CUDA_SM86_COMPACT_SCRATCH","0",1);
    assert(e.init(0,1,6656,256,32,true));auto unused=check();e.destroy();(void)check();
    assert(e.init_lm_only(0,6656));auto narrow=check();e.destroy();(void)check();
    assert(!narrow.device.live && !narrow.pinned.live && !narrow.host.live);
    std::printf("LM-only initialization at H=6656: FFN device/pinned/table %llu/%llu/%llu -> 0/0/0 bytes\n",
        (unsigned long long)unused.device.live,(unsigned long long)unused.pinned.live,(unsigned long long)unused.host.live);
    printf("owner lifetimes: 8 compact/pipeline/borrow runs, 8 partial init failures, copy payloads=%zu, table=%llu, tiny pin old=8388608 now=%zu\n",copies,(unsigned long long)table,qb);
}
