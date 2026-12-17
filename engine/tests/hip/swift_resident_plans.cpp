// Physical-only parity for the native Swift verify planner. Exit 77 off gfx1101.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace {
using namespace strata::kernels;
constexpr int kCap = 64, kVocab = 256, k = 8;
constexpr int kPtr = (4 + (kCap + 1) + 2 * kCap + 1) & ~1;
constexpr int kPlanWords = kPtr + 5 * kCap + 16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

template<class T>
auto alloc(size_t n) {
    T* dst = nullptr;
    ck(cudaMalloc((void**) &dst, sizeof(T) * n), "allocate parity input");
    return dst;
}

template<class F>
auto capture(cudaStream_t cs, F fn) {
    cudaGraph_t g{};
    cudaGraphExec_t out{};
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
    fn();
    ck(cudaStreamEndCapture(cs, &g), "end capture");
    ck(cudaGraphInstantiate(&out, g, 0), "instantiate");
    ck(cudaGraphDestroy(g), "destroy graph");
    return out;
}

uint32_t advance(uint32_t& seed) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed;
}

struct Snap {
    std::array<int32_t,kPlanWords> plan;
    uint32_t err;
    std::array<int32_t,k> ids;
    std::array<float,k> weights;
    bool same(const Snap& b) const {
        return plan == b.plan && err == b.err && ids == b.ids &&
            std::memcmp(weights.data(), b.weights.data(), sizeof(weights)) == 0;
    }
};
}

int main() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.warpSize != 32 || !gfx_arch_is(p.gcnArchName,"gfx1101")) return 77;
    for (const char* flag : {"STRATA_HIP_ROUTER_OLD", "STRATA_HIP_ROUTER_LOGIT_FIRST", "STRATA_HIP_ROUTER_FAST_EXP",
                             "STRATA_MOE_DECOUPLED_K1", "STRATA_MOE_DECOUPLED_K2"}) ::unsetenv(flag);
    cudaStream_t cs{};
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    auto *logits = alloc<float>(kVocab), *weights = alloc<float>(k);
    auto *ids = alloc<int32_t>(kCap), *res = alloc<int32_t>(kVocab), *plan = alloc<int32_t>(kPlanWords);
    auto* err = alloc<uint32_t>(1);
    auto* base = alloc<uint8_t>(kVocab * 64);
    auto* offsets = alloc<unsigned long long>(kVocab);
    std::array<unsigned long long,kVocab> h_off;
    for (size_t i=0; i<h_off.size(); ++i) h_off[i]=64 * (h_off.size() - 1 - i);
    ck(cudaMemcpy(offsets, h_off.data(), sizeof(h_off), cudaMemcpyHostToDevice), "slot offsets");

    auto execute = [&](cudaGraphExec_t g) {
        ck(cudaMemsetAsync(plan, 0xab, sizeof(int32_t)*kPlanWords, cs), "sentinel plan");
        ck(cudaMemsetAsync(err, 0, sizeof(*err), cs), "reset error");
        ck(cudaGraphLaunch(g,cs), "replay");
        Snap s;
        ck(cudaMemcpyAsync(s.plan.data(),plan,sizeof(s.plan),cudaMemcpyDeviceToHost,cs), "copy plan");
        ck(cudaMemcpyAsync(&s.err,err,sizeof(s.err),cudaMemcpyDeviceToHost,cs), "copy plan error");
        ck(cudaMemcpyAsync(s.ids.data(),ids,sizeof(s.ids),cudaMemcpyDeviceToHost,cs), "copy IDs");
        ck(cudaMemcpyAsync(s.weights.data(),weights,sizeof(s.weights),cudaMemcpyDeviceToHost,cs), "copy weights");
        ck(cudaStreamSynchronize(cs), "published plan");
        return s;
    };
    std::array<int32_t,kVocab> h_res;
    std::array<int32_t,kCap> h_ids;
    std::array<float,kVocab> h_logits;
    uint32_t seed=815741u;
    int cases=0;
    for (bool direct : {true,false}) {
        const auto* slot_offsets = direct ? nullptr : offsets;
        const auto std_t1=capture(cs,[&]{
            router_top10(logits,1,kVocab,k,ids,weights,cs);
            resident_plan(ids,k,k,res,kVocab,base,slot_offsets,64,plan,kCap,nullptr,0,cs,err);
        });
        const auto new_t1=capture(cs,[&]{
            const SwiftRouterT1Plan p1{res,base,slot_offsets,64,plan,kCap,err};
            check(try_swift_router_t1_plan(logits,ids,weights,kVocab,k,p1,cs), "T1 fused route is reachable");
        });
        for(int mode=0;mode<512;++mode){
            for(int i=0;i<kVocab;++i){
                h_res[i]=(mode&4)?-1:i;
                const float v=float(int(advance(seed)%1031)-515)/16.0f;
                switch(mode&3){
                    case 0: h_logits[i]=v; break;
                    case 1: h_logits[i]=i%5 ? 1.0f : 1.0f+0x1p-22f; break;
                    case 2: h_logits[i]=std::numeric_limits<float>::quiet_NaN(); break;
                    default: h_logits[i]=i%7 ? -std::numeric_limits<float>::infinity() : v; break;
                }
            }
            ck(cudaMemcpy(res,h_res.data(),sizeof(h_res),cudaMemcpyHostToDevice),"T1 offsets");
            ck(cudaMemcpy(logits,h_logits.data(),sizeof(h_logits),cudaMemcpyHostToDevice),"T1 logits");
            const auto a=execute(std_t1),b=execute(new_t1);
            check(a.same(b), "T1 oracle: exact weights, IDs, resident plan, guards and untouched words");
            check(b.err==uint32_t((mode&4)!=0), "T1 invalid slots fail closed");
            ++cases;
        }
        ck(cudaGraphExecDestroy(std_t1),"destroy old T1"); ck(cudaGraphExecDestroy(new_t1),"destroy new T1");
        for(int T=4;T<=8;++T) for(bool all:{true,false}) {
            const auto stock=capture(cs,[&]{
                if(all) resident_plan(ids,T*k,k,res,kVocab,base,slot_offsets,64,plan,kCap,nullptr,0,cs,err);
                else resident_hits_plan(ids,T*k,k,res,kVocab,base,slot_offsets,64,plan,kCap,cs);
            });
            const auto masked=capture(cs,[&]{
                check(try_swift_resident_plan_mask(ids,T*k,res,base,slot_offsets,64,plan,kCap,err,all,cs),
                      "mask route is reachable");
            });
            for(int repeat=0;repeat<128;++repeat) {
                for(int i=0;i<kVocab;++i) h_res[i]=((repeat&1)&&i%2==0)?-1:i;
                for(int i=0;i<kCap;++i) h_ids[i]=int(advance(seed)%((repeat&2)?11u:256u));
                if (repeat&4) h_ids[0]=-1;
                ck(cudaMemcpy(res,h_res.data(),sizeof(h_res),cudaMemcpyHostToDevice),"group residency");
                ck(cudaMemcpy(ids,h_ids.data(),sizeof(h_ids),cudaMemcpyHostToDevice),"group IDs");
                const auto a=execute(stock),b=execute(masked);
                check(a.plan==b.plan && a.err==b.err, "mask oracle: same ordered plan and unchanged words");
                ++cases;
            }
            ck(cudaGraphExecDestroy(stock),"destroy stock"); ck(cudaGraphExecDestroy(masked),"destroy candidate");
        }
    }
    ck(cudaFree(logits),"cleanup"); ck(cudaFree(weights),"cleanup");
    ck(cudaFree(ids),"cleanup"); ck(cudaFree(res),"cleanup"); ck(cudaFree(plan),"cleanup"); ck(cudaFree(err),"cleanup");
    ck(cudaFree(base),"cleanup"); ck(cudaFree(offsets),"cleanup"); ck(cudaStreamDestroy(cs),"cleanup");
    std::printf("Swift resident plan parity: %d stock-vs-candidate graph pairs, including invalid-slot and partial-hit guards\n",cases);
}
