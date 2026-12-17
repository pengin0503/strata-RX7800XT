// Keep the mock's host assertions active in Release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/split_handoff_copy.hpp"
#include "strata/prefill/mixed_prefill_handoff.hpp"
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
static void mixed_prefill_contract() {
    using namespace strata::prefill;
    assert(mixed_prefill_stage(0, 40, 40, false, false, false) == MixedPrefillStage::local);
    for (int cut = 0; cut <= 40; ++cut) {
        const auto producer = mixed_prefill_stage(0, cut, 40, false, true, false);
        const auto consumer = mixed_prefill_stage(cut, 40, 40, true, false, false);
        assert((producer == MixedPrefillStage::producer) == (cut >= 2 && cut < 40));
        assert((consumer == MixedPrefillStage::consumer) == (cut >= 2 && cut < 40));
    }
    assert(mixed_prefill_stage(2, 30, 40, true, true, false) == MixedPrefillStage::invalid);
    assert(mixed_prefill_stage(2, 40, 40, true, false, true) == MixedPrefillStage::invalid);
    assert(mixed_prefill_stage(2, 30, 40, true, false, false) == MixedPrefillStage::invalid);
    assert(!mixed_prefill_span(0, 0, 8192));
    assert(!mixed_prefill_span(-1, 1, 8192));
    assert(!mixed_prefill_span(0, 1, INT64_MAX));
    assert(!mixed_prefill_span(INT64_MAX - 1, 2, INT64_MAX - 1));
    assert(!mixed_prefill_span(8191, 2, 8192));
    assert(mixed_prefill_span(8191, 1, 8192) && mixed_prefill_span(0, 8192, 8192));
    for (int n : {1, 4095, 4096, 4097, 8191, 8192}) {
        int seen = 0;
        for (int at=0; at<n; at+=4096) {
            const int rows = std::min(4096, n-at);
            assert(mixed_prefill_span(at, rows, n));
            seen += rows;
        }
        assert(seen == n);
    }
}

static void mixed_prefill_ahead_contract() {
    using namespace strata::prefill;
    assert(!mixed_prefill_ahead_enabled(nullptr));
    for (const char* spelling : {"", "0", "2", "01", "true", "1 "})
        assert(!mixed_prefill_ahead_enabled(spelling));
    assert(mixed_prefill_ahead_enabled("1"));
    // Exact future chunk from the active plan: ordinary, ragged, first-chunk
    // adjustment, 8K and 32K read segments. Never ask the plan at the end.
    for (int64_t cap : {128, 512, 4096, 8192})
        for (int64_t n : {1, 127, 128, 129, 4095, 4096, 4097, 8191, 8192, 8193, 32768, 32769})
            for (int64_t warm : {0, 63, 127})
                for (int floor : {0, 128, 1536}) {
                    auto plan = [=](int64_t at) -> int64_t {
                        assert(at >= 0 && at < n);
                        return std::min(n - at, at == 0 && warm > 0 ? warm : cap);
                    };
                    auto checked_plan = [&](int64_t at) -> int64_t {
                        assert(at != 0);
                        return plan(at);
                    };
                    for (int64_t at = 0, rows = 0; at < n; at += rows) {
                        rows = plan(at);
                        const int64_t planned = at + rows == n ? 0 : plan(at + rows);
                        const int64_t want = planned < floor && planned > 100 ? 0 : planned;
                        assert(mixed_prefill_next_rows(at, rows, n, cap, floor, 100, checked_plan) == want);
                    }
                }
    int calls = 0;
    const auto counted = [&](int64_t) { ++calls; return int64_t{17}; };
    assert(mixed_prefill_next_rows(-1, 1, 64, 64, 0, 0, counted) == 0);
    assert(mixed_prefill_next_rows(0, 0, 64, 64, 0, 0, counted) == 0);
    assert(mixed_prefill_next_rows(64, 1, 64, 64, 0, 0, counted) == 0);
    assert(mixed_prefill_next_rows(INT64_MAX - 1, 2, INT64_MAX, 64, 0, 0, counted) == 0);
    assert(calls == 0);
    assert(mixed_prefill_next_rows(INT64_MAX - 2, 1, INT64_MAX, 64, 0, 0, counted) == 0);
    assert(mixed_prefill_next_rows(0, 32, 64, 16, 0, 0, counted) == 0);
    assert(mixed_prefill_next_rows(0, 32, 64, 64, 18, 16, counted) == 0);
    assert(mixed_prefill_next_rows(0, 32, 64, 64, 18, 17, counted) == 17);
    assert(mixed_prefill_next_rows(0, 32, 64, 64, 17, 0, counted) == 17);
    assert(calls == 5);
}

int main() {
    mixed_prefill_contract();
    mixed_prefill_ahead_contract();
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
    std::puts("PASS: mixed prefill stage, span and ahead contracts; 16 split shapes, both directions and policies, alignment fallback");
}
