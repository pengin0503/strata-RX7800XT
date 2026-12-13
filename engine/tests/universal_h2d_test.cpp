// Exercise the production staging ring with deferred DMA, including failed submissions.
// No SDK, GPU, model, filesystem access or changes to the process environment.
#include "strata/core/expert_cache.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #c); std::abort(); } } while (0)
namespace {
using strata::core::BlobPart;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaHostAllocDefault = 0, cudaStreamNonBlocking = 1;
constexpr int cudaEventDisableTiming = 2, cudaMemcpyHostToDevice = 3;
struct Stream { int owner; };
struct Event { int seq = -1; };
using cudaStream_t = Stream*;
using cudaEvent_t = Event*;
struct Transfer { void* dst; const void* src; size_t n; };
std::deque<Transfer> dma;
int legacy_wait = -1, legacy_sync = 0;
int current = 0, submitted = 0, completed = 0, waits = 0, drains = 0, allocations = 0;
int fail_copy = -1;
bool fail_record = false, fail_sync = false, fail_wait = false, fail_tail = false;
size_t pinned = 0;
struct OnDevice {
    int prev = current;
    explicit OnDevice(int d) { if (d >= 0) current = d; }
    ~OnDevice() { current = prev; }
};
const char* cudaGetErrorString(int) { return "injected"; }
int cudaGetDevice(int* d) { *d = current; return 0; }
int cudaStreamCreateWithFlags(Stream** s, int) { *s = new Stream{current}; return 0; }
int cudaStreamDestroy(Stream* s) { CHECK(s->owner == current && dma.empty()); delete s; return 0; }
int cudaEventCreateWithFlags(Event** e, int) { *e = new Event; return 0; }
int cudaEventDestroy(Event* e) { delete e; return 0; }
int cudaHostAlloc(void** p, size_t n, int) {
    CHECK(!pinned && n <= (52u << 20));
    pinned = n;
    ++allocations;
    // Deliberately return a misaligned address.
    *p = static_cast<uint8_t*>(std::malloc(n + 1)) + 1;
    return 0;
}
int cudaFreeHost(void* p) {
    CHECK(dma.empty() && pinned);
    pinned = 0;
    std::free(static_cast<uint8_t*>(p) - 1);
    return 0;
}
void complete(int seq) {
    CHECK(seq >= 0 && seq <= submitted);
    while (completed < seq) {
        auto op = dma.front();
        if (op.src) std::memcpy(op.dst, op.src, op.n);
        else std::memset(op.dst, 0, op.n);
        dma.pop_front();
        ++completed;
    }
}
int cudaMemcpyAsync(void* d, const void* p, size_t n, int kind, Stream* s) {
    CHECK(s && current == s->owner && kind == cudaMemcpyHostToDevice);
    CHECK(reinterpret_cast<uintptr_t>(p) % 64 == 0);
    if (submitted == fail_copy) return 1;
    dma.push_back({d, p, n});
    ++submitted;
    return 0;
}
int cudaMemsetAsync(void* d, int v, size_t n, Stream* s) {
    CHECK(s && current == s->owner && !v);
    if (fail_tail) return 1;
    dma.push_back({d, nullptr, n});
    ++submitted;
    return 0;
}
int cudaEventRecord(Event* e, Stream* s) {
    CHECK(!s || s->owner == current);
    if (fail_record && s) return 1;
    e->seq = submitted;
    return 0;
}
int cudaEventSynchronize(Event* e) { ++waits; complete(e->seq); return 0; }
int cudaStreamSynchronize(Stream* s) {
    if (!s) {
        ++legacy_sync;
        if (fail_sync) return 1;
        complete(legacy_wait);
        return 0;
    }
    CHECK(s->owner == current);
    ++drains;
    if (fail_sync) return 1;
    complete(submitted);
    return 0;
}
int cudaStreamWaitEvent(Stream* s, Event* e, int) {
    CHECK(e->seq >= 0 && (!s || s->owner == current));
    if (fail_wait) return 1;
    if (!s) legacy_wait = e->seq;
    return 0;
}
#include "../src/core/universal_h2d.inl"

void exercise() {
    UniversalDoubleBufH2D ring;
    bool staged = false;
    std::string err;
    std::vector<uint8_t> src(4096), dst(4096, 0xee), expected = dst;
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 37 + 5);
    const BlobPart pieces[] = {{src.data(), 1, 0}, {nullptr, 0, 1},
                               {src.data()+5, 65, 3}, {src.data()+68, 2047, 68}};
    auto submit = [&](size_t n) {
        const BlobPart part{src.data(), n, 0};
        return ring.try_submit(dst.data(), &part, 1, n, dst.size(), staged, err, true);
    };
    CHECK(ring.sync_and_handoff(err));
    CHECK(ring.try_submit(dst.data(), pieces, 4, 2115, dst.size(), staged, err, false) && !staged);
    CHECK(!allocations && !drains && !waits);
    CHECK(ring.try_submit(dst.data(), pieces, 4, 2115, dst.size(), staged, err, true) && staged);
    CHECK(allocations == 1 && drains == 0 && waits == 1);
    for (auto p : pieces) if (p.n) std::memcpy(expected.data()+p.at, p.p, p.n);
    std::memset(expected.data()+2115, 0, 512);
    std::fill(src.begin(), src.end(), 0x5a);
    current = 1;
    CHECK(submit(64) && !staged);
    CHECK(ring.sync_and_handoff(err) && !dma.empty());
    current = 0;
    CHECK(ring.try_submit(dst.data(), pieces, 4, 2115, dst.size(), staged, err, false) && !staged);
    CHECK(dma.empty() && dst == expected && drains == 0 && legacy_sync == 1);
    CHECK(submit(63) && staged && submit(64) && staged && waits == 1);
    fail_sync = true;
    CHECK(!submit(4096) && allocations == 1 && !dma.empty());
    CHECK(!submit(1) && !dma.empty());
    fail_sync = false;
    CHECK(submit(4096) && allocations == 2);
    CHECK(ring.sync_and_handoff(err) && dst == src);
    CHECK(submit(1));
    fail_sync = true;
    CHECK(!ring.sync_and_handoff(err) && !dma.empty());
    CHECK(!submit(1));
    fail_sync = false;
    CHECK(ring.sync_and_handoff(err) && dma.empty());
    fail_record = fail_sync = true;
    CHECK(!submit(4096) && !dma.empty());
    fail_record = false;
    CHECK(!submit(4096) && dma.size() == 1);
    fail_sync = false;
    CHECK(ring.sync_and_handoff(err) && dma.empty());
    fail_copy = submitted + 1;
    CHECK(!ring.try_submit(dst.data(), pieces, 4, 2115, dst.size(), staged, err, true) && dma.empty());
    fail_copy = -1;
    fail_tail = true;
    CHECK(!submit(64) && dma.empty());
    fail_tail = false;
    CHECK(submit(64));
    fail_wait = true;
    CHECK(!ring.sync_and_handoff(err) && dma.empty());
    fail_wait = false;
    const size_t cap = kMallCapHalfBufferBytes;
    dst.resize(cap + 73);
    src.resize(dst.size(), 0xda);
    src.back() = 42;
    CHECK(submit(src.size()) && staged && ring.sync_and_handoff(err) && src == dst);
    CHECK(submit(src.size()) && ring.sync_and_handoff(err) && allocations == 3);
    current = 1;  // pool destruction must restore the caller's device
}
} // namespace
int main() {
    exercise();
    CHECK(current == 1 && !pinned && dma.empty());
    std::puts("universal H2D: mixed parts, reuse, split devices, failures and 52 MiB cap passed");
}
