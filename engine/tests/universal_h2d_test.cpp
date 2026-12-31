// Exercise the production staging ring with deferred DMA, including failed submissions.
// No SDK, GPU, model or filesystem access; the pack test restores its environment.
#include "strata/core/expert_cache.hpp"
#include "strata/core/stage_read_fence.hpp"
#include <unordered_map>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#ifdef __linux__
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #c); std::abort(); } } while (0)
namespace {
using strata::core::BlobPart;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaHostAllocDefault = 0, cudaStreamNonBlocking = 1;
constexpr int cudaErrorMemoryAllocation = 2;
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
bool fail_copy_after_submit = false;
bool fail_publish = false, shutdown_runtime = false, free_reports_error = false;
int reverse_waits = 0, forward_waits = 0, event_records = 0;
bool fail_record = false, fail_sync = false, fail_wait = false, fail_tail = false;
size_t pinned = 0;
size_t fail_alloc_above = (std::numeric_limits<size_t>::max)();
int allocation_failures = 0;
struct OnDevice {
    int prev = current;
    explicit OnDevice(int d) { if (d >= 0) current = d; }
    ~OnDevice() { current = prev; }
};
const char* cudaGetErrorString(int) { return "injected"; }
int cudaGetDevice(int* d) { *d = current; return shutdown_runtime ? 1 : 0; }
int cudaStreamCreateWithFlags(Stream** s, int) { *s = new Stream{current}; return 0; }
int cudaStreamDestroy(Stream* s) { CHECK(s->owner == current && dma.empty()); delete s; return 0; }
int cudaEventCreateWithFlags(Event** e, int) { *e = new Event; return 0; }
int cudaEventDestroy(Event* e) { delete e; return 0; }
int cudaHostAlloc(void** p, size_t n, int) {
    CHECK(!pinned && n <= (52u << 20));
    if (n > fail_alloc_above) { ++allocation_failures; return cudaErrorMemoryAllocation; }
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
    return free_reports_error ? 1 : cudaSuccess;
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
    const bool failing = submitted == fail_copy;
    if (failing && !fail_copy_after_submit) return 1;
    dma.push_back({d, p, n});
    ++submitted;
    return failing ? 1 : 0;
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
    ++event_records;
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
    if (fail_wait || (!s && fail_publish)) return 1;
    if (s) ++reverse_waits;
    if (!s) { ++forward_waits; legacy_wait = e->seq; }
    return 0;
}
#define STRATA_USE_HIP 1
constexpr int hipErrorInvalidValue = 1, hipSuccess = 0, hipMemoryTypeHost = 1;
struct hipPointerAttribute_t { int type; };
alignas(64) uint8_t pinned_src[128];
int hipPointerGetAttributes(hipPointerAttribute_t* a, const void* p) {
    if (p != pinned_src && p != pinned_src + 64) return hipErrorInvalidValue;
    a->type = hipMemoryTypeHost;
    return hipSuccess;
}
int hipGetLastError() { return 0; }
int cudaGetLastError() { return hipGetLastError(); }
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
void pinned_cases() {
    UniversalDoubleBufH2D ring;
    bool handled = false;
    std::string err;
    uint8_t dst[256]{}, pageable[64]{};
    const BlobPart parts[] = {{pinned_src, 64, 0}, {pinned_src + 64, 64, 64}};
    auto send = [&] { return ring.try_submit(dst, parts, 2, 128, 256, handled, err, true); };
    const int before = allocations;
    std::memset(pinned_src, 41, sizeof pinned_src);
    CHECK(send() && handled && allocations == before && legacy_wait == submitted && dma.size() == 3);
    // A legacy event recorded by note_async_read now covers both parts
    // and tail. Recycling after that event may not change the destination.
    complete(legacy_wait);
    std::memset(pinned_src, 42, sizeof pinned_src);
    CHECK(dst[0] == 41 && dst[127] == 41 && dst[128] == 0);
    const BlobPart mixed[] = {{pageable, 64, 0}, {pinned_src, 64, 64}};
    const int starts = reverse_waits;
    CHECK(ring.try_submit(dst, mixed, 2, 128, 256, handled, err, true) && handled);
    CHECK(reverse_waits == starts + 1 && allocations == before + 1);
    CHECK(send() && legacy_wait == submitted);
    const int owner = current;
    current = 1 - owner;
    CHECK(ring.try_submit(dst, parts, 2, 128, 256, handled, err, false) && !handled);
    CHECK(dma.empty() && current != owner && dst[0] == 42);
    current = owner;
    fail_record = true;
    CHECK(!send() && dma.empty());
    fail_record = false;
    fail_publish = true;
    CHECK(!send() && dma.empty());
    fail_publish = false;
    fail_copy = submitted + 1;
    CHECK(!send() && dma.empty());
    fail_copy = -1;
    fail_tail = true;
    CHECK(!send() && dma.empty());
    fail_tail = false;
#ifdef __linux__
    for (int failure = 0; failure < 4; ++failure) {
        const auto child = fork();
        CHECK(child >= 0);
        if (child == 0) {
            fail_sync = true;
            if (failure == 0) fail_record = true;
            if (failure == 1) fail_publish = true;
            if (failure == 2) fail_tail = true;
            if (failure == 3) fail_copy = submitted + 1;
            const bool first_ok = send();
            if (first_ok || !ring.poisoned()) std::_Exit(9);
            // Once poisoned, further submissions and handoffs must fail cleanly.
            fail_sync = fail_record = fail_publish = fail_tail = false;
            fail_copy = -1;
            if (send() || ring.sync_and_handoff(err)) std::_Exit(10);
            std::_Exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
#endif
}
void published_handoff_cases() {
    UniversalDoubleBufH2D ring;
    bool staged = false, fenced = false;
    std::string err;
    uint8_t dst[256]{}, pageable[64]{};
    const BlobPart direct[] = {{pinned_src, 64, 0}, {pinned_src + 64, 64, 64}};
    auto send = [&] { return ring.try_submit(dst, direct, 2, 128, 256, staged, err, true); };
    std::memset(pinned_src, 37, sizeof pinned_src);
    std::memset(dst, 99, sizeof dst);
    CHECK(send() && staged && !dma.empty());
    const int records = event_records, forwards = forward_waits, fences = legacy_sync;
    CHECK(ring.sync_and_handoff(err, &fenced) && fenced && dma.empty());
    CHECK(event_records == records && forward_waits == forwards && legacy_sync == fences + 1);
    CHECK(std::all_of(dst, dst + 128, [](uint8_t b) { return b == 37; }));
    CHECK(std::all_of(dst + 128, dst + 256, [](uint8_t b) { return b == 0; }));
    CHECK(ring.sync_and_handoff(err, &fenced) && !fenced && legacy_sync == fences + 1);

    // Preallocate the staging buffers to exercise a direct-to-pageable
    // transition without a capacity-growth drain masking an unpublished copy.
    CHECK(ring.ensure_capacity(64, current, err));
    CHECK(send());
    std::memset(pageable, 59, sizeof pageable);
    const BlobPart mixed[] = {{pageable, 64, 0}, {pinned_src, 64, 64}};
    CHECK(ring.try_submit(dst, mixed, 2, 128, 256, staged, err, true) && staged);
    const int mixed_records = event_records, mixed_forwards = forward_waits;
    CHECK(legacy_wait < submitted);
    CHECK(ring.sync_and_handoff(err, &fenced) && fenced && dma.empty());
    CHECK(event_records == mixed_records + 1 && forward_waits == mixed_forwards + 1);
    CHECK(std::all_of(dst, dst + 64, [](uint8_t b) { return b == 59; }));
    CHECK(std::all_of(dst + 64, dst + 128, [](uint8_t b) { return b == 37; }));

    // After a failed legacy fence AND failed recovery drain, do not trust
    // the cached handoff. A later successful retry must publish again.
    CHECK(send());
    fail_sync = true;
    const int failed_forwards = forward_waits;
    CHECK(!ring.sync_and_handoff(err, &fenced) && !fenced && !dma.empty());
    CHECK(forward_waits == failed_forwards);
    fail_sync = false;
    CHECK(ring.sync_and_handoff(err, &fenced) && fenced && dma.empty());
    CHECK(forward_waits == failed_forwards + 1);
    std::puts("published H2D handoff: 2 redundant runtime calls removed; mixed/retry publication preserved");
}
#ifdef __linux__
void pack_capacity_cases() {
    const char* prior = std::getenv("STRATA_UNIVERSAL_H2D_PACK");
    const bool had_prior = prior != nullptr;
    const std::string old = prior ? prior : "";
    auto run = [](bool pack, bool oom, bool warm) {
        CHECK(setenv("STRATA_UNIVERSAL_H2D_PACK", pack ? "1" : "0", 1) == 0);
        UniversalDoubleBufH2D ring;
        bool staged = false;
        std::string err;
        std::vector<uint8_t> src(512), dst(256), expected(256);
        BlobPart parts[8];
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 13 + 7);
        for (size_t i = 0; i < 8; ++i) {
            parts[i] = {src.data() + i * 64, 32, i * 32};
            std::memcpy(expected.data() + i * 32, parts[i].p, 32);
        }
        if (warm) CHECK(ring.ensure_capacity(32, current, err, H2DStagingGrowth::Exact));
        if (oom) fail_alloc_above = 2 * 64 + 63;
        const int a = allocations, f = allocation_failures, before = submitted;
        CHECK(ring.try_submit(dst.data(), parts, 8, 256, 256, staged, err, true,
                              H2DStagingGrowth::Exact) && staged);
        const int commands = submitted - before;
        CHECK(allocations - a == (warm ? 0 : 1));
        CHECK(allocation_failures - f == (oom ? 1 : 0));
        CHECK(pinned <= (pack && !oom && !warm ? 2 * 256 + 63 : 2 * 64 + 63));
        std::fill(src.begin(), src.end(), 0xff);
        CHECK(ring.sync_and_handoff(err) && dst == expected);
        fail_alloc_above = (std::numeric_limits<size_t>::max)();
        return commands;
    };
    // A long run must not reserve more than 256 KiB per slot solely for packing.
    {
        CHECK(setenv("STRATA_UNIVERSAL_H2D_PACK", "1", 1) == 0);
        UniversalDoubleBufH2D ring;
        bool staged = false;
        std::string err;
        constexpr size_t piece = 4096, count = 128;
        std::vector<uint8_t> src(piece * count), dst(src.size(), 0);
        BlobPart parts[count];
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 17 + i / piece);
        for (size_t i = 0; i < count; ++i) parts[i] = {src.data() + i * piece, piece, i * piece};
        const int before = submitted;
        CHECK(ring.try_submit(dst.data(), parts, count, src.size(), dst.size(), staged, err, true,
                              H2DStagingGrowth::Exact) && staged);
        CHECK(pinned <= 2 * 256 * 1024 + 63 && submitted - before == 2);
        CHECK(ring.sync_and_handoff(err) && dst == src);
    }
    const int exact = run(false, false, false);
    const int packed = run(true, false, false);
    const int fallback = run(true, true, false);
    const int warm = run(true, false, true);
    CHECK(exact == 8 && packed == 1 && fallback == 4 && warm == 4);
    if (had_prior) CHECK(setenv("STRATA_UNIVERSAL_H2D_PACK", old.c_str(), 1) == 0);
    else CHECK(unsetenv("STRATA_UNIVERSAL_H2D_PACK") == 0);
    std::printf("fresh H2D pack: %d -> %d copies, OOM fallback=%d, warm reuse=%d\n", exact, packed, fallback, warm);
}
void adjacent_pack_cases() {
    const char* prior = std::getenv("STRATA_UNIVERSAL_H2D_PACK");
    const bool had_prior = prior != nullptr;
    const std::string old = prior ? prior : "";
    auto run = [](bool pack) {
        CHECK(setenv("STRATA_UNIVERSAL_H2D_PACK", pack ? "1" : "0", 1) == 0);
        UniversalDoubleBufH2D ring;
        bool staged = false;
        std::string err;
        CHECK(ring.ensure_capacity(256, current, err));
        const int alloc_before = allocations;
        std::vector<uint8_t> src(512), dst(1024, 0xee), expected = dst;
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 37 + 11);
        // Adjacent destination pieces with distinct source offsets; a zero
        // piece, a gap, an overlap, a capacity boundary and an out-of-order write.
        const BlobPart parts[] = {{src.data(), 32, 0}, {nullptr, 0, 32},
            {src.data()+40, 48, 32}, {src.data()+100, 16, 80},
            {src.data()+120, 32, 128}, {src.data()+160, 16, 144},
            {src.data()+180, 16, 160}, {src.data()+200, 200, 176},
            {src.data()+400, 64, 376}, {src.data()+480, 8, 16}};
        constexpr int n = sizeof(parts) / sizeof(parts[0]);
        for (const auto& part : parts) if (part.n)
            std::memcpy(expected.data()+part.at, part.p, part.n);
        std::memset(expected.data()+440, 0, 512);
        const int before = submitted;
        CHECK(ring.try_submit(dst.data(), parts, n, 440, dst.size(), staged, err, true) && staged);
        const int commands = submitted - before;
        CHECK(allocations == alloc_before);
        // Caller-owned pageable memory is safe to overwrite immediately.
        const auto original = src;
        std::fill(src.begin(), src.end(), 0xff);
        CHECK(ring.sync_and_handoff(err) && dst == expected);
        std::copy(original.begin(), original.end(), src.begin());
        std::fill(dst.begin(), dst.end(), 0xee);
        // A failed later DMA must drain the earlier batch, then allow retry.
        fail_copy = submitted + 1;
        CHECK(!ring.try_submit(dst.data(), parts, n, 440, dst.size(), staged, err, true));
        CHECK(dma.empty() && !ring.poisoned());
        fail_copy = -1;
        CHECK(ring.try_submit(dst.data(), parts, n, 440, dst.size(), staged, err, true) && staged);
        CHECK(ring.sync_and_handoff(err) && dst == expected);
        return commands;
    };
    const int exact = run(false), packed = run(true);
    if (had_prior) CHECK(setenv("STRATA_UNIVERSAL_H2D_PACK", old.c_str(), 1) == 0);
    else CHECK(unsetenv("STRATA_UNIVERSAL_H2D_PACK") == 0);
    CHECK(exact == 10 && packed == 6); // nine/five copies, plus one tail clear
    std::printf("pageable H2D packing: %d -> %d DMA/tail commands; exact bytes and recovery passed\n", exact, packed);
}
#endif
void growth_cases() {
    auto variable_sizes = [](H2DStagingGrowth grow) {
        UniversalDoubleBufH2D ring;
        bool staged = false;
        std::string err;
        std::vector<uint8_t> src(2048), dst(2048);
        const int before = allocations;
        for (size_t n = 1024; n <= src.size(); n += 64) {
            std::fill(src.begin(), src.end(), uint8_t(n / 64));
            const BlobPart part{src.data(), n, 0};
            CHECK(ring.try_submit(dst.data(), &part, 1, n, n, staged, err, true, grow) && staged);
            CHECK(ring.sync_and_handoff(err));
            CHECK(std::equal(src.begin(), src.begin() + n, dst.begin()));
        }
        return allocations - before;
    };
    CHECK(variable_sizes(H2DStagingGrowth::Exact) == 17);
    CHECK(variable_sizes(H2DStagingGrowth::Geometric) == 3);
    {
        UniversalDoubleBufH2D ring;
        std::string err;
        CHECK(ring.ensure_capacity(1024, current, err, H2DStagingGrowth::Geometric));
        // Speculative growth would pin 3072+63 bytes. Exact size fits.
        fail_alloc_above = 2 * 1088 + 63;
        const int before = allocation_failures;
        CHECK(ring.ensure_capacity(1088, current, err, H2DStagingGrowth::Geometric));
        CHECK(ring.reserved == 1088 && allocation_failures == before + 1);
        fail_alloc_above = (std::numeric_limits<size_t>::max)();
        CHECK(ring.ensure_capacity(kMallCapHalfBufferBytes + 1, current, err, H2DStagingGrowth::Geometric));
        CHECK(pinned <= kMallCapTotalStagingBytes && ring.reserved == kMallCapHalfBufferBytes);
    }
    CHECK(!pinned && dma.empty());
}
} // namespace
void stage_multiple_stream_receipts() {
    using namespace strata::core;
    StageReadEvents bank;
    void* a=reinterpret_cast<void*>(uintptr_t(1));
    void* b=reinterpret_cast<void*>(uintptr_t(2));
    int creates=0,records=0,queries=0,completions=0,retires=0,syncs=0;
    std::unordered_map<void*,bool> busy;
    bool mark_ready=false,fail_create=false,fail_record=false,fail_sync=false,fail_complete=false;
    bool prefer_owner=false;
    auto note=[&](int dev,void* stream) {
        return record_stage_read(bank,dev,stream,0,1,9,
            [&](StageReadEvent& old){++queries;if(mark_ready)busy[old.event]=false;return busy[old.event]?1:0;},
            [&](StageReadEvent& old){++completions;if(fail_complete)return 7;busy[old.event]=false;old.live=0;return 0;},
            [&](StageReadEvent& old){++retires;if(fail_complete)return 7;busy.erase(old.event);old.live=0;return 0;},
            [&](void*& out){++creates;out=fail_create?nullptr:reinterpret_cast<void*>(uintptr_t(100+creates));return fail_create?4:0;},
            [&](void* ev,void*){CHECK(!busy[ev]);++records;busy[ev]=true;return fail_record?5:0;},
            [&](void*){++syncs; if(fail_sync)return 8;for(auto& kv:busy)kv.second=false;return 0;},prefer_owner);
    };
    CHECK(note(0,a)==0 && creates==1 && records==1 && !queries && !completions && !syncs);
    CHECK(note(0,a)==0 && creates==2 && records==2 && queries==1 && !completions && !syncs);
    CHECK(note(0,b)==0 && creates==3 && records==3 && !completions && !syncs);
    CHECK(note(1,nullptr)==0 && creates==4 && records==4 && !retires && !syncs);
    CHECK(note(0,nullptr)==0 && creates==4 && records==5 && completions==1 && !syncs);
    CHECK(note(1,nullptr)==0 && retires==1 && creates==5 && records==6 && !syncs);
    fail_complete=true;
    CHECK(note(0,b)==7 && records==6);
    fail_complete=false;
    mark_ready=true;
    CHECK(note(0,b)==0 && creates==5 && records==7); // finished receipt reuses existing handle
    fail_record=true;
    CHECK(note(0,b)==0 && syncs==1);
    fail_sync=true;
    CHECK(note(0,b)==8);
    CHECK(bank.slots[0].live || bank.slots[1].live || bank.slots[2].live || bank.slots[3].live);
    fail_record=fail_sync=false;
    StageReadEvents empty;
    bank=empty;
    fail_create=true;
    CHECK(note(1,b)==0 && syncs==3);
    fail_sync=true;
    CHECK(note(1,b)==8);
    // Opt-in local event reuse: all four receipts live, owners alternate.
    // The fifth submission needs no foreign-device retire/create.
    bank={};busy.clear();creates=records=queries=completions=retires=syncs=0;
    prefer_owner=true;mark_ready=fail_create=fail_record=fail_sync=fail_complete=false;
    for(int i=0;i<4;++i)CHECK(note(i%2,a)==0);
    bank.next=0;
    CHECK(note(1,b)==0 && creates==4 && completions==1 && retires==0);
    // When a foreign-device handle is idle, use it before blocking on
    // any of the other pending ones.
    bank.slots[2].live=0;busy[bank.slots[2].event]=false;
    CHECK(note(2,b)==0 && creates==5 && completions==1 && retires==1);

}
int main() {
    stage_multiple_stream_receipts();
    {
        // Source lifetime is not transferable after any unsuccessful fence.
        for (int query : {0, 1, 2}) for (int sync : {0, 2}) {
            char live = 1;
            int queries = 0, waits = 0;
            const auto result = strata::core::complete_stage_read(live,true,0,1,2,
                [&]{++queries;return query;},[&]{++waits;return sync;});
            CHECK(queries == 1 && waits == (query == 1 ? 1 : 0));
            CHECK(result == (query == 1 ? sync : query) && bool(live) == (result != 0));
        }
        char live=1;
        CHECK(strata::core::complete_stage_read(live,false,0,1,2,[]{return 0;},[]{return 0;})==2 && live);
        live=0;
        CHECK(strata::core::complete_stage_read(live,false,0,1,2,[]{return 2;},[]{return 2;})==0 && !live);
    }
    exercise();
    CHECK(current == 1 && !pinned && dma.empty());
    pinned_cases();
    CHECK(current == 1 && !pinned && dma.empty());
    published_handoff_cases();
    CHECK(current == 1 && !pinned && dma.empty());
#ifdef __linux__
    adjacent_pack_cases();
    pack_capacity_cases();
    CHECK(current == 1 && !pinned && dma.empty());
#endif
    {
        // The driver may report an error even after work was accepted.
        // A failure of the FIRST submission used to see active==false.
        UniversalDoubleBufH2D ring;
        alignas(64) uint8_t src[64] = {}, dst[64] = {};
        std::string err; bool staged = false;
        for (const uint8_t* p : {static_cast<const uint8_t*>(src),
                                 static_cast<const uint8_t*>(pinned_src)}) {
            BlobPart part{p, 64, 0};
            fail_copy = submitted;
            fail_copy_after_submit = true;
            CHECK(!ring.try_submit(dst,&part,1,64,64,staged,err,true) && dma.empty() && !ring.poisoned());
            fail_copy_after_submit = false;
            fail_copy = -1;
        }
    }
    growth_cases();
    {
        UniversalDoubleBufH2D ring;
        std::string err;
        CHECK(ring.ensure_capacity(64, current, err));
        free_reports_error = true;
        CHECK(!ring.ensure_capacity(128, current, err));
        free_reports_error = false;
        // A free call can report a prior async error, even though the old
        // allocation is gone. Retrying must not touch or free that address.
        CHECK(!pinned && !ring.raw && !ring.aligned && ring.reserved == 0 && ring.buf_cap == 0);
        CHECK(ring.ensure_capacity(128, current, err));
    }
    CHECK(!pinned && dma.empty());
    std::puts("universal H2D: mixed parts, reuse, split devices, failures and 52 MiB cap passed");
}
