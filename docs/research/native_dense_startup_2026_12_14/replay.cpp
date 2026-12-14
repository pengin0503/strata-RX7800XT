// Linux host-only probe. Link against the two production .cpp files, NOT libamdhip64.
#include <cuda_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <new>
#include <set>
#include <string>
#include <vector>

#ifdef NDEBUG
#error "This probe requires assertions."
#endif

using namespace strata;
using namespace strata::core;

// Single-threaded, no allocator bookkeeping in the counters themselves.
struct Counts {
    size_t opens, closes, maps, unmaps, allocations, bytes;
    size_t hints, advised, copies, copied, syncs;
};
static Counts counts{};
static size_t buffers, pending;

void* operator new(size_t n) {
    ++counts.allocations;
    counts.bytes += n;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

extern "C" {
int __real_open(const char*, int, ...);
int __real_close(int);
void* __real_mmap(void*, size_t, int, int, int, off_t);
int __real_munmap(void*, size_t);
int __wrap_open(const char* path, int flags, ...) {
    assert(!(flags & O_CREAT));
    ++counts.opens;
    return __real_open(path, flags);
}
int __wrap_close(int fd) {
    ++counts.closes;
    return __real_close(fd);
}
void* __wrap_mmap(void* p, size_t n, int prot, int flags, int fd, off_t offset) {
    ++counts.maps;
    return __real_mmap(p, n, prot, flags, fd, offset);
}
int __wrap_munmap(void* p, size_t n) {
    assert(!pending);
    ++counts.unmaps;
    return __real_munmap(p, n);
}
}

// One-byte placeholders: count requests, never dereference a mock device pointer.
hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipMalloc(void** d, size_t) {
    *d = std::malloc(1);
    assert(*d);
    ++buffers;
    return hipSuccess;
}
hipError_t hipFree(void* d) {
    if (d) --buffers;
    std::free(d);
    return hipSuccess;
}
hipError_t hipHostMalloc(void** d, size_t n, unsigned) { return hipMalloc(d, n); }
hipError_t hipFreeHost(void* d) { return hipFree(d); }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(&pending);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* d, const void* src, size_t n, hipMemcpyKind kind, hipStream_t) {
    assert(src && d && kind == hipMemcpyHostToDevice);
    ++pending;
    counts.copied += n;
    ++counts.copies;
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
    ++counts.syncs;
    pending = 0;
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t) { assert(!pending); return hipSuccess; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned) { std::abort(); }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { std::abort(); }
hipError_t hipEventSynchronize(hipEvent_t) { std::abort(); }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { std::abort(); }
const char* hipGetErrorString(hipError_t) { return "mock"; }

namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
void advise_willneed(int, uint64_t, uint64_t) {}
void advise_willneed(const void*, uint64_t bytes) {
    ++counts.hints;
    counts.advised += bytes;
}
}

namespace strata::kernels {
// Only the formats serving 2-D projections in this pinned geometry.
bool native_mmvq_supported(int t) noexcept {
    return t == 8 || t == 12 || t == 13 || t == 14 || t == 23;
}
size_t native_mmvq_weight_bytes(int t, int a, int b) {
    int elems, width;
    assert(block_geometry(t, elems, width));
    return size_t(a / elems) * b * width;
}
size_t native_q8_1_bytes(int a, int b) { return a / 32 * 36 * b; }
bool native_q8_0_packed_enabled() { return false; }
bool native_q8_0_inplace_enabled() { return false; }
bool native_q8_0_packed_eligible(int, int) { std::abort(); }
bool native_q8_0_inplace_eligible(int, int) { std::abort(); }
void native_q8_0_pack_host(const void*, void*, int, int) { std::abort(); }
void native_q8_0_packed_register(const void*, const void*, int, int) { std::abort(); }
void native_q8_0_packed_unregister(const void*) { std::abort(); }
void fused_gr_quantize_q8_0(const uint16_t*, uint8_t*, int64_t, void*) { std::abort(); }
void fused_gr_dequant_q8_0(const uint8_t*, uint16_t*, int64_t, void*) { std::abort(); }
}

static void report(const char* label) {
    const Counts& c = counts;
    std::printf("%s open=%zu mmap=%zu alloc=%zu bytes=%zu hints=%zu advised=%zu "
                "dma=%zu dma_bytes=%zu sync=%zu\n", label, c.opens, c.maps,
                c.allocations, c.bytes, c.hints, c.advised, c.copies, c.copied, c.syncs);
    assert(c.opens == c.closes && c.maps == c.unmaps && !pending);
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    std::string dir = argv[1], error;
    const bool split = std::atoi(argv[2]) != 0;
    std::vector<std::string> paths{dir + (split ? "/a.gguf" : "/all.gguf")};
    if (split) paths.push_back(dir + "/b.gguf");

    // Warm the header cache and skip payloads in the canonical weight table.
    std::set<std::string> skip, all;
    for (const auto& path : paths) {
        GgufFile g(path);
        for (const auto& t : g.tensors()) all.insert(t.name);
    }
    counts = {};
    assert(NativeDense::served_names(paths, true, skip, error));
    report("served");
    assert(all.size() == 1021 && skip.size() == 230 && counts.maps == 0);

    WeightTable table;
    assert(table.load(dir, nullptr, 0, error, &all));
    std::array<uint64_t, 820> prices{};
    size_t index = 0;
    counts = {};
    for (int lo = 0; lo < 40; ++lo) {
        for (int hi = lo + 1; hi <= 40; ++hi) {
            assert(NativeDense::weight_bytes_for(paths, table, true, lo, hi, prices[index], error));
            ++index;
        }
    }
    report("820-prices");
    assert(index == prices.size());
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<const char*>(prices.data()), prices.size() * sizeof(uint64_t));
    output.close();
    if (!output) return 1;

    struct Stage { int lo, hi; size_t price, copies, bytes; };
    constexpr Stage stages[] = {
        {0, 40, 1207959552, 250, 942473216},
        {0, 20,  610271232, 125, 482082816},
        {20, 40, 597688320, 125, 460390400},
    };
    for (auto [lo, hi, price, copies, bytes] : stages) {
        NativeDense dense;
        assert(table.load(dir, nullptr, 0, error, &all));
        NativeDense::set_layer_range(lo == 0 && hi == 40 ? -1 : lo, hi);
        uint64_t planned = 0;
        assert(NativeDense::weight_bytes_for(paths, table, true, lo, hi, planned, error));
        counts = {};
        if (!dense.load(paths, table, error, true)) {
            std::fprintf(stderr, "load failed: %s\n", error.c_str());
            return 1;
        }
        report("load");
        assert(planned == price && price == dense.allocated_bytes());
        assert(counts.copies == copies && copies == dense.tensor_count());
        assert(counts.copied == bytes && bytes == dense.weight_bytes());
        std::printf("range=%d..%d price=%zu uploads=%zu\n", lo, hi, price, copies);
        dense.release();
        assert(buffers == 0);
    }
}
