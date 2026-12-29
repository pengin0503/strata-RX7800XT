#pragma once
// Only on the weight and native dense staging tests' include path. Defer reads until each event
// completes: premature reuse of a DMA source must corrupt the fixture.
#include <cstdlib>
#include <cstring>
#include <deque>

namespace staging_mock {
struct Copy { void* dst; const void* src; size_t bytes; };
struct Event { int owner; size_t copies; };
inline int device = 0;
inline size_t events_destroyed = 0, allocations_freed = 0;
inline std::deque<Copy> queue;
inline bool fail_record = false, fail_stream = false;
inline size_t pinned = 0, copies = 0, done = 0, syncs = 0, sync_copies = 0;
inline size_t sync_host_to_device = 0, sync_device_to_host = 0;
inline void flush(size_t end) {
    while (done < end) {
        const Copy c = queue.front();
        std::memcpy(c.dst, c.src, c.bytes);
        queue.pop_front();
        ++done;
    }
}
}  // namespace staging_mock

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = staging_mock::Event*;
constexpr int cudaErrorNotReady = 34;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr int cudaSuccess = 0, cudaHostAllocDefault = 0, cudaEventDisableTiming = 2;
constexpr int cudaStreamNonBlocking = 1, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
inline int cudaGetDevice(int* d) { *d = staging_mock::device; return 0; }
inline int cudaSetDevice(int d) { staging_mock::device = d; return 0; }
inline const char* cudaGetErrorString(int) { return "staging mock error"; }
inline int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, int) { std::abort(); }
inline int cudaGetLastError() { return 0; }
inline int cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    // Host-only mock: 16 GiB RX 7800 XT with a plausible headless free fraction.
    if (free_bytes) *free_bytes = static_cast<size_t>(12) << 30;
    if (total_bytes) *total_bytes = static_cast<size_t>(16) << 30;
    return cudaSuccess;
}
inline int cudaMalloc(void** p, size_t n) {
    // The driver guarantees >=256 B alignment (the NativeDense arena carves 256 B slices from it).
    *p = std::aligned_alloc(256, (n + 255u) & ~size_t{255u});
    return *p ? 0 : 1;
}
inline int cudaHostAlloc(void** p, size_t n, int) {
    staging_mock::pinned = n;
    return cudaMalloc(p, n);
}
inline int cudaFree(void* p) { if (p) ++staging_mock::allocations_freed; std::free(p); return 0; }
inline int cudaFreeHost(void* p) {
    if (!staging_mock::queue.empty()) std::abort();
    return cudaFree(p);
}
inline int cudaStreamCreateWithFlags(cudaStream_t* s, int) {
    if (staging_mock::fail_stream) return 1;
    *s = &staging_mock::queue;
    return 0;
}
inline int cudaStreamDestroy(cudaStream_t) { return 0; }
inline int cudaStreamQuery(cudaStream_t) {
    return staging_mock::done == staging_mock::copies ? cudaSuccess : cudaErrorNotReady;
}
inline int cudaStreamSynchronize(cudaStream_t) {
    ++staging_mock::syncs;
    staging_mock::flush(staging_mock::copies);
    return 0;
}
inline int cudaEventCreateWithFlags(cudaEvent_t* e, int) {
    *e = new staging_mock::Event{staging_mock::device, 0};
    return 0;
}
inline int cudaEventDestroy(cudaEvent_t e) {
    if (e->owner != staging_mock::device) std::abort();
    ++staging_mock::events_destroyed;
    delete e;
    return 0;
}
inline int cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    if (staging_mock::fail_record) return 1;
    e->copies = staging_mock::copies;
    return 0;
}
inline int cudaEventQuery(cudaEvent_t e) {
    return staging_mock::done >= e->copies ? cudaSuccess : cudaErrorNotReady;
}
inline int cudaEventSynchronize(cudaEvent_t e) { staging_mock::flush(e->copies); return 0; }
inline int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, cudaStream_t) {
    staging_mock::queue.push_back({dst, src, bytes});
    ++staging_mock::copies;
    return 0;
}

inline int cudaMemcpy(void* dst, const void* src, size_t bytes, int direction) {
    if (!staging_mock::queue.empty()) std::abort();
    std::memcpy(dst, src, bytes);
    ++staging_mock::sync_copies;
    if (direction == cudaMemcpyHostToDevice) staging_mock::sync_host_to_device += bytes;
    if (direction == cudaMemcpyDeviceToHost) staging_mock::sync_device_to_host += bytes;
    return cudaSuccess;
}
