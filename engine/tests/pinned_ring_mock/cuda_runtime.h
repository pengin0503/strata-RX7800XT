#pragma once
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <set>

using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorNotReady = 1, cudaErrorInvalidValue = 2;
constexpr int cudaMemcpyHostToDevice = 0, cudaMemcpyDeviceToHost = 1;
constexpr int cudaHostAllocPortable = 0, cudaEventDisableTiming = 0;
namespace ring_mock {
struct Copy { void* dst; const void* src; size_t bytes; };
struct Stream { int device = 0; size_t submitted = 0, done = 0; std::deque<Copy> queue; };
struct Event { int device; Stream* stream = nullptr; size_t end = 0; };
inline int current = 0, waits = 0, queries = 0, allocations = 0, last_error = 0;
inline bool fail_event_wait = false, fail_stream_wait = false, fail_record = false;
inline std::map<void*, size_t> live;
inline std::set<Stream*> pending_streams;
inline void finish(Stream& s, size_t end) {
    while (s.done < end) {
        const Copy c = s.queue.front();
        std::memcpy(c.dst, c.src, c.bytes);
        s.queue.pop_front();
        ++s.done;
    }
    if (s.queue.empty()) pending_streams.erase(&s);
}
}
using cudaStream_t = ring_mock::Stream*;
using cudaEvent_t = ring_mock::Event*;
inline int cudaGetLastError() {
    const int e = ring_mock::last_error; ring_mock::last_error = 0; return e;
}
inline const char* cudaGetErrorString(int) { return "injected failure"; }
inline int cudaGetDevice(int* d) { *d = ring_mock::current; return 0; }
inline int cudaSetDevice(int d) { ring_mock::current = d; return 0; }
inline int cudaHostAlloc(void** p, size_t n, int) {
    *p = std::malloc(n);
    if (!*p) return 2;
    ring_mock::live.emplace(*p, n);
    ++ring_mock::allocations;
    return 0;
}
inline int cudaFreeHost(void* p) {
    if (ring_mock::live.erase(p) != 1) std::abort();
    std::free(p);
    return 0;
}
inline int cudaEventCreateWithFlags(cudaEvent_t* e, int) {
    *e = new ring_mock::Event{ring_mock::current};
    return 0;
}
inline int cudaEventDestroy(cudaEvent_t e) {
    if (e->device != ring_mock::current) return 2;
    delete e;
    return 0;
}
inline int cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    if (ring_mock::fail_record || e->device != ring_mock::current) return 2;
    e->stream = s; e->end = s->submitted;
    return 0;
}
inline int cudaEventSynchronize(cudaEvent_t e) {
    ++ring_mock::waits;
    if (ring_mock::fail_event_wait || e->device != ring_mock::current) return 2;
    ring_mock::finish(*e->stream, e->end);
    return 0;
}
inline int cudaEventQuery(cudaEvent_t e) {
    ++ring_mock::queries;
    if (e->device != ring_mock::current) return 2;
    if (e->stream->done >= e->end) return cudaSuccess;
    ring_mock::last_error = cudaErrorNotReady;
    return cudaErrorNotReady;
}
inline int cudaStreamSynchronize(cudaStream_t s) {
    if (ring_mock::fail_stream_wait || s->device != ring_mock::current) return 2;
    ring_mock::finish(*s, s->submitted);
    return 0;
}
inline int cudaDeviceSynchronize() {
    if (ring_mock::fail_stream_wait) return 2;
    const auto pending = ring_mock::pending_streams;
    for (auto* s : pending)
        if (s->device == ring_mock::current) ring_mock::finish(*s, s->submitted);
    return 0;
}
inline int cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t s) {
    if (s->device != ring_mock::current) return 2;
    s->queue.push_back({dst, src, n});
    ring_mock::pending_streams.insert(s);
    ++s->submitted;
    return 0;
}
