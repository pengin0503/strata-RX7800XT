#pragma once
// Only on the weight and native dense staging tests' include path. Defer reads until each event
// completes: premature reuse of a DMA source must corrupt the fixture.
#define STRATA_WEIGHT_STAGING_MOCK 1

#include "strata/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>

namespace staging_mock {
enum class OpKind { Copy, WidenF16 };
struct Op {
    OpKind kind;
    void* dst;
    const void* src;
    size_t count;  // bytes for Copy, fp16 elements for WidenF16
};
inline std::deque<Op> queue;
inline bool fail_record = false, fail_stream = false, fail_dev_malloc = false, fail_widen = false;
inline size_t pinned = 0, copies = 0, widens = 0, seq = 0, done = 0, syncs = 0, h2d_bytes = 0;
inline void reset() {
    pinned = copies = widens = seq = done = h2d_bytes = 0;
}
inline void flush(size_t end) {
    while (done < end) {
        const Op op = queue.front();
        if (op.kind == OpKind::Copy) {
            std::memcpy(op.dst, op.src, op.count);
        } else {
            float* out = static_cast<float*>(op.dst);
            const uint16_t* in = static_cast<const uint16_t*>(op.src);
            for (size_t i = 0; i < op.count; ++i) {
                out[i] = strata::kernels::f32_from_f16(in[i]);
            }
        }
        queue.pop_front();
        ++done;
    }
}
inline int enqueue_widen_f16(float* dst, const uint16_t* src, uint64_t count, void*) {
    if (fail_widen) return 1;
    if (count == 0) return 0;
    queue.push_back({OpKind::WidenF16, dst, src, static_cast<size_t>(count)});
    ++widens;
    ++seq;
    return 0;
}
}  // namespace staging_mock

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = size_t*;
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaHostAllocDefault = 0, cudaEventDisableTiming = 2;
constexpr int cudaStreamNonBlocking = 1, cudaMemcpyHostToDevice = 1;
inline int cudaGetDevice(int* d) { *d = 0; return 0; }
inline int cudaSetDevice(int) { return 0; }
inline const char* cudaGetErrorString(int) { return "staging mock error"; }
inline int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, int) { std::abort(); }
inline int cudaGetLastError() { return 0; }
inline int cudaMalloc(void** p, size_t n) {
    if (staging_mock::fail_dev_malloc) { *p = nullptr; return 1; }
    *p = std::malloc(n);
    return *p ? 0 : 1;
}
inline int cudaHostAlloc(void** p, size_t n, int) {
    staging_mock::pinned = n;
    *p = std::malloc(n);
    return *p ? 0 : 1;
}
inline int cudaFree(void* p) { std::free(p); return 0; }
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
inline int cudaStreamSynchronize(cudaStream_t) {
    ++staging_mock::syncs;
    staging_mock::flush(staging_mock::seq);
    return 0;
}
inline int cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = new size_t(0); return 0; }
inline int cudaEventDestroy(cudaEvent_t e) { delete e; return 0; }
inline int cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    if (staging_mock::fail_record) return 1;
    *e = staging_mock::seq;
    return 0;
}
inline int cudaEventSynchronize(cudaEvent_t e) { staging_mock::flush(*e); return 0; }
inline int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, cudaStream_t) {
    staging_mock::queue.push_back({staging_mock::OpKind::Copy, dst, src, bytes});
    ++staging_mock::copies;
    ++staging_mock::seq;
    staging_mock::h2d_bytes += bytes;
    return 0;
}
