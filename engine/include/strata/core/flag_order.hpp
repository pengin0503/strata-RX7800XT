// include/strata/core/flag_order.hpp - flag B is raised behind the copies queued before it (PR #5096, @AlanJager).
//
// Flag B tells the graph that a layer's PCIe experts have landed in staging.  It is one counter that only rises, and the
// graph waits for "flag B >= layer + 1".  A non-empty plan raises it from a host function on the copy stream, so it
// rises after that plan's copies.  An empty plan used to raise it on the spot, even when the copy stream still held an
// earlier layer's (or the other token group's) uploads: the counter jumped past a layer whose bytes had not landed, and
// the graph read a half-written staging slot.  raise_flag_b_ordered() keeps the counter behind every copy queued on the
// stream, and raises it directly only when nothing was queued in this window.  The plain raise is shared with Verifier.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#if defined(_WIN32)
#include <intrin.h>
#endif

namespace strata::core {

/// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
inline void flag_raise_max(uint32_t* flag, uint32_t value) {
    if (flag == nullptr) return;
#if defined(_WIN32)
    volatile long* f = (volatile long*) flag;
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n(flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n(flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// Single submitter per copy stream; callbacks execute in stream order.
// Keep generations across windows, independently of the mapped flag reset.
struct FlagCompletion {
    uint64_t issued = 0;
    std::atomic<uint64_t> completed{0};
};

/// The argument of the host function (it must outlive the call: it lives in the Verifier's table).
struct FlagRaise {
    uint32_t* flag;
    uint32_t value;
    FlagCompletion* completion = nullptr;
    uint64_t generation = 0;
};

/// Raise `flag` to `value` once every copy queued so far on `copy` has landed.  `copies_queued` is false when nothing was
/// queued on the stream since it was last drained: then there is nothing to wait for and the flag rises at once.
/// Returns the launch status (cudaSuccess when the flag was raised directly).  On a failure the flag has NOT been raised:
/// the caller must not release the consumers (Verifier::fetch_dma stops the engine).
inline cudaError_t raise_flag_b_ordered(bool copies_queued, cudaStream_t copy, FlagRaise* slot, uint32_t* flag, uint32_t value,
                                         FlagCompletion* completion = nullptr, bool new_upload = false) {
    if (!copies_queued || copy == nullptr) {
        flag_raise_max(flag, value);
        return cudaSuccess;
    }
    // An empty plan can publish immediately only after all previously
    // submitted callbacks (and therefore their DMA) have completed.
    if (completion && !new_upload &&
        completion->completed.load(std::memory_order_acquire) == completion->issued) {
        flag_raise_max(flag, value);
        return cudaSuccess;
    }
    if (slot == nullptr || flag == nullptr) return cudaErrorInvalidValue;
    slot->flag = flag;
    slot->value = value;
    if (!completion) return cudaLaunchHostFunc(copy, [](void* p) {
        FlagRaise* s = (FlagRaise*) p;
        flag_raise_max(s->flag, s->value);
    }, slot);
    slot->completion = completion;
    slot->generation = ++completion->issued;
    // Deliberately do NOT roll back completion->issued on failure: a failed launch
    // must keep completed != issued so subsequent empty plans stay fail-closed.
    return cudaLaunchHostFunc(copy, [](void* p) {
        FlagRaise* s = (FlagRaise*) p;
        auto* completion = s->completion;
        const uint64_t generation = s->generation;
        flag_raise_max(s->flag, s->value);
        completion->completed.store(generation, std::memory_order_release);
    }, slot);
}

}  // namespace strata::core
