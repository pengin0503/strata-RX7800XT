// ink_hip_promote_policy.h - may the HIP hybrid engine use an expert whose async copy into the VRAM cache ring is still running? (no HIP, unit-tested)
//
// Same policy as the SYCL hybrid engine had in one version (INK_SYCL_PROMOTE_ASYNC, reverted there); one setting name, STRATA_INK_PROMOTE_ASYNC, documented in the settings register.  The hybrid engine copies a hot host
// expert into an elastic VRAM cache slot on a DMA stream.  Once the copy is done the expert is computed from VRAM by the GPU kernel; before
// that it is computed on the CPU.  The two paths do not round alike, so WHICH path an expert takes changes the logits.
//
// probe_ready() used to look at the copy with a non-blocking hipEventQuery: finished, use the VRAM copy; running, use the CPU.  That depends on
// timing, so two runs of the same prompt placed experts differently.  The victim choice of the next prefetch skipped slots whose copy was still
// running, which also depends on timing.  The default is now to WAIT for the copy (hipEventSynchronize) where the poll was, so the placement
// depends only on the routing history.  STRATA_INK_PROMOTE_ASYNC=1 brings the poll back (speed experiments, not answers that must repeat).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ink_hip {

// true: poll the copy (timing dependent); false (default): wait for it.
inline bool ink_hip_promote_async_poll(const char* env_value) {
    return env_value != nullptr && env_value[0] == '1';
}

inline bool ink_hip_promote_async_poll() { return ink_hip_promote_async_poll(std::getenv("STRATA_INK_PROMOTE_ASYNC")); }

// Is a copy that may still be running treated as usable at this point?  `copy_complete` is what a status poll would say right now.
inline bool ink_hip_promote_usable_now(bool async_poll, bool copy_complete) {
    return async_poll ? copy_complete : true;  // deterministic mode waits for the copy, so it is complete by definition
}

// Adapted from Strata v0.2.47 #12288. Actual allocations are 64-byte-aligned
// slots, not raw expert sizes. Never debit more than the available budget.
struct CacheBudget { size_t resident, ring; bool staging_fits; };
inline CacheBudget cache_budget(size_t budget, size_t expert, bool large) noexcept {
    if (!expert || expert > SIZE_MAX - 63) return {budget, 0, false};
    const size_t stride = (expert + 63) & ~size_t(63);
    if (stride > budget / 2) return {0, 0, false};
    const size_t room = budget - 2 * stride;
    const bool wide = large && room > 0 && stride <= (room - 1) / 32;
    const size_t floor = wide ? 32 : 16;
    size_t cache = 0;
    if (room && stride <= (room - 1) / floor) {
        const size_t cap = size_t(wide ? 2048 : 256) << 20;
        cache = std::min(cap, std::max(floor * stride, budget / (wide ? 4 : 10)));
        cache -= cache % stride;
    }
    return {room - cache, cache, true};
}

// One compute stream consumes cache pointers. Each route readback fences all
// its preceding kernels. Until the next such fence, none of this route's hits
// may be evicted, even if more promotions occur before kernels are submitted.
struct ProbeEpoch {
    uint64_t generation = 1;
    void after_fence() noexcept { ++generation; }
    void claim(uint64_t& slot) const noexcept { slot = generation; }
    bool claimed(uint64_t slot) const noexcept { return generation == slot; }
};

}  // namespace ink_hip
