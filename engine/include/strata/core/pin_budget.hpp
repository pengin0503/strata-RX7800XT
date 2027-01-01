// include/strata/core/pin_budget.hpp - pinned (page-locked) host memory is a budget, and the expert arena must not spend all of it.
//
// Windows (WDDM) lets a process page-lock about half the RAM for the GPU (the shared-memory segment).  The expert arena
// is registered slice by slice until the driver refuses one, which leaves NOTHING for the pinned/mapped buffers the
// engine allocates after it: the verify window's staging, the session's pool staging, the KV copy's tables.  Those were
// only a few MiB, and their failure ended the load ("verify: mapped staging allocation failed", exit 1) on a PC with
// 64 GB of free RAM.
//
// So the engine takes two reserves BEFORE the arena pins anything and gives them back after it:
//   * the SOFT reserve is released right after the arena is placed: the prompt path's staging and everything else
//     that already degrades to pageable memory then finds room, as it always did;
//   * the HARD reserve (the buffers whose failure ended the load) stays held until the first such allocation fails or
//     the engine is up; the allocation then releases it and retries once (host_alloc_guarded).
// A reserve that cannot be had is shrunk, then skipped: this never fails a start.
//
// Defaults: Windows WDDM (CUDA and HIP) 640 + 160 MiB; Linux off (the NVIDIA driver there pins past RLIMIT_MEMLOCK and has no such
// ceiling; checked with a 4 GiB cudaHostRegister under `ulimit -l 1 GiB`).  STRATA_PIN_RESERVE_MIB=N sets the soft
// reserve (0 = off) on any OS; the hard one is a quarter of it, at least 64 MiB.
//
// STRATA_TEST_PIN_BUDGET_MIB=N is a TEST knob: it makes the engine's own pinned allocations and registrations that go
// through these wrappers (the arena's, the verify window's, the session's, the KV copy's) fail once N MiB are
// outstanding, which is what the WDDM ceiling does on Windows.  It lets Linux reproduce the exhaustion.
#pragma once

#include "strata/core/hip_ttm_budget.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

namespace pin_detail {

inline bool parse_env_u64(const char* e, uint64_t& out) noexcept {
    if (e == nullptr || *e == '\0') return false;
    while (*e == ' ' || *e == '\t') ++e;
    if (*e == '\0' || *e == '-') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(e, &end, 10);
    if (end == e || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}
inline uint64_t shift_sat(uint64_t v, unsigned shift) noexcept {
    const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
    return (v > (max_u64 >> shift)) ? max_u64 : (v << shift);
}
inline bool sim_fits(uint64_t used, uint64_t bytes, uint64_t budget) noexcept {
    return bytes <= budget && used <= budget - bytes;
}

struct State {
    std::mutex mu;
    std::atomic<uint64_t> sim_budget{0};  // bytes; 0 = no simulated ceiling
    uint64_t sim_used = 0;
    uint64_t sim_peak = 0;
    std::map<const void*, uint64_t> sim_ptrs;
    // X05 combined AMD pinned-cap accounting (STRATA_PF_COMBINED_PIN_CAP=1).
    struct CombinedEntry { uint64_t bytes; int owner; };
    std::mutex combined_mu;
    std::map<const void*, CombinedEntry> combined_ptrs;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    std::vector<void*> registered_ptrs;   // host ranges registered via pin_register (for WDDM quiet exit teardown)
#endif
    void* soft = nullptr;
    uint64_t soft_bytes = 0;
    void* hard = nullptr;
    uint64_t hard_bytes = 0;
    bool taken = false;
    uint64_t arena_pinned = 0;    // what the arena registered (for the hint)
    int hard_retries = 0;
    State() {
        uint64_t mib = 0;
        if (parse_env_u64(std::getenv("STRATA_TEST_PIN_BUDGET_MIB"), mib))
            sim_budget.store(shift_sat(mib, 20), std::memory_order_relaxed);
    }
};
inline State& st() {
    static State s;
    return s;
}
// caller holds the lock
inline bool sim_charge(State& s, const void* p, uint64_t bytes) {
    const uint64_t budget = s.sim_budget.load(std::memory_order_acquire);
    if (budget == 0) return true;
    uint64_t prev_bytes = 0;
    if (p != nullptr) {
        auto it = s.sim_ptrs.find(p);
        if (it != s.sim_ptrs.end()) prev_bytes = it->second;
    }
    const uint64_t base_used = s.sim_used >= prev_bytes ? (s.sim_used - prev_bytes) : 0;
    if (!sim_fits(base_used, bytes, budget)) return false;
    if (p != nullptr) {
        try {
            s.sim_ptrs[p] = bytes;
        } catch (...) {
            return false;
        }
    }
    s.sim_used = base_used + bytes;
    if (s.sim_used > s.sim_peak) s.sim_peak = s.sim_used;
    return true;
}
inline void sim_uncharge(State& s, const void* p) {
    if (s.sim_budget.load(std::memory_order_acquire) == 0) return;
    auto it = s.sim_ptrs.find(p);
    if (it == s.sim_ptrs.end()) return;
    s.sim_used = s.sim_used >= it->second ? (s.sim_used - it->second) : 0;
    s.sim_ptrs.erase(it);
}

inline bool x05_try_reserve(uint64_t bytes, int owner) {
    if (!amd_combined_pin_cap_enabled()) return true;
    auto& b = amd_pinned_budget();
    if (b.cap() == 0) b.refresh_cap();  // size once unless the caller already set the cap
    return b.reserve(owner, bytes);
}
inline void x05_release_bytes(uint64_t bytes, int owner) {
    if (amd_combined_pin_cap_enabled())
        amd_pinned_budget().release(owner, bytes);
}
inline void x05_track(State& s, const void* p, uint64_t bytes, int owner) {
    if (!amd_combined_pin_cap_enabled() || p == nullptr) return;
    std::lock_guard<std::mutex> g(s.combined_mu);
    (void) s.combined_ptrs.erase(p);
    try { s.combined_ptrs[p] = State::CombinedEntry{bytes, owner}; } catch (...) {}
}
inline void x05_untrack_release(State& s, const void* p) {
    if (!amd_combined_pin_cap_enabled() || p == nullptr) return;
    State::CombinedEntry e{0, -1};
    {
        std::lock_guard<std::mutex> g(s.combined_mu);
        auto it = s.combined_ptrs.find(p);
        if (it == s.combined_ptrs.end()) return;
        e = it->second;
        s.combined_ptrs.erase(it);
    }
    amd_pinned_budget().release(e.owner, e.bytes);
}

inline cudaError_t alloc_locked(State& s, void** p, size_t bytes, unsigned flags,
                                int owner = PinnedBudget::kOwnerOther) {
    if (p == nullptr) return cudaErrorInvalidValue;
    const uint64_t n = static_cast<uint64_t>(bytes);
    const uint64_t budget = s.sim_budget.load(std::memory_order_acquire);
    if (budget != 0 && !sim_fits(s.sim_used, n, budget)) return cudaErrorMemoryAllocation;
    if (!x05_try_reserve(n, owner)) return cudaErrorMemoryAllocation;
    const cudaError_t e = cudaHostAlloc(p, bytes, flags);
    if (e == cudaSuccess) {
        (void) sim_charge(s, *p, n);
        x05_track(s, *p, n, owner);
    } else {
        x05_release_bytes(n, owner);
    }
    return e;
}
inline cudaError_t free_locked(State& s, void* p) {
    if (p == nullptr) return cudaSuccess;
    const auto result=cudaFreeHost(p);
    if (result!=cudaSuccess) return result; // ownership unknown: retain the budget charge

    sim_uncharge(s, p);
    x05_untrack_release(s, p);
    return cudaSuccess;
}

inline uint64_t soft_reserve_default_mib() {
    uint64_t parsed = 0;
    if (parse_env_u64(std::getenv("STRATA_PIN_RESERVE_MIB"), parsed))
        return parsed;
#if defined(_WIN32)   // Windows WDDM (CUDA and HIP): keep soft/hard headroom so verify/session/drafter mapped buffers succeed after arena pinning
    return 640;
#else
    return st().sim_budget.load(std::memory_order_acquire) != 0 ? 640 : 0;   // Linux: only when the test ceiling is on
#endif
}
}  // namespace pin_detail

/// cudaHostRegister through the (test) budget, charging `owner` in the combined AMD cap.
inline cudaError_t pin_register_owner(void* p, size_t bytes, unsigned flags,
                                      int owner = PinnedBudget::kOwnerExpert) {
    auto& s = pin_detail::st();
    const uint64_t n = static_cast<uint64_t>(bytes);
    if (!pin_detail::x05_try_reserve(n, owner)) return cudaErrorMemoryAllocation;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    if (s.sim_budget.load(std::memory_order_acquire) == 0) {
        const cudaError_t e = cudaHostRegister(p, bytes, flags);
        if (e == cudaSuccess) {
            pin_detail::x05_track(s, p, n, owner);
            std::lock_guard<std::mutex> g(s.mu);
            try { s.registered_ptrs.push_back(p); } catch (...) {}
        } else {
            pin_detail::x05_release_bytes(n, owner);
        }
        return e;
    }
    std::lock_guard<std::mutex> g(s.mu);
    const uint64_t budget = s.sim_budget.load(std::memory_order_acquire);
    if (budget != 0 && !pin_detail::sim_fits(s.sim_used, n, budget)) {
        pin_detail::x05_release_bytes(n, owner);
        return cudaErrorMemoryAllocation;
    }
    const cudaError_t e = cudaHostRegister(p, bytes, flags);
    if (e == cudaSuccess) {
        (void) pin_detail::sim_charge(s, p, n);
        pin_detail::x05_track(s, p, n, owner);
        if (p != nullptr) { try { s.registered_ptrs.push_back(p); } catch (...) {} }
    } else {
        pin_detail::x05_release_bytes(n, owner);
    }
    return e;
#else
    if (s.sim_budget.load(std::memory_order_acquire) == 0) {
        const cudaError_t e = cudaHostRegister(p, bytes, flags);
        if (e == cudaSuccess) pin_detail::x05_track(s, p, n, owner);
        else pin_detail::x05_release_bytes(n, owner);
        return e;
    }
    std::lock_guard<std::mutex> g(s.mu);
    const uint64_t budget = s.sim_budget.load(std::memory_order_acquire);
    if (budget != 0 && !pin_detail::sim_fits(s.sim_used, n, budget)) {
        pin_detail::x05_release_bytes(n, owner);
        return cudaErrorMemoryAllocation;
    }
    const cudaError_t e = cudaHostRegister(p, bytes, flags);
    if (e == cudaSuccess) {
        (void) pin_detail::sim_charge(s, p, n);
        pin_detail::x05_track(s, p, n, owner);
    } else {
        pin_detail::x05_release_bytes(n, owner);
    }
    return e;
#endif
}
inline cudaError_t pin_register(void* p, size_t bytes, unsigned flags) {
    return pin_register_owner(p, bytes, flags, PinnedBudget::kOwnerExpert);
}
inline cudaError_t pin_unregister(void* p) {
    const cudaError_t e = cudaHostUnregister(p);
    if (e != cudaSuccess) return e;
    auto& s = pin_detail::st();
    pin_detail::x05_untrack_release(s, p);
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    {
        std::lock_guard<std::mutex> g(s.mu);
        if (s.sim_budget.load(std::memory_order_acquire) != 0) pin_detail::sim_uncharge(s, p);
        auto it = std::find(s.registered_ptrs.begin(), s.registered_ptrs.end(), p);
        if (it != s.registered_ptrs.end()) s.registered_ptrs.erase(it);
    }
#else
    if (s.sim_budget.load(std::memory_order_acquire) != 0) {
        std::lock_guard<std::mutex> g(s.mu);
        pin_detail::sim_uncharge(s, p);
    }
#endif
    return e;
}

#if defined(_WIN32) && defined(STRATA_USE_HIP)
/// Windows HIP graceful exit teardown: drops the GPU driver's registration of every host range currently registered via
/// pin_register (and releases any still-held headroom reserves) for a process that ends right after via _Exit().
/// The arenas stay mapped; their destructors must not run after this call.  Returns the number of ranges unregistered.
inline int pin_unregister_all_tracked() {
    auto& s = pin_detail::st();
    std::vector<void*> ptrs;
    void* soft = nullptr;
    void* hard = nullptr;
    {
        std::lock_guard<std::mutex> g(s.mu);
        ptrs.swap(s.registered_ptrs);
        soft = s.soft;
        s.soft = nullptr;
        s.soft_bytes = 0;
        hard = s.hard;
        s.hard = nullptr;
        s.hard_bytes = 0;
    }
    int n = 0;
    for (void* p : ptrs) {
        if (p != nullptr && cudaHostUnregister(p) == cudaSuccess) ++n;
    }
    if (soft != nullptr) (void) cudaFreeHost(soft);
    if (hard != nullptr) (void) cudaFreeHost(hard);
    (void) cudaGetLastError();
    return n;
}
#endif

/// Take the reserves (call before the expert arena pins).  Never fails.
inline void pin_reserve_take() {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    if (s.taken) return;
    s.taken = true;
    const uint64_t soft_mib = pin_detail::soft_reserve_default_mib();
    if (soft_mib == 0) return;
    const uint64_t hard_mib = soft_mib / 4 > 64 ? soft_mib / 4 : 64;
    // the hard one first: it is the one whose absence ends a load.  Shrink by halves down to 16 MiB.
    auto take = [&](void*& p, uint64_t& got, uint64_t mib) {
        const uint64_t max_mib = static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) >> 20;
        if (mib > max_mib) mib = max_mib;
        for (; mib >= 16; mib /= 2) {
            void* q = nullptr;
            const uint64_t bytes = mib << 20;
            if (pin_detail::alloc_locked(s, &q, static_cast<size_t>(bytes), cudaHostAllocPortable) == cudaSuccess) {
                p = q;
                got = bytes;
                return;
            }
            (void) cudaGetLastError();
        }
    };
    take(s.hard, s.hard_bytes, hard_mib);
    take(s.soft, s.soft_bytes, soft_mib);
    const uint64_t got_mib = (s.soft_bytes >> 20) + (s.hard_bytes >> 20);
    const uint64_t want_mib = soft_mib > (std::numeric_limits<uint64_t>::max)() - hard_mib
        ? (std::numeric_limits<uint64_t>::max)() : (soft_mib + hard_mib);
    std::fprintf(stderr, "strata: pinned-memory headroom: holding %llu MiB for the buffers allocated after the expert arena "
                         "(released after it: %llu MiB; kept until needed: %llu MiB; STRATA_PIN_RESERVE_MIB changes it)\n",
                 (unsigned long long) got_mib, (unsigned long long) (s.soft_bytes >> 20),
                 (unsigned long long) (s.hard_bytes >> 20));
    if (got_mib < want_mib)
        std::fprintf(stderr, "strata: WARNING: pinned-memory budget is already nearly spent before the expert arena "
                             "(got %llu of %llu MiB of headroom)\n",
                     (unsigned long long) got_mib, (unsigned long long) want_mib);
}
/// The arena is placed: hand the soft reserve back.
inline void pin_reserve_release_soft() {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    if (s.soft == nullptr) return;
    const auto freed=pin_detail::free_locked(s,s.soft);
    s.soft=nullptr; // do not retry an ambiguous driver free
    if (freed!=cudaSuccess) {
        std::fprintf(stderr,"strata: soft pinned headroom release not confirmed: %s\n",cudaGetErrorString(freed));
        s.soft_bytes=0; return;
    }
    std::fprintf(stderr, "strata: pinned-memory headroom: %llu MiB handed back after the expert arena\n",
                 (unsigned long long) (s.soft_bytes >> 20));
    s.soft_bytes = 0;
}
/// The engine is up (or the hard allocation needs it): hand the hard reserve back.
inline void pin_reserve_release_hard() {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    if (s.hard == nullptr) return;
    pin_detail::free_locked(s, s.hard);
    s.hard = nullptr;
    s.hard_bytes = 0;
}
inline void pin_note_arena(uint64_t pinned_bytes) {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    s.arena_pinned = pinned_bytes;
    // TEST knob: the driver took everything but N KiB (what WDDM did on the 64 GB PC: the arena pinned to the ceiling)
    if (s.sim_budget.load(std::memory_order_acquire) != 0) {
        uint64_t left_kib = 0;
        if (pin_detail::parse_env_u64(std::getenv("STRATA_TEST_PIN_LEFT_KIB"), left_kib)) {
            const uint64_t add_bytes = pin_detail::shift_sat(left_kib, 10);
            const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
            const uint64_t next_budget = (s.sim_used > max_u64 - add_bytes) ? max_u64 : (s.sim_used + add_bytes);
            s.sim_budget.store(next_budget, std::memory_order_release);
        }
    }
}
inline uint64_t pin_sim_peak() {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    return s.sim_peak;
}
/// Test knob only: one line with the simulated ceiling, what is pinned now and the peak.
inline void pin_sim_report(const char* when) {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    const uint64_t budget = s.sim_budget.load(std::memory_order_acquire);
    if (budget == 0) return;
    std::fprintf(stderr, "strata: test pinned budget %llu MiB: %llu MiB charged, peak %llu MiB (%s)\n",
                 (unsigned long long) (budget >> 20), (unsigned long long) (s.sim_used >> 20),
                 (unsigned long long) (s.sim_peak >> 20), when ? when : "unknown");
}

/// cudaHostAlloc for a buffer the engine cannot run without.  On a refusal it hands the reserves back and tries once
/// more; the caller still reports a second refusal.
inline cudaError_t host_alloc_guarded_owner(void** p, size_t bytes, unsigned flags,
                                            int owner = PinnedBudget::kOwnerOther) {
    if (p == nullptr) return cudaErrorInvalidValue;
    auto& s = pin_detail::st();
    {
        std::lock_guard<std::mutex> g(s.mu);
        const cudaError_t e = pin_detail::alloc_locked(s, p, bytes, flags, owner);
        if (e == cudaSuccess) return e;
        (void) cudaGetLastError();
        if (e != cudaErrorMemoryAllocation || (s.hard == nullptr && s.soft == nullptr)) return e;
        cudaError_t first_error=cudaSuccess;
        auto retire=[&](void*& ptr,uint64_t& held) {
            if (!ptr) return;
            const auto ret=pin_detail::free_locked(s,ptr);
            ptr=nullptr; held=0;
            if (first_error==cudaSuccess) first_error=ret;
        };
        retire(s.soft,s.soft_bytes);
        retire(s.hard,s.hard_bytes);
        if (first_error!=cudaSuccess) return first_error;
        ++s.hard_retries;
        std::fprintf(stderr, "strata: pinned-memory headroom: a %llu KiB pinned buffer was refused; the held headroom is handed back "
                             "and the allocation retried\n", (unsigned long long) (bytes >> 10));
        const cudaError_t e2 = pin_detail::alloc_locked(s, p, bytes, flags, owner);
        if (e2 != cudaSuccess) (void) cudaGetLastError();
        return e2;
    }
}
inline cudaError_t host_alloc_guarded(void** p, size_t bytes, unsigned flags) {
    return host_alloc_guarded_owner(p, bytes, flags, PinnedBudget::kOwnerOther);
}
/// Matching free for host_alloc_guarded / host_alloc_guarded_owner: returns
/// the simulated-budget and combined-cap reservation exactly once.
inline void host_free_guarded(void* p) {
    if (p == nullptr) return;
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    pin_detail::free_locked(s, p);
}

/// The sentence every hard failure ends with, so the app can recognise it in the log.
inline std::string pin_exhausted_hint() {
    auto& s = pin_detail::st();
    uint64_t arena_pinned = 0;
    {
        std::lock_guard<std::mutex> g(s.mu);
        arena_pinned = s.arena_pinned;
    }
    const uint64_t gib = arena_pinned >> 30;
    std::string t = "[pinned-memory-exhausted] the OS gave no more page-locked memory";
    if (gib > 2) t += "; start again with STRATA_ARENA_PIN_GIB=" + std::to_string(gib - 2) + " (pin less of the expert arena) or with the low-RAM option";
    return t;
}

}  // namespace strata::core
