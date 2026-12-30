// Design-origin X05 (upstream v0.2.45 #11266, hip_ttm_budget.hpp):
// combined process-wide cap for AMD host-pinned KV and expert arena memory.
//
// Both the KV host pool and the pinned expert arena used to compute their own
// Linux AMDGPU ttm.pages_limit ceiling independently, so together they could
// exceed what TTM / host RAM can actually pin.  The shared budget uses
//   min(floor(ttm.pages_limit * 4096 * 0.85), MemAvailable)
// and accounts for pinned bytes by owner (KV, Expert, Other) with an atomic
// check+reserve so concurrent owners cannot both pass the same ceiling.
//
// An unreadable / zero cap is reported as Unavailable (never "unlimited"), and
// a readable cap with zero remaining bytes is reported as Exhausted.  CUDA-side
// pinned regions are reflected through MemAvailable and are not added twice to
// the AMD TTM owner counters.  Default-OFF opt-in via
// STRATA_PF_COMBINED_PIN_CAP=1; when off the legacy per-owner paths are intact.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::core {

enum class PinBudgetState : uint8_t {
    Unavailable = 0,  // cap could not be read or is zero: never interpreted as unlimited
    Exhausted = 1,    // valid cap, no remaining bytes (or reservation overflow)
    Ok = 2
};

struct PinBudgetStatus {
    PinBudgetState state = PinBudgetState::Unavailable;
    uint64_t cap_bytes = 0;
    uint64_t pinned_bytes = 0;
    uint64_t remaining_bytes = 0;
};

/// Safe total pinned-GTT ceiling: 85% of Linux AMDGPU ttm.pages_limit (4 KiB pages).
/// Returns 0 for invalid/zero/huge page counts (saturating arithmetic).
inline uint64_t hip_ttm_total_cap_bytes(uint64_t ttm_pages) noexcept {
    constexpr uint64_t kMaxPages = 1ull << 48;
    if (ttm_pages == 0 || ttm_pages >= kMaxPages) return 0;
    const uint64_t bytes = ttm_pages * 4096ull;  // cannot overflow for ttm_pages < 2^48
    return static_cast<uint64_t>(0.85 * static_cast<double>(bytes));
}

/// Combined cap from TTM and host-wide available RAM (0 when either is unavailable).
inline uint64_t combined_pin_cap_bytes(uint64_t ttm_pages, uint64_t mem_available_bytes) noexcept {
    const uint64_t ttm_cap = hip_ttm_total_cap_bytes(ttm_pages);
    if (ttm_cap == 0 || mem_available_bytes == 0) return 0;
    return ttm_cap < mem_available_bytes ? ttm_cap : mem_available_bytes;
}

inline PinBudgetStatus pin_budget_status(uint64_t cap_bytes, uint64_t pinned_bytes) noexcept {
    PinBudgetStatus s;
    s.cap_bytes = cap_bytes;
    s.pinned_bytes = pinned_bytes;
    if (cap_bytes == 0) {
        s.state = PinBudgetState::Unavailable;
        return s;
    }
    if (pinned_bytes >= cap_bytes) {
        s.state = PinBudgetState::Exhausted;
        s.remaining_bytes = 0;
        return s;
    }
    s.state = PinBudgetState::Ok;
    s.remaining_bytes = cap_bytes - pinned_bytes;
    return s;
}

#if defined(__linux__)
/// Read Linux AMDGPU ttm.pages_limit (4 KiB pages), falling back to 50% of physical RAM if absent.
inline uint64_t hip_linux_read_ttm_pages_limit() noexcept {
    if (std::FILE* tf = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
        unsigned long long pages = 0;
        const bool ok = std::fscanf(tf, "%llu", &pages) == 1 && pages > 0 && pages < (1ull << 48);
        std::fclose(tf);
        if (ok) return static_cast<uint64_t>(pages);
    }
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (phys_pages > 0 && page_sz > 0)
        return (static_cast<uint64_t>(phys_pages) * static_cast<uint64_t>(page_sz) / 2ull) / 4096ull;
    return 0;
}

/// Read Linux /proc/meminfo MemAvailable in bytes (0 if unavailable).
inline uint64_t hip_linux_read_mem_available_bytes() noexcept {
    if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, mf)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                std::fclose(mf);
                return static_cast<uint64_t>(kb) * 1024ull;
            }
        }
        std::fclose(mf);
    }
    return 0;
}
#endif

inline bool amd_combined_pin_cap_enabled() noexcept {
    const char* e = std::getenv("STRATA_PF_COMBINED_PIN_CAP");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

/// Process-wide owner-counted pinned budget with atomic check+reserve.
class PinnedBudget {
public:
    static constexpr int kOwnerKv = 0;
    static constexpr int kOwnerExpert = 1;
    static constexpr int kOwnerOther = 2;
    static constexpr int kOwners = 3;

    void set_cap(uint64_t cap_bytes) noexcept { cap_.store(cap_bytes, std::memory_order_release); }
    uint64_t cap() const noexcept { return cap_.load(std::memory_order_acquire); }

#if defined(__linux__)
    /// Refresh the cap from live TTM and MemAvailable; returns the new cap.
    uint64_t refresh_cap() noexcept {
        const uint64_t cap = combined_pin_cap_bytes(hip_linux_read_ttm_pages_limit(),
                                                    hip_linux_read_mem_available_bytes());
        set_cap(cap);
        return cap;
    }
#endif

    uint64_t owner_bytes(int owner) const noexcept {
        return owner >= 0 && owner < kOwners ? owner_[owner].load(std::memory_order_relaxed) : 0;
    }
    uint64_t total_pinned() const noexcept { return total_.load(std::memory_order_acquire); }
    PinBudgetStatus status() const noexcept { return pin_budget_status(cap(), total_pinned()); }

    /// Atomically check the cap and reserve `bytes` for `owner`.  A cap of 0
    /// (Unavailable) never succeeds; a zero remaining budget never means
    /// unlimited.  Returns false on invalid owner, overflow or exhaustion.
    bool reserve(int owner, uint64_t bytes) noexcept {
        if (owner < 0 || owner >= kOwners || bytes == 0) return false;
        const uint64_t cap = cap_.load(std::memory_order_acquire);
        if (cap == 0) return false;
        uint64_t cur = total_.load(std::memory_order_acquire);
        for (;;) {
            if (cur >= cap || bytes > cap - cur) return false;
            if (total_.compare_exchange_weak(cur, cur + bytes,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                owner_[owner].fetch_add(bytes, std::memory_order_relaxed);
                return true;
            }
        }
    }

    /// Release a previously reserved range (saturating per owner and in total).
    void release(int owner, uint64_t bytes) noexcept {
        if (owner < 0 || owner >= kOwners || bytes == 0) return;
        auto& counter = owner_[owner];
        uint64_t owned = counter.load(std::memory_order_relaxed);
        uint64_t give_back = 0;
        while (owned > 0) {
            const uint64_t next = owned > bytes ? owned - bytes : 0;
            if (counter.compare_exchange_weak(owned, next, std::memory_order_relaxed)) {
                give_back = owned - next;
                break;
            }
        }
        uint64_t cur = total_.load(std::memory_order_acquire);
        while (cur > 0 && !total_.compare_exchange_weak(cur, cur > give_back ? cur - give_back : 0,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {}
    }

    void reset() noexcept {
        for (auto& c : owner_) c.store(0, std::memory_order_relaxed);
        total_.store(0, std::memory_order_release);
        cap_.store(0, std::memory_order_release);
    }

private:
    std::atomic<uint64_t> cap_{0};
    std::array<std::atomic<uint64_t>, kOwners> owner_{};
    std::atomic<uint64_t> total_{0};
};

inline PinnedBudget& amd_pinned_budget() noexcept {
    static PinnedBudget budget;
    return budget;
}

}  // namespace strata::core
