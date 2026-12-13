// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata / Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/host_range_lock.hpp
//
// Header-only C++17 port of XeStrata's dynamic host range lock (commit e4ad10e) for parked K/V
// buffers, strengthening the 0-SSD invariant on Ubuntu 24.04.5 LTS & Windows 11.
//
// Design invariants:
// - Opt-in default OFF: DynamicHostRangeLocker performs zero OS mlock/VirtualLock calls until
//   explicitly enabled.
// - Strict 0-SSD budget cap: total locked bytes never exceed the configured static or dynamic cap.
// - Overlapping & adjacent range accounting: disjoint elementary segments are reference-counted so
//   overlapping ranges never double-count locked bytes or prematurely unlock still-held regions,
//   and adjacent ranges remain cleanly independent.
// - Graceful fallback on ENOMEM/EPERM: partial grants and OS refusals are non-fatal, keep
//   unlocked bytes pageable, and never corrupt accounting or crash.
#pragma once

#include "strata/platform/working_set.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// Page-locks a host memory range against OS reclaim/swap and unlocks it.
/// `lock` returns the bytes actually locked (fewer than requested on partial success or refusal;
/// the remainder stays pageable) and `unlock` releases the exact range previously locked.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes) = nullptr;
    void (*unlock)(const void* p, size_t bytes) = nullptr;
};

/// Lightweight host memory telemetry snapshot used to compute a dynamic per-park lock ceiling.
struct HostMemorySnapshot {
    bool valid = false;
    uint64_t available = 0;      ///< smallest of MemAvailable, cgroup room, and operator cap
    uint64_t mem_available = 0;  ///< OS MemAvailable (0 if unknown)
    uint64_t cma_free = 0;       ///< Linux CmaFree bytes (0 elsewhere)
};

namespace detail {

/// Default safety reserve kept unlocked for the OS, GPU driver, and non-KV process pages (2.5 GiB).
inline constexpr uint64_t kDefaultHostLockReserveBytes = uint64_t(2560) << 20;

/// Rate-limited diagnostic log (at most once every 10 seconds across all ranges and parks).
inline void note_short_host_lock(size_t asked, size_t got, const std::string& note) {
    static std::atomic<int64_t> last{(std::numeric_limits<int64_t>::min)() / 2};
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    int64_t prev = last.load(std::memory_order_relaxed);
    if (now - prev < 10 || !last.compare_exchange_strong(prev, now)) return;
    std::fprintf(stderr, "strata: host range lock: page lock took %zu of %zu MiB (%s)\n",
                 got >> 20, asked >> 20, note.c_str());
}

inline size_t os_lock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
    const strata::platform::PageLockOutcome r =
        strata::platform::lock_pages_resident(const_cast<void*>(p), static_cast<uint64_t>(bytes));
    if (r.locked_bytes < bytes) note_short_host_lock(bytes, static_cast<size_t>(r.locked_bytes), r.note);
    return static_cast<size_t>(r.locked_bytes);
}

inline void os_unlock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    strata::platform::unlock_pages_resident(const_cast<void*>(p), static_cast<uint64_t>(bytes));
}

}  // namespace detail

/// OS page-lock hook (`mlock` on Linux, dynamic working-set minimum + `VirtualLock` on Windows).
/// Refusals and partial locks are non-fatal: unlocked ranges stay pageable.
inline const HostRangeLock kMlockRange = {detail::os_lock_range, detail::os_unlock_range};

/// Dynamic ceiling on total page-locked bytes for a parked K/V tier (ported from XeStrata's
/// `conversation_lock_cap`). Re-evaluated on each park from current host memory (subtracting
/// Linux CMA free pages) and the reserve floor (`max(reserve_bytes, default_reserve_bytes)`),
/// bounded by `budget`.
inline size_t compute_conversation_lock_cap(
    size_t budget, size_t already_locked, uint64_t reserve_bytes, const HostMemorySnapshot& mem,
    uint64_t default_reserve_bytes = detail::kDefaultHostLockReserveBytes) {
    if (budget == 0) return 0;
    // Unknown telemetry: ask up to the tier budget and let the OS refuse what cannot fit.
    if (!mem.valid) return budget;

    uint64_t avail = mem.available;
    if (mem.cma_free > 0 && mem.mem_available > 0) {
        const uint64_t host_pinnable =
            mem.mem_available > mem.cma_free ? (mem.mem_available - mem.cma_free) : 0;
        avail = (std::min)(avail, host_pinnable);
    }

    const uint64_t floor = (std::max)(reserve_bytes, default_reserve_bytes);
    const uint64_t spare = avail > floor ? (avail - floor) : 0;
    const uint64_t cap =
        spare > (std::numeric_limits<uint64_t>::max)() - already_locked
            ? (std::numeric_limits<uint64_t>::max)()
            : static_cast<uint64_t>(already_locked) + spare;
    return cap < budget ? static_cast<size_t>(cap) : budget;
}

/// Telemetry counters for DynamicHostRangeLocker.
struct HostRangeLockStats {
    bool enabled = false;
    size_t locked_bytes = 0;
    size_t active_leases = 0;
    size_t active_segments = 0;
    uint64_t lock_calls = 0;
    uint64_t unlock_calls = 0;
    uint64_t os_lock_calls = 0;
    uint64_t os_unlock_calls = 0;
    uint64_t partial_locks = 0;
    uint64_t refusals = 0;
    uint64_t budget_capped_bytes = 0;
};

/// Dynamic host range locker for parked K/V buffers.
///
/// Opt-in default OFF: until `enable(...)` or `set_enabled(true)` is called with a non-zero
/// budget cap and valid lock hooks, all lock requests return 0 without touching the OS.
/// Supports arbitrary overlapping, duplicate, and adjacent ranges via reference-counted disjoint
/// elementary segments and per-lease span tracking.
class DynamicHostRangeLocker {
public:
    DynamicHostRangeLocker() = default;

    ~DynamicHostRangeLocker() { unlock_all(); }

    DynamicHostRangeLocker(const DynamicHostRangeLocker&) = delete;
    DynamicHostRangeLocker& operator=(const DynamicHostRangeLocker&) = delete;

    /// Returns whether dynamic host range locking is enabled (default: false).
    bool enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    /// Explicitly enables or disables locking. Disabling immediately unlocks all held ranges.
    void set_enabled(bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on) {
            unlock_all_locked();
            enabled_ = false;
            return;
        }
        if (hooks_ == nullptr) hooks_ = &kMlockRange;
        enabled_ = true;
    }

    /// Configures a static strict 0-SSD budget cap in bytes.
    void set_budget_cap(size_t cap_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        cap_of_ = [cap_bytes]() -> size_t { return cap_bytes; };
    }

    /// Configures a dynamic budget cap callback re-read on every `lock_range()` call.
    template <class CapFn, class = std::enable_if_t<std::is_invocable_r_v<size_t, CapFn>>>
    void set_cap_provider(CapFn&& cap_fn) {
        std::lock_guard<std::mutex> lk(mu_);
        cap_of_ = std::forward<CapFn>(cap_fn);
    }

    /// Replaces the OS page-lock hook pair. Unlocks any currently held ranges first so the old
    /// hook pairs cleanly with its own unlocks.
    void set_lock_hooks(const HostRangeLock* hooks) {
        std::lock_guard<std::mutex> lk(mu_);
        unlock_all_locked();
        hooks_ = hooks;
    }

    /// Opt-in convenience helper: enables locking with `kMlockRange` and a static budget cap.
    void enable_default_lock(size_t budget_cap_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        unlock_all_locked();
        hooks_ = &kMlockRange;
        cap_of_ = [budget_cap_bytes]() -> size_t { return budget_cap_bytes; };
        enabled_ = (budget_cap_bytes > 0);
    }

    /// Opt-in convenience helper: enables locking with `kMlockRange` and a dynamic cap callback.
    template <class CapFn, class = std::enable_if_t<std::is_invocable_r_v<size_t, CapFn>>>
    void enable_default_lock(CapFn&& cap_fn) {
        std::lock_guard<std::mutex> lk(mu_);
        unlock_all_locked();
        hooks_ = &kMlockRange;
        cap_of_ = std::forward<CapFn>(cap_fn);
        enabled_ = true;
    }

    /// Attempts to page-lock [p, p + bytes) within the current budget cap.
    ///
    /// - When disabled (default OFF) or `p == nullptr` or `bytes == 0`, returns 0.
    /// - Any subrange already locked by an overlapping lease is reference-counted without
    ///   redundant OS lock calls or double-charging the budget.
    /// - Uncovered subranges are locked up to `cap - locked_bytes()`. On OS partial grant or
    ///   refusal (ENOMEM/EPERM), only the actually locked prefix is recorded and the rest stays
    ///   pageable.
    /// - Returns the total bytes of [p, p + bytes) now held under this lease (already-locked +
    ///   newly-locked).
    size_t lock_range(const void* p, size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        ++lock_calls_;
        if (!enabled_ || hooks_ == nullptr || hooks_->lock == nullptr || hooks_->unlock == nullptr) {
            return 0;
        }
        if (p == nullptr || bytes == 0) return 0;

        const uintptr_t start = reinterpret_cast<uintptr_t>(p);
        if (bytes > (std::numeric_limits<uintptr_t>::max)() - start) return 0;
        const uintptr_t end = start + bytes;

        const size_t cap = cap_of_ ? cap_of_() : 0;

        // Ensure segment boundaries exist at `start` and `end` if they fall inside existing segments.
        split_segment_at_locked(start);
        split_segment_at_locked(end);

        Lease lease;
        lease.start = start;
        lease.requested = bytes;

        uintptr_t cur = start;
        bool had_partial = false;
        bool had_refusal = false;

        auto it = segments_.lower_bound(start);
        while (cur < end) {
            if (it != segments_.end() && it->first == cur) {
                // Already locked segment inside [start, end): bump refcount, no OS call, no extra budget.
                const uintptr_t seg_end = it->second.end;
                ++it->second.refcount;
                lease.spans.emplace_back(cur, seg_end);
                lease.covered += static_cast<size_t>(seg_end - cur);
                cur = seg_end;
                ++it;
                continue;
            }

            // Uncovered gap [cur, gap_end).
            const uintptr_t gap_end = (it != segments_.end() && it->first < end) ? it->first : end;
            const size_t gap_len = static_cast<size_t>(gap_end - cur);

            if (locked_bytes_ >= cap) {
                budget_capped_bytes_ += gap_len;
                cur = gap_end;
                continue;
            }

            const size_t remaining_budget = cap - locked_bytes_;
            const size_t ask = (std::min)(gap_len, remaining_budget);
            if (ask < gap_len) {
                budget_capped_bytes_ += (gap_len - ask);
            }

            ++os_lock_calls_;
            const size_t got = hooks_->lock(reinterpret_cast<const void*>(cur), ask);
            const size_t clamped_got = (std::min)(got, ask);

            if (clamped_got == 0) {
                had_refusal = true;
            } else {
                if (clamped_got < ask) had_partial = true;
                const uintptr_t locked_end = cur + clamped_got;
                segments_.emplace(cur, Segment{locked_end, 1});
                locked_bytes_ += clamped_got;
                lease.spans.emplace_back(cur, locked_end);
                lease.covered += clamped_got;
            }

            cur = gap_end;
        }

        if (had_refusal) ++refusals_;
        if (had_partial) ++partial_locks_;

        if (!lease.spans.empty()) {
            leases_.push_back(std::move(lease));
            return leases_.back().covered;
        }
        return 0;
    }

    /// Releases a previously acquired lease starting at `p` (matching `bytes` against either the
    /// requested or covered length; if `bytes == 0`, releases the earliest lease starting at `p`).
    /// Decrements reference counts only on the exact spans acquired by that lease, calling OS
    /// `unlock` only when a segment's reference count drops to zero.
    /// Returns the number of bytes actually unlocked at the OS level.
    size_t unlock_range(const void* p, size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        ++unlock_calls_;
        if (p == nullptr) return 0;

        const uintptr_t start = reinterpret_cast<uintptr_t>(p);
        auto lease_it = find_lease_locked(start, bytes);
        if (lease_it == leases_.end()) return 0;

        const Lease lease = std::move(*lease_it);
        leases_.erase(lease_it);

        size_t os_unlocked = 0;
        for (const auto& span : lease.spans) {
            os_unlocked += release_span_locked(span.first, span.second);
        }
        return os_unlocked;
    }

    /// Unlocks all currently locked ranges immediately and clears all leases.
    void unlock_all() {
        std::lock_guard<std::mutex> lk(mu_);
        unlock_all_locked();
    }

    size_t locked_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return locked_bytes_;
    }

    size_t active_leases() const {
        std::lock_guard<std::mutex> lk(mu_);
        return leases_.size();
    }

    size_t active_segments() const {
        std::lock_guard<std::mutex> lk(mu_);
        return segments_.size();
    }

    HostRangeLockStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        HostRangeLockStats s;
        s.enabled = enabled_;
        s.locked_bytes = locked_bytes_;
        s.active_leases = leases_.size();
        s.active_segments = segments_.size();
        s.lock_calls = lock_calls_;
        s.unlock_calls = unlock_calls_;
        s.os_lock_calls = os_lock_calls_;
        s.os_unlock_calls = os_unlock_calls_;
        s.partial_locks = partial_locks_;
        s.refusals = refusals_;
        s.budget_capped_bytes = budget_capped_bytes_;
        return s;
    }

private:
    struct Segment {
        uintptr_t end = 0;
        size_t refcount = 0;
    };

    struct Lease {
        uintptr_t start = 0;
        size_t requested = 0;
        size_t covered = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    };

    /// If `addr` falls strictly inside an existing segment [seg_start, seg_end), splits it into
    /// [seg_start, addr) and [addr, seg_end) preserving `refcount`.
    void split_segment_at_locked(uintptr_t addr) {
        if (segments_.empty()) return;
        auto it = segments_.lower_bound(addr);
        if (it == segments_.begin()) return;
        --it;
        if (it->first < addr && addr < it->second.end) {
            const uintptr_t orig_end = it->second.end;
            const size_t rc = it->second.refcount;
            it->second.end = addr;
            segments_.emplace(addr, Segment{orig_end, rc});
        }
    }

    std::vector<Lease>::iterator find_lease_locked(uintptr_t start, size_t bytes) {
        // First pass: exact match on (start, requested) or (start, covered).
        if (bytes > 0) {
            for (auto it = leases_.begin(); it != leases_.end(); ++it) {
                if (it->start == start && (it->requested == bytes || it->covered == bytes)) {
                    return it;
                }
            }
        }
        // Fallback: earliest lease at `start` if `bytes == 0`.
        if (bytes == 0) {
            for (auto it = leases_.begin(); it != leases_.end(); ++it) {
                if (it->start == start) return it;
            }
        }
        return leases_.end();
    }

    size_t release_span_locked(uintptr_t span_start, uintptr_t span_end) {
        if (span_start >= span_end) return 0;
        split_segment_at_locked(span_start);
        split_segment_at_locked(span_end);

        size_t unlocked_total = 0;
        auto it = segments_.lower_bound(span_start);
        while (it != segments_.end() && it->first < span_end) {
            const uintptr_t seg_start = it->first;
            const uintptr_t seg_end = it->second.end;
            const size_t seg_len = static_cast<size_t>(seg_end - seg_start);
            if (it->second.refcount > 1) {
                --it->second.refcount;
                ++it;
            } else {
                if (hooks_ != nullptr && hooks_->unlock != nullptr) {
                    ++os_unlock_calls_;
                    hooks_->unlock(reinterpret_cast<const void*>(seg_start), seg_len);
                }
                locked_bytes_ = locked_bytes_ > seg_len ? (locked_bytes_ - seg_len) : 0;
                unlocked_total += seg_len;
                it = segments_.erase(it);
            }
        }
        return unlocked_total;
    }

    void unlock_all_locked() {
        if (hooks_ != nullptr && hooks_->unlock != nullptr) {
            for (const auto& kv : segments_) {
                const size_t len = static_cast<size_t>(kv.second.end - kv.first);
                ++os_unlock_calls_;
                hooks_->unlock(reinterpret_cast<const void*>(kv.first), len);
            }
        }
        segments_.clear();
        leases_.clear();
        locked_bytes_ = 0;
    }

    mutable std::mutex mu_;
    bool enabled_ = false;
    const HostRangeLock* hooks_ = &kMlockRange;
    std::function<size_t()> cap_of_;
    std::map<uintptr_t, Segment> segments_;
    std::vector<Lease> leases_;
    size_t locked_bytes_ = 0;
    uint64_t lock_calls_ = 0;
    uint64_t unlock_calls_ = 0;
    uint64_t os_lock_calls_ = 0;
    uint64_t os_unlock_calls_ = 0;
    uint64_t partial_locks_ = 0;
    uint64_t refusals_ = 0;
    uint64_t budget_capped_bytes_ = 0;
};

}  // namespace strata::core
