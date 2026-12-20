// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata / Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/platform/working_set.hpp
//
// Cross-platform working-set & mlock budget tracking ported from XeStrata (commit e4ad10e).
// - Windows (_WIN32): tracks process-wide hard working-set minimum via WorkingSetLedger and
//   SetProcessWorkingSetSizeEx (QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)
//   plus chunked VirtualLock / VirtualUnlock so park/restore cycles inside the 512 MiB slack band
//   avoid repeated OS quota calls and released regions return their quota room.
// - Linux / POSIX: tracks mlock/munlock resident byte accounting, inspects RLIMIT_MEMLOCK,
//   raises soft RLIMIT_MEMLOCK to hard limit once on first ENOMEM/EPERM refusal, and degrades
//   gracefully without crashing when locked-memory limits are exceeded.
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::platform {

/// Process-wide bookkeeping for working-set minimum headroom (ported from XeStrata).
///
/// VirtualLock on Windows can lock no more pages than the process's minimum working set holds,
/// so every locked region needs room in that minimum. The minimum is a single process-wide number
/// shared across regions that lock and unlock in any order, so it is derived from the bytes
/// currently held rather than accumulated monotonically per call.
class WorkingSetLedger {
public:
    /// Headroom kept above the locked bytes for the rest of the process's pages (512 MiB).
    static constexpr uint64_t kSlack = uint64_t(512) << 20;

    /// `base` is the process's own working-set minimum before any region was held.
    explicit WorkingSetLedger(uint64_t base = 0) : base_(base), applied_(base) {}

    /// Reserves `bytes` in the minimum. The minimum stays `base` while nothing is held, then grows
    /// to at least `base + held + kSlack` when locked bytes outgrow it.
    /// Returns true when `minimum()` changed and must be applied to the OS.
    bool hold(uint64_t bytes) {
        held_ = sat_add(held_, bytes);
        const uint64_t floor = sat_add(base_, held_);
        if (floor <= applied_) return false;
        applied_ = sat_add(floor, kSlack);
        return true;
    }

    /// Releases `bytes` from the minimum (clamped to `held()`). When `held()` remains non-zero,
    /// the minimum is lowered only once headroom above `target` exceeds another `kSlack` so
    /// park/restore cycles inside the 512 MiB slack band avoid OS quota calls.
    /// Returns true when `minimum()` changed and must be applied to the OS.
    bool release(uint64_t bytes) {
        held_ -= (std::min)(bytes, held_);
        const uint64_t target = held_ == 0 ? base_ : sat_add(sat_add(base_, held_), kSlack);
        if (held_ != 0 && applied_ <= sat_add(target, kSlack)) return false;
        if (applied_ == target) return false;
        applied_ = target;
        return true;
    }

    /// Reverts `minimum()` after the OS rejected the last requested minimum.
    void refused(uint64_t previous) { applied_ = previous; }

    uint64_t minimum() const { return applied_; }
    uint64_t held() const { return held_; }
    uint64_t base() const { return base_; }

    static uint64_t sat_add(uint64_t a, uint64_t b) {
        return b > (std::numeric_limits<uint64_t>::max)() - a
                   ? (std::numeric_limits<uint64_t>::max)()
                   : a + b;
    }

private:
    uint64_t base_ = 0;
    uint64_t applied_ = 0;
    uint64_t held_ = 0;
};

/// Result of a page-lock attempt via `lock_pages_resident`.
struct PageLockOutcome {
    bool ok = false;                ///< true if at least one byte was locked (partial or full)
    bool full = false;              ///< true if all requested bytes were locked
    uint64_t locked_bytes = 0;      ///< exact prefix locked (may be < requested on refusal)
    int error_code = 0;             ///< errno on POSIX, GetLastError() on Win32 (0 on full success)
    bool raised_soft_limit = false; ///< true on Linux if soft RLIMIT_MEMLOCK was raised to hard
    std::string note;               ///< human-readable diagnostic summary
};

/// Snapshot of Linux/POSIX RLIMIT_MEMLOCK (or unavailable stub on Windows).
struct MemlockLimitInfo {
    bool valid = false;
    bool soft_unlimited = false;
    bool hard_unlimited = false;
    uint64_t soft_bytes = 0;
    uint64_t hard_bytes = 0;
    int error_code = 0;
};

/// OS virtual memory page size in bytes (cached).
inline uint64_t os_page_size() {
#if defined(_WIN32)
    static const uint64_t cached = []() -> uint64_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize > 0 ? static_cast<uint64_t>(si.dwPageSize) : 4096ull;
    }();
    return cached;
#else
    static const uint64_t cached = []() -> uint64_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return ps > 0 ? static_cast<uint64_t>(ps) : 4096ull;
    }();
    return cached;
#endif
}

/// Reads Linux `CmaFree:` from `/proc/meminfo` (in bytes). Returns 0 on non-Linux or if absent.
inline uint64_t cma_free_bytes_from_meminfo(const std::string& path = "/proc/meminfo") {
#if defined(__linux__)
    std::ifstream in(path);
    if (!in) return 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("CmaFree:", 0) == 0) {
            std::istringstream iss(line.substr(8));
            iss >> std::ws;
            const int ch = iss.peek();
            if (ch < '0' || ch > '9') return 0;
            uint64_t kib = 0;
            if ((iss >> kib) && kib <= (std::numeric_limits<uint64_t>::max)() / 1024ull) {
                return kib * 1024ull;
            }
            return 0;
        }
    }
    return 0;
#else
    (void) path;
    return 0;
#endif
}

/// Queries the current process's RLIMIT_MEMLOCK on POSIX.
inline MemlockLimitInfo query_memlock_limit() {
    MemlockLimitInfo info;
#if !defined(_WIN32)
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        info.error_code = errno;
        return info;
    }
    info.valid = true;
    info.soft_unlimited = (rl.rlim_cur == RLIM_INFINITY);
    info.hard_unlimited = (rl.rlim_max == RLIM_INFINITY);
    info.soft_bytes = info.soft_unlimited ? (std::numeric_limits<uint64_t>::max)()
                                          : static_cast<uint64_t>(rl.rlim_cur);
    info.hard_bytes = info.hard_unlimited ? (std::numeric_limits<uint64_t>::max)()
                                          : static_cast<uint64_t>(rl.rlim_max);
#endif
    return info;
}

/// Attempts once to raise the soft RLIMIT_MEMLOCK up to the hard limit on POSIX.
/// Returns true if the limit was raised.
inline bool try_raise_soft_memlock_to_hard(MemlockLimitInfo* after = nullptr) {
#if !defined(_WIN32)
    struct rlimit rl {};
    bool raised = false;
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY &&
        (rl.rlim_max == RLIM_INFINITY || rl.rlim_cur < rl.rlim_max)) {
        rl.rlim_cur = rl.rlim_max;
        if (::setrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            raised = true;
        }
    }
    if (after != nullptr) *after = query_memlock_limit();
    return raised;
#else
    if (after != nullptr) *after = query_memlock_limit();
    return false;
#endif
}

namespace detail {

#if defined(_WIN32)
inline void enable_win32_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}

struct Win32WorkingSetQuota {
    std::mutex mu;
    bool read = false;
    bool usable = false;
    std::string read_note;
    SIZE_T max0 = 0;
    DWORD flags0 = 0;
    WorkingSetLedger ledger;
};

inline Win32WorkingSetQuota& win32_working_set_quota() {
    // Intentionally leaked so static destructors unlocking resident buffers stay safe.
    static Win32WorkingSetQuota* q = new Win32WorkingSetQuota;
    return *q;
}

inline std::string apply_win32_working_set(Win32WorkingSetQuota& q, uint64_t previous) {
    const uint64_t min_ws = q.ledger.minimum();
    if (min_ws > (std::numeric_limits<SIZE_T>::max)()) {
        q.ledger.refused(previous);
        return "SetProcessWorkingSetSizeEx: requested working set exceeds SIZE_T";
    }
    const uint64_t min_plus = WorkingSetLedger::sat_add(min_ws, WorkingSetLedger::kSlack);
    const SIZE_T min_plus_sz = min_plus > (std::numeric_limits<SIZE_T>::max)()
        ? (std::numeric_limits<SIZE_T>::max)()
        : static_cast<SIZE_T>(min_plus);
    const SIZE_T max_ws = (std::max)(q.max0, min_plus_sz);
    const DWORD flags =
        q.ledger.held() == 0 ? q.flags0 : (QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), static_cast<SIZE_T>(min_ws), max_ws, flags)) {
        return {};
    }
    q.ledger.refused(previous);
    return "SetProcessWorkingSetSizeEx(" + std::to_string(static_cast<unsigned long long>(min_ws >> 20)) +
           " MiB) failed (error " + std::to_string(GetLastError()) + ")";
}

inline std::string hold_win32_working_set(uint64_t bytes) {
    Win32WorkingSetQuota& q = win32_working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.read) {
        q.read = true;
        enable_win32_privilege(L"SeIncreaseWorkingSetPrivilege");
        enable_win32_privilege(L"SeLockMemoryPrivilege");
        SIZE_T min_ws = 0;
        q.usable = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_ws, &q.max0, &q.flags0) != 0;
        if (q.usable) {
            q.ledger = WorkingSetLedger(static_cast<uint64_t>(min_ws));
        } else {
            q.read_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        }
    }
    if (!q.usable) return q.read_note;
    const uint64_t previous = q.ledger.minimum();
    return q.ledger.hold(bytes) ? apply_win32_working_set(q, previous) : std::string();
}

inline void release_win32_working_set(uint64_t bytes) {
    if (bytes == 0) return;
    Win32WorkingSetQuota& q = win32_working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.usable) return;
    const uint64_t previous = q.ledger.minimum();
    if (q.ledger.release(bytes)) (void) apply_win32_working_set(q, previous);
}
#else
struct LinuxMlockLedgerState {
    std::mutex mu;
    WorkingSetLedger ledger{0};
};

inline LinuxMlockLedgerState& linux_mlock_ledger_state() {
    static LinuxMlockLedgerState* s = new LinuxMlockLedgerState;
    return *s;
}
#endif

}  // namespace detail

/// Returns the process-wide held bytes tracked by the working-set / mlock ledger.
inline uint64_t tracked_resident_locked_bytes() {
#if defined(_WIN32)
    auto& q = detail::win32_working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    return q.ledger.held();
#else
    auto& s = detail::linux_mlock_ledger_state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.ledger.held();
#endif
}

/// Locks [p, p + bytes) into physical RAM without crashing on OS refusal.
/// - Windows: reserves working-set minimum via WorkingSetLedger + SetProcessWorkingSetSizeEx,
///   then VirtualLock in chunks (default 1 GiB on Win32, or `chunk_bytes` if smaller/specified).
///   On partial failure, releases unused working-set reservation and reports locked prefix.
/// - Linux/POSIX: calls `mlock` in chunks (default 256 MiB) so a refusal preserves the exact
///   locked prefix. On first ENOMEM/EPERM, attempts to raise soft RLIMIT_MEMLOCK to hard limit.
inline PageLockOutcome lock_pages_resident(void* p, uint64_t bytes,
                                           uint64_t chunk_bytes = (256ull << 20)) {
    PageLockOutcome out;
    if (p == nullptr || bytes == 0) {
        out.note = "nothing to lock";
        return out;
    }
    const uint64_t chunk = chunk_bytes > 0 ? chunk_bytes : (256ull << 20);
    auto* base = static_cast<uint8_t*>(p);

#if defined(_WIN32)
    const std::string quota_note = detail::hold_win32_working_set(bytes);
    const uint64_t win_chunk = chunk_bytes > 0 ? chunk_bytes : (1ull << 30);
    for (uint64_t off = 0; off < bytes; off += win_chunk) {
        const uint64_t n = (bytes - off < win_chunk) ? (bytes - off) : win_chunk;
        if (!VirtualLock(base + off, static_cast<SIZE_T>(n))) {
            out.error_code = static_cast<int>(GetLastError());
            out.ok = (off > 0);
            out.full = false;
            out.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                       std::to_string(static_cast<unsigned long long>(off >> 20)) + " of " +
                       std::to_string(static_cast<unsigned long long>(bytes >> 20)) + " MiB (error " +
                       std::to_string(out.error_code) + ")";
            detail::release_win32_working_set(bytes - out.locked_bytes);
            return out;
        }
        out.locked_bytes = off + n;
    }
    out.ok = true;
    out.full = true;
    const std::string locked_str = std::to_string(static_cast<unsigned long long>(bytes >> 20)) + " MiB";
    out.note = quota_note.empty()
                   ? "locked " + locked_str + " via working-set minimum + VirtualLock"
                   : quota_note + "; locked " + locked_str + " with the quota already in place";
    return out;
#else
    bool raised = false;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = (bytes - off < chunk) ? (bytes - off) : chunk;
        int rc = ::mlock(base + off, static_cast<size_t>(n));
        int mlock_err = (rc != 0) ? errno : 0;
        if (rc != 0 && (mlock_err == ENOMEM || mlock_err == EPERM) && !raised) {
            raised = true;
            if (try_raise_soft_memlock_to_hard()) {
                out.raised_soft_limit = true;
                rc = ::mlock(base + off, static_cast<size_t>(n));
                mlock_err = (rc != 0) ? errno : 0;
            }
        }
        if (rc != 0) {
            const int err = mlock_err;
            out.error_code = err;
            out.ok = (off > 0);
            out.full = false;
            if (out.locked_bytes > 0) {
                auto& s = detail::linux_mlock_ledger_state();
                std::lock_guard<std::mutex> lk(s.mu);
                (void) s.ledger.hold(out.locked_bytes);
            }
            std::ostringstream oss;
            oss << "mlock locked " << (out.locked_bytes >> 20) << " of " << (bytes >> 20) << " MiB: ";
            const MemlockLimitInfo lim = query_memlock_limit();
            auto fmt_mib = [](bool unlim, uint64_t v) -> std::string {
                return unlim ? std::string("unlimited")
                             : std::to_string(static_cast<unsigned long long>(v >> 20)) + " MiB";
            };
            if ((err == ENOMEM || err == EPERM) && lim.valid && !lim.soft_unlimited) {
                oss << "RLIMIT_MEMLOCK is " << fmt_mib(lim.soft_unlimited, lim.soft_bytes)
                    << " (hard " << fmt_mib(lim.hard_unlimited, lim.hard_bytes)
                    << "); raise it with `ulimit -l unlimited`, systemd LimitMEMLOCK=infinity, "
                       "or memlock in /etc/security/limits.conf";
            } else {
                oss << std::strerror(err);
            }
            out.note = oss.str();
            return out;
        }
        out.locked_bytes = off + n;
    }
    {
        auto& s = detail::linux_mlock_ledger_state();
        std::lock_guard<std::mutex> lk(s.mu);
        (void) s.ledger.hold(out.locked_bytes);
    }
    out.ok = true;
    out.full = true;
    out.note = out.raised_soft_limit ? "mlock, soft limit raised to the hard limit" : "mlock";
    return out;
#endif
}

/// Unlocks [p, p + bytes) previously locked via `lock_pages_resident` (best effort).
inline void unlock_pages_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    auto* base = static_cast<uint8_t*>(p);
#if defined(_WIN32)
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = (bytes - off < chunk) ? (bytes - off) : chunk;
        (void) VirtualUnlock(base + off, static_cast<SIZE_T>(n));
    }
    detail::release_win32_working_set(bytes);
#else
    (void) ::munlock(base, static_cast<size_t>(bytes));
    {
        auto& s = detail::linux_mlock_ledger_state();
        std::lock_guard<std::mutex> lk(s.mu);
        (void) s.ledger.release(bytes);
    }
#endif
}

}  // namespace strata::platform
