#pragma once
// engine/include/strata/platform/large_pages_win32.hpp
//
// Phase G: Opt-in Windows 11 2 MiB Large-Page Arena Allocator (STRATA_WIN32_LARGE_PAGES=1, default OFF).
// Reduces TLB pressure by 512x across 12-20 GB of sparse RAM-resident MoE cold experts on Ryzen 7 9700X (Zen 5)
// and prevents hardware prefetchers from stopping at 4 KiB page boundaries.
// Always falls back cleanly to standard allocation if SeLockMemoryPrivilege is unavailable or memory is fragmented.
// Header-only C++17, zero CMake changes required.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::platform {

inline bool win32_large_pages_env_enabled() noexcept {
    const char* v = std::getenv("STRATA_WIN32_LARGE_PAGES");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Round `bytes` up to a multiple of `granularity` (power-of-two or arbitrary positive alignment).
inline std::size_t align_up_large_page(std::size_t bytes, std::size_t granularity) noexcept {
    if (granularity == 0) return bytes;
    const std::size_t rem = bytes % granularity;
    if (rem == 0) return bytes;
    const std::size_t add = granularity - rem;
    if (bytes > (std::numeric_limits<std::size_t>::max)() - add) return 0;
    return bytes + add;
}

struct LargePageAllocResult {
    void* ptr = nullptr;
    std::size_t allocated_bytes = 0;
    bool used_large_pages = false;
};

#if defined(_WIN32)
inline bool try_enable_lock_memory_privilege() noexcept {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
        return false;
    }
    LUID luid{};
    bool ok = false;
    if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &luid)) {
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        ok = AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr) != 0 &&
             GetLastError() == ERROR_SUCCESS;
    }
    CloseHandle(tok);
    return ok;
}

inline LargePageAllocResult alloc_expert_arena_win32(std::size_t bytes,
                                                     bool allow_large_pages = win32_large_pages_env_enabled()) noexcept {
    LargePageAllocResult res;
    if (bytes == 0) return res;
    if (allow_large_pages) {
        static const bool priv_ok = try_enable_lock_memory_privilege();
        const SIZE_T lp_min = GetLargePageMinimum();
        if (priv_ok && lp_min > 0) {
            const std::size_t aligned = align_up_large_page(bytes, static_cast<std::size_t>(lp_min));
            void* p = aligned > 0
                          ? VirtualAlloc(nullptr, aligned, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)
                          : nullptr;
            if (p != nullptr) {
                res.ptr = p;
                res.allocated_bytes = aligned;
                res.used_large_pages = true;
                return res;
            }
        }
    }
    void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (p != nullptr) {
        res.ptr = p;
        res.allocated_bytes = bytes;
    }
    return res;
}

inline void free_expert_arena_win32(void* ptr) noexcept {
    if (ptr != nullptr) VirtualFree(ptr, 0, MEM_RELEASE);
}
#else
inline LargePageAllocResult alloc_expert_arena_win32(std::size_t bytes, bool /*allow_large_pages*/ = false) noexcept {
    LargePageAllocResult res;
    if (bytes == 0) return res;
    void* p = std::malloc(bytes);
    if (p != nullptr) {
        res.ptr = p;
        res.allocated_bytes = bytes;
    }
    return res;
}

inline void free_expert_arena_win32(void* ptr) noexcept {
    std::free(ptr);
}
#endif

}  // namespace strata::platform
