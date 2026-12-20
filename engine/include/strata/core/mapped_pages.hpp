// Give the pages of a copied-out range of a read-only file mapping back to the OS (strata-inkling GGUF loader).
//
// The GGUF is mmapped read-only and every tensor is COPIED out of the mapping (trunk arena, VRAM upload buffer, host expert arena). The mapped
// pages stay in the process's resident set after the copy, so a 15.7 GB UD-IQ4_XS sat next to its copies: peak RSS 32-36 GiB with 11-13 GiB
// of experts in RAM. Dropping the pages of a range that is already copied removes them from the process (they stay in the OS page cache,
// reclaimable, and fault back in if the range is read again), so nothing is lost but the double count.
// STRATA_INK_KEEP_MAPPED_PAGES=1 turns it off.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#endif

namespace strata::core {

inline bool keep_mapped_pages() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return true;
#else
    const char* e = std::getenv("STRATA_INK_KEEP_MAPPED_PAGES");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
#endif
}

inline uintptr_t mapped_page_size_bytes() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 4096;
#elif defined(_WIN32)
    static const uintptr_t kPage = []() noexcept -> uintptr_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uintptr_t ps = static_cast<uintptr_t>(si.dwPageSize);
        return (ps >= 4096 && (ps & (ps - 1)) == 0) ? ps : 4096;
    }();
    return kPage;
#else
    static const uintptr_t kPage = []() noexcept -> uintptr_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps >= 4096) {
            const uintptr_t u = static_cast<uintptr_t>(ps);
            if ((u & (u - 1)) == 0) return u;
        }
        return 4096;
    }();
    return kPage;
#endif
}

// Only whole pages inside [p, p + n) are released (rounded inward, so a neighbour's page that is still to be read is never dropped).
// Returns the number of bytes handed back (0 when off, too small, or the OS call failed).
inline size_t release_mapped_pages(const void* p, size_t n) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void) p;
    (void) n;
    return 0;
#else
    if (!p || n == 0 || keep_mapped_pages()) return 0;
    const uintptr_t page = mapped_page_size_bytes();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    constexpr uintptr_t kMaxAddr = (std::numeric_limits<uintptr_t>::max)();
    if (addr > kMaxAddr - (page - 1) || n > kMaxAddr - addr) return 0;
    const uintptr_t b = (addr + page - 1) & ~(page - 1);
    const uintptr_t e = (addr + n) & ~(page - 1);
    if (e <= b) return 0;
#ifdef _WIN32
    // VirtualUnlock on pages that are not locked trims them from the working set (and reports ERROR_NOT_LOCKED, which is expected here).
    const BOOL ok = VirtualUnlock(reinterpret_cast<void*>(b), static_cast<SIZE_T>(e - b));
    if (!ok && GetLastError() != ERROR_NOT_LOCKED) return 0;
    return static_cast<size_t>(e - b);
#else
    return madvise(reinterpret_cast<void*>(b), static_cast<size_t>(e - b), MADV_DONTNEED) == 0 ? static_cast<size_t>(e - b) : 0;
#endif
#endif
}

}  // namespace strata::core
