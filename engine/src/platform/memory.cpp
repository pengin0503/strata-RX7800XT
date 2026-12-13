// src/platform/memory.cpp - see include/strata/platform/memory.hpp.
#include "strata/platform/memory.hpp"

#include <cstdlib>
#include <limits>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <cstring>
#else
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::platform {

namespace {

constexpr uint64_t kMinOsHeadroomBytes = 4ull << 30;  // 4 GiB OS / WDDM headroom (0-SSD-wear on 32 GB DDR5)

/// Safe pinned host memory budget: <= 75% of physical RAM and always leaving >= 4 GiB headroom
/// (24 GiB cap on 32 GiB DDR5-5600) so OS/WDDM never thrash the SSD pagefile.
uint64_t compute_safe_pin_cap_bytes(uint64_t phys_bytes) {
    if (phys_bytes == 0) return 0;
    if (phys_bytes <= kMinOsHeadroomBytes) return phys_bytes / 2;
    const uint64_t by_headroom = phys_bytes - kMinOsHeadroomBytes;
    const uint64_t by_fraction = (phys_bytes / 4) * 3;
    return by_fraction < by_headroom ? by_fraction : by_headroom;
}

/// Returns true when locking `requested_bytes` would breach physical RAM or the safe DDR5 pin cap.
/// Hard guard: unconditionally refuses requests >= physical RAM (impossible to lock without thrashing).
/// Opt-in guard: STRATA_HOST_PIN_CAP_ENFORCE=1 (default OFF) also refuses requests above 75% / (RAM - 4 GiB).
bool exceeds_host_pin_safety_cap(uint64_t requested_bytes, std::string& reason) {
    const uint64_t phys = total_physical_memory();
    if (phys == 0) return false;
    if (requested_bytes >= phys) {
        reason = "requested host pin (" + std::to_string((unsigned long long) (requested_bytes >> 20)) +
                 " MiB) exceeds physical RAM (" + std::to_string((unsigned long long) (phys >> 20)) +
                 " MiB); refused to prevent SSD swap thrash";
        return true;
    }
    const char* enforce = std::getenv("STRATA_HOST_PIN_CAP_ENFORCE");
    if (enforce != nullptr && enforce[0] == '1') {
        const uint64_t safe_cap = compute_safe_pin_cap_bytes(phys);
        if (safe_cap > 0 && requested_bytes > safe_cap) {
            reason = "requested host pin (" + std::to_string((unsigned long long) (requested_bytes >> 20)) +
                     " MiB) exceeds safe DDR5 pin cap (" + std::to_string((unsigned long long) (safe_cap >> 20)) +
                     " MiB of " + std::to_string((unsigned long long) (phys >> 20)) +
                     " MiB RAM; 4 GiB OS/WDDM headroom reserved)";
            return true;
        }
    }
    return false;
}

#if !defined(_WIN32)
inline uintptr_t page_size_bytes() noexcept {
    static const uintptr_t pg = [] {
        const long ps = sysconf(_SC_PAGE_SIZE);
        return ps > 0 ? static_cast<uintptr_t>(ps) : static_cast<uintptr_t>(4096u);
    }();
    return pg;
}

// Page-aligns [p, p + bytes) for Linux KFD/ROCm pinned memory alignment. Returns false on integer overflow.
inline bool align_region_for_kfd(void* p, uint64_t bytes, void*& aligned_p, size_t& aligned_len) noexcept {
    const uintptr_t pg = page_size_bytes();
    const uintptr_t start = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a_start = start & ~(pg - 1u);
    const uint64_t delta = static_cast<uint64_t>(start - a_start);
    const uint64_t pg64 = static_cast<uint64_t>(pg);
    if (bytes > (std::numeric_limits<uint64_t>::max)() - delta) return false;
    const uint64_t raw_len = bytes + delta;
    if (raw_len > (std::numeric_limits<uint64_t>::max)() - (pg64 - 1u)) return false;
    const uint64_t a_len = (raw_len + (pg64 - 1u)) & ~(pg64 - 1u);
    if (a_len > (std::numeric_limits<size_t>::max)()) return false;
    aligned_p = reinterpret_cast<void*>(a_start);
    aligned_len = static_cast<size_t>(a_len);
    return true;
}
#endif

}  // namespace

#if defined(_WIN32)
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(bytes, r.note)) return r;
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        r.note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    // Locked pages count against the minimum working set, so it must grow by the region plus headroom for the
    // rest of the process. Soft limits: the maximum is not enforced, only the minimum is raised.
    const SIZE_T margin = (SIZE_T) 512 << 20;
    if (bytes > (uint64_t) ((std::numeric_limits<SIZE_T>::max)() - margin) ||
        (SIZE_T) bytes + margin > (std::numeric_limits<SIZE_T>::max)() - min_ws) {
        r.note = "working-set size overflow for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
        return r;
    }
    const SIZE_T new_min = min_ws + (SIZE_T) bytes + margin;
    const SIZE_T new_max = (new_min <= (std::numeric_limits<SIZE_T>::max)() - margin && max_ws <= new_min + margin)
                               ? (new_min + margin)
                               : (max_ws > new_min ? max_ws : new_min);
    if (!SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                    QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        r.note = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (new_min >> 20)) +
                 " MiB) failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    const uint64_t chunk = 1ull << 30;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = "VirtualLock stopped at " + std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;
            return r;
        }
        r.locked_bytes = off + n;
    }
    r.ok = true;
    r.note = "locked " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB via working-set minimum + VirtualLock";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (g.second > (std::numeric_limits<uint64_t>::max)() - total) {
            r.note = "region size sum overflow";
            return r;
        }
        total += g.second;
    }
    if (total == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(total, r.note)) return r;
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        r.note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    // same growth as lock_resident, but for the sum of the regions and with ONE margin
    const SIZE_T margin = (SIZE_T) 512 << 20;
    if (total > (uint64_t) ((std::numeric_limits<SIZE_T>::max)() - margin) ||
        (SIZE_T) total + margin > (std::numeric_limits<SIZE_T>::max)() - min_ws) {
        r.note = "working-set size overflow for " + std::to_string((unsigned long long) (total >> 20)) + " MiB";
        return r;
    }
    const SIZE_T new_min = min_ws + (SIZE_T) total + margin;
    const SIZE_T new_max = (new_min <= (std::numeric_limits<SIZE_T>::max)() - margin && max_ws <= new_min + margin)
                               ? (new_min + margin)
                               : (max_ws > new_min ? max_ws : new_min);
    if (!SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                    QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        r.note = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (new_min >> 20)) +
                 " MiB) failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    const uint64_t chunk = 1ull << 30;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        uint8_t* base = (uint8_t*) g.first;
        for (uint64_t off = 0; off < g.second; off += chunk) {
            const uint64_t n = g.second - off < chunk ? g.second - off : chunk;
            if (!VirtualLock(base + off, (SIZE_T) n)) {
                r.note = "VirtualLock stopped after " + std::to_string((unsigned long long) (r.locked_bytes >> 20)) +
                         " of " + std::to_string((unsigned long long) (total >> 20)) + " MiB (error " +
                         std::to_string(GetLastError()) + ")";
                r.ok = r.locked_bytes > 0;
                return r;
            }
            r.locked_bytes += n;
        }
    }
    r.ok = true;
    r.note = "locked " + std::to_string((unsigned long long) (total >> 20)) + " MiB in " +
             std::to_string(regions.size()) + " regions via working-set minimum + VirtualLock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
}

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    if (luid == nullptr) { why = "null LUID"; return false; }
    // dxgi.dll is loaded when asked, not linked: a start that never needs this keeps the imports it had
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { why = "dxgi.dll not found"; return false; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
        why = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return false;
    }
    bool ok = false;
    why = "no DXGI adapter has the CUDA device's LUID";
    for (UINT i = 0; !ok; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr &&
                SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                budget = info.Budget;
                usage = info.CurrentUsage;
                ok = budget > 0;
                why = ok ? "" : "the adapter reports no shared-memory budget";
            } else {
                why = "QueryVideoMemoryInfo failed";
            }
            if (a3 != nullptr) a3->Release();
            a->Release();
            break;
        }
        a->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
    return ok;
}

uint64_t total_physical_memory() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
}

bool read_ahead_enabled() { return false; }
void advise_willneed(const void*, uint64_t) {}
void advise_willneed(int, uint64_t, uint64_t) {}
#else
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(bytes, r.note)) return r;
    void* aligned_p = nullptr;
    size_t aligned_len = 0;
    if (!align_region_for_kfd(p, bytes, aligned_p, aligned_len)) {
        r.note = "region alignment size overflow";
        return r;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (aligned_len >= (2ull << 20)) {
        (void) ::madvise(aligned_p, aligned_len, MADV_HUGEPAGE);
    }
#endif
    if (mlock(aligned_p, aligned_len) != 0) {
        const int err = errno;
        r.note = "mlock failed (errno " + std::to_string(err) + ": " + std::strerror(err) + "; raise ulimit -l)";
        return r;
    }
    r.ok = true;
    r.locked_bytes = bytes;
    r.note = "mlock (KFD/ROCm page-aligned)";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (g.second > (std::numeric_limits<uint64_t>::max)() - total) {
            r.note = "region size sum overflow";
            return r;
        }
        total += g.second;
    }
    if (total == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(total, r.note)) return r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        void* aligned_p = nullptr;
        size_t aligned_len = 0;
        if (!align_region_for_kfd(g.first, g.second, aligned_p, aligned_len)) {
            r.note = "region alignment size overflow";
            r.ok = r.locked_bytes > 0;
            return r;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (aligned_len >= (2ull << 20)) {
            (void) ::madvise(aligned_p, aligned_len, MADV_HUGEPAGE);
        }
#endif
        if (mlock(aligned_p, aligned_len) != 0) {
            const int err = errno;
            r.note = "mlock failed (errno " + std::to_string(err) + ": " + std::strerror(err) + "; raise ulimit -l)";
            r.ok = r.locked_bytes > 0;
            return r;
        }
        r.locked_bytes += g.second;
    }
    r.ok = r.locked_bytes > 0;
    r.note = r.ok ? "mlock of " + std::to_string(regions.size()) + " KFD/ROCm page-aligned regions" : "nothing to lock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    void* aligned_p = nullptr;
    size_t aligned_len = 0;
    if (!align_region_for_kfd(p, bytes, aligned_p, aligned_len)) return;
    (void) munlock(aligned_p, aligned_len);
}

bool gpu_shared_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

uint64_t total_physical_memory() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
}

namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() {
    const char* v = std::getenv("STRATA_READ_AHEAD");
    return v == nullptr || std::atoi(v) != 0;
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const uintptr_t start = (uintptr_t) p;
    if (bytes > (std::numeric_limits<uintptr_t>::max)() - start) return;
    const uintptr_t pg = page_size_bytes(), end = start + (uintptr_t) bytes;
    const uintptr_t aligned_start = start & ~(pg - 1u);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr uint64_t kHuge = 2ull << 20;
    if (bytes >= kHuge && (aligned_start & (kHuge - 1u)) == 0u) {
        (void) madvise((void*) aligned_start, (size_t) (end - aligned_start), MADV_HUGEPAGE);
    }
#endif
    uintptr_t a = aligned_start;
    while (a < end) {
        const uintptr_t rem = end - a;
        const uintptr_t step = std::min<uintptr_t>(kAdviseStep, rem);
        (void) madvise((void*) a, (size_t) step, MADV_WILLNEED);
        if (step == rem) break;
        a += step;
    }
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || bytes == 0 || !read_ahead_enabled()) return;
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (offset >= max_off) return;
    const uint64_t clamped_bytes = std::min<uint64_t>(bytes, max_off - offset);
    if (clamped_bytes == 0) return;
#if defined(__linux__)
    if (clamped_bytes >= (256ull << 10)) {
        (void) posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(clamped_bytes), POSIX_FADV_SEQUENTIAL);
    }
#endif
    uint64_t at = 0;
    while (at < clamped_bytes) {
        const uint64_t rem = clamped_bytes - at;
        const uint64_t step = std::min<uint64_t>(kAdviseStep, rem);
#if defined(__APPLE__)   // macOS: F_RDADVISE is the read-ahead hint
        radvisory ra{static_cast<off_t>(offset + at), static_cast<int>(step)};
        (void) fcntl(fd, F_RDADVISE, &ra);
#else
        (void) posix_fadvise(fd, static_cast<off_t>(offset + at), static_cast<off_t>(step), POSIX_FADV_WILLNEED);
#endif
        if (step == rem) break;
        at += step;
    }
}
#endif

ProcIo proc_io_sample() {
    ProcIo r;
#if defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        unsigned long long v;
        while (std::fscanf(f, "%63[^:]: %llu\n", key, &v) == 2)
            if (std::strcmp(key, "read_bytes") == 0) { r.read_bytes = v; r.valid = true; }
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        if (const char* p = std::strrchr(buf, ')'); p != nullptr && p[1] != '\0' && p[2] != '\0') {
            // fields after the command: state ppid ... minflt cminflt majflt
            unsigned long long minflt = 0, cminflt = 0, majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                r.major_faults = majflt;
        }
    }
#endif
    return r;
}

}  // namespace strata::platform
