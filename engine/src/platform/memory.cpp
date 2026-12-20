// src/platform/memory.cpp - see include/strata/platform/memory.hpp.
#include "strata/platform/memory.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#else
#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::platform {

namespace {

constexpr uint64_t kMinOsHeadroomBytes = 4ull << 30;  // 4 GiB OS / WDDM headroom (0-SSD-wear on 32 GB DDR5)

// Dynamically reads an integer boolean env var with overflow/ERANGE safety.
bool parse_env_bool_flag(const char* name, bool default_val) noexcept {
    if (name == nullptr || name[0] == '\0') return default_val;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end != v && *end == '\0' && errno != ERANGE) return parsed != 0;
    return default_val;
}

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
        reason = "requested host pin (" + std::to_string(static_cast<unsigned long long>(requested_bytes >> 20)) +
                 " MiB) exceeds physical RAM (" + std::to_string(static_cast<unsigned long long>(phys >> 20)) +
                 " MiB); refused to prevent SSD swap thrash";
        return true;
    }
    if (parse_env_bool_flag("STRATA_HOST_PIN_CAP_ENFORCE", false)) {
        const uint64_t safe_cap = compute_safe_pin_cap_bytes(phys);
        if (safe_cap > 0 && requested_bytes > safe_cap) {
            reason = "requested host pin (" + std::to_string(static_cast<unsigned long long>(requested_bytes >> 20)) +
                     " MiB) exceeds safe DDR5 pin cap (" + std::to_string(static_cast<unsigned long long>(safe_cap >> 20)) +
                     " MiB of " + std::to_string(static_cast<unsigned long long>(phys >> 20)) +
                     " MiB RAM; 4 GiB OS/WDDM headroom reserved)";
            return true;
        }
    }
    return false;
}

#if defined(_WIN32)
bool raise_working_set_for_lock(uint64_t total_bytes, std::string& note) {
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    // Locked pages count against the minimum working set, so it must grow by the region plus headroom for the
    // rest of the process. Soft limits: the maximum is not enforced, only the minimum is raised.
    const SIZE_T margin = static_cast<SIZE_T>(512) << 20;
    const SIZE_T max_sz = (std::numeric_limits<SIZE_T>::max)();
    if (total_bytes > static_cast<uint64_t>(max_sz - margin) ||
        static_cast<SIZE_T>(total_bytes) + margin > max_sz - min_ws) {
        note = "working-set size overflow for " + std::to_string(static_cast<unsigned long long>(total_bytes >> 20)) + " MiB";
        return false;
    }
    const SIZE_T new_min = min_ws + static_cast<SIZE_T>(total_bytes) + margin;
    const SIZE_T new_max = (new_min <= max_sz - margin && max_ws <= new_min + margin)
                               ? (new_min + margin)
                               : (max_ws > new_min ? max_ws : new_min);
    if (!SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                    QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        note = "SetProcessWorkingSetSizeEx(" + std::to_string(static_cast<unsigned long long>(new_min >> 20)) +
               " MiB) failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    return true;
}

bool virtual_lock_chunks(void* p, uint64_t bytes, uint64_t total_bytes, LockResult& r) {
    constexpr uint64_t kChunk = 1ull << 30;
    auto* base = static_cast<uint8_t*>(p);
    for (uint64_t off = 0; off < bytes; off += kChunk) {
        const uint64_t n = (bytes - off) < kChunk ? (bytes - off) : kChunk;
        if (!VirtualLock(base + off, static_cast<SIZE_T>(n))) {
            r.note = "VirtualLock stopped after " + std::to_string(static_cast<unsigned long long>(r.locked_bytes >> 20)) +
                     " of " + std::to_string(static_cast<unsigned long long>(total_bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = r.locked_bytes > 0;
            return false;
        }
        r.locked_bytes += n;
    }
    return true;
}
#else
inline uintptr_t page_size_bytes() noexcept {
    static const uintptr_t pg = [] {
        const long ps = sysconf(_SC_PAGE_SIZE);
        if (ps > 0) {
            const uintptr_t u = static_cast<uintptr_t>(ps);
            if ((u & (u - 1u)) == 0u) return u;
        }
        return static_cast<uintptr_t>(4096u);
    }();
    return pg;
}

// Page-aligns [p, p + bytes) for Linux KFD/ROCm pinned memory alignment. Returns false on null/zero/overflow.
inline bool align_region_for_kfd(void* p, uint64_t bytes, void*& aligned_p, size_t& aligned_len) noexcept {
    if (p == nullptr || bytes == 0) return false;
    const uintptr_t pg = page_size_bytes();
    const uintptr_t start = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a_start = start & ~(pg - 1u);
    const uint64_t delta = static_cast<uint64_t>(start - a_start);
    const uint64_t pg64 = static_cast<uint64_t>(pg);
    if (bytes > (std::numeric_limits<uint64_t>::max)() - delta) return false;
    const uint64_t raw_len = bytes + delta;
    if (raw_len > (std::numeric_limits<uint64_t>::max)() - (pg64 - 1u)) return false;
    const uint64_t a_len = (raw_len + (pg64 - 1u)) & ~(pg64 - 1u);
    if (a_len == 0 || a_len > (std::numeric_limits<size_t>::max)() ||
        a_len > static_cast<uint64_t>((std::numeric_limits<uintptr_t>::max)() - a_start)) {
        return false;
    }
    aligned_p = reinterpret_cast<void*>(a_start);
    aligned_len = static_cast<size_t>(a_len);
    return true;
}

bool mlock_aligned_region(void* p, uint64_t bytes, std::string& note) {
    void* aligned_p = nullptr;
    size_t aligned_len = 0;
    if (!align_region_for_kfd(p, bytes, aligned_p, aligned_len)) {
        note = "region alignment size overflow";
        return false;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (aligned_len >= (2ull << 20)) {
        (void) ::madvise(aligned_p, aligned_len, MADV_HUGEPAGE);
    }
#endif
    constexpr int kMaxMlockAttempts = 4;
    int last_err = 0;
    for (int attempt = 0; attempt < kMaxMlockAttempts; ++attempt) {
        if (mlock(aligned_p, aligned_len) == 0) return true;
        last_err = errno;
        if ((last_err == EINTR || (last_err == EAGAIN && attempt == 0)) && (attempt + 1 < kMaxMlockAttempts)) {
            continue;
        }
        break;
    }
    note = "mlock failed (errno " + std::to_string(last_err) + ": " + std::strerror(last_err);
    if (last_err == ENOMEM || last_err == EPERM) {
        struct rlimit rl{};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
            note += "; RLIMIT_MEMLOCK=" +
                    std::to_string(static_cast<unsigned long long>(rl.rlim_cur >> 10)) + " KiB, raise ulimit -l";
        } else {
            note += "; raise ulimit -l";
        }
    }
    note += ")";
    return false;
}
#endif

}  // namespace

#if defined(_WIN32)
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(bytes, r.note)) return r;
    if (!raise_working_set_for_lock(bytes, r.note)) return r;
    if (!virtual_lock_chunks(p, bytes, bytes, r)) return r;
    r.ok = true;
    r.note = "locked " + std::to_string(static_cast<unsigned long long>(bytes >> 20)) + " MiB via working-set minimum + VirtualLock";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    size_t active_regions = 0;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (g.second > (std::numeric_limits<uint64_t>::max)() - total) {
            r.note = "region size sum overflow";
            return r;
        }
        total += g.second;
        ++active_regions;
    }
    if (total == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(total, r.note)) return r;
    if (!raise_working_set_for_lock(total, r.note)) return r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (!virtual_lock_chunks(g.first, g.second, total, r)) return r;
    }
    r.ok = true;
    r.note = "locked " + std::to_string(static_cast<unsigned long long>(total >> 20)) + " MiB in " +
             std::to_string(active_regions) + " regions via working-set minimum + VirtualLock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    constexpr uint64_t kChunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += kChunk)
        VirtualUnlock(static_cast<uint8_t*>(p) + off, static_cast<SIZE_T>((bytes - off) < kChunk ? (bytes - off) : kChunk));
}

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    if (luid == nullptr) { why = "null LUID"; return false; }
    // dxgi.dll is loaded when asked, not linked: a start that never needs this keeps the imports it had
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { why = "dxgi.dll not found"; return false; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || factory == nullptr) {
        why = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return false;
    }
    bool ok = false;
    why = "no DXGI adapter has the CUDA device's LUID";
    for (UINT i = 0; !ok; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (FAILED(factory->EnumAdapters1(i, &a)) || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3))) && a3 != nullptr &&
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
    return GlobalMemoryStatusEx(&ms) ? static_cast<uint64_t>(ms.ullTotalPhys) : 0;
}

bool read_ahead_enabled() { return false; }
void advise_willneed(const void*, uint64_t) {}
void advise_willneed(int, uint64_t, uint64_t) {}
#else
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(bytes, r.note)) return r;
    if (!mlock_aligned_region(p, bytes, r.note)) return r;
    r.ok = true;
    r.locked_bytes = bytes;
    r.note = "mlock (KFD/ROCm page-aligned)";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    size_t active_regions = 0;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (g.second > (std::numeric_limits<uint64_t>::max)() - total) {
            r.note = "region size sum overflow";
            return r;
        }
        total += g.second;
        ++active_regions;
    }
    if (total == 0) { r.note = "nothing to lock"; return r; }
    if (exceeds_host_pin_safety_cap(total, r.note)) return r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (!mlock_aligned_region(g.first, g.second, r.note)) {
            r.ok = r.locked_bytes > 0;
            return r;
        }
        r.locked_bytes += g.second;
    }
    r.ok = r.locked_bytes > 0;
    r.note = r.ok ? "mlock of " + std::to_string(active_regions) + " KFD/ROCm page-aligned regions" : "nothing to lock";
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
    static const uint64_t cached = []() -> uint64_t {
        const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
        if (pages <= 0 || page <= 0) return 0ull;
        const uint64_t u_pages = static_cast<uint64_t>(pages);
        const uint64_t u_page = static_cast<uint64_t>(page);
        if (u_pages > (std::numeric_limits<uint64_t>::max)() / u_page) return 0ull;
        return u_pages * u_page;
    }();
    return cached;
}

namespace {
#if defined(__linux__)
// 2 MiB THP-aligned step cuts madvise/posix_fadvise syscalls by 16x on Linux 6.x while staying bounded.
constexpr uint64_t kAdviseStep = 2ull << 20;
#else
constexpr uint64_t kAdviseStep = 128ull << 10;
#endif

// Clamp readahead hints to the safe physical RAM cap (leaving >= 4 GiB OS headroom) so MADV_WILLNEED /
// POSIX_FADV_WILLNEED never pressure the kernel into SSD swap thrashing.
uint64_t clamp_advise_bytes_for_swap_safety(uint64_t bytes) noexcept {
    const uint64_t phys = total_physical_memory();
    if (phys == 0) return bytes;
    const uint64_t safe_cap = compute_safe_pin_cap_bytes(phys);
    return (safe_cap > 0 && bytes > safe_cap) ? safe_cap : bytes;
}
}  // namespace

bool read_ahead_enabled() {
    return parse_env_bool_flag("STRATA_READ_AHEAD", true);
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    bytes = clamp_advise_bytes_for_swap_safety(bytes);
    if (bytes == 0) return;
    const uintptr_t start = reinterpret_cast<uintptr_t>(p);
    if (bytes > (std::numeric_limits<uintptr_t>::max)() - start) return;
    const uintptr_t pg = page_size_bytes(), end = start + static_cast<uintptr_t>(bytes);
    const uintptr_t aligned_start = start & ~(pg - 1u);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr uintptr_t kHuge = static_cast<uintptr_t>(2ull << 20);
    if (bytes >= kHuge && aligned_start <= (std::numeric_limits<uintptr_t>::max)() - (kHuge - 1u)) {
        const uintptr_t huge_start = (aligned_start + (kHuge - 1u)) & ~(kHuge - 1u);
        const uintptr_t huge_end = end & ~(kHuge - 1u);
        if (huge_end > huge_start) {
            (void) madvise(reinterpret_cast<void*>(huge_start), static_cast<size_t>(huge_end - huge_start),
                           MADV_HUGEPAGE);
        }
    }
#endif
    uintptr_t a = aligned_start;
    while (a < end) {
        const uintptr_t rem = end - a;
        const uintptr_t step = std::min<uintptr_t>(kAdviseStep, rem);
        (void) madvise(reinterpret_cast<void*>(a), static_cast<size_t>(step), MADV_WILLNEED);
        if (step == rem) break;
        a += step;
    }
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || bytes == 0 || !read_ahead_enabled()) return;
    bytes = clamp_advise_bytes_for_swap_safety(bytes);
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

#if defined(__linux__)
namespace {
size_t read_proc_file_small(const char* path, char* buf, size_t cap) noexcept {
    if (path == nullptr || buf == nullptr || cap <= 1u) return 0;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    size_t total = 0;
    while (total + 1u < cap) {
        const ssize_t n = ::read(fd, buf + total, (cap - 1u) - total);
        if (n > 0) {
            total += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    ::close(fd);
    buf[total] = '\0';
    return total;
}
}  // namespace
#endif

ProcIo proc_io_sample() {
    ProcIo r;
#if defined(__linux__)
    {
        char io_buf[512];
        const size_t n = read_proc_file_small("/proc/self/io", io_buf, sizeof(io_buf));
        if (n > 0) {
            const char* line = io_buf;
            constexpr const char kKey[] = "read_bytes:";
            constexpr size_t kKeyLen = sizeof(kKey) - 1u;
            while (*line != '\0') {
                if (std::strncmp(line, kKey, kKeyLen) == 0) {
                    const char* p = line + kKeyLen;
                    while (*p == ' ' || *p == '\t') ++p;
                    errno = 0;
                    char* end = nullptr;
                    const unsigned long long v = std::strtoull(p, &end, 10);
                    if (end != p && errno != ERANGE && (*end == '\n' || *end == '\r' || *end == '\0')) {
                        r.read_bytes = v;
                        r.valid = true;
                    }
                    break;
                }
                const char* nl = std::strchr(line, '\n');
                if (nl == nullptr) break;
                line = nl + 1;
            }
        }
    }
    {
        char stat_buf[1024];
        const size_t n = read_proc_file_small("/proc/self/stat", stat_buf, sizeof(stat_buf));
        if (n > 0) {
            if (const char* p = std::strrchr(stat_buf, ')'); p != nullptr && p[1] != '\0' && p[2] != '\0') {
                // fields after the command: state ppid ... minflt cminflt majflt
                unsigned long long minflt = 0, cminflt = 0, majflt = 0;
                if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                    r.major_faults = majflt;
            }
        }
    }
#endif
    return r;
}

}  // namespace strata::platform
