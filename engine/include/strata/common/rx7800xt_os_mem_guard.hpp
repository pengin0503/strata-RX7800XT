// engine/include/strata/common/rx7800xt_os_mem_guard.hpp
// Standalone C++17 header-only OS memory guard unifying Linux ROCm 10.2.0
// and Windows 11 WDDM 0-SSD memory management for RX 7800 XT (gfx1101)
// across Qwen4, Gemma4, and MiniCPM5.
//
// MIT License - Copyright (c) 2026 Strata contributors.
#ifndef STRATA_COMMON_RX7800XT_OS_MEM_GUARD_HPP
#define STRATA_COMMON_RX7800XT_OS_MEM_GUARD_HPP

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include "strata/core/sota_common_primitives.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::common {

// ============================================================================
// Platform & Model Constants
// ============================================================================

enum class TargetModelFamily : uint8_t {
    Unknown  = 0,
    Qwen4    = 1,
    Gemma4   = 2,
    MiniCpm5 = 3,
};

enum class OsMemPlatform : uint8_t {
    Unknown     = 0,
    LinuxRocm   = 1,
    WindowsWddm = 2,
};

inline constexpr uint64_t kKiB = 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// RX 7800 XT (16 GiB VRAM) platform caps (sourced from rx7800xt_env_guard.hpp)
inline constexpr uint64_t kRx7800XtPhysicalVramMib = 16384ULL;
inline constexpr uint64_t kLinuxRocmVramCapMib     = kLinuxRocmVramCapMiB; // 15872 MiB (15.50 GiB)
inline constexpr uint64_t kLinuxRocmVramCapBytes   = kLinuxRocmVramCapMib * kMiB;
inline constexpr uint64_t kLinuxZeroSsdRamCapMib   = kLinuxRocmRamCapMiB;  // 28160 MiB (27.50 GiB)
inline constexpr uint64_t kLinuxZeroSsdRamCapBytes = kLinuxZeroSsdRamCapMib * kMiB;

// Windows 11 WDDM anti-sawtooth defaults
inline constexpr uint64_t kWddmDefaultReserveMib   = 768ULL;
inline constexpr uint64_t kWddmDefaultCeilingMib   = kWin11WddmVramCapMiB; // 14848 MiB (14.50 GiB)
inline constexpr uint64_t kWddmDefaultCeilingBytes = kWddmDefaultCeilingMib * kMiB;

// Win32 large page constants (host-testable without <windows.h>)
inline constexpr uint64_t kWin32StandardPageBytes  = 4096ULL;
inline constexpr uint64_t kWin32LargePageBytes     = 2ULL * kMiB;
inline constexpr uint32_t kWin32MemCommit          = 0x00001000u;
inline constexpr uint32_t kWin32MemReserve         = 0x00002000u;
inline constexpr uint32_t kWin32MemLargePages      = 0x20000000u;

// ============================================================================
// 1. Opt-in Default-OFF Environment Checks & Saturating Arithmetic
// ============================================================================

namespace detail {

inline std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return ::strata::core::sota_common::saturating_add_u64(a, b);
}

inline constexpr uint64_t sat_sub_u64(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

inline constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
}

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  return ::strata::core::sota_common::ascii_iequals(a, b);
}

inline bool parse_bool_str(const char* raw, bool default_value) noexcept {
    if (!raw || *raw == '\0') return default_value;
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
    if (sv.empty()) return default_value;

    if (sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on") || ascii_iequals(sv, "yes")) {
        return true;
    }
    if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off") || ascii_iequals(sv, "no")) {
        return false;
    }
    return default_value;
}

inline uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1ULL) return value;
    const uint64_t rem = value % alignment;
    if (rem == 0ULL) return value;
    return sat_add_u64(value, alignment - rem);
}

} // namespace detail

inline bool read_env_flag_default_off(const char* name) noexcept {
    return detail::parse_bool_str(default_env_lookup(name), false);
}

inline bool is_rx7800xt_os_tune_enabled() noexcept {
    for (const char* name : {"STRATA_RX7800XT_OS_TUNE", "STRATA_MINICPM5_OS_TUNE"}) {
        const char* v = std::getenv(name);
        if (v != nullptr && *v != '\0') {
            return detail::parse_bool_str(v, false);
        }
    }
    return false;
}

inline bool is_strict_zero_ssd_enabled() noexcept {
    return read_env_flag_default_off("STRATA_STRICT_ZERO_SSD");
}

inline bool is_wddm_anti_sawtooth_enabled() noexcept {
    return read_env_flag_default_off("STRATA_WDDM_ANTI_SAWTOOTH");
}

inline bool is_win32_large_pages_enabled() noexcept {
    return read_env_flag_default_off("STRATA_WIN32_LARGE_PAGES");
}

inline bool is_hip_graph_explicitly_disabled() noexcept {
    const char* v = std::getenv("STRATA_HIP_GRAPH");
    return (v != nullptr && *v != '\0') && !detail::parse_bool_str(v, true);
}

struct OsMemEnvConfig {
    bool rx7800xt_os_tune   = false; // STRATA_RX7800XT_OS_TUNE (alias STRATA_MINICPM5_OS_TUNE)
    bool strict_zero_ssd    = false; // STRATA_STRICT_ZERO_SSD
    bool wddm_anti_sawtooth = false; // STRATA_WDDM_ANTI_SAWTOOTH
    bool win32_large_pages  = false; // STRATA_WIN32_LARGE_PAGES
    bool hip_graph_disabled = false; // STRATA_HIP_GRAPH=0

    static OsMemEnvConfig from_env() noexcept {
        return OsMemEnvConfig{
            is_rx7800xt_os_tune_enabled(),
            is_strict_zero_ssd_enabled(),
            is_wddm_anti_sawtooth_enabled(),
            is_win32_large_pages_enabled(),
            is_hip_graph_explicitly_disabled(),
        };
    }
};

// ============================================================================
// 2. Linux ROCm 10.2.0 Support (/proc/meminfo, 0-SSD, madvise/mlock, VRAM cap)
// ============================================================================

struct LinuxMemInfo {
    uint64_t mem_total_kib     = 0;
    uint64_t mem_available_kib = 0;
    uint64_t swap_total_kib    = 0;
    uint64_t swap_free_kib     = 0;
    bool has_mem_total         = false;
    bool has_mem_available     = false;
    bool has_swap_total        = false;
    bool has_swap_free         = false;

    bool parsed_ok() const noexcept { return has_mem_total && has_mem_available; }
    uint64_t swap_used_kib() const noexcept { return detail::sat_sub_u64(swap_total_kib, swap_free_kib); }
    uint64_t mem_total_mib() const noexcept { return mem_total_kib / 1024ULL; }
    uint64_t mem_available_mib() const noexcept { return mem_available_kib / 1024ULL; }
    uint64_t swap_total_mib() const noexcept { return swap_total_kib / 1024ULL; }
    uint64_t swap_free_mib() const noexcept { return swap_free_kib / 1024ULL; }
    uint64_t swap_used_mib() const noexcept { return swap_used_kib() / 1024ULL; }
};

namespace detail {

inline bool parse_meminfo_line(std::string_view line, std::string_view key, uint64_t& out_kib) noexcept {
    if (line.size() <= key.size() || line[key.size()] != ':' ||
        line.compare(0, key.size(), key) != 0) {
        return false;
    }

    std::string_view rest = line.substr(key.size() + 1);
    while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) {
        rest.remove_prefix(1);
    }
    if (rest.empty() || rest.front() < '0' || rest.front() > '9') return false;

    uint64_t val = 0;
    while (!rest.empty() && rest.front() >= '0' && rest.front() <= '9') {
        const uint64_t digit = static_cast<uint64_t>(rest.front() - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) return false;
        val = val * 10ULL + digit;
        rest.remove_prefix(1);
    }
    while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) {
        rest.remove_prefix(1);
    }
    while (!rest.empty() && (rest.back() == ' ' || rest.back() == '\t')) {
        rest.remove_suffix(1);
    }
    if (!rest.empty() && rest != "kB") return false;
    out_kib = val;
    return true;
}

} // namespace detail

inline LinuxMemInfo parse_proc_meminfo_string(std::string_view content) noexcept {
    LinuxMemInfo info{};
    size_t pos = 0;
    while (pos < content.size()) {
        const size_t eol = content.find('\n', pos);
        const size_t end = (eol == std::string_view::npos) ? content.size() : eol;
        std::string_view line = content.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

        uint64_t val = 0;
        if (!info.has_mem_total && detail::parse_meminfo_line(line, "MemTotal", val)) {
            info.mem_total_kib = val;
            info.has_mem_total = true;
        } else if (!info.has_mem_available && detail::parse_meminfo_line(line, "MemAvailable", val)) {
            info.mem_available_kib = val;
            info.has_mem_available = true;
        } else if (!info.has_swap_total && detail::parse_meminfo_line(line, "SwapTotal", val)) {
            info.swap_total_kib = val;
            info.has_swap_total = true;
        } else if (!info.has_swap_free && detail::parse_meminfo_line(line, "SwapFree", val)) {
            info.swap_free_kib = val;
            info.has_swap_free = true;
        }

        if (info.has_mem_total && info.has_mem_available &&
            info.has_swap_total && info.has_swap_free) {
            break;
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return info;
}

inline LinuxMemInfo read_proc_meminfo(const char* path = "/proc/meminfo") noexcept {
    if (!path) return LinuxMemInfo{};
    const int saved_errno = errno;
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        errno = saved_errno;
        return LinuxMemInfo{};
    }

    constexpr size_t kMaxMeminfoBytes = 64u * 1024u;
    std::string buf;
    char chunk[1024];
    bool io_error = false;
    bool overflow = false;
    try {
        for (;;) {
            const size_t n = std::fread(chunk, 1, sizeof(chunk), f);
            if (n > 0) {
                if (n > kMaxMeminfoBytes - buf.size()) {
                    overflow = true;
                    break;
                }
                buf.append(chunk, n);
            }
            if (n < sizeof(chunk)) {
                io_error = (std::ferror(f) != 0);
                break;
            }
        }
    } catch (...) {
        io_error = true;
    }
    std::fclose(f);
    errno = saved_errno;
    if (io_error || overflow) return LinuxMemInfo{};
    return parse_proc_meminfo_string(buf);
}

struct ZeroSsdCheckResult {
    bool ok                    = false;
    bool meminfo_valid         = false;
    bool swap_zero             = false;
    bool within_ram_cap        = false;
    bool within_mem_available  = false;
    uint64_t swap_used_kib     = 0;
    uint64_t mem_available_mib = 0;
    uint64_t requested_ram_mib = 0;
    uint64_t ram_cap_mib       = kLinuxZeroSsdRamCapMib;
};

inline bool verify_swap_used_zero(const LinuxMemInfo& info) noexcept {
    return info.parsed_ok() &&
           info.has_swap_total && info.has_swap_free &&
           info.swap_free_kib <= info.swap_total_kib &&
           info.swap_used_kib() == 0ULL;
}

inline bool verify_swap_used_zero(const char* meminfo_path = "/proc/meminfo") noexcept {
    return verify_swap_used_zero(read_proc_meminfo(meminfo_path));
}

inline ZeroSsdCheckResult verify_linux_zero_ssd_budget(
    const LinuxMemInfo& info,
    uint64_t requested_ram_mib = 0ULL,
    uint64_t ram_cap_mib = kLinuxZeroSsdRamCapMib) noexcept {
    ZeroSsdCheckResult res{};
    res.meminfo_valid        = info.parsed_ok();
    res.swap_used_kib        = info.swap_used_kib();
    res.mem_available_mib    = info.mem_available_mib();
    res.requested_ram_mib    = requested_ram_mib;
    res.ram_cap_mib          = ram_cap_mib;
    const bool swap_valid    = info.has_swap_total && info.has_swap_free &&
                               (info.swap_free_kib <= info.swap_total_kib);
    res.swap_zero            = res.meminfo_valid && swap_valid && (res.swap_used_kib == 0ULL);
    res.within_ram_cap       = (requested_ram_mib <= ram_cap_mib);
    res.within_mem_available = res.meminfo_valid && (requested_ram_mib <= res.mem_available_mib);
    res.ok = res.meminfo_valid && res.swap_zero && res.within_ram_cap && res.within_mem_available;
    return res;
}

struct LinuxColdRegionAdviceResult {
    bool executed        = false;
    bool willneed_ok     = false;
    bool hugepage_ok     = false;
    bool mlocked         = false;
    int  willneed_errno  = 0;
    int  hugepage_errno  = 0;
    int  mlock_errno     = 0;
    size_t aligned_bytes = 0;
};

namespace detail {

inline size_t linux_page_size() noexcept {
#if defined(__linux__)
    static const size_t cached = []() noexcept -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<size_t>(ps) : 4096U;
    }();
    return cached;
#else
    return 4096U;
#endif
}

inline bool align_region_for_syscall(const void* addr, size_t len, void*& out_addr, size_t& out_len) noexcept {
    if (!addr || len == 0U) return false;
    const uintptr_t ps = static_cast<uintptr_t>(linux_page_size());
    const uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t aligned_start = raw & ~(ps - 1U);
    const uintptr_t delta = raw - aligned_start;
    if (len > SIZE_MAX - delta) return false;
    const size_t total = len + delta;
    const size_t rem = total % static_cast<size_t>(ps);
    const size_t pad = (rem == 0U) ? 0U : (static_cast<size_t>(ps) - rem);
    if (total > SIZE_MAX - pad) return false;
    out_addr = reinterpret_cast<void*>(aligned_start);
    out_len  = total + pad;
    return true;
}

inline bool win32_prefetch_virtual_memory(void* addr, std::size_t len, int& err_out) noexcept {
    err_out = 0;
#if defined(_WIN32)
    if (!addr || len == 0U) return false;
    struct LocalMemoryRangeEntry {
        void* VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, LocalMemoryRangeEntry*, ULONG);
    HMODULE k32 = ::GetModuleHandleA("kernel32.dll");
    if (!k32) {
        err_out = static_cast<int>(::GetLastError());
        return false;
    }
    const auto fn = reinterpret_cast<PrefetchFn>(
        reinterpret_cast<void*>(::GetProcAddress(k32, "PrefetchVirtualMemory")));
    if (!fn) {
        err_out = static_cast<int>(::GetLastError());
        return false;
    }
    LocalMemoryRangeEntry entry{addr, static_cast<SIZE_T>(len)};
    if (fn(::GetCurrentProcess(), 1U, &entry, 0U) != 0) {
        return true;
    }
    err_out = static_cast<int>(::GetLastError());
    return false;
#else
    (void)addr;
    (void)len;
    return false;
#endif
}

inline bool win32_try_grow_working_set(std::size_t required_bytes) noexcept {
#if defined(_WIN32)
    if (required_bytes == 0U) return true;
    HANDLE self = ::GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!::GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        return false;
    }
    const SIZE_T margin = static_cast<SIZE_T>(512ULL * kMiB);
    const SIZE_T max_sz = (std::numeric_limits<SIZE_T>::max)();
    const SIZE_T req_size = static_cast<SIZE_T>(required_bytes);
    const SIZE_T req_min = (req_size > max_sz - margin) ? req_size : (req_size + margin);
    const SIZE_T new_min = (min_ws > req_min) ? min_ws : req_min;
    const SIZE_T min_plus_margin = (new_min > max_sz - margin) ? new_min : (new_min + margin);
    const SIZE_T new_max = (max_ws > min_plus_margin) ? max_ws : min_plus_margin;
    return ::SetProcessWorkingSetSizeEx(
               self, new_min, new_max,
               QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE) != 0;
#else
    (void)required_bytes;
    return false;
#endif
}

} // namespace detail

inline bool disable_win32_eco_qos() noexcept {
#if defined(_WIN32) && defined(PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    PROCESS_POWER_THROTTLING_STATE state{};
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = 0;
    return ::SetProcessInformation(
               ::GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state)) != 0;
#else
    return false;
#endif
}

inline LinuxColdRegionAdviceResult advise_linux_cold_region(
    void* addr,
    size_t len,
    bool try_mlock = false) noexcept {
    LinuxColdRegionAdviceResult res{};
    void* aligned_addr = nullptr;
    size_t aligned_len = 0;
    if (!detail::align_region_for_syscall(addr, len, aligned_addr, aligned_len)) {
        return res;
    }
    res.aligned_bytes = aligned_len;

#if defined(__linux__)
    res.executed = true;
#if defined(MADV_WILLNEED)
    if (::madvise(aligned_addr, aligned_len, MADV_WILLNEED) == 0) {
        res.willneed_ok = true;
    } else {
        res.willneed_errno = errno;
    }
#endif
#if defined(MADV_HUGEPAGE)
    if (::madvise(aligned_addr, aligned_len, MADV_HUGEPAGE) == 0) {
        res.hugepage_ok = true;
    } else {
        res.hugepage_errno = errno;
    }
#endif
    if (try_mlock) {
        if (::mlock(aligned_addr, aligned_len) == 0) {
            res.mlocked = true;
        } else {
            res.mlock_errno = errno; // Graceful fallback on RLIMIT_MEMLOCK / EPERM / ENOMEM.
        }
    }
#else
    (void)try_mlock;
#endif
    return res;
}

inline bool munlock_linux_cold_region(void* addr, size_t len) noexcept {
    void* aligned_addr = nullptr;
    size_t aligned_len = 0;
    if (!detail::align_region_for_syscall(addr, len, aligned_addr, aligned_len)) {
        return false;
    }
#if defined(__linux__)
    return ::munlock(aligned_addr, aligned_len) == 0;
#else
    return false;
#endif
}

inline LinuxColdRegionAdviceResult apply_linux_cold_region_tune(
    void* addr,
    size_t len,
    bool try_mlock = false,
    bool force_enable = false) noexcept {
    if (!force_enable && !is_rx7800xt_os_tune_enabled()) {
        return LinuxColdRegionAdviceResult{};
    }
    if (is_strict_zero_ssd_enabled() && !verify_swap_used_zero()) {
        return LinuxColdRegionAdviceResult{};
    }
    return advise_linux_cold_region(addr, len, try_mlock);
}

// ============================================================================
// 3. Windows 11 WDDM Support (Anti-Sawtooth, DXGI Reclaim, 2 MiB Large Pages)
// ============================================================================

class WddmAntiSawtoothGuard {
public:
    static constexpr uint64_t kDefaultReserveMib = kWddmDefaultReserveMib; // 768 MiB
    static constexpr uint64_t kDefaultCeilingMib = kWddmDefaultCeilingMib; // 14,848 MiB (14.50 GiB)

    explicit WddmAntiSawtoothGuard(
        uint64_t ceiling_mib = kDefaultCeilingMib,
        uint64_t reserve_mib = kDefaultReserveMib,
        uint64_t hysteresis_mib = kDefaultReserveMib) noexcept
        : ceiling_bytes_(detail::sat_mul_u64(ceiling_mib, kMiB)),
          reserve_bytes_(detail::sat_mul_u64(reserve_mib, kMiB)),
          hysteresis_bytes_(detail::sat_mul_u64(hysteresis_mib, kMiB)) {}

    uint64_t ceiling_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return ceiling_bytes_;
    }

    uint64_t reserve_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return reserve_bytes_;
    }

    uint64_t soft_limit_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return soft_limit_locked();
    }

    uint64_t low_watermark_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return low_watermark_locked();
    }

    uint64_t used_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return used_bytes_;
    }

    uint64_t peak_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return peak_bytes_;
    }

    uint64_t available_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return detail::sat_sub_u64(soft_limit_locked(), used_bytes_);
    }

    bool is_throttled() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return throttled_;
    }

    bool can_allocate(uint64_t bytes) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (bytes == 0ULL) return true;
        if (throttled_) return false;
        const uint64_t limit = soft_limit_locked();
        return bytes <= limit && used_bytes_ <= (limit - bytes);
    }

    bool try_acquire(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (bytes == 0ULL) return true;
        if (throttled_) return false;
        const uint64_t limit = soft_limit_locked();
        if (bytes > limit || used_bytes_ > (limit - bytes)) {
            throttled_ = true;
            ++throttle_trips_;
            return false;
        }
        used_bytes_ += bytes;
        if (used_bytes_ > peak_bytes_) peak_bytes_ = used_bytes_;
        if (used_bytes_ >= limit) {
            throttled_ = true;
            ++throttle_trips_;
        }
        return true;
    }

    void on_alloc(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        used_bytes_ = detail::sat_add_u64(used_bytes_, bytes);
        if (used_bytes_ > peak_bytes_) peak_bytes_ = used_bytes_;
        if (used_bytes_ >= soft_limit_locked()) {
            if (!throttled_) ++throttle_trips_;
            throttled_ = true;
        }
    }

    void on_free(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        used_bytes_ = detail::sat_sub_u64(used_bytes_, bytes);
        if (throttled_ && used_bytes_ <= low_watermark_locked()) {
            throttled_ = false;
        }
    }

    uint64_t throttle_trips() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return throttle_trips_;
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        used_bytes_     = 0ULL;
        peak_bytes_     = 0ULL;
        throttled_      = false;
        throttle_trips_ = 0ULL;
    }

    static bool should_disable_hip_graph() noexcept {
        return is_wddm_anti_sawtooth_enabled() || is_hip_graph_explicitly_disabled();
    }

private:
    uint64_t soft_limit_locked() const noexcept {
        return detail::sat_sub_u64(ceiling_bytes_, reserve_bytes_);
    }

    uint64_t low_watermark_locked() const noexcept {
        return detail::sat_sub_u64(soft_limit_locked(), hysteresis_bytes_);
    }

    mutable std::mutex mu_;
    uint64_t ceiling_bytes_    = 0ULL;
    uint64_t reserve_bytes_    = 0ULL;
    uint64_t hysteresis_bytes_ = 0ULL;
    uint64_t used_bytes_       = 0ULL;
    uint64_t peak_bytes_       = 0ULL;
    uint64_t throttle_trips_   = 0ULL;
    bool     throttled_        = false;
};

class WddmDxgiReclaimTracker {
public:
    explicit WddmDxgiReclaimTracker(
        uint64_t reclaim_hold_threshold_bytes = 256ULL * kMiB,
        uint64_t cooldown_ms = 250ULL) noexcept
        : reclaim_hold_threshold_bytes_(reclaim_hold_threshold_bytes),
          cooldown_ms_(cooldown_ms) {}

    void on_alloc(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        tracked_allocated_bytes_ = detail::sat_add_u64(tracked_allocated_bytes_, bytes);
        recent_freed_bytes_ = detail::sat_sub_u64(recent_freed_bytes_, bytes);
        if (reclaim_hold_active_ && recent_freed_bytes_ == 0ULL) {
            reclaim_hold_active_ = false;
        }
    }

    void on_free(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        tracked_allocated_bytes_ = detail::sat_sub_u64(tracked_allocated_bytes_, bytes);
        recent_freed_bytes_ = detail::sat_add_u64(recent_freed_bytes_, bytes);
        last_free_tp_ = std::chrono::steady_clock::now();
        if (recent_freed_bytes_ >= reclaim_hold_threshold_bytes_) {
            reclaim_hold_active_ = true;
        }
    }

    void observe_dxgi_free(uint64_t dxgi_free_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const auto now = std::chrono::steady_clock::now();
        if (reclaim_hold_active_) {
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - last_free_tp_).count();
            if (elapsed_ms >= 0 && static_cast<uint64_t>(elapsed_ms) >= cooldown_ms_) {
                reclaim_hold_active_ = false;
            }
        }
        const uint64_t prev_free = last_dxgi_free_bytes_;
        last_dxgi_free_bytes_ = dxgi_free_bytes;
        has_dxgi_observation_ = true;

        // Detect Shrink<->Grow oscillation while recently freed or holding against WDDM reclaim.
        if (prev_free > 0ULL && dxgi_free_bytes < prev_free) {
            const uint64_t drop = prev_free - dxgi_free_bytes;
            if (drop >= reclaim_hold_threshold_bytes_ || reclaim_hold_active_) {
                ++sawtooth_events_;
                reclaim_hold_active_ = true;
                last_free_tp_ = now;
            }
        }
    }

    bool should_suppress_regrow(uint64_t requested_bytes) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!reclaim_hold_active_) return false;
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - last_free_tp_).count();
        if (elapsed_ms >= 0 && static_cast<uint64_t>(elapsed_ms) >= cooldown_ms_) {
            return false;
        }
        if (has_dxgi_observation_ && requested_bytes > last_dxgi_free_bytes_) {
            return true;
        }
        return requested_bytes >= reclaim_hold_threshold_bytes_;
    }

    uint64_t tracked_allocated_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return tracked_allocated_bytes_;
    }

    uint64_t recent_freed_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return recent_freed_bytes_;
    }

    uint64_t last_dxgi_free_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return last_dxgi_free_bytes_;
    }

    uint64_t sawtooth_events() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return sawtooth_events_;
    }

    bool is_reclaim_hold_active() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return reclaim_hold_active_;
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        tracked_allocated_bytes_ = 0ULL;
        recent_freed_bytes_      = 0ULL;
        last_dxgi_free_bytes_    = 0ULL;
        sawtooth_events_         = 0ULL;
        reclaim_hold_active_     = false;
        has_dxgi_observation_    = false;
    }

private:
    mutable std::mutex mu_;
    uint64_t reclaim_hold_threshold_bytes_ = 0ULL;
    uint64_t cooldown_ms_                  = 0ULL;
    uint64_t tracked_allocated_bytes_      = 0ULL;
    uint64_t recent_freed_bytes_           = 0ULL;
    uint64_t last_dxgi_free_bytes_         = 0ULL;
    uint64_t sawtooth_events_              = 0ULL;
    bool     reclaim_hold_active_          = false;
    bool     has_dxgi_observation_         = false;
    std::chrono::steady_clock::time_point last_free_tp_{};
};

struct Win32LargePagePlan {
    bool        enabled                = false;
    bool        use_large_pages        = false;
    uint64_t    requested_bytes        = 0ULL;
    uint64_t    aligned_bytes          = 0ULL;
    uint64_t    page_size_bytes        = kWin32StandardPageBytes;
    uint64_t    page_count             = 0ULL;
    uint64_t    internal_waste_bytes   = 0ULL;
    uint32_t    recommended_mem_flags  = kWin32MemCommit | kWin32MemReserve;
    uint32_t    fallback_mem_flags     = kWin32MemCommit | kWin32MemReserve;
    const char* required_privilege     = "SeLockMemoryPrivilege";
};

inline Win32LargePagePlan advise_win32_large_pages(
    uint64_t requested_bytes,
    bool force_enable = false,
    uint64_t min_large_page_arena_bytes = kWin32LargePageBytes) noexcept {
    Win32LargePagePlan plan{};
    plan.requested_bytes = requested_bytes;
    plan.enabled         = force_enable || is_win32_large_pages_enabled();
    if (requested_bytes == 0ULL) return plan;

    plan.use_large_pages       = plan.enabled && (requested_bytes >= min_large_page_arena_bytes);
    plan.page_size_bytes       = plan.use_large_pages ? kWin32LargePageBytes : kWin32StandardPageBytes;
    if (requested_bytes > UINT64_MAX - (plan.page_size_bytes - 1ULL)) {
        plan.use_large_pages = false;
        plan.aligned_bytes = 0ULL;
        plan.page_count = 0ULL;
        plan.internal_waste_bytes = 0ULL;
        plan.recommended_mem_flags = kWin32MemCommit | kWin32MemReserve;
        return plan;
    }
    plan.aligned_bytes         = detail::align_up_u64(requested_bytes, plan.page_size_bytes);
    plan.page_count            = plan.aligned_bytes / plan.page_size_bytes;
    plan.internal_waste_bytes  = plan.aligned_bytes - requested_bytes;
    plan.recommended_mem_flags = kWin32MemCommit | kWin32MemReserve |
                                 (plan.use_large_pages ? kWin32MemLargePages : 0u);
    return plan;
}

// ============================================================================
// Unified Budget Profile (Qwen4 / Gemma4 / MiniCPM5)
// ============================================================================

struct Rx7800XtOsBudgetProfile {
    OsMemPlatform     platform           = OsMemPlatform::Unknown;
    TargetModelFamily model_family       = TargetModelFamily::Unknown;
    uint64_t          vram_cap_mib       = 0ULL;
    uint64_t          ram_zero_ssd_mib   = kLinuxZeroSsdRamCapMib;
    uint64_t          wddm_reserve_mib   = kWddmDefaultReserveMib;
    bool              hip_graph_disabled = false;
    uint32_t          arch_id            = strata::gfx1101::ext_wave4::kGfx1101ArchId;
    bool              is_gfx1101         = true;
    bool              uses_wmma_256b     = true;
    uint64_t          graph_idle_evict_us  = strata::gfx1101::ext_wave4::kGraphIdleEvictUs;
    uint64_t          graph_evict_sweep_us = strata::gfx1101::ext_wave4::kGraphEvictSweepUs;
    OsMemEnvConfig    env{};
};

inline OsMemPlatform detect_os_mem_platform() noexcept {
#if defined(_WIN32)
    return OsMemPlatform::WindowsWddm;
#elif defined(__linux__)
    return OsMemPlatform::LinuxRocm;
#else
    return OsMemPlatform::Unknown;
#endif
}

inline Rx7800XtOsBudgetProfile build_os_budget_profile(
    TargetModelFamily model_family,
    OsMemPlatform platform = detect_os_mem_platform(),
    uint32_t arch_id = strata::gfx1101::ext_wave4::kGfx1101ArchId) noexcept {
    Rx7800XtOsBudgetProfile p{};
    p.platform     = platform;
    p.model_family = model_family;
    p.env          = OsMemEnvConfig::from_env();

    const bool is_wddm   = (platform == OsMemPlatform::WindowsWddm);
    p.vram_cap_mib       = is_wddm ? kWddmDefaultCeilingMib : kLinuxRocmVramCapMib;
    p.wddm_reserve_mib   = is_wddm ? kWddmDefaultReserveMib : 0ULL;
    p.hip_graph_disabled = p.env.hip_graph_disabled || (is_wddm && p.env.wddm_anti_sawtooth);
    p.arch_id            = arch_id;
    p.is_gfx1101         = strata::gfx1101::ext_wave4::is_gfx1101(arch_id);
    p.uses_wmma_256b     = strata::gfx1101::ext_wave4::uses_wmma_256b(arch_id);
    return p;
}

// Default-ON Wave s11p75 (Wave 4 Track 10) VRAM residency / auto-batch / idle-graph helpers.
inline constexpr bool fits_os_vram_residency_gate(
    uint64_t model_bytes, uint64_t kv_bytes, uint32_t n_batch,
    uint64_t vram_cap_bytes = kLinuxRocmVramCapBytes) noexcept {
    const uint64_t reserve = strata::gfx1101::ext_wave4::generation_batch_reserve_bytes(n_batch);
    const uint64_t mk = (model_bytes > UINT64_MAX - kv_bytes) ? UINT64_MAX : (model_bytes + kv_bytes);
    const uint64_t predicted = (mk > UINT64_MAX - reserve) ? UINT64_MAX : (mk + reserve);
    if (predicted > (UINT64_MAX / 100ULL) || vram_cap_bytes > (UINT64_MAX / 80ULL)) return false;
    return strata::gfx1101::ext_wave4::fits_residency_gate(predicted, vram_cap_bytes);
}

inline constexpr uint32_t select_os_auto_generation_batch(
    uint64_t model_and_kv_bytes,
    uint64_t vram_cap_bytes = kLinuxRocmVramCapBytes) noexcept {
    if (model_and_kv_bytes > (UINT64_MAX / 100ULL)) return 256u;
    return strata::gfx1101::ext_wave4::select_auto_generation_batch(model_and_kv_bytes, vram_cap_bytes);
}

inline constexpr bool should_evict_os_idle_hip_graph(
    uint64_t now_us, uint64_t last_used_us,
    uint64_t idle_threshold_us = strata::gfx1101::ext_wave4::kGraphIdleEvictUs) noexcept {
    return strata::gfx1101::ext_wave4::should_evict_idle_hip_graph(now_us, last_used_us, idle_threshold_us);
}

inline constexpr uint64_t estimate_os_f16_kv_bytes(
    uint32_t n_layers, uint32_t n_kv_heads, uint32_t head_dim, uint32_t n_ctx) noexcept {
    return strata::gfx1101::ext_wave4::estimate_f16_kv_bytes(n_layers, n_kv_heads, head_dim, n_ctx);
}

} // namespace strata::common

#endif // STRATA_COMMON_RX7800XT_OS_MEM_GUARD_HPP
