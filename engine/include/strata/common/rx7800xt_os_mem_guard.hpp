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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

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

// RX 7800 XT (16 GiB VRAM) platform caps
inline constexpr uint64_t kRx7800XtPhysicalVramMib = 16384ULL;
inline constexpr uint64_t kLinuxRocmVramCapMib     = 15872ULL; // 15.50 GiB
inline constexpr uint64_t kLinuxRocmVramCapBytes   = kLinuxRocmVramCapMib * kMiB;
inline constexpr uint64_t kLinuxZeroSsdRamCapMib   = 28160ULL; // 27.50 GiB
inline constexpr uint64_t kLinuxZeroSsdRamCapBytes = kLinuxZeroSsdRamCapMib * kMiB;

// Windows 11 WDDM anti-sawtooth defaults
inline constexpr uint64_t kWddmDefaultReserveMib   = 768ULL;
inline constexpr uint64_t kWddmDefaultCeilingMib   = 14848ULL; // 14.50 GiB
inline constexpr uint64_t kWddmDefaultCeilingBytes = kWddmDefaultCeilingMib * kMiB;

// Win32 large page constants (host-testable without <windows.h>)
inline constexpr uint64_t kWin32StandardPageBytes  = 4096ULL;
inline constexpr uint64_t kWin32LargePageBytes     = 2ULL * kMiB;
inline constexpr uint32_t kWin32MemCommit          = 0x00001000u;
inline constexpr uint32_t kWin32MemReserve         = 0x00002000u;
inline constexpr uint32_t kWin32MemLargePages      = 0x20000000u;

// ============================================================================
// 1. Opt-in Default-OFF Environment Checks
// ============================================================================

namespace detail {

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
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

inline bool env_is_set_nonempty(const char* name) noexcept {
    if (!name) return false;
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

inline uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1ULL) return value;
    const uint64_t rem = value % alignment;
    if (rem == 0ULL) return value;
    const uint64_t add = alignment - rem;
    if (value > UINT64_MAX - add) return UINT64_MAX;
    return value + add;
}

} // namespace detail

inline bool read_env_flag_default_off(const char* name) noexcept {
    if (!name) return false;
    return detail::parse_bool_str(std::getenv(name), false);
}

inline bool is_rx7800xt_os_tune_enabled() noexcept {
    if (detail::env_is_set_nonempty("STRATA_RX7800XT_OS_TUNE")) {
        return detail::parse_bool_str(std::getenv("STRATA_RX7800XT_OS_TUNE"), false);
    }
    if (detail::env_is_set_nonempty("STRATA_MINICPM5_OS_TUNE")) {
        return detail::parse_bool_str(std::getenv("STRATA_MINICPM5_OS_TUNE"), false);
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
    if (!v || *v == '\0') return false;
    return !detail::parse_bool_str(v, true);
}

struct OsMemEnvConfig {
    bool rx7800xt_os_tune  = false; // STRATA_RX7800XT_OS_TUNE (alias STRATA_MINICPM5_OS_TUNE)
    bool strict_zero_ssd   = false; // STRATA_STRICT_ZERO_SSD
    bool wddm_anti_sawtooth = false; // STRATA_WDDM_ANTI_SAWTOOTH
    bool win32_large_pages = false; // STRATA_WIN32_LARGE_PAGES
    bool hip_graph_disabled = false; // STRATA_HIP_GRAPH=0

    static OsMemEnvConfig from_env() noexcept {
        OsMemEnvConfig cfg{};
        cfg.rx7800xt_os_tune   = is_rx7800xt_os_tune_enabled();
        cfg.strict_zero_ssd    = is_strict_zero_ssd_enabled();
        cfg.wddm_anti_sawtooth = is_wddm_anti_sawtooth_enabled();
        cfg.win32_large_pages  = is_win32_large_pages_enabled();
        cfg.hip_graph_disabled = is_hip_graph_explicitly_disabled();
        return cfg;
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

    bool parsed_ok() const noexcept {
        return has_mem_total && has_mem_available;
    }

    uint64_t swap_used_kib() const noexcept {
        if (swap_total_kib <= swap_free_kib) return 0ULL;
        return swap_total_kib - swap_free_kib;
    }

    uint64_t mem_total_mib() const noexcept { return mem_total_kib / 1024ULL; }
    uint64_t mem_available_mib() const noexcept { return mem_available_kib / 1024ULL; }
    uint64_t swap_total_mib() const noexcept { return swap_total_kib / 1024ULL; }
    uint64_t swap_free_mib() const noexcept { return swap_free_kib / 1024ULL; }
    uint64_t swap_used_mib() const noexcept { return swap_used_kib() / 1024ULL; }
};

namespace detail {

inline bool parse_meminfo_line(std::string_view line, std::string_view key, uint64_t& out_kib) noexcept {
    if (line.size() <= key.size()) return false;
    if (line.compare(0, key.size(), key) != 0) return false;
    if (line[key.size()] != ':') return false;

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
    out_kib = val;
    return true;
}

} // namespace detail

inline LinuxMemInfo parse_proc_meminfo_string(std::string_view content) noexcept {
    LinuxMemInfo info{};
    size_t pos = 0;
    while (pos < content.size()) {
        size_t eol = content.find('\n', pos);
        if (eol == std::string_view::npos) eol = content.size();
        std::string_view line = content.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

        uint64_t val = 0;
        if (detail::parse_meminfo_line(line, "MemTotal", val)) {
            info.mem_total_kib = val;
            info.has_mem_total = true;
        } else if (detail::parse_meminfo_line(line, "MemAvailable", val)) {
            info.mem_available_kib = val;
            info.has_mem_available = true;
        } else if (detail::parse_meminfo_line(line, "SwapTotal", val)) {
            info.swap_total_kib = val;
            info.has_swap_total = true;
        } else if (detail::parse_meminfo_line(line, "SwapFree", val)) {
            info.swap_free_kib = val;
            info.has_swap_free = true;
        }

        pos = eol + 1;
    }
    return info;
}

inline LinuxMemInfo read_proc_meminfo(const char* path = "/proc/meminfo") noexcept {
    if (!path) return LinuxMemInfo{};
    std::FILE* f = std::fopen(path, "r");
    if (!f) return LinuxMemInfo{};

    std::string buf;
    char chunk[1024];
    while (true) {
        const size_t n = std::fread(chunk, 1, sizeof(chunk), f);
        if (n > 0) buf.append(chunk, n);
        if (n < sizeof(chunk)) break;
    }
    std::fclose(f);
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
    if (!info.parsed_ok()) return false;
    return info.swap_used_kib() == 0ULL;
}

inline bool verify_swap_used_zero(const char* meminfo_path = "/proc/meminfo") noexcept {
    return verify_swap_used_zero(read_proc_meminfo(meminfo_path));
}

inline ZeroSsdCheckResult verify_linux_zero_ssd_budget(
    const LinuxMemInfo& info,
    uint64_t requested_ram_mib = 0ULL,
    uint64_t ram_cap_mib = kLinuxZeroSsdRamCapMib) noexcept {
    ZeroSsdCheckResult res{};
    res.meminfo_valid     = info.parsed_ok();
    res.swap_used_kib     = info.swap_used_kib();
    res.mem_available_mib = info.mem_available_mib();
    res.requested_ram_mib = requested_ram_mib;
    res.ram_cap_mib       = ram_cap_mib;
    res.swap_zero         = res.meminfo_valid && (res.swap_used_kib == 0ULL);
    res.within_ram_cap    = (requested_ram_mib <= ram_cap_mib);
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
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps > 0) return static_cast<size_t>(ps);
#endif
    return 4096U;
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
    SIZE_T min_ws = 0;
    SIZE_T max_ws = 0;
    DWORD flags = 0;
    if (!::GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        return false;
    }
    const SIZE_T margin = static_cast<SIZE_T>(512ULL * 1024ULL * 1024ULL);
    const SIZE_T req_size = static_cast<SIZE_T>(required_bytes);
    const SIZE_T req_min = (req_size > (std::numeric_limits<SIZE_T>::max)() - margin)
                               ? req_size
                               : (req_size + margin);
    const SIZE_T new_min = min_ws > req_min ? min_ws : req_min;
    const SIZE_T min_plus_margin = (new_min > (std::numeric_limits<SIZE_T>::max)() - margin)
                                       ? new_min
                                       : (new_min + margin);
    const SIZE_T new_max = max_ws > min_plus_margin ? max_ws : min_plus_margin;
    return ::SetProcessWorkingSetSizeEx(
               self,
               new_min,
               new_max,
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
    // Call madvise separately for MADV_WILLNEED and MADV_HUGEPAGE (distinct enum values on Linux).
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
            res.mlock_errno = errno; // Graceful fallback when RLIMIT_MEMLOCK / EPERM / ENOMEM occurs.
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
        : ceiling_bytes_(ceiling_mib * kMiB),
          reserve_bytes_(reserve_mib * kMiB),
          hysteresis_bytes_(hysteresis_mib * kMiB) {}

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
        const uint64_t limit = soft_limit_locked();
        return (used_bytes_ < limit) ? (limit - used_bytes_) : 0ULL;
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
        if (bytes > limit) return false;
        return used_bytes_ <= (limit - bytes);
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
        used_bytes_ += bytes;
        if (used_bytes_ > peak_bytes_) peak_bytes_ = used_bytes_;
        if (used_bytes_ >= soft_limit_locked()) {
            if (!throttled_) ++throttle_trips_;
            throttled_ = true;
        }
    }

    void on_free(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        used_bytes_ = (bytes >= used_bytes_) ? 0ULL : (used_bytes_ - bytes);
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
        return (ceiling_bytes_ > reserve_bytes_) ? (ceiling_bytes_ - reserve_bytes_) : 0ULL;
    }

    uint64_t low_watermark_locked() const noexcept {
        const uint64_t soft = soft_limit_locked();
        return (soft > hysteresis_bytes_) ? (soft - hysteresis_bytes_) : 0ULL;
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
        tracked_allocated_bytes_ += bytes;
        ++alloc_count_;
        if (bytes >= recent_freed_bytes_) {
            recent_freed_bytes_ = 0ULL;
        } else {
            recent_freed_bytes_ -= bytes;
        }
        if (reclaim_hold_active_ && recent_freed_bytes_ == 0ULL) {
            reclaim_hold_active_ = false;
        }
    }

    void on_free(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        tracked_allocated_bytes_ =
            (bytes >= tracked_allocated_bytes_) ? 0ULL : (tracked_allocated_bytes_ - bytes);
        recent_freed_bytes_ += bytes;
        ++free_count_;
        last_free_tp_ = std::chrono::steady_clock::now();
        if (recent_freed_bytes_ >= reclaim_hold_threshold_bytes_) {
            reclaim_hold_active_ = true;
        }
    }

    void observe_dxgi_free(uint64_t dxgi_free_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t prev_free = last_dxgi_free_bytes_;
        last_dxgi_free_bytes_ = dxgi_free_bytes;
        has_dxgi_observation_ = true;

        // Detect Shrink<->Grow oscillation: DXGI free drops sharply while we recently freed
        // or are holding against WDDM demotion/reclaim.
        if (prev_free > 0ULL && dxgi_free_bytes < prev_free) {
            const uint64_t drop = prev_free - dxgi_free_bytes;
            if (drop >= reclaim_hold_threshold_bytes_ || reclaim_hold_active_) {
                ++sawtooth_events_;
                reclaim_hold_active_ = true;
                last_free_tp_ = std::chrono::steady_clock::now();
            }
        }
    }

    bool should_suppress_regrow(uint64_t requested_bytes) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!reclaim_hold_active_) return false;
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - last_free_tp_).count();
        if (elapsed_ms >= static_cast<int64_t>(cooldown_ms_)) {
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
        alloc_count_             = 0ULL;
        free_count_              = 0ULL;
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
    uint64_t alloc_count_                  = 0ULL;
    uint64_t free_count_                   = 0ULL;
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

    if (requested_bytes == 0ULL) {
        return plan;
    }

    if (plan.enabled && requested_bytes >= min_large_page_arena_bytes) {
        plan.use_large_pages       = true;
        plan.page_size_bytes       = kWin32LargePageBytes;
        plan.aligned_bytes         = detail::align_up_u64(requested_bytes, kWin32LargePageBytes);
        plan.page_count            = plan.aligned_bytes / kWin32LargePageBytes;
        plan.internal_waste_bytes  = plan.aligned_bytes - requested_bytes;
        plan.recommended_mem_flags = kWin32MemCommit | kWin32MemReserve | kWin32MemLargePages;
    } else {
        plan.use_large_pages       = false;
        plan.page_size_bytes       = kWin32StandardPageBytes;
        plan.aligned_bytes         = detail::align_up_u64(requested_bytes, kWin32StandardPageBytes);
        plan.page_count            = plan.aligned_bytes / kWin32StandardPageBytes;
        plan.internal_waste_bytes  = plan.aligned_bytes - requested_bytes;
        plan.recommended_mem_flags = kWin32MemCommit | kWin32MemReserve;
    }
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
    OsMemPlatform platform = detect_os_mem_platform()) noexcept {
    Rx7800XtOsBudgetProfile p{};
    p.platform     = platform;
    p.model_family = model_family;
    p.env          = OsMemEnvConfig::from_env();

    if (platform == OsMemPlatform::WindowsWddm) {
        p.vram_cap_mib       = kWddmDefaultCeilingMib;
        p.wddm_reserve_mib   = kWddmDefaultReserveMib;
        p.hip_graph_disabled = p.env.wddm_anti_sawtooth || p.env.hip_graph_disabled;
    } else {
        p.vram_cap_mib       = kLinuxRocmVramCapMib;
        p.wddm_reserve_mib   = 0ULL;
        p.hip_graph_disabled = p.env.hip_graph_disabled;
    }
    return p;
}

} // namespace strata::common

#endif // STRATA_COMMON_RX7800XT_OS_MEM_GUARD_HPP
