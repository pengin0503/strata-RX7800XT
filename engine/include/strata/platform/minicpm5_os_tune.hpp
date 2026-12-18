// SPDX-License-Identifier: MIT
// engine/include/strata/platform/minicpm5_os_tune.hpp
//
// MiniCPM5-15B-A2.5B OS Memory-Tuning & WDDM Anti-Sawtooth Contracts
// Delegates shared OS/VRAM/RAM/mlock/WDDM/large-page logic to strata/common/rx7800xt_os_mem_guard.hpp.
//
// Strictly opt-in, default-OFF environment gate:
//   STRATA_MINICPM5_OS_TUNE=1  (Delta-KLD = 0.0 when unset or != "1")
//
// Header-only C++17; portable across Linux and Windows for host unit testing.
#ifndef STRATA_PLATFORM_MINICPM5_OS_TUNE_HPP
#define STRATA_PLATFORM_MINICPM5_OS_TUNE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <system_error>

#include "strata/common/rx7800xt_os_mem_guard.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::platform::minicpm5_os_tune {

inline constexpr uint64_t kKiB = strata::common::kKiB;
inline constexpr uint64_t kMiB = strata::common::kMiB;
inline constexpr uint64_t kGiB = strata::common::kGiB;
inline constexpr uint64_t kUnlimited = ~uint64_t{0};

/// Strictly opt-in environment variable name (default OFF, Delta-KLD = 0.0 when unset).
inline constexpr const char* kEnvGateName = "STRATA_MINICPM5_OS_TUNE";

/// Ubuntu 24.04.5 LTS + ROCm 10.2.0 VRAM cap: 15,872 MiB (15.50 GiB).
inline constexpr uint64_t kLinuxRocmVramCapMib = strata::common::kLinuxRocmVramCapMib;
inline constexpr uint64_t kLinuxRocmVramCapBytes = strata::common::kLinuxRocmVramCapBytes;

/// Safe RAM headroom floor on 32 GiB bare-metal Linux hosts: 2.50 GiB (2,560 MiB).
inline constexpr uint64_t kLinuxDefaultHeadroomFloorBytes = 2560ULL * kMiB;

/// Windows 11 WDDM anti-sawtooth VRAM ceiling: 14,848 MiB (14.50 GiB).
inline constexpr uint64_t kWin11WddmVramCeilingMib = strata::common::kWddmDefaultCeilingMib;
inline constexpr uint64_t kWin11WddmVramCeilingBytes = strata::common::kWddmDefaultCeilingBytes;

/// Windows 11 WDDM hysteresis band below the 14,848 MiB ceiling (512 MiB -> 14,336 MiB / 14.00 GiB resume).
inline constexpr uint64_t kWin11WddmHysteresisBandMib = 512ULL;
inline constexpr uint64_t kWin11WddmLowWaterMib = kWin11WddmVramCeilingMib - kWin11WddmHysteresisBandMib;
inline constexpr uint64_t kWin11WddmLowWaterBytes = kWin11WddmLowWaterMib * kMiB;

/// Shared-GPU-memory paging trigger/clear thresholds (bytes) for Windows 11 WDDM hysteresis guard.
inline constexpr uint64_t kWin11WddmSharedPagingTriggerBytes = 64ULL * kMiB;
inline constexpr uint64_t kWin11WddmSharedPagingClearBytes = 16ULL * kMiB;

/// Single-margin DXGI VRAM reserve bounds (MiB) under Windows 11 WDDM anti-sawtooth.
inline constexpr int kWddmDefaultReserveMib = static_cast<int>(strata::common::kWddmDefaultReserveMib);
inline constexpr int kWddmMinReserveMib = 256;
inline constexpr int kWddmMaxReserveMib = 4096;

/// Strictly opt-in environment gate: STRATA_MINICPM5_OS_TUNE=1 (default OFF, Delta-KLD = 0.0 when unset).
inline bool os_tune_env_enabled(const char* env_override = nullptr) noexcept {
    const char* v = (env_override != nullptr) ? env_override : std::getenv(kEnvGateName);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// ============================================================================
// Part 1: Ubuntu 24.04.5 LTS + ROCm 10.2.0 Memory Tune & SwapUsed == 0 Contract
// ============================================================================

/// Returns the effective VRAM cap for Ubuntu 24.04.5 LTS + ROCm 10.2.0 (15,872 MiB / 15.50 GiB).
/// When `enabled == false`, returns `device_total_bytes` unchanged (Delta-KLD = 0.0).
inline uint64_t linux_rocm_vram_cap_bytes(uint64_t device_total_bytes,
                                          bool enabled = os_tune_env_enabled()) noexcept {
    if (!enabled) return device_total_bytes;
    if (device_total_bytes == 0) return kLinuxRocmVramCapBytes;
    return std::min(device_total_bytes, kLinuxRocmVramCapBytes);
}

enum class ThpMode {
    Unknown = 0,
    Always,
    Madvise,
    Never,
};

inline const char* thp_mode_name(ThpMode m) noexcept {
    switch (m) {
        case ThpMode::Always:  return "always";
        case ThpMode::Madvise: return "madvise";
        case ThpMode::Never:   return "never";
        default:               return "unknown";
    }
}

enum class LinuxTuneDecision {
    DisabledByEnv = 0,
    UnsupportedPlatform,
    InvalidRange,
    RefusedMeminfoUnavailable,
    RefusedSwapNonZero,
    RefusedInsufficientHeadroom,
    ApplyWillneedOnlyRlimitLow,
    ApplyWillneedAndMlock,
};

inline const char* linux_tune_decision_name(LinuxTuneDecision d) noexcept {
    switch (d) {
        case LinuxTuneDecision::DisabledByEnv:               return "disabled_by_env";
        case LinuxTuneDecision::UnsupportedPlatform:         return "unsupported_platform";
        case LinuxTuneDecision::InvalidRange:                return "invalid_range";
        case LinuxTuneDecision::RefusedMeminfoUnavailable:   return "refused_meminfo_unavailable";
        case LinuxTuneDecision::RefusedSwapNonZero:          return "refused_swap_non_zero";
        case LinuxTuneDecision::RefusedInsufficientHeadroom: return "refused_insufficient_headroom";
        case LinuxTuneDecision::ApplyWillneedOnlyRlimitLow:  return "apply_willneed_only_rlimit_low";
        case LinuxTuneDecision::ApplyWillneedAndMlock:       return "apply_willneed_and_mlock";
        default:                                             return "unknown";
    }
}

struct LinuxProbePaths {
    std::string proc_meminfo = "/proc/meminfo";
    std::string thp_enabled = "/sys/kernel/mm/transparent_hugepage/enabled";
};

struct LinuxMemInfo {
    bool meminfo_ok = false;
    bool swap_fields_ok = false;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t swap_used_bytes = 0;
};

struct SwapVerifyResult {
    bool ok = false;
    bool swap_fields_ok = false;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t swap_used_bytes = 0;
    std::string note;
};

struct LinuxMemEnv {
    LinuxMemInfo meminfo;
    bool rlimit_ok = false;
    uint64_t rlimit_memlock_soft = 0;  ///< kUnlimited when RLIM_INFINITY
    uint64_t rlimit_memlock_hard = 0;  ///< kUnlimited when RLIM_INFINITY
    ThpMode thp_mode = ThpMode::Unknown;
    uint64_t page_size = 4096ULL;
};

struct LinuxColdExpertTuneConfig {
    bool enabled = false;
    uint64_t vram_cap_bytes = kLinuxRocmVramCapBytes;
    uint64_t headroom_floor_bytes = kLinuxDefaultHeadroomFloorBytes;
    bool allow_thp_madvise = true;
    bool require_swap_zero = true;

    static LinuxColdExpertTuneConfig from_env(const char* env_override = nullptr) noexcept {
        LinuxColdExpertTuneConfig cfg;
        cfg.enabled = os_tune_env_enabled(env_override);
        return cfg;
    }
};

struct ColdExpertTunePlan {
    LinuxTuneDecision decision = LinuxTuneDecision::DisabledByEnv;
    bool should_madvise_willneed = false;
    bool should_madvise_hugepage = false;
    bool should_mlock = false;
    bool swap_zero_verified = false;
    uint64_t vram_cap_bytes = kLinuxRocmVramCapBytes;
    uint64_t requested_bytes = 0;
    uint64_t headroom_floor_bytes = kLinuxDefaultHeadroomFloorBytes;
    uint64_t mem_available_bytes = 0;
    uint64_t max_safe_lock_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t rlimit_memlock_soft = 0;
    ThpMode thp_mode = ThpMode::Unknown;
    std::string note;
};

struct ColdExpertTuneResult {
    ColdExpertTunePlan plan;
    bool madvise_willneed_called = false;
    bool madvise_willneed_ok = false;
    int madvise_willneed_errno = 0;
    bool madvise_hugepage_called = false;
    bool madvise_hugepage_ok = false;
    int madvise_hugepage_errno = 0;
    bool mlock_called = false;
    bool mlock_ok = false;
    int mlock_errno = 0;
    uint64_t locked_bytes = 0;
    std::string note;
};

struct AlignedRange {
    void* addr = nullptr;
    uint64_t length = 0;
};

namespace detail {

inline void convert_common_meminfo(const strata::common::LinuxMemInfo& ci, LinuxMemInfo& out) noexcept {
    out = LinuxMemInfo{};
    out.meminfo_ok = ci.has_mem_available;
    out.swap_fields_ok = ci.has_swap_total && ci.has_swap_free;
    out.mem_total_bytes = ci.mem_total_kib * kKiB;
    out.mem_available_bytes = ci.mem_available_kib * kKiB;
    out.swap_total_bytes = ci.swap_total_kib * kKiB;
    out.swap_free_bytes = ci.swap_free_kib * kKiB;
    out.swap_used_bytes = out.swap_fields_ok ? (ci.swap_used_kib() * kKiB) : 0ULL;
}

inline strata::common::LinuxMemInfo to_common_meminfo(const LinuxMemInfo& info) noexcept {
    strata::common::LinuxMemInfo ci{};
    ci.has_mem_total = true;
    ci.has_mem_available = info.meminfo_ok;
    ci.has_swap_total = info.swap_fields_ok;
    ci.has_swap_free = info.swap_fields_ok;
    ci.mem_total_kib = info.mem_total_bytes / kKiB;
    ci.mem_available_kib = info.mem_available_bytes / kKiB;
    ci.swap_total_kib = info.swap_total_bytes / kKiB;
    ci.swap_free_kib = info.swap_free_bytes / kKiB;
    return ci;
}

inline uint64_t padded_memlock_request(uint64_t bytes, uint64_t page_size) noexcept {
    const uint64_t ps = (page_size > 0 && (page_size & (page_size - 1)) == 0) ? page_size : 4096ULL;
    const uint64_t pad = (ps <= (UINT64_MAX / 2ULL)) ? (2ULL * ps) : UINT64_MAX;
    return (bytes <= (UINT64_MAX - pad)) ? (bytes + pad) : UINT64_MAX;
}

inline void reject_plan(ColdExpertTunePlan& p, LinuxTuneDecision d) noexcept {
    p.decision = d;
    p.should_madvise_willneed = false;
    p.should_madvise_hugepage = false;
    p.should_mlock = false;
}

}  // namespace detail

/// Parses `/proc/meminfo` text (delegates to `strata::common::parse_proc_meminfo_string`).
inline bool parse_meminfo_text(const std::string& text, LinuxMemInfo& out) {
    detail::convert_common_meminfo(strata::common::parse_proc_meminfo_string(text), out);
    return out.meminfo_ok;
}

/// Reads `/proc/meminfo` or a fixture path (delegates to `strata::common::read_proc_meminfo`).
inline bool read_meminfo(LinuxMemInfo& out, const std::string& path = "/proc/meminfo") {
    detail::convert_common_meminfo(strata::common::read_proc_meminfo(path.c_str()), out);
    return out.meminfo_ok;
}

/// Strict `SwapUsed == 0` verifier (delegates to `strata::common::verify_swap_used_zero`).
inline SwapVerifyResult verify_swap_used_zero(const LinuxMemInfo& info) {
    SwapVerifyResult res;
    res.swap_fields_ok = info.swap_fields_ok;
    res.swap_total_bytes = info.swap_total_bytes;
    res.swap_free_bytes = info.swap_free_bytes;
    res.swap_used_bytes = info.swap_used_bytes;

    if (!info.meminfo_ok || !info.swap_fields_ok) {
        res.note = "SwapUsed verification failed: SwapTotal/SwapFree unavailable in /proc/meminfo";
        return res;
    }
    if (!strata::common::verify_swap_used_zero(detail::to_common_meminfo(info)) || info.swap_used_bytes != 0) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "SwapUsed verification failed: SwapUsed=%llu B (%.2f MiB) != 0",
                      static_cast<unsigned long long>(info.swap_used_bytes),
                      static_cast<double>(info.swap_used_bytes) / static_cast<double>(kMiB));
        res.note = buf;
        return res;
    }
    res.ok = true;
    res.note = "SwapUsed == 0 verified";
    return res;
}

/// Reads `/proc/meminfo` (or fixture path) and verifies `SwapUsed == 0`.
inline SwapVerifyResult verify_swap_used_zero_from_path(const std::string& path = "/proc/meminfo") {
    LinuxMemInfo info;
    (void)read_meminfo(info, path);
    return verify_swap_used_zero(info);
}

/// Parses `/sys/kernel/mm/transparent_hugepage/enabled` text (e.g. `always [madvise] never`).
inline ThpMode parse_thp_enabled_text(const std::string& text) {
    const auto lb = text.find('[');
    if (lb == std::string::npos) return ThpMode::Unknown;
    const auto rb = text.find(']', lb + 1);
    if (rb == std::string::npos || rb <= lb + 1) return ThpMode::Unknown;
    const std::string active = text.substr(lb + 1, rb - lb - 1);
    if (active == "always")  return ThpMode::Always;
    if (active == "madvise") return ThpMode::Madvise;
    if (active == "never")   return ThpMode::Never;
    return ThpMode::Unknown;
}

/// Reads `/sys/kernel/mm/transparent_hugepage/enabled` (or a synthetic fixture path).
inline ThpMode read_thp_enabled(const std::string& path = "/sys/kernel/mm/transparent_hugepage/enabled") {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return ThpMode::Unknown;
    std::string buf;
    char chunk[256];
    while (true) {
        const std::size_t n = std::fread(chunk, 1, sizeof(chunk), f);
        if (n > 0) buf.append(chunk, n);
        if (n < sizeof(chunk)) break;
    }
    std::fclose(f);
    return parse_thp_enabled_text(buf);
}

/// Queries `RLIMIT_MEMLOCK` on Linux. Returns false on non-Linux or syscall error.
inline bool query_rlimit_memlock(uint64_t& soft_bytes, uint64_t& hard_bytes) noexcept {
    soft_bytes = 0;
    hard_bytes = 0;
#if defined(__linux__)
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return false;
    soft_bytes = (rl.rlim_cur == RLIM_INFINITY) ? kUnlimited : static_cast<uint64_t>(rl.rlim_cur);
    hard_bytes = (rl.rlim_max == RLIM_INFINITY) ? kUnlimited : static_cast<uint64_t>(rl.rlim_max);
    return true;
#else
    return false;
#endif
}

/// Returns host page size in bytes (4096 fallback).
inline uint64_t host_page_size() noexcept {
#if defined(__linux__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
#else
    return 4096ULL;
#endif
}

/// Probes `/proc/meminfo`, `RLIMIT_MEMLOCK`, and `/sys/kernel/mm/transparent_hugepage/enabled`.
inline LinuxMemEnv probe_linux_mem_env(const LinuxProbePaths& paths = {}) {
    LinuxMemEnv env;
    (void)read_meminfo(env.meminfo, paths.proc_meminfo);
    env.rlimit_ok = query_rlimit_memlock(env.rlimit_memlock_soft, env.rlimit_memlock_hard);
    env.thp_mode = read_thp_enabled(paths.thp_enabled);
    env.page_size = host_page_size();
    return env;
}

/// Aligns `[ptr, ptr + bytes)` outward to `page_size` boundaries for `madvise`/`mlock`.
inline AlignedRange align_range_to_page(void* ptr, uint64_t bytes, uint64_t page_size) noexcept {
    AlignedRange out;
    if (ptr == nullptr || bytes == 0) return out;
    if (page_size == 0 || (page_size & (page_size - 1)) != 0) page_size = 4096ULL;
    const auto raw_addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t mask = static_cast<std::uintptr_t>(page_size - 1);
    const std::uintptr_t start = raw_addr & ~mask;
    const uint64_t prefix = static_cast<uint64_t>(raw_addr - start);
    if (bytes > (UINT64_MAX - prefix)) return out;
    const uint64_t span = prefix + bytes;
    const uint64_t rem = span & (page_size - 1);
    if (rem != 0 && span > (UINT64_MAX - (page_size - rem))) return out;
    out.addr = reinterpret_cast<void*>(start);
    out.length = (rem == 0) ? span : (span + (page_size - rem));
    return out;
}

/// Pure policy advisor for RAM-spilled MiniCPM5-15B-A2.5B cold experts on Ubuntu 24.04.5 LTS + ROCm 10.2.0.
inline ColdExpertTunePlan plan_linux_cold_expert_tune(uint64_t cold_expert_bytes,
                                                      const LinuxMemEnv& env,
                                                      const LinuxColdExpertTuneConfig& cfg) {
    ColdExpertTunePlan plan;
    plan.vram_cap_bytes = cfg.vram_cap_bytes;
    plan.requested_bytes = cold_expert_bytes;
    plan.headroom_floor_bytes = cfg.headroom_floor_bytes;
    plan.mem_available_bytes = env.meminfo.mem_available_bytes;
    plan.swap_used_bytes = env.meminfo.swap_used_bytes;
    plan.rlimit_memlock_soft = env.rlimit_memlock_soft;
    plan.thp_mode = env.thp_mode;

    if (!cfg.enabled) {
        plan.decision = LinuxTuneDecision::DisabledByEnv;
        plan.note = "STRATA_MINICPM5_OS_TUNE is OFF (default, Delta-KLD=0.0); skipping THP/mlock";
        return plan;
    }
    if (cold_expert_bytes == 0) {
        plan.decision = LinuxTuneDecision::InvalidRange;
        plan.note = "cold-expert spill region is 0 bytes; nothing to tune";
        return plan;
    }
    if (!env.meminfo.meminfo_ok) {
        plan.decision = LinuxTuneDecision::RefusedMeminfoUnavailable;
        plan.note = "cannot read MemAvailable from /proc/meminfo; refusing THP/mlock";
        return plan;
    }

    const SwapVerifyResult swap_res = verify_swap_used_zero(env.meminfo);
    plan.swap_zero_verified = swap_res.ok;
    if (cfg.require_swap_zero && !swap_res.ok) {
        plan.decision = LinuxTuneDecision::RefusedSwapNonZero;
        plan.note = swap_res.note;
        return plan;
    }

    plan.max_safe_lock_bytes =
        (env.meminfo.mem_available_bytes > cfg.headroom_floor_bytes)
            ? (env.meminfo.mem_available_bytes - cfg.headroom_floor_bytes)
            : 0ULL;

    char buf[256];
    if (cold_expert_bytes > plan.max_safe_lock_bytes) {
        plan.decision = LinuxTuneDecision::RefusedInsufficientHeadroom;
        std::snprintf(buf, sizeof(buf),
                      "refused cold-expert tune: need %.2f GiB + %.2f GiB headroom floor, MemAvailable=%.2f GiB (THP=%s)",
                      static_cast<double>(cold_expert_bytes) / static_cast<double>(kGiB),
                      static_cast<double>(cfg.headroom_floor_bytes) / static_cast<double>(kGiB),
                      static_cast<double>(env.meminfo.mem_available_bytes) / static_cast<double>(kGiB),
                      thp_mode_name(env.thp_mode));
        plan.note = buf;
        return plan;
    }

    plan.should_madvise_willneed = true;
    plan.should_madvise_hugepage = cfg.allow_thp_madvise && (env.thp_mode == ThpMode::Madvise);

    const uint64_t aligned_req = detail::padded_memlock_request(cold_expert_bytes, env.page_size);
    const bool rlimit_allows =
        env.rlimit_ok && (env.rlimit_memlock_soft == kUnlimited || env.rlimit_memlock_soft >= aligned_req);

    if (!rlimit_allows) {
        plan.decision = LinuxTuneDecision::ApplyWillneedOnlyRlimitLow;
        plan.should_mlock = false;
        std::snprintf(buf, sizeof(buf),
                      "headroom OK & SwapUsed==0 (MemAvailable=%.2f GiB, THP=%s), but RLIMIT_MEMLOCK (%llu B) < %.2f GiB; "
                      "applying MADV_WILLNEED only",
                      static_cast<double>(env.meminfo.mem_available_bytes) / static_cast<double>(kGiB),
                      thp_mode_name(env.thp_mode),
                      static_cast<unsigned long long>(env.rlimit_memlock_soft),
                      static_cast<double>(cold_expert_bytes) / static_cast<double>(kGiB));
        plan.note = buf;
        return plan;
    }

    plan.decision = LinuxTuneDecision::ApplyWillneedAndMlock;
    plan.should_mlock = true;
    std::snprintf(buf, sizeof(buf),
                  "approved THP/MADV_WILLNEED + mlock for %.2f GiB cold experts (MemAvailable=%.2f GiB, SwapUsed=0, THP=%s)",
                  static_cast<double>(cold_expert_bytes) / static_cast<double>(kGiB),
                  static_cast<double>(env.meminfo.mem_available_bytes) / static_cast<double>(kGiB),
                  thp_mode_name(env.thp_mode));
    plan.note = buf;
    return plan;
}

/// Applies Linux memory tuning (`MADV_HUGEPAGE`, `MADV_WILLNEED`, `mlock`) via `strata::common::advise_linux_cold_region`.
inline ColdExpertTuneResult apply_linux_cold_expert_tune_with_env(
    void* ptr,
    uint64_t cold_expert_bytes,
    const LinuxMemEnv& env,
    const LinuxColdExpertTuneConfig& cfg = LinuxColdExpertTuneConfig::from_env()) {
    ColdExpertTuneResult res;
    res.plan = plan_linux_cold_expert_tune(cold_expert_bytes, env, cfg);
    res.note = res.plan.note;

    if (ptr == nullptr && cfg.enabled && cold_expert_bytes > 0) {
        detail::reject_plan(res.plan, LinuxTuneDecision::InvalidRange);
        res.note = "cold-expert mapping pointer is null; skipping THP/mlock";
        return res;
    }
    if (!res.plan.should_madvise_willneed && !res.plan.should_mlock) return res;

#if !defined(__linux__)
    detail::reject_plan(res.plan, LinuxTuneDecision::UnsupportedPlatform);
    res.note = "Linux cold-expert THP/mlock tuning is only active on Linux hosts";
    return res;
#else
    const AlignedRange range = align_range_to_page(ptr, cold_expert_bytes, env.page_size);
    if (range.addr == nullptr || range.length == 0) {
        detail::reject_plan(res.plan, LinuxTuneDecision::InvalidRange);
        res.note = "failed to page-align cold-expert mapping range";
        return res;
    }

    const strata::common::LinuxColdRegionAdviceResult adv =
        strata::common::advise_linux_cold_region(
            range.addr, static_cast<std::size_t>(range.length), res.plan.should_mlock);

#if defined(MADV_HUGEPAGE)
    if (res.plan.should_madvise_hugepage) {
        res.madvise_hugepage_called = adv.executed;
        res.madvise_hugepage_ok = adv.hugepage_ok;
        res.madvise_hugepage_errno = adv.hugepage_errno;
    }
#endif
    if (res.plan.should_madvise_willneed) {
        res.madvise_willneed_called = adv.executed;
        res.madvise_willneed_ok = adv.willneed_ok;
        res.madvise_willneed_errno = adv.willneed_errno;
    }
    if (res.plan.should_mlock) {
        res.mlock_called = adv.executed;
        if (adv.mlocked) {
            res.mlock_ok = true;
            res.locked_bytes = static_cast<uint64_t>(adv.aligned_bytes);
        } else {
            res.mlock_errno = adv.mlock_errno;
            const std::string err_msg = std::error_code(res.mlock_errno, std::generic_category()).message();
            res.note = res.plan.note + " (mlock failed: errno=" + std::to_string(res.mlock_errno) + " " + err_msg + ")";
        }
    }
    return res;
#endif
}

/// Best-effort raise of soft RLIMIT_MEMLOCK up to hard limit when needed (non-fatal if denied).
inline void try_raise_rlimit_memlock(uint64_t required_bytes, LinuxMemEnv& env) noexcept {
#if defined(__linux__)
    if (!env.rlimit_ok || env.rlimit_memlock_soft == kUnlimited || env.rlimit_memlock_soft >= required_bytes)
        return;
    if (env.rlimit_memlock_hard <= env.rlimit_memlock_soft) return;
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return;
    struct rlimit up = rl;
    if (rl.rlim_max == RLIM_INFINITY) {
        up.rlim_cur = RLIM_INFINITY;
    } else {
        const rlim_t req = (required_bytes >= static_cast<uint64_t>(rl.rlim_max))
                               ? rl.rlim_max
                               : static_cast<rlim_t>(required_bytes);
        if (req <= rl.rlim_cur) return;
        up.rlim_cur = req;
    }
    if (::setrlimit(RLIMIT_MEMLOCK, &up) == 0) {
        env.rlimit_memlock_soft =
            (up.rlim_cur == RLIM_INFINITY) ? kUnlimited : static_cast<uint64_t>(up.rlim_cur);
    }
#else
    (void)required_bytes;
    (void)env;
#endif
}

/// Probes the live Linux host and applies cold-expert THP/mlock tuning when `STRATA_MINICPM5_OS_TUNE=1`.
inline ColdExpertTuneResult apply_linux_cold_expert_tune(
    void* ptr,
    uint64_t cold_expert_bytes,
    const LinuxColdExpertTuneConfig& cfg = LinuxColdExpertTuneConfig::from_env(),
    const LinuxProbePaths& paths = {}) {
    if (!cfg.enabled) {
        LinuxMemEnv empty_env;
        return apply_linux_cold_expert_tune_with_env(ptr, cold_expert_bytes, empty_env, cfg);
    }
    LinuxMemEnv env = probe_linux_mem_env(paths);
    try_raise_rlimit_memlock(detail::padded_memlock_request(cold_expert_bytes, env.page_size), env);
    return apply_linux_cold_expert_tune_with_env(ptr, cold_expert_bytes, env, cfg);
}

/// Best-effort `munlock` (delegates to `strata::common::munlock_linux_cold_region`).
inline bool unlock_linux_cold_expert_region(void* ptr,
                                            uint64_t cold_expert_bytes,
                                            uint64_t page_size = host_page_size()) noexcept {
    const AlignedRange range = align_range_to_page(ptr, cold_expert_bytes, page_size);
    if (range.addr == nullptr || range.length == 0) return false;
    return strata::common::munlock_linux_cold_region(range.addr, static_cast<std::size_t>(range.length));
}

// ============================================================================
// Part 2: Windows 11 WDDM Anti-Sawtooth Ceiling, Hysteresis Guard & Large Pages
// ============================================================================

/// Returns the effective Windows 11 WDDM VRAM ceiling (14,848 MiB / 14.50 GiB).
/// When `enabled == false`, returns `dxgi_local_budget_bytes` unchanged (Delta-KLD = 0.0).
inline uint64_t wddm_anti_sawtooth_ceiling_bytes(uint64_t dxgi_local_budget_bytes,
                                                 bool enabled = os_tune_env_enabled()) noexcept {
    if (!enabled) return dxgi_local_budget_bytes;
    if (dxgi_local_budget_bytes == 0) return kWin11WddmVramCeilingBytes;
    return std::min(dxgi_local_budget_bytes, kWin11WddmVramCeilingBytes);
}

/// Single-margin DXGI reserve (MiB) for Windows 11 WDDM anti-sawtooth.
inline int wddm_anti_sawtooth_reserve_mib(bool reserve_given,
                                          int cur_reserve_mib,
                                          const char* reserve_env = nullptr) noexcept {
    if (reserve_given) return cur_reserve_mib;
    const char* raw = (reserve_env != nullptr)
                          ? reserve_env
                          : std::getenv("STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB");
    int target = kWddmDefaultReserveMib;
    if (raw != nullptr && raw[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0') {
            target = static_cast<int>(
                std::max<long>(kWddmMinReserveMib, std::min<long>(kWddmMaxReserveMib, v)));
        }
    }
    return std::max(cur_reserve_mib, target);
}

enum class WddmHysteresisState {
    Normal = 0,
    PagingGuarded,
};

inline const char* wddm_hysteresis_state_name(WddmHysteresisState s) noexcept {
    switch (s) {
        case WddmHysteresisState::Normal:        return "normal";
        case WddmHysteresisState::PagingGuarded: return "paging_guarded";
        default:                                 return "unknown";
    }
}

struct WddmHysteresisConfig {
    uint64_t ceiling_bytes = kWin11WddmVramCeilingBytes;
    uint64_t low_water_bytes = kWin11WddmLowWaterBytes;
    uint64_t shared_paging_trigger_bytes = kWin11WddmSharedPagingTriggerBytes;
    uint64_t shared_paging_clear_bytes = kWin11WddmSharedPagingClearBytes;
};

struct WddmObservation {
    uint64_t local_budget_bytes = 0;
    uint64_t local_current_usage_bytes = 0;
    uint64_t shared_current_usage_bytes = 0;
    uint64_t device_total_bytes = 0;
};

struct WddmGuardDecision {
    WddmHysteresisState state = WddmHysteresisState::Normal;
    bool allow_vram_growth = true;
    bool spill_cold_experts_to_ram = false;
    uint64_t effective_ceiling_bytes = 0;
    uint64_t effective_local_usage_bytes = 0;
    uint64_t headroom_bytes = 0;
    uint64_t shared_usage_bytes = 0;
};

/// Thread-safe Windows 11 WDDM DXGI reclaim tracker + hysteresis guard against shared-GPU-memory paging.
class WddmAntiSawtoothGuard {
public:
    static WddmAntiSawtoothGuard& instance() noexcept {
        static WddmAntiSawtoothGuard guard;
        return guard;
    }

    explicit WddmAntiSawtoothGuard(const WddmHysteresisConfig& cfg = {}) noexcept : cfg_(cfg) {}

    void configure(const WddmHysteresisConfig& cfg) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        cfg_.low_water_bytes = std::min(cfg_.low_water_bytes, cfg_.ceiling_bytes);
        cfg_.shared_paging_clear_bytes = std::min(cfg_.shared_paging_clear_bytes, cfg_.shared_paging_trigger_bytes);
    }

    void on_free(uint64_t freed_bytes) noexcept {
        if (freed_bytes == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_last_usage_) return;
        pending_reclaim_bytes_ = (freed_bytes > kUnlimited - pending_reclaim_bytes_)
                                     ? kUnlimited
                                     : (pending_reclaim_bytes_ + freed_bytes);
    }

    void on_alloc(uint64_t alloc_bytes) noexcept {
        if (alloc_bytes == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        pending_reclaim_bytes_ -= std::min(pending_reclaim_bytes_, alloc_bytes);
    }

    uint64_t observe_dxgi_free(uint64_t budget_bytes,
                               uint64_t current_usage_bytes,
                               uint64_t total_bytes,
                               bool enabled = os_tune_env_enabled()) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t effective_usage = reconcile_usage_locked(current_usage_bytes);
        const uint64_t cap = enabled ? effective_ceiling_locked(budget_bytes) : budget_bytes;
        uint64_t free_b = (cap > effective_usage) ? (cap - effective_usage) : 0ULL;
        if (total_bytes > 0 && free_b > total_bytes) free_b = total_bytes;
        return free_b;
    }

    /// When `enabled == false`, returns neutral `Normal` without blocking allocations (Delta-KLD = 0.0).
    WddmGuardDecision observe(const WddmObservation& obs,
                              bool enabled = os_tune_env_enabled()) noexcept {
        WddmGuardDecision dec;
        dec.shared_usage_bytes = obs.shared_current_usage_bytes;
        if (!enabled) {
            dec.effective_ceiling_bytes = obs.local_budget_bytes;
            dec.effective_local_usage_bytes = obs.local_current_usage_bytes;
            dec.headroom_bytes = (obs.local_budget_bytes > obs.local_current_usage_bytes)
                                     ? (obs.local_budget_bytes - obs.local_current_usage_bytes)
                                     : 0ULL;
            return dec;
        }

        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t eff_usage = reconcile_usage_locked(obs.local_current_usage_bytes);
        const uint64_t eff_ceiling = effective_ceiling_locked(obs.local_budget_bytes);
        const uint64_t eff_low_water = std::min(cfg_.low_water_bytes, eff_ceiling);

        if (state_ == WddmHysteresisState::Normal) {
            if (eff_usage >= eff_ceiling || obs.shared_current_usage_bytes >= cfg_.shared_paging_trigger_bytes) {
                state_ = WddmHysteresisState::PagingGuarded;
            }
        } else if (eff_usage <= eff_low_water && obs.shared_current_usage_bytes <= cfg_.shared_paging_clear_bytes) {
            state_ = WddmHysteresisState::Normal;
        }

        dec.state = state_;
        dec.effective_ceiling_bytes = eff_ceiling;
        dec.effective_local_usage_bytes = eff_usage;
        uint64_t headroom = (eff_ceiling > eff_usage) ? (eff_ceiling - eff_usage) : 0ULL;
        if (obs.device_total_bytes > 0 && headroom > obs.device_total_bytes) headroom = obs.device_total_bytes;
        dec.headroom_bytes = headroom;
        dec.allow_vram_growth = (state_ == WddmHysteresisState::Normal);
        dec.spill_cold_experts_to_ram = (state_ == WddmHysteresisState::PagingGuarded);
        return dec;
    }

    WddmHysteresisState state() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

    uint64_t pending_reclaim_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_reclaim_bytes_;
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        last_usage_bytes_ = 0;
        pending_reclaim_bytes_ = 0;
        has_last_usage_ = false;
        state_ = WddmHysteresisState::Normal;
    }

private:
    uint64_t effective_ceiling_locked(uint64_t budget_bytes) const noexcept {
        return (budget_bytes == 0) ? cfg_.ceiling_bytes : std::min(budget_bytes, cfg_.ceiling_bytes);
    }

    uint64_t reconcile_usage_locked(uint64_t current_usage_bytes) noexcept {
        if (has_last_usage_ && current_usage_bytes < last_usage_bytes_) {
            const uint64_t dropped = last_usage_bytes_ - current_usage_bytes;
            pending_reclaim_bytes_ -= std::min(pending_reclaim_bytes_, dropped);
        }
        last_usage_bytes_ = current_usage_bytes;
        has_last_usage_ = true;
        if (pending_reclaim_bytes_ > current_usage_bytes) pending_reclaim_bytes_ = current_usage_bytes;
        return current_usage_bytes - pending_reclaim_bytes_;
    }

    mutable std::mutex mu_;
    WddmHysteresisConfig cfg_;
    uint64_t last_usage_bytes_ = 0;
    uint64_t pending_reclaim_bytes_ = 0;
    bool has_last_usage_ = false;
    WddmHysteresisState state_ = WddmHysteresisState::Normal;
};

// --- Windows 11 SeLockMemoryPrivilege Large-Page Advisor & Allocator ---

/// Round `bytes` up to a multiple of `granularity` (returns 0 on overflow).
inline std::size_t align_up_large_page(std::size_t bytes, std::size_t granularity) noexcept {
    if (granularity == 0) return bytes;
    const std::size_t rem = bytes % granularity;
    if (rem == 0) return bytes;
    const std::size_t add = granularity - rem;
    if (bytes > std::numeric_limits<std::size_t>::max() - add) return 0;
    return bytes + add;
}

enum class Win32LargePageDecision {
    DisabledByEnv = 0,
    InvalidSize,
    FallbackPrivilegeUnavailable,
    FallbackGranularityUnavailable,
    FallbackOverflow,
    UseLargePages,
};

inline const char* win32_large_page_decision_name(Win32LargePageDecision d) noexcept {
    switch (d) {
        case Win32LargePageDecision::DisabledByEnv:                  return "disabled_by_env";
        case Win32LargePageDecision::InvalidSize:                    return "invalid_size";
        case Win32LargePageDecision::FallbackPrivilegeUnavailable:   return "fallback_privilege_unavailable";
        case Win32LargePageDecision::FallbackGranularityUnavailable: return "fallback_granularity_unavailable";
        case Win32LargePageDecision::FallbackOverflow:               return "fallback_overflow";
        case Win32LargePageDecision::UseLargePages:                  return "use_large_pages";
        default:                                                     return "unknown";
    }
}

struct Win32LargePageAdvice {
    Win32LargePageDecision decision = Win32LargePageDecision::DisabledByEnv;
    bool use_large_pages = false;
    std::size_t requested_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::size_t large_page_min_bytes = 0;
};

/// Pure policy advisor for `SeLockMemoryPrivilege` 2 MiB large-page allocation (delegates to `strata::common::advise_win32_large_pages`).
inline Win32LargePageAdvice advise_win32_large_pages(std::size_t bytes,
                                                     bool se_lock_memory_privilege_enabled,
                                                     std::size_t large_page_min_bytes,
                                                     bool enabled = os_tune_env_enabled()) noexcept {
    Win32LargePageAdvice adv;
    adv.requested_bytes = bytes;
    adv.aligned_bytes = bytes;
    adv.large_page_min_bytes = large_page_min_bytes;

    if (!enabled) { adv.decision = Win32LargePageDecision::DisabledByEnv; return adv; }
    if (bytes == 0) { adv.decision = Win32LargePageDecision::InvalidSize; return adv; }
    if (!se_lock_memory_privilege_enabled) {
        adv.decision = Win32LargePageDecision::FallbackPrivilegeUnavailable;
        return adv;
    }
    if (large_page_min_bytes == 0) {
        adv.decision = Win32LargePageDecision::FallbackGranularityUnavailable;
        return adv;
    }
    const std::size_t aligned = align_up_large_page(bytes, large_page_min_bytes);
    if (aligned == 0) { adv.decision = Win32LargePageDecision::FallbackOverflow; return adv; }

    const strata::common::Win32LargePagePlan common_plan =
        strata::common::advise_win32_large_pages(static_cast<uint64_t>(bytes), true, 1ULL);

    adv.decision = Win32LargePageDecision::UseLargePages;
    adv.use_large_pages = common_plan.use_large_pages;
    adv.aligned_bytes = (large_page_min_bytes == strata::common::kWin32LargePageBytes)
                            ? static_cast<std::size_t>(common_plan.aligned_bytes)
                            : aligned;
    return adv;
}

struct LargePageAllocResult {
    void* ptr = nullptr;
    std::size_t allocated_bytes = 0;
    bool used_large_pages = false;
    Win32LargePageAdvice advice;
};

#if defined(_WIN32)
inline bool try_enable_lock_memory_privilege() noexcept {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
    LUID luid{};
    bool ok = false;
    if (LookupPrivilegeValueW(nullptr, SE_LOCK_MEMORY_NAME, &luid)) {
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

inline LargePageAllocResult alloc_win32_cold_expert_arena(
    std::size_t bytes,
    bool enabled = os_tune_env_enabled()) noexcept {
    LargePageAllocResult res;
    if (bytes == 0) {
        res.advice.decision = Win32LargePageDecision::InvalidSize;
        return res;
    }
    static const bool priv_ok = try_enable_lock_memory_privilege();
    const std::size_t lp_min = static_cast<std::size_t>(GetLargePageMinimum());
    res.advice = advise_win32_large_pages(bytes, priv_ok, lp_min, enabled);
    if (res.advice.use_large_pages) {
        if (void* p = VirtualAlloc(nullptr, res.advice.aligned_bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)) {
            res.ptr = p;
            res.allocated_bytes = res.advice.aligned_bytes;
            res.used_large_pages = true;
            return res;
        }
    }
    if (void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)) {
        res.ptr = p;
        res.allocated_bytes = bytes;
    }
    return res;
}

inline void free_win32_cold_expert_arena(void* ptr) noexcept {
    if (ptr != nullptr) VirtualFree(ptr, 0, MEM_RELEASE);
}
#else
inline bool try_enable_lock_memory_privilege() noexcept { return false; }

inline LargePageAllocResult alloc_win32_cold_expert_arena(
    std::size_t bytes,
    bool enabled = os_tune_env_enabled()) noexcept {
    LargePageAllocResult res;
    res.advice = advise_win32_large_pages(bytes, false, 0, enabled);
    if (bytes == 0) return res;
    if (void* p = std::malloc(bytes)) {
        res.ptr = p;
        res.allocated_bytes = bytes;
    }
    return res;
}

inline void free_win32_cold_expert_arena(void* ptr) noexcept { std::free(ptr); }
#endif

}  // namespace strata::platform::minicpm5_os_tune

#endif  // STRATA_PLATFORM_MINICPM5_OS_TUNE_HPP
