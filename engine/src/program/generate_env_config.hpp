// src/program/generate_env_config.hpp - Centralized dynamic std::getenv and safe numeric parsing helpers for generate.cpp.
#pragma once

#include "generate_numeric.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace strata::program::env_cfg {

namespace detail {

/// Snapshots a process environment variable into an owned std::string so the
/// cached pointer remains valid across later setenv()/unsetenv()/_putenv_s()
/// mutations in generate.cpp.
inline std::optional<std::string> copy_env(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr ? std::optional<std::string>(v) : std::nullopt;
}

inline bool is_eq1(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace detail

// ---- Safe numeric prefix parsers (replacing raw atoi/atol/atoll/atof without UB) ----

inline int parse_int(const char* s, int def = 0) noexcept {
    if (s == nullptr || s[0] == '\0') return def;
    const int saved_errno = errno;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    const int err = errno;
    errno = saved_errno;
    if (end == s) return def;
    if (v > (std::numeric_limits<int>::max)()) return (std::numeric_limits<int>::max)();
    if (v < (std::numeric_limits<int>::min)()) return (std::numeric_limits<int>::min)();
    if (err == ERANGE) return v < 0 ? (std::numeric_limits<int>::min)() : (std::numeric_limits<int>::max)();
    return static_cast<int>(v);
}

inline int64_t parse_i64(const char* s, int64_t def = 0) noexcept {
    if (s == nullptr || s[0] == '\0') return def;
    const int saved_errno = errno;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    const int err = errno;
    errno = saved_errno;
    if (end == s) return def;
    if (err == ERANGE) return v < 0 ? (std::numeric_limits<int64_t>::min)() : (std::numeric_limits<int64_t>::max)();
    return static_cast<int64_t>(v);
}

inline double parse_double(const char* s, double def = 0.0) noexcept {
    if (s == nullptr || s[0] == '\0') return def;
    const int saved_errno = errno;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    errno = saved_errno;
    if (end == s || !std::isfinite(v)) return def;
    return v;
}

// ---- Dynamic STRATA_* environment helpers (evaluated freshly per call; zero static caching) ----

inline bool env_is_set(const char* k) noexcept { return std::getenv(k) != nullptr; }
inline bool env_eq1(const char* k) noexcept { return detail::is_eq1(k); }
inline bool env_set_ne0(const char* k) noexcept { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' && v[0] != '0'; }
inline bool env_set_nonempty_ne0(const char* k) noexcept { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' && v[0] != '0'; }
inline bool env_default_on(const char* k) noexcept { const char* v = std::getenv(k); return v == nullptr || v[0] != '0'; }
inline bool env_flag_nonzero(const char* k) noexcept { const char* v = std::getenv(k); return v != nullptr && parse_int(v, 0) != 0; }
inline bool env_flag_default_on(const char* k) noexcept { const char* v = std::getenv(k); return v == nullptr || parse_int(v, 1) != 0; }
inline int env_int(const char* k, int def) noexcept { const char* v = std::getenv(k); return v != nullptr ? parse_int(v, def) : def; }
inline int64_t env_i64(const char* k, int64_t def) noexcept { const char* v = std::getenv(k); return v != nullptr ? parse_i64(v, def) : def; }
inline double env_double(const char* k, double def) noexcept { const char* v = std::getenv(k); return v != nullptr ? parse_double(v, def) : def; }

// ---- Dynamic STRATA_* environment settings (evaluated freshly per call) ----

#define STRATA_ENV_RAW(fn, var)                                                   \
    inline const char* fn() {                                                     \
        return std::getenv(var);                                                  \
    }

#define STRATA_ENV_SET(fn, var)                                                   \
    inline bool fn() {                                                            \
        return std::getenv(var) != nullptr;                                       \
    }

#define STRATA_ENV_EQ1(fn, var)                                                   \
    inline bool fn() {                                                            \
        return detail::is_eq1(var);                                               \
    }

STRATA_ENV_RAW(trace_raw, "STRATA_TRACE")
inline bool trace_on() { return trace_raw() != nullptr; }

STRATA_ENV_SET(spill_off, "STRATA_SPILL_OFF")

/// Zero is an explicit override. Invalid values must not erase the automatic safety reserve.
inline std::optional<double> resident_headroom_gib() {
    return generate_numeric::gib(std::getenv("STRATA_RESIDENT_HEADROOM_GIB"));
}

inline std::optional<uint64_t> resident_headroom_bytes() {
    if (const auto gib = resident_headroom_gib())
        return static_cast<uint64_t>(*gib * generate_numeric::bytes_per_gib);
    return std::nullopt;
}

/// Converts a non-negative finite GiB value to bytes, saturating before uint64_t overflow.
inline uint64_t gib_to_bytes_clamped(double gib) {
    if (!std::isfinite(gib) || gib <= 0.0) return 0ull;
    constexpr double kMaxGib = 17179869183.0;   // < UINT64_MAX / 1073741824
    return gib >= kMaxGib ? (std::numeric_limits<uint64_t>::max)() : static_cast<uint64_t>(gib * 1073741824.0);
}

STRATA_ENV_RAW(stage_trim_raw, "STRATA_STAGE_TRIM")
inline bool stage_trim_off() {
    const char* s = stage_trim_raw();
    return s != nullptr && std::strcmp(s, "0") == 0;
}
inline bool stage_trim_on() {
    const char* s = stage_trim_raw();
    return s != nullptr && s[0] != '\0' && std::strcmp(s, "0") != 0;
}

STRATA_ENV_EQ1(arena_mmap_on, "STRATA_ARENA_MMAP")

inline int primary_device() {
    const char* s = std::getenv("STRATA_PRIMARY_DEVICE");
    const int n = parse_int(s, 0);
    return n > 0 ? n : 0;
}

STRATA_ENV_RAW(resident_pin_raw, "STRATA_RESIDENT_PIN")
STRATA_ENV_RAW(io_stats_raw, "STRATA_IO_STATS")
inline bool io_stats_on() {
    const char* s = io_stats_raw();
    return s != nullptr && parse_int(s, 0) != 0;
}

STRATA_ENV_SET(park_trace_on, "STRATA_PARK_TRACE")
STRATA_ENV_RAW(kfd_quiet_raw, "STRATA_KFD_QUIET")
STRATA_ENV_RAW(gfx1151_defaults_raw, "STRATA_GFX1151_DEFAULTS")
STRATA_ENV_RAW(prefill_borrow_raw, "STRATA_PREFILL_BORROW")
STRATA_ENV_RAW(split_cover_b_raw, "STRATA_SPLIT_COVER_B")
STRATA_ENV_RAW(prefill_lend_pct_raw, "STRATA_PREFILL_LEND_PCT")
STRATA_ENV_RAW(prefill_equal_raw, "STRATA_PREFILL_EQUAL")
STRATA_ENV_RAW(pipe_adapt_every_raw, "STRATA_PIPE_ADAPT_EVERY")
STRATA_ENV_RAW(adapt_mid_raw, "STRATA_ADAPT_MID")
STRATA_ENV_RAW(logpos_raw, "STRATA_LOGPOS")
inline bool logpos_on() { return logpos_raw() != nullptr; }

STRATA_ENV_SET(adapt_checkres_on, "STRATA_ADAPT_CHECKRES")
STRATA_ENV_EQ1(spec_cost_on, "STRATA_SPEC_COST")
STRATA_ENV_RAW(adapt_fetch_min_raw, "STRATA_ADAPT_FETCH_MIN")
STRATA_ENV_RAW(adapt_fetch_margin_raw, "STRATA_ADAPT_FETCH_MARGIN")
STRATA_ENV_SET(adapt_fetch_verify_on, "STRATA_ADAPT_FETCH_VERIFY")
STRATA_ENV_SET(cold_overlap_on, "STRATA_COLD_OVERLAP")
STRATA_ENV_SET(head_host_off, "STRATA_HEAD_HOST_OFF")
STRATA_ENV_RAW(kv_disk_dir_raw, "STRATA_KV_DISK_DIR")
STRATA_ENV_EQ1(kv_fp8_on, "STRATA_KV_FP8")
STRATA_ENV_EQ1(hc_q8_env_on, "STRATA_HC_Q8")

/// Per-turn / per-request snapshot of dynamic STRATA_* flags consulted inside
/// tight decode, adaptation, refill, and slot loops. Always refreshed via
/// `capture()` (never `static const`), eliminating per-token `std::getenv`
/// overhead while preserving dynamic environment visibility across requests.
struct DecodeEnvSnapshot {
    bool adapt_nowait = false;
    int adapt_lag = 1;
    bool adapt_evict_sync = true;
    bool trace_adapt = false;
    bool refill_blocking = false;
    bool logpos_on = false;
    bool mixed_split_timing = false;
    bool hip_adapt_kernel_copy = false;
    bool pipe_byield_nodrain = false;
    bool admit_merge_first = false;
    bool park_async = false;
    bool slot_ckpt_move = false;
    bool slot_copy_batchsync = false;
    bool pin_blobs = false;

    static DecodeEnvSnapshot capture() noexcept {
        DecodeEnvSnapshot s;
        s.adapt_nowait = env_eq1("STRATA_ADAPT_NOWAIT");
        const int lag = env_int("STRATA_ADAPT_LAG", 1);
        s.adapt_lag = lag > 1 ? lag : 1;
        s.adapt_evict_sync = env_flag_default_on("STRATA_ADAPT_EVICT_SYNC");
        s.trace_adapt = env_is_set("STRATA_TRACE_ADAPT");
        s.refill_blocking = env_is_set("STRATA_REFILL_BLOCKING");
        s.logpos_on = strata::program::env_cfg::logpos_on();
        s.mixed_split_timing = env_is_set("STRATA_SPLIT_TIMING");
        s.hip_adapt_kernel_copy = env_eq1("STRATA_HIP_ADAPT_KERNEL_COPY");
        s.pipe_byield_nodrain = env_set_ne0("STRATA_PIPE_BYIELD_NODRAIN");
        s.admit_merge_first = env_set_ne0("STRATA_ADMIT_MERGE_FIRST");
        s.park_async = env_eq1("STRATA_PARK_ASYNC");
        s.slot_ckpt_move = env_set_ne0("STRATA_SLOT_CKPT_MOVE");
        s.slot_copy_batchsync = env_set_ne0("STRATA_SLOT_COPY_BATCHSYNC");
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
        s.pin_blobs = env_eq1("STRATA_ARENA_MMAP");
#else
        s.pin_blobs = false;
#endif
        return s;
    }
};

#undef STRATA_ENV_RAW
#undef STRATA_ENV_SET
#undef STRATA_ENV_EQ1

}  // namespace strata::program::env_cfg
