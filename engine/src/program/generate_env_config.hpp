// src/program/generate_env_config.hpp - Centralized cached/inline std::getenv helpers for generate.cpp.
#pragma once

#include "generate_numeric.hpp"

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
    const int n = s != nullptr ? std::atoi(s) : 0;
    return n > 0 ? n : 0;
}

STRATA_ENV_RAW(resident_pin_raw, "STRATA_RESIDENT_PIN")
STRATA_ENV_RAW(io_stats_raw, "STRATA_IO_STATS")
inline bool io_stats_on() {
    const char* s = io_stats_raw();
    return s != nullptr && std::atoi(s) != 0;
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

#undef STRATA_ENV_RAW
#undef STRATA_ENV_SET
#undef STRATA_ENV_EQ1

}  // namespace strata::program::env_cfg
