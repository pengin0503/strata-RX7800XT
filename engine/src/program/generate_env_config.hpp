// src/program/generate_env_config.hpp - Centralized cached/inline std::getenv helpers for generate.cpp.
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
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
    return v != nullptr && v[0] == '1';
}

}  // namespace detail

// ---- Process-immutable STRATA_* environment settings (cached on first read) ----

#define STRATA_ENV_RAW(fn, var)                                                   \
    inline const char* fn() {                                                     \
        static const std::optional<std::string> v = detail::copy_env(var);        \
        return v ? v->c_str() : nullptr;                                          \
    }

#define STRATA_ENV_SET(fn, var)                                                   \
    inline bool fn() {                                                            \
        static const bool v = std::getenv(var) != nullptr;                        \
        return v;                                                                 \
    }

#define STRATA_ENV_EQ1(fn, var)                                                   \
    inline bool fn() {                                                            \
        static const bool v = detail::is_eq1(var);                                \
        return v;                                                                 \
    }

STRATA_ENV_RAW(trace_raw, "STRATA_TRACE")
inline bool trace_on() { return trace_raw() != nullptr; }

STRATA_ENV_SET(spill_off, "STRATA_SPILL_OFF")

/// Parsed STRATA_RESIDENT_HEADROOM_GIB when set to a finite value >= 0.0; std::nullopt otherwise.
inline std::optional<double> resident_headroom_gib() {
    static const std::optional<double> v = []() -> std::optional<double> {
        const char* s = std::getenv("STRATA_RESIDENT_HEADROOM_GIB");
        if (s == nullptr) return std::nullopt;
        char* end = nullptr;
        const double gib = std::strtod(s, &end);
        return (end != s && std::isfinite(gib) && gib >= 0.0) ? std::optional<double>(gib) : std::nullopt;
    }();
    return v;
}

STRATA_ENV_RAW(stage_trim_raw, "STRATA_STAGE_TRIM")
inline bool stage_trim_off() {
    static const bool v = [] {
        const char* s = stage_trim_raw();
        return s != nullptr && std::strcmp(s, "0") == 0;
    }();
    return v;
}
inline bool stage_trim_on() {
    static const bool v = [] {
        const char* s = stage_trim_raw();
        return s != nullptr && s[0] != '\0' && std::strcmp(s, "0") != 0;
    }();
    return v;
}

STRATA_ENV_EQ1(arena_mmap_on, "STRATA_ARENA_MMAP")

inline int primary_device() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_PRIMARY_DEVICE");
        const int n = s != nullptr ? std::atoi(s) : 0;
        return n > 0 ? n : 0;
    }();
    return v;
}

STRATA_ENV_RAW(resident_pin_raw, "STRATA_RESIDENT_PIN")
STRATA_ENV_RAW(io_stats_raw, "STRATA_IO_STATS")
inline bool io_stats_on() {
    static const bool v = [] {
        const char* s = io_stats_raw();
        return s != nullptr && std::atoi(s) != 0;
    }();
    return v;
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
