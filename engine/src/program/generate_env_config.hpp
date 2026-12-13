// src/program/generate_env_config.hpp - Centralized cached/inline std::getenv helpers for generate.cpp.
#pragma once

#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

namespace strata::program::env_cfg {

namespace detail {

/// Snapshots a process environment variable into an owned std::string so the
/// cached pointer remains valid across later setenv()/unsetenv()/_putenv_s()
/// mutations in generate.cpp (POSIX/C++ allow getenv() pointers to be
/// invalidated by environment modifications).
inline std::optional<std::string> copy_env(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr ? std::optional<std::string>(v) : std::nullopt;
}

}  // namespace detail

/// Raw process environment lookup (uncached).
inline const char* raw(const char* key) {
    return std::getenv(key);
}

/// True when `key` is present in the environment (even if empty).
inline bool is_set(const char* key) {
    return std::getenv(key) != nullptr;
}

/// True when `key` is present and starts with `'1'`.
inline bool is_eq1(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] == '1';
}

/// True when `key` is present and equals `"0"`.
inline bool is_eq0(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && std::strcmp(v, "0") == 0;
}

/// True when `key` is present and parses to a non-zero integer via `std::atoi`.
inline bool is_nonzero_int(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && std::atoi(v) != 0;
}

// ---- Process-immutable STRATA_* environment settings (cached on first read) ----

inline const char* trace_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_TRACE");
    return v ? v->c_str() : nullptr;
}

inline bool trace_on() {
    return trace_raw() != nullptr;
}

inline bool spill_off() {
    static const bool v = std::getenv("STRATA_SPILL_OFF") != nullptr;
    return v;
}

/// Parsed STRATA_RESIDENT_HEADROOM_GIB when set and >= 0.0; std::nullopt otherwise.
inline std::optional<double> resident_headroom_gib() {
    static const std::optional<double> v = []() -> std::optional<double> {
        const char* s = std::getenv("STRATA_RESIDENT_HEADROOM_GIB");
        if (s == nullptr) return std::nullopt;
        const double gib = std::atof(s);
        return gib >= 0.0 ? std::optional<double>(gib) : std::nullopt;
    }();
    return v;
}

inline const char* stage_trim_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_STAGE_TRIM");
    return v ? v->c_str() : nullptr;
}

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

inline bool arena_mmap_on() {
    static const bool v = is_eq1("STRATA_ARENA_MMAP");
    return v;
}

inline int primary_device() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_PRIMARY_DEVICE");
        const int n = s != nullptr ? std::atoi(s) : 0;
        return n > 0 ? n : 0;
    }();
    return v;
}

inline const char* resident_pin_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_RESIDENT_PIN");
    return v ? v->c_str() : nullptr;
}

inline const char* io_stats_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_IO_STATS");
    return v ? v->c_str() : nullptr;
}

inline bool io_stats_on() {
    static const bool v = [] {
        const char* s = io_stats_raw();
        return s != nullptr && std::atoi(s) != 0;
    }();
    return v;
}

inline bool park_trace_on() {
    static const bool v = std::getenv("STRATA_PARK_TRACE") != nullptr;
    return v;
}

inline const char* kfd_quiet_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_KFD_QUIET");
    return v ? v->c_str() : nullptr;
}

inline const char* gfx1151_defaults_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_GFX1151_DEFAULTS");
    return v ? v->c_str() : nullptr;
}

inline const char* prefill_borrow_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_PREFILL_BORROW");
    return v ? v->c_str() : nullptr;
}

inline const char* split_cover_b_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_SPLIT_COVER_B");
    return v ? v->c_str() : nullptr;
}

inline const char* prefill_lend_pct_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_PREFILL_LEND_PCT");
    return v ? v->c_str() : nullptr;
}

inline const char* prefill_equal_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_PREFILL_EQUAL");
    return v ? v->c_str() : nullptr;
}

inline const char* pipe_adapt_every_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_PIPE_ADAPT_EVERY");
    return v ? v->c_str() : nullptr;
}

inline const char* adapt_mid_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_ADAPT_MID");
    return v ? v->c_str() : nullptr;
}

inline const char* logpos_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_LOGPOS");
    return v ? v->c_str() : nullptr;
}

inline bool logpos_on() {
    return logpos_raw() != nullptr;
}

inline bool adapt_checkres_on() {
    static const bool v = std::getenv("STRATA_ADAPT_CHECKRES") != nullptr;
    return v;
}

inline bool spec_cost_on() {
    static const bool v = is_eq1("STRATA_SPEC_COST");
    return v;
}

inline const char* adapt_fetch_min_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_ADAPT_FETCH_MIN");
    return v ? v->c_str() : nullptr;
}

inline const char* adapt_fetch_margin_raw() {
    static const std::optional<std::string> v = detail::copy_env("STRATA_ADAPT_FETCH_MARGIN");
    return v ? v->c_str() : nullptr;
}

inline bool adapt_fetch_verify_on() {
    static const bool v = std::getenv("STRATA_ADAPT_FETCH_VERIFY") != nullptr;
    return v;
}

inline bool cold_overlap_on() {
    static const bool v = std::getenv("STRATA_COLD_OVERLAP") != nullptr;
    return v;
}

inline bool head_host_off() {
    static const bool v = std::getenv("STRATA_HEAD_HOST_OFF") != nullptr;
    return v;
}

}  // namespace strata::program::env_cfg
