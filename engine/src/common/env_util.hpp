#pragma once
// ============================================================================
// Strata Engine Shared Host Env-Var Parsing & Atomic Caching Helpers (SSOT)
//
// Pure C++17/20 header (no GPU headers). Delegates uncached parsing to
// strata/platform/host_helpers.hpp semantics and provides bug-free atomic
// cached wrappers (avoiding sentinel mismatch bugs such as -1 vs INT_MIN).
//
// DO NOT copy-paste env_eq1 / pf_env_*_cached into individual .cu/.cpp files;
// #include this header and delegate here (see docs/MODEL_DEDUP_ARCHITECTURE.md).
// ============================================================================

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace strata::src_common {

inline bool env_eq1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_starts1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

inline bool env_present_cached(std::atomic<int>& cache, const char* name) noexcept {
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    v = (e != nullptr && e[0] != '\0') ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

inline bool env_flag_cached(std::atomic<int>& cache, const char* name, bool default_val) noexcept {
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') {
        v = default_val ? 1 : 0;
    } else if (e[0] == '0' && e[1] == '\0') {
        v = 0;
    } else if (e[0] == '1' && e[1] == '\0') {
        v = 1;
    } else {
        v = (std::strtol(e, nullptr, 10) != 0) ? 1 : 0;
    }
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

struct CachedEnvInt {
    std::atomic<bool> ready{false};
    std::atomic<int> value{0};

    int get(const char* name, int default_val) noexcept {
        if (ready.load(std::memory_order_acquire)) {
            return value.load(std::memory_order_relaxed);
        }
        const char* e = std::getenv(name);
        int parsed = default_val;
        if (e != nullptr && e[0] != '\0') {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && *end == '\0') {
                parsed = static_cast<int>(v);
            }
        }
        value.store(parsed, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return parsed;
    }
};

}  // namespace strata::src_common
