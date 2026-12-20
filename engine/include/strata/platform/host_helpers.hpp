#pragma once

// Canonical host-side platform helpers shared across Strata engine families.
// Pure C++17/20, zero GPU dependencies, no static-cached getenv, no raw string-to-int shortcuts.

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdlib.h>
#include <string_view>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::platform {

namespace detail {

inline bool ascii_ieq(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        const auto fa = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca | 0x20u) : ca;
        const auto fb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb | 0x20u) : cb;
        if (fa != fb) return false;
    }
    return true;
}

}  // namespace detail

/// Strictly parse an integer environment variable using base-10 strtoll with full-string and
/// int range validation. Returns `fallback` if unset, empty, malformed, or out of `int` range.
inline int parse_env_int(const char* name, int fallback) noexcept {
    if (name == nullptr || name[0] == '\0') return fallback;
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;

    const char first = raw[0];
    if (!(first == '-' || first == '+' || (first >= '0' && first <= '9'))) return fallback;

    const int saved_errno = errno;
    errno = 0;
    char* endp = nullptr;
    const long long val = std::strtoll(raw, &endp, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (parse_errno != 0 || endp == raw || *endp != '\0') return fallback;
    if (val < static_cast<long long>(std::numeric_limits<int>::min()) ||
        val > static_cast<long long>(std::numeric_limits<int>::max())) {
        return fallback;
    }
    return static_cast<int>(val);
}

/// Presence-based environment flag check. Returns `default_val` when `name` is unset; returns
/// `true` when `name` is defined in the environment (even if empty).
inline bool env_flag(const char* name, bool default_val = false) noexcept {
    if (name == nullptr || name[0] == '\0') return default_val;
    return std::getenv(name) != nullptr ? true : default_val;
}

/// Boolean environment variable check. Returns `default_val` when unset or empty.
/// Recognizes "0", "false", "off", "no" (case-insensitive) as false; all other non-empty
/// values (e.g. "1", "true", "on", "yes") evaluate to true.
inline bool env_bool(const char* name, bool default_val = false) noexcept {
    if (name == nullptr || name[0] == '\0') return default_val;
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;

    const std::string_view sv(raw);
    if (sv == "0" || detail::ascii_ieq(sv, "false") ||
        detail::ascii_ieq(sv, "off") || detail::ascii_ieq(sv, "no")) {
        return false;
    }
    return true;
}

/// Cross-platform environment variable setter. When `overwrite` is false, preserves any
/// existing binding for `k`.
inline void setenv_opt(const char* k, const char* v, bool overwrite = false) noexcept {
    if (k == nullptr || k[0] == '\0' || v == nullptr) return;
    const int saved_errno = errno;
#if defined(_WIN32)
    if (overwrite || std::getenv(k) == nullptr) {
        (void) _putenv_s(k, v);
    }
#else
    (void) ::setenv(k, v, overwrite ? 1 : 0);
#endif
    errno = saved_errno;
}

/// Available host physical RAM in bytes (0 when unavailable on the current platform).
/// Linux reads `MemAvailable:` from `/proc/meminfo`; Windows queries `GlobalMemoryStatusEx`.
inline std::size_t host_avail_ram_bytes() noexcept {
#if defined(__linux__)
    const int saved_errno = errno;
    std::size_t result = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "rb")) {
        char line[256];
        bool at_line_start = true;
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            const std::size_t len = std::strlen(line);
            const bool has_nl = (len > 0 && line[len - 1] == '\n');
            if (at_line_start && std::strncmp(line, "MemAvailable:", 13) == 0) {
                const char* p = line + 13;
                while (*p == ' ' || *p == '\t') ++p;
                if (*p >= '0' && *p <= '9') {
                    errno = 0;
                    char* endp = nullptr;
                    const unsigned long long v = std::strtoull(p, &endp, 10);
                    const int parse_errno = errno;
                    if (parse_errno == 0 && endp != p &&
                        v <= (std::numeric_limits<std::size_t>::max() >> 10)) {
                        while (*endp == ' ' || *endp == '\t') ++endp;
                        if (std::strncmp(endp, "kB", 2) == 0 &&
                            (endp[2] == '\0' || endp[2] == '\n' || endp[2] == '\r' ||
                             endp[2] == ' ' || endp[2] == '\t')) {
                            result = static_cast<std::size_t>(v) << 10;
                        }
                    }
                }
                break;
            }
            at_line_start = has_nl;
        }
        std::fclose(f);
    }
    errno = saved_errno;
    return result;
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) != 0) {
        constexpr auto kMaxSz =
            static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
        return static_cast<std::size_t>(st.ullAvailPhys > kMaxSz ? kMaxSz : st.ullAvailPhys);
    }
    return 0;
#else
    return 0;
#endif
}

inline constexpr std::uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
inline constexpr std::uint64_t kFnv1a64Prime = 1099511628211ULL;

/// 64-bit FNV-1a hash over `[data, data + len)`. Safe for `data == nullptr` when `len == 0`.
inline std::uint64_t fnv1a_64(const void* data, std::size_t len,
                              std::uint64_t seed = kFnv1a64OffsetBasis) noexcept {
    std::uint64_t h = seed;
    if (data == nullptr || len == 0) return h;
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(bytes[i]);
        h *= kFnv1a64Prime;
    }
    return h;
}

}  // namespace strata::platform
