// Native generate/serve command line and RAM policy share the same exact numeric grammar.
#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

namespace strata::program::generate_numeric {

inline const char* skip_space(const char* s) {
    return s + std::strspn(s, " \t\r\n\f\v");
}

// Keep decimal integer syntax (including a leading '+') and floating-point
// exponents, but never accept trailing text, overflow or a missing value as 0.
template<class T>
std::optional<T> number(const char* s) {
    if (!s) return std::nullopt;
    s = skip_space(s);
    if (!*s) return std::nullopt;
    static_assert(!std::is_same_v<T, bool>, "number<bool> is not supported");
    if constexpr (std::is_integral_v<T>) {
        if (*s == '+') {
            ++s;
            if (*s == '-') return std::nullopt;
        }
        T value{};
        const auto parsed = std::from_chars(s, s + std::strlen(s), value);
        if (parsed.ec != std::errc{} || *skip_space(parsed.ptr)) return std::nullopt;
        return value;
    } else {
        char* end = nullptr;
        errno = 0;
        const double value = std::strtod(s, &end);
        if (end == s || *skip_space(end) || (value == 0.0 && errno == ERANGE) || !std::isfinite(value) ||
            std::abs(value) > (std::numeric_limits<T>::max)()) return std::nullopt;
        const auto narrowed = static_cast<T>(value);
        if (value != 0 && narrowed == 0) return std::nullopt;
        return narrowed;
    }
}

// Preserve legacy signed Philox seeds while accepting all 64 unsigned bits.
inline std::optional<uint64_t> seed(const char* s) {
    if (s && *skip_space(s) == '-') {
        if (const auto v = number<int64_t>(s)) return static_cast<uint64_t>(*v);
        return std::nullopt;
    }
    return number<uint64_t>(s);
}

// A malformed serving field fails only this request, not the whole process.
// Retain direct strtof rounding for serving, distinct from the CLI's atof cast.
inline std::optional<float> request_float(const char* s) {
    if (!s) return std::nullopt;
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(s, &end);
    // A positive temperature underflowing to zero silently switches to greedy.
    // Keep representable subnormals, for which strtof may also set ERANGE.
    if (end == s || *end || !std::isfinite(v) || (v == 0.0f && errno == ERANGE)) return std::nullopt;
    return v;
}

inline constexpr double bytes_per_gib = 1073741824.0;
inline std::optional<double> gib(const char* s) {
    const auto v = number<double>(s);
    // A nonzero budget may not truncate to zero (a special mode selector),
    // or overflow uint64_t on conversion to bytes.
    if (!v || *v < 0 || *v >= 17179869184.0 || (*v > 0 && *v * bytes_per_gib < 1)) return std::nullopt;
    return v;
}

template<class T>
T required(const char* flag, std::optional<T> value) {
    if (value) return *value;
    std::fprintf(stderr, "strata generate: %s needs a valid in-range %s\n", flag,
                 std::is_integral_v<T> ? "integer" : "finite number");
    std::exit(2);
}

}  // namespace strata::program::generate_numeric
