#pragma once
// engine/include/strata/core/strata_opt_common.hpp
//
// PR #19 Wave 2 Lane W2-06: Shared RX 7800 XT (gfx1101) Optimization Primitives.
// Consolidates opt-in env-var parsing, Fixed-Baseline KLD gate constants/tiers,
// RX 7800 XT hardware caps, and IQ2 GGUF guard predicates across core planners.
//
// Portable C++17 header-only (Windows 11 MSVC/Clang-CL + Linux GCC).

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::core {

namespace opt {

// RX 7800 XT (gfx1101) hardware invariants & Fixed-Baseline KLD gate caps.
// Nested in strata::core::opt so kRx7800XtSafeHipCapMiB never collides with
// existing unguarded definitions in other PR #18 headers (e.g. mixed_cold_quant_planner.hpp).
inline constexpr double kKldGoldMax = 0.001;
inline constexpr double kKldSilverMax = 0.005;
inline constexpr double kRx7800XtSafeHipCapMiB = 14848.0;
inline constexpr std::uint64_t kRdna3MallBytes = 64ULL << 20;  // 64 MiB Infinity Cache (MALL)

namespace detail {

inline const char* read_env_cstr(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void) name;
    return nullptr;
#else
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* val = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return val;
#endif
}

}  // namespace detail

// Strict opt-in flag parser: ONLY exact "1" enables; unset, "", "0", or any other value -> false.
inline bool env_flag_enabled(const char* name) noexcept {
    const char* v = detail::read_env_cstr(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Parse finite double from env var; returns fallback when unset, empty, malformed, or non-finite.
inline double env_double(const char* name, double fallback) noexcept {
    const char* v = detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(v, &end);
    if (errno != 0 || end == v || *end != '\0' || !std::isfinite(parsed)) {
        return fallback;
    }
    return parsed;
}

// Parse base-10 int from env var; returns fallback when unset, empty, malformed, or out of range.
inline int env_int(const char* name, int fallback) noexcept {
    const char* v = detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' ||
        parsed < static_cast<long long>((std::numeric_limits<int>::min)()) ||
        parsed > static_cast<long long>((std::numeric_limits<int>::max)())) {
        return fallback;
    }
    return static_cast<int>(parsed);
}

// GGUF ggml_type IDs for IQ2 variants (16=IQ2_XXS, 17=IQ2_XS, 22=IQ2_S; forbidden under KLD policy).
inline constexpr bool is_iq2_gguf_type(std::int32_t ggml_type) noexcept {
    return ggml_type == 16 || ggml_type == 17 || ggml_type == 22;
}

}  // namespace opt

using opt::env_double;
using opt::env_flag_enabled;
using opt::env_int;
using opt::is_iq2_gguf_type;
using opt::kKldGoldMax;
using opt::kKldSilverMax;
using opt::kRdna3MallBytes;

#ifndef STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED
#define STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

inline constexpr double kFixedBaselineKldGoldCap = kKldGoldMax;
inline constexpr double kFixedBaselineKldSilverCap = kKldSilverMax;

enum class FixedBaselineKldTier : std::uint8_t {
    GoldAutoAccept = 0,
    SilverAcceptable = 1,
    Reject = 2,
};

inline const char* fixed_baseline_kld_tier_name(FixedBaselineKldTier tier) noexcept {
    switch (tier) {
        case FixedBaselineKldTier::GoldAutoAccept:
            return "GoldAutoAccept";
        case FixedBaselineKldTier::SilverAcceptable:
            return "SilverAcceptable";
        case FixedBaselineKldTier::Reject:
            return "Reject";
    }
    return "Reject";
}

inline FixedBaselineKldTier classify_fixed_baseline_kld(double delta_kld) noexcept {
    if (!std::isfinite(delta_kld)) {
        return FixedBaselineKldTier::Reject;
    }
    const double clamped = (delta_kld < 0.0) ? 0.0 : delta_kld;
    if (clamped <= kFixedBaselineKldGoldCap) {
        return FixedBaselineKldTier::GoldAutoAccept;
    }
    if (clamped <= kFixedBaselineKldSilverCap) {
        return FixedBaselineKldTier::SilverAcceptable;
    }
    return FixedBaselineKldTier::Reject;
}

#endif  // STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

}  // namespace strata::core
