#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

// ============================================================================
// Strata SOTA Common Primitives (Header-Only Shared Foundation)
//
// Centralizes canonical env-toggle parsing, hardware-invariant guards,
// overflow-safe integer math, finite-float sanitization, and RX 7800 XT
// (gfx1101) / RTX 3060 (sm_86) / Zen 5 hardware constants to eliminate
// duplicated boilerplate across SOTA optimization modules.
//
// Hard Invariants:
//   - STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS, GDN Linear-Only.
//   - Dynamic runtime env reads on every call (NEVER static-const cached).
//   - All opt-in flags default OFF to preserve bit-exact baseline.
// ============================================================================

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "Strata invariant violated: STRATA_KV_FP8 must remain 0.");

#ifndef STRATA_HC_Q8
#define STRATA_HC_Q8 0
#endif
static_assert(STRATA_HC_Q8 == 0,
              "Strata invariant violated: STRATA_HC_Q8 must remain 0.");

namespace strata::core::sota_common {

// Canonical target hardware constants
inline constexpr std::uint64_t kRx7800XtVramBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kRx7800XtComputeUnits = 60u;
inline constexpr std::uint32_t kRx7800XtWaveSize = 32u;
inline constexpr std::uint64_t kRx7800XtMallBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kRx7800XtMallSafePinBytes = 52ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kRx7800XtLdsBytes = 64u * 1024u;

inline constexpr std::uint64_t kRtx3060VramBytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kRtx3060SmCount = 28u;
inline constexpr std::uint32_t kRtx3060WarpSize = 32u;
inline constexpr std::uint64_t kRtx3060L2Bytes = 3ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kRtx3060L2SafePinBytes = 2457ULL * 1024ULL;
inline constexpr std::uint32_t kRtx3060SmemBytes = 48u * 1024u;

inline constexpr std::uint32_t kZen5PhysicalCores = 8u;
inline constexpr std::uint32_t kZen5CacheLineBytes = 64u;
inline constexpr std::uint64_t kHostDdr5Bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kHostPinnedSafeCapBytes = 20ULL * 1024ULL * 1024ULL * 1024ULL;

// Case-insensitive ASCII equality helper
inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
    if (ca != cb) return false;
  }
  return true;
}

// Dynamic runtime env flag parser (default OFF; NEVER static-const cached).
// Caller contract: std::getenv is not synchronized against concurrent setenv/unsetenv.
// Accepts "1", "true", "on", "yes" (case-insensitive, trimmed).
inline bool env_flag_enabled(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  (void)name;
  return false;
#else
  if (!name || name[0] == '\0') return false;
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return false;
  std::string_view sv(raw);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  if (sv.empty()) return false;
  return sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on") || ascii_iequals(sv, "yes");
#endif
}

// Dynamic runtime env flag explicit-false detector (for fail-closed default-ON guards
// like STRATA_ZERO_SSD_PASS and STRATA_GDN_LINEAR_ONLY).
// Caller contract: std::getenv is not synchronized against concurrent setenv/unsetenv.
inline bool env_flag_explicitly_disabled(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  (void)name;
  return false;
#else
  if (!name || name[0] == '\0') return false;
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return false;
  std::string_view sv(raw);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  if (sv.empty()) return false;
  return sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off") || ascii_iequals(sv, "no");
#endif
}

// Returns true if any global Strata safety invariant is violated in the environment.
inline bool runtime_invariants_violated() noexcept {
  if (env_flag_enabled("STRATA_HC_Q8")) return true;
  if (env_flag_enabled("STRATA_KV_FP8")) return true;
  if (env_flag_enabled("STRATA_ALLOW_SSD_KV_SPILL")) return true;
  if (env_flag_explicitly_disabled("STRATA_ZERO_SSD_PASS")) return true;
  if (env_flag_explicitly_disabled("STRATA_GDN_LINEAR_ONLY")) return true;
  return false;
}

// Overflow-safe 64-bit integer arithmetic
inline bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  if (a > (std::numeric_limits<std::uint64_t>::max)() - b) return false;
  out = a + b;
  return true;
}

inline bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > (std::numeric_limits<std::uint64_t>::max)() / b) return false;
  out = a * b;
  return true;
}

inline std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  std::uint64_t out = 0u;
  return checked_add_u64(a, b, out) ? out : (std::numeric_limits<std::uint64_t>::max)();
}

inline std::uint64_t saturating_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
  std::uint64_t out = 0u;
  return checked_mul_u64(a, b, out) ? out : (std::numeric_limits<std::uint64_t>::max)();
}

// Finite float/double sanitization (flushes NaN/Inf/subnormals safely)
inline float sanitize_finite_f32(float v, float fallback = 0.0f) noexcept {
  const float safe_fb =
      (std::isfinite(fallback) && std::fpclassify(fallback) != FP_SUBNORMAL) ? fallback : 0.0f;
  if (!std::isfinite(v)) return safe_fb;
  if (std::fpclassify(v) == FP_SUBNORMAL) return 0.0f;
  return v;
}

inline double sanitize_finite_f64(double v, double fallback = 0.0) noexcept {
  const double safe_fb =
      (std::isfinite(fallback) && std::fpclassify(fallback) != FP_SUBNORMAL) ? fallback : 0.0;
  if (!std::isfinite(v)) return safe_fb;
  if (std::fpclassify(v) == FP_SUBNORMAL) return 0.0;
  return v;
}

inline float clamp_finite_f32(float v, float lo, float hi, float fallback) noexcept {
  if (!std::isfinite(lo) || !std::isfinite(hi)) return 0.0f;
  if (lo > hi) {
    const float tmp = lo;
    lo = hi;
    hi = tmp;
  }
  const float s = sanitize_finite_f32(v, fallback);
  if (s < lo) return lo;
  if (s > hi) return hi;
  return s;
}


// Wave s11p68: canonical small numeric / alignment / saturating helpers (SSOT).
inline constexpr double clamp_unit(double v) noexcept {
  if (!(v > 0.0)) return 0.0;
  return (v < 1.0) ? v : 1.0;
}

inline bool is_finite_positive(double v) noexcept {
  return std::isfinite(v) && v > 0.0;
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) noexcept {
  return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline constexpr bool is_power_of_two_u32(std::uint32_t v) noexcept {
  return v != 0u && (v & (v - 1u)) == 0u;
}

inline constexpr std::uint64_t sub_clamped_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return (a > b) ? (a - b) : 0ULL;
}

}  // namespace strata::core::sota_common
