// engine/include/strata/common/cpu_simd_utils.hpp
// Shared low-level CPU cache, pause, prefetch, streaming store, and finite-guard utilities.
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strata::common {

inline constexpr std::size_t kCacheLineBytes = 64u;

/// Architecture-aware spin-loop pause hint.
inline void cpu_relax_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) || (defined(__arm__) && (defined(__ARM_ARCH_6K__) || (defined(__ARM_ARCH) && __ARM_ARCH >= 7)))
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

/// Bounds-checked non-temporal prefetch (never forms a pointer past ptr + limit).
/// Returns true if a prefetch was issued, false if ptr is null or offset >= limit.
inline bool prefetch_nta_bounds_checked(const void* ptr, std::size_t offset, std::size_t limit) noexcept {
  if (ptr == nullptr || offset >= limit) {
    return false;
  }
  const uint8_t* target = static_cast<const uint8_t*>(ptr) + offset;
#if defined(__x86_64__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1) || defined(__SSE__) || defined(__AVX2__) || defined(__AVX512F__)
  _mm_prefetch(reinterpret_cast<const char*>(target), _MM_HINT_NTA);
  return true;
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(target, 0, 0);
  return true;
#else
  (void)target;
  return false;
#endif
}

/// Streaming read-only prefetch with low temporal locality (L2/L3 without polluting L1).
inline void prefetch_stream_l2(const void* ptr) noexcept {
  if (ptr == nullptr) {
    return;
  }
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(ptr, 0, 1);
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)
  _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T1);
#else
  (void)ptr;
#endif
}

/// Non-temporal single-float streaming store with global visibility fence on x86_64/SSE2,
/// falling back cleanly to a normal store on unaligned pointers or non-x86 targets.
inline void stream_store_f32_nt(float* dst, float val) noexcept {
  if (dst == nullptr) {
    return;
  }
#if defined(__x86_64__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
  if ((reinterpret_cast<std::uintptr_t>(dst) & (alignof(int) - 1u)) == 0u) {
    const int bits = std::bit_cast<int>(val);
    _mm_stream_si32(reinterpret_cast<int*>(dst), bits);
    _mm_sfence();
    return;
  }
#endif
  std::memcpy(dst, &val, sizeof(val));
}

/// Strict finite guard for scalar float inputs/scales/outputs (Inf/NaN -> 0.0f).
inline float sanitize_finite_f32(float v) noexcept {
  return std::isfinite(v) ? v : 0.0f;
}

}  // namespace strata::common
