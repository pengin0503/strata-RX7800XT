#ifndef STRATA_COMMON_PREFETCH_NTA_HPP
#define STRATA_COMMON_PREFETCH_NTA_HPP

// engine/include/strata/common/prefetch_nta.hpp
// Shared non-temporal (NTA) cache-line prefetching, streaming staging copy,
// and ping-pong double-buffer slot state machine for cold DDR5 -> pinned DMA
// expert staging.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strata::common {

// ============================================================================
// Cache-Line Geometry & Non-Temporal (NTA) Prefetch / Staging Helpers
// ============================================================================

inline constexpr std::size_t kPrefetchCacheLineBytes = 64U;
inline constexpr std::size_t kPrefetchDefaultLookaheadLines = 12U;  // 768 B (Zen 5 DDR5-5600 Little's Law)

inline void prefetch_nta_line(const void* ptr) noexcept {
  if (!ptr) return;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(ptr, 0, 0);
#else
  (void)ptr;
#endif
}

// Issues non-temporal (NTA) prefetch hints across
// [src, src + min(byte_size, max_bytes_hint)) at kPrefetchCacheLineBytes stride.
// Safe for nullptr, byte_size == 0, sub-cache-line sizes, and unaligned tails.
// Returns the number of cache-line NTA hints issued.
inline std::size_t prefetch_block_nta(const void* src,
                                      std::size_t byte_size,
                                      std::size_t max_bytes_hint = 0U) noexcept {
  if (!src || byte_size == 0U) {
    return 0U;
  }
  const std::size_t effective_bytes =
      (max_bytes_hint > 0U && max_bytes_hint < byte_size) ? max_bytes_hint : byte_size;
  const auto* base = static_cast<const std::uint8_t*>(src);
  std::size_t lines_issued = 0U;
  for (std::size_t offset = 0U; offset < effective_bytes;) {
    prefetch_nta_line(base + offset);
    ++lines_issued;
    if (effective_bytes - offset <= kPrefetchCacheLineBytes) {
      break;
    }
    offset += kPrefetchCacheLineBytes;
  }
  return lines_issued;
}

// Copies [src, src + byte_size) into dst while issuing NTA lookahead prefetches
// to avoid evicting hot activations/router tables from L3.
// Safe for nullptr, byte_size == 0, unaligned addresses, and arbitrary sizes.
// Precondition: [dst, dst + byte_size) and [src, src + byte_size) must not overlap.
// Returns the number of bytes staged (0 on invalid arguments or zero size).
inline std::size_t stage_block_nta(
    void* dst,
    const void* src,
    std::size_t byte_size,
    std::size_t lookahead_lines = kPrefetchDefaultLookaheadLines) noexcept {
  if (!dst || !src || byte_size == 0U) {
    return 0U;
  }
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  const std::size_t max_lines =
      std::numeric_limits<std::size_t>::max() / kPrefetchCacheLineBytes;
  const std::size_t safe_lines = std::min(lookahead_lines, max_lines);
  const std::size_t lookahead_bytes =
      std::min(safe_lines * kPrefetchCacheLineBytes, byte_size);

  if (lookahead_bytes > 0U) {
    (void)prefetch_block_nta(in, byte_size, lookahead_bytes);
  }

  std::size_t offset = 0U;
  while (offset < byte_size) {
    const std::size_t chunk =
        std::min<std::size_t>(kPrefetchCacheLineBytes, byte_size - offset);
    if (lookahead_bytes > 0U && lookahead_bytes < byte_size &&
        offset < (byte_size - lookahead_bytes)) {
      prefetch_nta_line(in + offset + lookahead_bytes);
    }
    std::memcpy(out + offset, in + offset, chunk);
    offset += chunk;
  }
  return byte_size;
}

// ============================================================================
// Ping-Pong Double-Buffer Slot State Machine
//   IDLE -> (CLAIMING ->) PREFETCHING -> READY -> IN_USE -> IDLE
//   Optional cancellation: CLAIMING / PREFETCHING / READY -> IDLE
// ============================================================================

enum class PingPongSlotState : std::uint8_t {
  IDLE = 0,
  PREFETCHING = 1,
  READY = 2,
  IN_USE = 3,
  CLAIMING = 4,
};

inline constexpr bool is_legal_slot_transition(PingPongSlotState from,
                                               PingPongSlotState to,
                                               bool allow_cancel = false) noexcept {
  if (from == PingPongSlotState::IDLE && to == PingPongSlotState::CLAIMING) return true;
  if (from == PingPongSlotState::CLAIMING && to == PingPongSlotState::PREFETCHING) return true;
  if (from == PingPongSlotState::IDLE && to == PingPongSlotState::PREFETCHING) return true;
  if (from == PingPongSlotState::PREFETCHING && to == PingPongSlotState::READY) return true;
  if (from == PingPongSlotState::READY && to == PingPongSlotState::IN_USE) return true;
  if (from == PingPongSlotState::IN_USE && to == PingPongSlotState::IDLE) return true;
  if (allow_cancel &&
      (from == PingPongSlotState::CLAIMING ||
       from == PingPongSlotState::PREFETCHING ||
       from == PingPongSlotState::READY) &&
      to == PingPongSlotState::IDLE) {
    return true;
  }
  return false;
}

}  // namespace strata::common

#endif  // STRATA_COMMON_PREFETCH_NTA_HPP
