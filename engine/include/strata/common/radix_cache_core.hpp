#ifndef STRATA_COMMON_RADIX_CACHE_CORE_HPP
#define STRATA_COMMON_RADIX_CACHE_CORE_HPP

// engine/include/strata/common/radix_cache_core.hpp
// Shared radix prefix-cache primitives: SplitMix64 & FNV-1a token-block hashing,
// common-prefix matching, saturating subtraction, and monotonic-tick LRU leaf
// eviction indexing.
//
// Pure C++17/20 header-only; zero GPU/CUDA/HIP dependencies.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <type_traits>
#include <utility>
#if __cplusplus >= 202002L
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#endif

namespace strata::common {

// ============================================================================
// Token-Block Hashing (SplitMix64 & FNV-1a)
// ============================================================================

inline constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

template <typename TokenT>
inline uint64_t hash_token_chunk_splitmix64(const TokenT* data, size_t count) noexcept {
  static_assert(std::is_integral_v<TokenT> && sizeof(TokenT) <= sizeof(uint64_t),
                "hash_token_chunk_splitmix64 requires integral TokenT <= 64 bits");
  if (data == nullptr || count == 0U) return 0x9E3779B97F4A7C15ULL;
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(count);
  for (size_t i = 0U; i < count; ++i) {
    const uint64_t z = splitmix64_mix(static_cast<uint64_t>(data[i]));
    h ^= z + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  }
  return h;
}

template <typename TokenT>
inline uint64_t fnv1a64_tokens(const TokenT* data,
                               size_t count,
                               uint64_t seed = 14695981039346656037ULL) noexcept {
  static_assert(std::is_integral_v<TokenT> && sizeof(TokenT) <= sizeof(uint64_t),
                "fnv1a64_tokens requires integral TokenT <= 64 bits");
  uint64_t h = seed;
  if (data == nullptr || count == 0U) return h;
  for (size_t i = 0U; i < count; ++i) {
    const uint64_t v = static_cast<uint64_t>(data[i]);
    for (unsigned b = 0U; b < sizeof(TokenT); ++b) {
      h ^= (v >> (8U * b)) & 0xFFULL;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

// ============================================================================
// Prefix-Match & Saturating Accounting Helpers
// ============================================================================

template <typename TokenT>
inline size_t common_prefix_length(const TokenT* a,
                                   size_t na,
                                   const TokenT* b,
                                   size_t nb) noexcept {
  if (a == nullptr || b == nullptr || na == 0U || nb == 0U) return 0U;
  const size_t limit = std::min(na, nb);
  size_t matched = 0U;
  while (matched < limit && a[matched] == b[matched]) {
    ++matched;
  }
  return matched;
}

inline constexpr size_t sat_sub_size(size_t a, size_t b) noexcept {
  return (a > b) ? (a - b) : 0U;
}

// ============================================================================
// Monotonic-Tick LRU Evictable-Leaf Index
// ============================================================================

class LruLeafIndex {
 public:
  using Entry = std::pair<uint64_t, uint64_t>;  // (last_access_tick, node_id)

  void clear() noexcept { entries_.clear(); }
  bool empty() const noexcept { return entries_.empty(); }
  size_t size() const noexcept { return entries_.size(); }

  void insert(uint64_t tick, uint64_t node_id) {
    entries_.emplace(tick, node_id);
  }

  void erase(uint64_t tick, uint64_t node_id) {
    entries_.erase(Entry{tick, node_id});
  }

  void update_tick(uint64_t old_tick, uint64_t new_tick, uint64_t node_id) {
    if (old_tick == new_tick) return;
    auto node = entries_.extract(Entry{old_tick, node_id});
    if (!node.empty()) {
      node.value().first = new_tick;
      entries_.insert(std::move(node));
    } else {
      entries_.emplace(new_tick, node_id);
    }
  }

  bool contains(uint64_t tick, uint64_t node_id) const noexcept {
    return entries_.find(Entry{tick, node_id}) != entries_.end();
  }

  std::optional<Entry> oldest() const noexcept {
    if (entries_.empty()) return std::nullopt;
    return *entries_.begin();
  }

  auto begin() const noexcept { return entries_.begin(); }
  auto end() const noexcept { return entries_.end(); }

 private:
  std::set<Entry> entries_;
};

#if __cplusplus >= 202002L
// Wave s11p76: StateCostPolicy, MonotonicArcBatchState, PrefixRetentionPolicy & KV content-hash guard.
using Wave5StateCostPolicy = ::strata::gfx1101::ext_wave5::StateCostPolicy;
using Wave5MonotonicArcBatchState = ::strata::gfx1101::ext_wave5::MonotonicArcBatchState;
using Wave5PrefixRetentionPolicy = ::strata::gfx1101::ext_wave5::PrefixRetentionPolicy;

[[nodiscard]] constexpr bool is_valid_kv_content_hash(std::uint64_t hi64) noexcept {
    return ::strata::gfx1101::ext_wave5::is_kv_content_hash(hi64);
}

[[nodiscard]] constexpr bool evaluate_state_cost_pop(
    Wave5StateCostPolicy& policy,
    double heap_priority,
    double cost_stamp,
    std::uint64_t fallback_depth,
    std::uint64_t node_depth,
    double& out_new_priority) noexcept {
    return policy.evaluate_pop(
        heap_priority, cost_stamp, fallback_depth, node_depth, out_new_priority);
}
#endif

}  // namespace strata::common

#endif  // STRATA_COMMON_RADIX_CACHE_CORE_HPP
