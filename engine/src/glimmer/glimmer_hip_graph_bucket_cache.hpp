#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Multi-Bucket Power-of-Two HIP Graph Capture Cache
//
// Target: AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2)
// Design:
//   - Buckets active token count M into powers of two: {1, 2, 4, 8, 16}
//     across {Decode, TreeVerify} (10 base graph shapes per epoch/KV format/
//     pointer signature).
//   - O(1) lookup and LRU promotion via hash map + doubly-linked list.
//   - Bounded cache capacity (default max_entries = 32) with LRU eviction.
//   - Explicit stale-epoch invalidation (`invalidate_stale_epochs`) for
//     adapter backing-slab rebinds while avoiding recapture on live hot-toggles
//     that only update indirect device state.
//   - Header-only, zero ROCm header dependency (opaque uint64_t graph handle
//     for host-side planning and unit testing).
// ============================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <unordered_map>
#include <utility>

namespace strata::glimmer::graph_cache {

inline constexpr std::array<uint32_t, 5> kPowerOfTwoBuckets = {1u, 2u, 4u, 8u, 16u};
inline constexpr uint32_t kMinBucketM = 1u;
inline constexpr uint32_t kMaxBucketM = 16u;
inline constexpr size_t kDefaultMaxCacheEntries = 32u;

// Selects the smallest power-of-two bucket in {1, 2, 4, 8, 16} covering
// `active_tokens`.
//   - For 1 <= active_tokens <= 16: guarantees active_tokens <= bucket < 2 * active_tokens.
//   - For active_tokens == 0: returns 1u.
//   - For active_tokens > 16: clamps to 16u (caller should chunk larger batches).
[[nodiscard]] constexpr uint32_t select_power_of_two_bucket(uint32_t active_tokens) noexcept {
  if (active_tokens <= kMinBucketM) {
    return kMinBucketM;
  }
  if (active_tokens >= kMaxBucketM) {
    return kMaxBucketM;
  }
  return std::bit_ceil(active_tokens);
}

struct GraphBucketKey {
  uint32_t bucket_m = kMinBucketM;
  bool is_tree_verify = false;
  uint64_t adapter_epoch = 0ULL;
  uint32_t kv_format_id = 0u;
  uint64_t pointer_signature = 0ULL;
  uint32_t kv_bucket = 0u;

  [[nodiscard]] constexpr bool operator==(const GraphBucketKey&) const noexcept = default;
};

[[nodiscard]] constexpr GraphBucketKey make_bucket_key(
    uint32_t active_tokens,
    bool is_tree_verify,
    uint64_t adapter_epoch,
    uint32_t kv_format_id,
    uint64_t pointer_signature,
    uint32_t kv_bucket = 0u) noexcept {
  return GraphBucketKey{
      .bucket_m = select_power_of_two_bucket(active_tokens),
      .is_tree_verify = is_tree_verify,
      .adapter_epoch = adapter_epoch,
      .kv_format_id = kv_format_id,
      .pointer_signature = pointer_signature,
      .kv_bucket = kv_bucket,
  };
}

struct GraphBucketKeyHash {
  [[nodiscard]] static constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
  }

  [[nodiscard]] size_t operator()(const GraphBucketKey& k) const noexcept {
    uint64_t h = splitmix64((static_cast<uint64_t>(k.bucket_m) << 1u) |
                            static_cast<uint64_t>(k.is_tree_verify ? 1u : 0u));
    h ^= splitmix64(k.adapter_epoch ^ 0xA0761D6478BD642FULL);
    h ^= splitmix64(static_cast<uint64_t>(k.kv_format_id) ^ 0xE7037ED1A0B428DBULL);
    h ^= splitmix64(k.pointer_signature ^ 0x8EBC6AF09C88C6E3ULL);
    h ^= splitmix64(static_cast<uint64_t>(k.kv_bucket) ^ 0x517CC1B727220A95ULL);
    return static_cast<size_t>(splitmix64(h));
  }
};

struct CacheStats {
  uint64_t hits = 0ULL;
  uint64_t captures = 0ULL;
  uint64_t evictions = 0ULL;

  [[nodiscard]] constexpr uint64_t total_lookups() const noexcept {
    return hits + captures;
  }

  [[nodiscard]] constexpr double hit_rate() const noexcept {
    const uint64_t total = total_lookups();
    if (total == 0ULL) {
      return 0.0;
    }
    return static_cast<double>(hits) / static_cast<double>(total);
  }
};

struct GraphCacheEntry {
  GraphBucketKey key{};
  uint64_t graph_handle = 0ULL;
  uint64_t capture_seq = 0ULL;
  uint64_t replay_count = 0ULL;
  uint64_t last_access_seq = 0ULL;
};

struct GraphCacheLookupResult {
  bool hit = false;
  bool evicted = false;
  uint64_t graph_handle = 0ULL;
  uint32_t bucket_m = kMinBucketM;
};

class HipGraphBucketCache {
 public:
  using DestroyFn = std::function<void(uint64_t graph_handle)>;

  explicit HipGraphBucketCache(size_t max_entries = kDefaultMaxCacheEntries,
                               DestroyFn on_destroy = nullptr)
      : max_entries_(max_entries == 0u ? 1u : max_entries),
        on_destroy_(std::move(on_destroy)) {
    index_.reserve(max_entries_ * 2u);
  }

  ~HipGraphBucketCache() { clear(); }

  HipGraphBucketCache(const HipGraphBucketCache&) = delete;
  HipGraphBucketCache& operator=(const HipGraphBucketCache&) = delete;
  HipGraphBucketCache(HipGraphBucketCache&&) noexcept = default;
  HipGraphBucketCache& operator=(HipGraphBucketCache&&) noexcept = default;

  [[nodiscard]] bool contains(const GraphBucketKey& key) const noexcept {
    return index_.find(key) != index_.end();
  }

  [[nodiscard]] size_t size() const noexcept { return lru_.size(); }
  [[nodiscard]] size_t max_entries() const noexcept { return max_entries_; }
  [[nodiscard]] const CacheStats& stats() const noexcept { return stats_; }

  void reset_stats() noexcept { stats_ = CacheStats{}; }

  // O(1) lookup with LRU promotion. On miss, inserts a newly captured entry
  // (using `new_graph_handle` if non-zero, else an auto-assigned handle) and
  // evicts the least-recently-used entry if at capacity.
  [[nodiscard]] GraphCacheLookupResult lookup_or_capture(
      const GraphBucketKey& key,
      uint64_t new_graph_handle = 0ULL) {
    return lookup_or_capture_with(key, [new_graph_handle](const GraphBucketKey&) {
      return new_graph_handle;
    });
  }

  // O(1) lookup with LRU promotion. On miss, invokes `capture_fn(key)` once
  // to obtain the captured graph handle.
  template <typename CaptureFn>
  [[nodiscard]] GraphCacheLookupResult lookup_or_capture_with(
      const GraphBucketKey& key,
      CaptureFn&& capture_fn) {
    ++access_clock_;
    const auto it = index_.find(key);
    if (it != index_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second);
      GraphCacheEntry& entry = *it->second;
      entry.last_access_seq = access_clock_;
      ++entry.replay_count;
      ++stats_.hits;
      return GraphCacheLookupResult{
          .hit = true,
          .evicted = false,
          .graph_handle = entry.graph_handle,
          .bucket_m = entry.key.bucket_m,
      };
    }

    bool evicted = false;
    if (lru_.size() >= max_entries_) {
      evict_lru_one();
      evicted = true;
    }

    uint64_t handle = std::forward<CaptureFn>(capture_fn)(key);
    if (handle == 0ULL) {
      handle = next_handle_++;
    }

    const uint64_t cap_seq = ++capture_clock_;
    lru_.push_front(GraphCacheEntry{
        .key = key,
        .graph_handle = handle,
        .capture_seq = cap_seq,
        .replay_count = 0ULL,
        .last_access_seq = access_clock_,
    });
    index_.emplace(key, lru_.begin());
    ++stats_.captures;

    return GraphCacheLookupResult{
        .hit = false,
        .evicted = evicted,
        .graph_handle = handle,
        .bucket_m = key.bucket_m,
    };
  }

  // Invalidates all cached entries whose adapter_epoch is strictly older than
  // `active_epoch`. Returns the number of entries removed.
  size_t invalidate_stale_epochs(uint64_t active_epoch) noexcept {
    size_t removed = 0u;
    for (auto it = lru_.begin(); it != lru_.end();) {
      if (it->key.adapter_epoch < active_epoch) {
        const uint64_t handle = it->graph_handle;
        index_.erase(it->key);
        it = lru_.erase(it);
        if (on_destroy_) {
          on_destroy_(handle);
        }
        ++removed;
      } else {
        ++it;
      }
    }
    return removed;
  }

  void clear() noexcept {
    if (on_destroy_) {
      for (const auto& entry : lru_) {
        on_destroy_(entry.graph_handle);
      }
    }
    index_.clear();
    lru_.clear();
  }

 private:
  void evict_lru_one() noexcept {
    if (lru_.empty()) {
      return;
    }
    const GraphCacheEntry& victim = lru_.back();
    const uint64_t victim_handle = victim.graph_handle;
    index_.erase(victim.key);
    lru_.pop_back();
    if (on_destroy_) {
      on_destroy_(victim_handle);
    }
    ++stats_.evictions;
  }

  size_t max_entries_ = kDefaultMaxCacheEntries;
  DestroyFn on_destroy_{};
  std::list<GraphCacheEntry> lru_{};
  std::unordered_map<GraphBucketKey, std::list<GraphCacheEntry>::iterator, GraphBucketKeyHash>
      index_{};
  CacheStats stats_{};
  uint64_t access_clock_ = 0ULL;
  uint64_t capture_clock_ = 0ULL;
  uint64_t next_handle_ = 1ULL;
};

}  // namespace strata::glimmer::graph_cache
