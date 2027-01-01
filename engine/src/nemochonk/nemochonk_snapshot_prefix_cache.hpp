#pragma once

#include "nemochonk_prefix_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Opt-in Snapshot Mode Prefix Cache for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on RX 7800 XT.
//
// Port of vllm-project/vllm#74749:
//   "[Core] Opt-in snapshot mode for the prefix cache (--prefix-caching-mode snapshot)"
//
// Architecture:
//   - PrefixCachingMode::Block vs PrefixCachingMode::Snapshot.
//   - Tree of SnapshotNodes keyed by chained 128-bit prefix hash (PrefixHash128).
//     Each node holds `parent_id`, incremental DSA sparse-MQA KV block IDs since its parent,
//     and an optional GDP 32-layer recurrent state block ID at that node's aligned token boundary.
//   - Right-to-left `match(prefix_hashes, max_allowed_pos)`:
//     Scans from the rightmost aligned position and stops at the first resumable snapshot node
//     (exact hit reads only 1 hash position), assembling the full KV chain via parent links
//     even if an ancestor lost its own GDP recurrent state.
//   - Request lifecycle:
//     * `pin_hit(node_id)` — removes node from eviction queues and increments pin_count.
//     * `commit(request_state)` / `cache_blocks_on_free(request_state)` — commits prefill boundary
//       snapshot AND (in Snapshot mode) the latest completed decode-boundary candidate snapshot
//       when generation ends, then releases request block refs and hit pin.
//     * `release(node_id)` — decrements pin_count; when last pin leaves, returns node to MRU end
//       of Queue 2 (or Queue 1 if superseded).
//   - 2-Queue Eviction (`evict(blocks_needed)`):
//     * Queue 1: Superseded GDP recurrent states (FIFO — e.g., turn T1 superseded by T3 while T2
//       remains in normal LRU as 1-turn fallback).
//     * Queue 2: Eligible resumable snapshots (LRU).
//     * Evicting a hybrid node's GDP state releases its state block while preserving shared KV
//       blocks for sibling/child branches (`ref_cnt == 0 && cache_held == 0` invariant in
//       SnapshotBlockPool).
//   - `SnapshotIndex::check_invariants()` self-audit verifies every resumable node has an intact
//     parent KV chain, valid `cache_held` counts, and exact eviction-queue consistency.

enum class PrefixCachingMode : uint8_t {
  Block = 0,
  Snapshot = 1,
};

enum class BlockKind : uint8_t {
  DsaKv = 0,
  GdpState = 1,
  Any = 2,
};

enum class EvictionQueueKind : uint8_t {
  None = 0,
  SupersededFifo = 1, // Queue 1: Superseded GDP recurrent states (FIFO)
  EligibleLru = 2,    // Queue 2: Active resumable snapshots (LRU)
};

using BlockId = uint64_t;
inline constexpr BlockId kInvalidBlockId = 0;
inline constexpr NodeId kSnapshotRootNodeId = 1;

// ============================================================================
// Chained 128-bit Prefix Hash
// ============================================================================

struct PrefixHash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const PrefixHash128& other) const noexcept {
    return lo == other.lo && hi == other.hi;
  }
  bool operator!=(const PrefixHash128& other) const noexcept {
    return !(*this == other);
  }
  bool operator<(const PrefixHash128& other) const noexcept {
    if (hi != other.hi) return hi < other.hi;
    return lo < other.lo;
  }
};

struct PrefixHash128Hash {
  size_t operator()(const PrefixHash128& h) const noexcept {
    const uint64_t mixed = h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL + (h.lo << 6U) + (h.lo >> 2U));
    return static_cast<size_t>(mixed);
  }
};

namespace detail {

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

inline PrefixHash128 chain_block_hash(PrefixHash128 parent_hash,
                                      const TokenId* tokens,
                                      size_t count) noexcept {
  uint64_t lo = splitmix64(parent_hash.lo ^ 0xA0761D6478BD642FULL ^ static_cast<uint64_t>(count));
  uint64_t hi = splitmix64(parent_hash.hi ^ 0xE7037ED1A0B428DBULL ^ static_cast<uint64_t>(count));
  for (size_t i = 0; i < count; ++i) {
    const uint64_t t = static_cast<uint64_t>(tokens[i]);
    const uint64_t m0 = splitmix64(t ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
    const uint64_t m1 = splitmix64((t + 0x517CC1B727220A95ULL) ^
                                   (static_cast<uint64_t>(i) * 0xD6E8FEB86659FD93ULL));
    lo ^= m0 + 0x9E3779B97F4A7C15ULL + (lo << 6U) + (lo >> 2U);
    hi ^= m1 + 0xBF58476D1CE4E5B9ULL + (hi << 7U) + (hi >> 3U);
  }
  lo = splitmix64(lo ^ hi);
  hi = splitmix64(hi ^ (lo * 0x94D049BB133111EBULL));
  return PrefixHash128{lo, hi};
}

} // namespace detail

inline constexpr PrefixHash128 kPrefixRootHash{0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL};

// Compute chained 128-bit prefix hashes for all complete aligned blocks in `tokens`.
// Output size = tokens.size() / block_size_tokens.
inline std::vector<PrefixHash128> compute_chained_prefix_hashes(
    const std::vector<TokenId>& tokens, uint32_t block_size_tokens) {
  std::vector<PrefixHash128> out;
  if (block_size_tokens == 0) return out;
  const size_t num_blocks = tokens.size() / static_cast<size_t>(block_size_tokens);
  out.reserve(num_blocks);
  PrefixHash128 cur=kPrefixRootHash;
  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t offset = b * static_cast<size_t>(block_size_tokens);
    cur = detail::chain_block_hash(cur, tokens.data() + offset,
                                   static_cast<size_t>(block_size_tokens));
    out.push_back(cur);
  }
  return out;
}

// ============================================================================
// Configuration & Stats
// ============================================================================

struct SnapshotPrefixCacheConfig {
  PrefixCachingMode mode = PrefixCachingMode::Snapshot;
  uint32_t block_size_tokens = 64; // Default 64 (DSA KV page size); also supports 16, 32, etc.
  bool fp8_dsa_kv = true;          // 5 KiB/tok if true, 10 KiB/tok if false
  StateTier gdp_snapshot_tier = StateTier::Ram;
  bool allow_disk_spill = false;   // 0-SSD hard invariant: must remain false
  bool require_gdp_state = true;   // Hybrid NemoChonk requires GDP recurrent state for resumption
  uint32_t max_kv_blocks = 1024;
  uint32_t max_state_blocks = 64;

  // Interoperability helper from existing CoupledHybridPrefixCache configuration.
  static SnapshotPrefixCacheConfig from_prefix_cache_config(
      const PrefixCacheConfig& base,
      PrefixCachingMode caching_mode = PrefixCachingMode::Snapshot) {
    SnapshotPrefixCacheConfig cfg{};
    cfg.mode = caching_mode;
    cfg.block_size_tokens = base.page_size_tokens;
    cfg.fp8_dsa_kv = base.fp8_dsa_kv;
    cfg.gdp_snapshot_tier = base.gdp_snapshot_tier;
    cfg.allow_disk_spill = base.allow_disk_spill;
    cfg.require_gdp_state = true;
    const uint64_t kv_block_bytes =
        (base.page_size_tokens > 0)
            ? dsa_kv_bytes_per_page(base.page_size_tokens, base.fp8_dsa_kv)
            : 1ULL;
    // When GDP snapshots share VRAM with KV blocks, partition max_vram_bytes so
    // max_kv_blocks * kv_block_bytes + max_state_blocks * kGdpTotalStateBytes <= max_vram_bytes.
    uint64_t kv_budget = base.max_vram_bytes;
    uint64_t state_budget = base.max_ram_bytes;
    if (base.gdp_snapshot_tier == StateTier::Vram) {
      state_budget = std::min<uint64_t>(base.max_vram_bytes, std::max<uint64_t>(base.max_vram_bytes / 4ULL, kGdpTotalStateBytes));
      if (state_budget > base.max_vram_bytes) state_budget = base.max_vram_bytes;
      kv_budget = base.max_vram_bytes - state_budget;
    }
    const uint64_t kv_cap = kv_budget / kv_block_bytes;
    cfg.max_kv_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(kv_cap, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    const uint64_t state_cap = state_budget / kGdpTotalStateBytes;
    cfg.max_state_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(state_cap, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    return cfg;
  }
};

inline bool validate_snapshot_cache_config(const SnapshotPrefixCacheConfig& cfg,
                                           std::string* reason = nullptr) {
  if (cfg.allow_disk_spill) {
    if (reason) {
      *reason = "0-SSD policy violation: disk spill is forbidden for NemoChonk snapshot cache.";
    }
    return false;
  }
  if (cfg.block_size_tokens == 0 || cfg.block_size_tokens > kMaxPositionEmbeddings) {
    if (reason) {
      *reason = "block_size_tokens must be in [1, kMaxPositionEmbeddings].";
    }
    return false;
  }
  if (cfg.max_kv_blocks == 0) {
    if (reason) {
      *reason = "max_kv_blocks must be >= 1.";
    }
    return false;
  }
  if (cfg.require_gdp_state && cfg.max_state_blocks == 0) {
    if (reason) {
      *reason = "max_state_blocks must be >= 1 when require_gdp_state is true.";
    }
    return false;
  }
  return true;
}

// ============================================================================
// SnapshotBlockPool (enforces `ref_cnt == 0 && !cache_held` free invariant)
// ============================================================================

struct PoolBlock {
  BlockId id = kInvalidBlockId;
  BlockKind kind = BlockKind::DsaKv;
  uint32_t ref_cnt = 0;    // Active request references
  uint32_t cache_held = 0; // Live SnapshotNode references
  bool allocated = false;

  bool is_freeable() const noexcept { return ref_cnt == 0U && cache_held == 0U; }
};

class SnapshotBlockPool {
 public:
  SnapshotBlockPool(uint32_t max_kv_blocks = 1024, uint32_t max_state_blocks = 64)
      : max_kv_blocks_(max_kv_blocks), max_state_blocks_(max_state_blocks) {
    reset(max_kv_blocks, max_state_blocks);
  }

  void reset(uint32_t max_kv_blocks, uint32_t max_state_blocks) {
    max_kv_blocks_ = max_kv_blocks;
    max_state_blocks_ = max_state_blocks;
    blocks_.clear();
    free_kv_blocks_.clear();
    free_state_blocks_.clear();
    allocated_kv_blocks_ = 0;
    allocated_state_blocks_ = 0;

    // Reserve block IDs 1..max_kv_blocks for DSA KV, and
    // (max_kv_blocks + 1)..(max_kv_blocks + max_state_blocks) for GDP state.
    const size_t total =
        static_cast<size_t>(max_kv_blocks_) + static_cast<size_t>(max_state_blocks_);
    blocks_.reserve(total);
    free_kv_blocks_.reserve(max_kv_blocks_);
    free_state_blocks_.reserve(max_state_blocks_);

    BlockId next_id = 1;
    for (uint32_t i = 0; i < max_kv_blocks_; ++i) {
      PoolBlock blk{};
      blk.id = next_id++;
      blk.kind = BlockKind::DsaKv;
      blocks_.emplace(blk.id, blk);
      free_kv_blocks_.push_back(blk.id);
    }
    for (uint32_t i = 0; i < max_state_blocks_; ++i) {
      PoolBlock blk{};
      blk.id = next_id++;
      blk.kind = BlockKind::GdpState;
      blocks_.emplace(blk.id, blk);
      free_state_blocks_.push_back(blk.id);
    }
    // Reverse so lowest IDs are handed out first via pop_back().
    std::reverse(free_kv_blocks_.begin(), free_kv_blocks_.end());
    std::reverse(free_state_blocks_.begin(), free_state_blocks_.end());
  }

  uint32_t capacity(BlockKind kind) const noexcept {
    if (kind == BlockKind::DsaKv) return max_kv_blocks_;
    if (kind == BlockKind::GdpState) return max_state_blocks_;
    const uint64_t sum = static_cast<uint64_t>(max_kv_blocks_) + static_cast<uint64_t>(max_state_blocks_);
    return static_cast<uint32_t>(std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
  }

  uint32_t free_count(BlockKind kind) const noexcept {
    if (kind == BlockKind::DsaKv) return static_cast<uint32_t>(free_kv_blocks_.size());
    if (kind == BlockKind::GdpState) return static_cast<uint32_t>(free_state_blocks_.size());
    const uint64_t sum = static_cast<uint64_t>(free_kv_blocks_.size()) + static_cast<uint64_t>(free_state_blocks_.size());
    return static_cast<uint32_t>(std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
  }

  uint32_t allocated_count(BlockKind kind) const noexcept {
    if (kind == BlockKind::DsaKv) return allocated_kv_blocks_;
    if (kind == BlockKind::GdpState) return allocated_state_blocks_;
    const uint64_t sum = static_cast<uint64_t>(allocated_kv_blocks_) + static_cast<uint64_t>(allocated_state_blocks_);
    return static_cast<uint32_t>(std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
  }

  // Allocate a fresh block with ref_cnt = 1, cache_held = 0. Returns kInvalidBlockId if exhausted.
  BlockId allocate(BlockKind kind) {
    if (kind != BlockKind::DsaKv && kind != BlockKind::GdpState) {
      return kInvalidBlockId;
    }
    auto& free_list = (kind == BlockKind::DsaKv) ? free_kv_blocks_ : free_state_blocks_;
    if (free_list.empty()) return kInvalidBlockId;

    const BlockId id = free_list.back();
    free_list.pop_back();

    PoolBlock& blk = blocks_.at(id);
    blk.allocated = true;
    blk.ref_cnt = 1U;
    blk.cache_held = 0U;
    if (kind == BlockKind::DsaKv) {
      ++allocated_kv_blocks_;
    } else {
      ++allocated_state_blocks_;
    }
    return id;
  }

  // Increment active request reference count on an allocated block.
  bool inc_ref(BlockId id) {
    auto it = blocks_.find(id);
    if (it == blocks_.end() || !it->second.allocated) return false;
    ++it->second.ref_cnt;
    return true;
  }

  // Decrement active request reference count. Frees block iff `ref_cnt == 0 && !cache_held`.
  bool dec_ref(BlockId id, bool* freed_out = nullptr) {
    if (freed_out) *freed_out = false;
    auto it = blocks_.find(id);
    if (it == blocks_.end() || !it->second.allocated || it->second.ref_cnt == 0U) {
      return false;
    }
    --it->second.ref_cnt;
    if (it->second.is_freeable()) {
      free_block_internal(it->second);
      if (freed_out) *freed_out = true;
    }
    return true;
  }

  // Increment cache_held count when a SnapshotNode takes ownership of a block.
  bool retain_cache(BlockId id) {
    auto it = blocks_.find(id);
    if (it == blocks_.end() || !it->second.allocated) return false;
    ++it->second.cache_held;
    return true;
  }

  // Decrement cache_held count when a SnapshotNode releases ownership.
  // Frees block iff `ref_cnt == 0 && !cache_held`.
  bool release_cache(BlockId id, bool* freed_out = nullptr) {
    if (freed_out) *freed_out = false;
    auto it = blocks_.find(id);
    if (it == blocks_.end() || !it->second.allocated || it->second.cache_held == 0U) {
      return false;
    }
    --it->second.cache_held;
    if (it->second.is_freeable()) {
      free_block_internal(it->second);
      if (freed_out) *freed_out = true;
    }
    return true;
  }

  const PoolBlock* get_block(BlockId id) const {
    auto it = blocks_.find(id);
    if (it == blocks_.end()) return nullptr;
    return &it->second;
  }

  bool is_allocated(BlockId id) const {
    const PoolBlock* blk = get_block(id);
    return blk != nullptr && blk->allocated;
  }

  const std::unordered_map<BlockId, PoolBlock>& all_blocks() const noexcept { return blocks_; }

  bool verify_pool_invariants(
      const std::unordered_map<BlockId, uint32_t>& expected_cache_held,
      std::string* reason = nullptr) const {
    std::unordered_set<BlockId> seen_free;
    for (BlockId id : free_kv_blocks_) {
      const PoolBlock* blk = get_block(id);
      if (!blk || blk->kind != BlockKind::DsaKv || blk->allocated ||
          blk->ref_cnt != 0U || blk->cache_held != 0U) {
        if (reason) *reason = "Invalid block state in free_kv_blocks_";
        return false;
      }
      if (!seen_free.insert(id).second) {
        if (reason) *reason = "Duplicate block ID in free_kv_blocks_";
        return false;
      }
    }
    for (BlockId id : free_state_blocks_) {
      const PoolBlock* blk = get_block(id);
      if (!blk || blk->kind != BlockKind::GdpState || blk->allocated ||
          blk->ref_cnt != 0U || blk->cache_held != 0U) {
        if (reason) *reason = "Invalid block state in free_state_blocks_";
        return false;
      }
      if (!seen_free.insert(id).second) {
        if (reason) *reason = "Duplicate block ID in free_state_blocks_";
        return false;
      }
    }

    uint32_t alloc_kv = 0;
    uint32_t alloc_state = 0;
    for (const auto& [id, blk] : blocks_) {
      const auto exp_it = expected_cache_held.find(id);
      const uint32_t exp_held = (exp_it != expected_cache_held.end()) ? exp_it->second : 0U;
      if (blk.cache_held != exp_held) {
        if (reason) {
          *reason = "PoolBlock cache_held mismatch against SnapshotIndex live nodes";
        }
        return false;
      }
      if (blk.allocated) {
        if (blk.ref_cnt == 0U && blk.cache_held == 0U) {
          if (reason) {
            *reason = "Allocated block violates `ref_cnt == 0 && !cache_held` free invariant";
          }
          return false;
        }
        if (seen_free.find(id) != seen_free.end()) {
          if (reason) *reason = "Allocated block also present in free list";
          return false;
        }
        if (blk.kind == BlockKind::DsaKv) {
          ++alloc_kv;
        } else {
          ++alloc_state;
        }
      } else {
        if (blk.ref_cnt != 0U || blk.cache_held != 0U) {
          if (reason) *reason = "Unallocated block has non-zero ref_cnt or cache_held";
          return false;
        }
        if (seen_free.find(id) == seen_free.end()) {
          if (reason) *reason = "Unallocated block missing from free list";
          return false;
        }
      }
    }

    if (alloc_kv != allocated_kv_blocks_ || alloc_state != allocated_state_blocks_) {
      if (reason) *reason = "Pool allocated_count mismatch";
      return false;
    }
    if (alloc_kv + static_cast<uint32_t>(free_kv_blocks_.size()) != max_kv_blocks_ ||
        alloc_state + static_cast<uint32_t>(free_state_blocks_.size()) != max_state_blocks_) {
      if (reason) *reason = "Pool allocated + free != capacity";
      return false;
    }
    return true;
  }

 private:
  void free_block_internal(PoolBlock& blk) {
    blk.allocated = false;
    if (blk.kind == BlockKind::DsaKv) {
      --allocated_kv_blocks_;
      free_kv_blocks_.push_back(blk.id);
    } else {
      --allocated_state_blocks_;
      free_state_blocks_.push_back(blk.id);
    }
  }

  uint32_t max_kv_blocks_ = 0;
  uint32_t max_state_blocks_ = 0;
  uint32_t allocated_kv_blocks_ = 0;
  uint32_t allocated_state_blocks_ = 0;
  std::unordered_map<BlockId, PoolBlock> blocks_;
  std::vector<BlockId> free_kv_blocks_;
  std::vector<BlockId> free_state_blocks_;
};

// ============================================================================
// SnapshotNode & SnapshotIndex
// ============================================================================

struct SnapshotNode {
  NodeId id = kInvalidNodeId;
  NodeId parent_id = kInvalidNodeId;
  PrefixHash128 prefix_hash{};
  uint32_t token_pos = 0;
  uint32_t block_pos = 0;

  // Incremental DSA sparse-MQA KV block IDs added between parent_id and this node.
  std::vector<BlockId> incremental_kv_blocks;

  // Optional GDP recurrent state block ID at this node's boundary.
  // kInvalidBlockId if this node's GDP state was evicted (KV-only ancestor) or pure-KV mode.
  BlockId gdp_state_block = kInvalidBlockId;
  uint64_t gdp_state_checksum = 0;

  std::vector<NodeId> children;

  uint32_t pin_count = 0;
  bool superseded = false;
  EvictionQueueKind queue_kind = EvictionQueueKind::None;
  std::list<NodeId>::iterator queue_it{};

  bool is_root() const noexcept { return id == kSnapshotRootNodeId; }
  bool has_gdp_state() const noexcept { return gdp_state_block != kInvalidBlockId; }
};

struct SnapshotMatchResult {
  bool hit = false;
  NodeId node_id = kInvalidNodeId;
  uint32_t matched_blocks = 0;
  uint32_t matched_tokens = 0;
  std::vector<BlockId> kv_blocks; // Full assembled KV chain from root to matched node
  BlockId gdp_state_block = kInvalidBlockId;
  uint64_t gdp_state_checksum = 0;
  uint32_t hashes_read = 0; // Exact count of prefix_hashes entries read during match
};

struct SnapshotCandidate {
  PrefixHash128 prefix_hash{};
  uint32_t token_pos = 0;
  std::vector<BlockId> full_kv_blocks;
  BlockId gdp_state_block = kInvalidBlockId;
  uint64_t gdp_state_checksum = 0;
  NodeId parent_hint_id = kInvalidNodeId;
};

struct SnapshotCommitResult {
  bool ok = false;
  NodeId node_id = kInvalidNodeId;
  NodeId parent_id = kInvalidNodeId;
  bool was_duplicate = false;
  bool reattached_gdp_state = false;
  uint32_t newly_cached_kv_blocks = 0;
  uint32_t newly_cached_state_blocks = 0;
  std::string error;
};

struct EvictionStepResult {
  bool evicted = false;
  NodeId victim_node_id = kInvalidNodeId;
  EvictionQueueKind from_queue = EvictionQueueKind::None;
  bool preserved_kv_for_children = false;
  uint32_t freed_kv_blocks = 0;
  uint32_t freed_state_blocks = 0;
  uint32_t pruned_nodes = 0;
};

struct SnapshotEvictSummary {
  uint32_t steps = 0;
  uint32_t evicted_from_superseded_fifo = 0;
  uint32_t evicted_from_eligible_lru = 0;
  uint32_t freed_kv_blocks = 0;
  uint32_t freed_state_blocks = 0;
  uint32_t pruned_nodes = 0;
};

// Request lifecycle state passed to `commit(request_state)` / `cache_blocks_on_free(request_state)`.
struct RequestSnapshotState {
  NodeId pinned_hit_node_id = kInvalidNodeId;

  // Chained prefix hashes for the full request (prompt + decode), used for ancestor discovery.
  std::vector<PrefixHash128> prefix_hashes;

  // Prefill boundary snapshot (aligned to block_size_tokens).
  bool has_prefill_snapshot = false;
  SnapshotCandidate prefill_snapshot;

  // Latest completed decode-boundary candidate snapshot (committed on free in Snapshot mode).
  bool has_decode_candidate = false;
  SnapshotCandidate decode_candidate;

  // All block IDs currently held with active request ref_cnt (released on free).
  std::vector<BlockId> active_kv_blocks;
  std::vector<BlockId> active_state_blocks;
};

struct RequestCommitSummary {
  bool prefill_committed = false;
  NodeId prefill_node_id = kInvalidNodeId;
  bool decode_committed = false;
  NodeId decode_node_id = kInvalidNodeId;
  bool released_hit_pin = false;
  uint32_t freed_request_kv_blocks = 0;
  uint32_t freed_request_state_blocks = 0;
};

struct SnapshotCacheStats {
  uint64_t match_hits = 0;
  uint64_t match_misses = 0;
  uint64_t total_hashes_read = 0;
  uint64_t commits = 0;
  uint64_t duplicate_commits = 0;
  uint64_t evictions_superseded_fifo = 0;
  uint64_t evictions_eligible_lru = 0;
  uint64_t kv_preserved_state_evictions = 0;
  uint64_t pruned_kv_only_ancestors = 0;
};

// Tree & 2-Queue Eviction Index owning SnapshotNode topology and cooperating with SnapshotBlockPool.
class SnapshotIndex {
 public:
  SnapshotIndex(SnapshotBlockPool& pool,
                uint32_t block_size_tokens,
                bool require_gdp_state = true)
      : pool_(pool),
        block_size_tokens_(block_size_tokens),
        require_gdp_state_(require_gdp_state) {
    init_root();
  }

  void clear() {
    // Release all cache_held references cleanly before clearing.
    for (const auto& [id, node] : nodes_) {
      if (node.is_root()) continue;
      for (BlockId kv_id : node.incremental_kv_blocks) {
        pool_.release_cache(kv_id);
      }
      if (node.gdp_state_block != kInvalidBlockId) {
        pool_.release_cache(node.gdp_state_block);
      }
    }
    nodes_.clear();
    hash_to_node_.clear();
    superseded_fifo_.clear();
    eligible_lru_.clear();
    next_node_id_ = kSnapshotRootNodeId + 1U;
    init_root();
  }

  bool is_resumable(const SnapshotNode& node) const noexcept {
    if (node.is_root()) return false;
    return require_gdp_state_ ? node.has_gdp_state() : true;
  }

  const SnapshotNode* get_node(NodeId id) const {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return nullptr;
    return &it->second;
  }

  const SnapshotNode* find_by_hash(const PrefixHash128& h) const {
    auto it = hash_to_node_.find(h);
    if (it == hash_to_node_.end()) return nullptr;
    return get_node(it->second);
  }

  size_t live_node_count() const noexcept {
    return (nodes_.size() > 0) ? (nodes_.size() - 1U) : 0U; // Exclude root
  }

  size_t superseded_queue_size() const noexcept { return superseded_fifo_.size(); }
  size_t eligible_lru_size() const noexcept { return eligible_lru_.size(); }

  std::vector<NodeId> superseded_queue_snapshot() const {
    return std::vector<NodeId>(superseded_fifo_.begin(), superseded_fifo_.end());
  }

  std::vector<NodeId> eligible_lru_snapshot() const {
    return std::vector<NodeId>(eligible_lru_.begin(), eligible_lru_.end());
  }

  // Right-to-left match over any random-access sequence of PrefixHash128.
  // Stops at the first resumable snapshot node (exact hit reads only the final hash position).
  // Assembles the full KV chain via parent links even if an ancestor lost its own GDP state.
  template <typename HashSequence>
  SnapshotMatchResult match(const HashSequence& prefix_hashes,
                            uint32_t max_allowed_pos = std::numeric_limits<uint32_t>::max()) const {
    SnapshotMatchResult res{};
    if (block_size_tokens_ == 0 || prefix_hashes.size() == 0) {
      return res;
    }

    const size_t max_blocks_by_pos =
        static_cast<size_t>(max_allowed_pos / block_size_tokens_);
    const size_t rightmost_blocks = std::min<size_t>(prefix_hashes.size(), max_blocks_by_pos);
    if (rightmost_blocks == 0) {
      return res;
    }

    for (size_t b = rightmost_blocks; b >= 1; --b) {
      const PrefixHash128 h = prefix_hashes[b - 1U];
      ++res.hashes_read;

      auto it = hash_to_node_.find(h);
      if (it == hash_to_node_.end()) {
        continue;
      }
      const SnapshotNode* node = get_node(it->second);
      if (node == nullptr || !is_resumable(*node) || node->block_pos != static_cast<uint32_t>(b)) {
        continue;
      }

      res.hit = true;
      res.node_id = node->id;
      res.matched_blocks = node->block_pos;
      res.matched_tokens = node->token_pos;
      res.kv_blocks = assemble_kv_chain(node->id);
      res.gdp_state_block = node->gdp_state_block;
      res.gdp_state_checksum = node->gdp_state_checksum;
      return res;
    }

    return res;
  }

  // Assemble the full root-to-node KV block chain by walking parent_id links.
  std::vector<BlockId> assemble_kv_chain(NodeId node_id) const {
    const SnapshotNode* n = get_node(node_id);
    if (!n || n->is_root()) return {};
    // Block position is the exact full-chain length. Fill each incremental
    // segment backwards directly into its final destination.
    std::vector<BlockId> out(n->block_pos);
    size_t remaining = out.size();
    while (n && !n->is_root()) {
      const auto& inc = n->incremental_kv_blocks;
      if (n->block_pos != remaining || inc.empty() || inc.size() > remaining) return {};
      remaining -= inc.size();
      std::copy(inc.begin(), inc.end(), out.begin()+static_cast<std::ptrdiff_t>(remaining));
      if (n->parent_id == kSnapshotRootNodeId || n->parent_id == kInvalidNodeId) break;
      n = get_node(n->parent_id);
      if (!n) return {};
    }
    if (remaining != 0) return {};
    return out;
  }

  // Pin a matched snapshot node: removes it from eviction queues and increments pin_count.
  bool pin_hit(NodeId node_id) {
    auto it = nodes_.find(node_id);
    if (it == nodes_.end() || it->second.is_root() || !is_resumable(it->second)) {
      return false;
    }
    SnapshotNode& node = it->second;
    if (node.pin_count == 0U) {
      remove_from_eviction_queue(node);
    }
    ++node.pin_count;
    return true;
  }

  // Release a pin on a snapshot node. When the last pin leaves, returns the node to the
  // MRU end of Queue 2 (or Queue 1 if superseded).
  bool release(NodeId node_id) {
    auto it = nodes_.find(node_id);
    if (it == nodes_.end() || it->second.is_root() || it->second.pin_count == 0U) {
      return false;
    }
    SnapshotNode& node = it->second;
    --node.pin_count;
    if (node.pin_count == 0U) {
      if (is_resumable(node)) {
        if (node.superseded) {
          push_to_superseded_fifo(node);
        } else {
          push_to_eligible_lru_mru(node);
        }
      } else if (node.children.empty()) {
        // Unpinned, non-resumable leaf: prune immediately.
        uint32_t dummy_kv = 0;
        uint32_t dummy_pruned = 0;
        prune_leaf_and_kv_only_ancestors(node.id, dummy_kv, dummy_pruned);
      }
    }
    return true;
  }

  // Commit a single snapshot candidate into the tree.
  // If `prefix_hashes` is non-empty and `parent_hint_id` is unset/invalid, discovers the deepest
  // existing ancestor (including KV-only ancestors) to share its KV blocks.
  SnapshotCommitResult commit_snapshot(const SnapshotCandidate& cand,
                                       const std::vector<PrefixHash128>* prefix_hashes = nullptr) {
    SnapshotCommitResult res{};
    if (block_size_tokens_ == 0 || cand.token_pos == 0 ||
        (cand.token_pos % block_size_tokens_) != 0U) {
      res.error = "Snapshot token_pos must be a positive multiple of block_size_tokens.";
      return res;
    }
    const uint32_t block_pos = cand.token_pos / block_size_tokens_;
    if (cand.full_kv_blocks.size() != static_cast<size_t>(block_pos)) {
      res.error = "full_kv_blocks length does not match token_pos / block_size_tokens.";
      return res;
    }
    if (require_gdp_state_ || cand.gdp_state_block != kInvalidBlockId) {
      const PoolBlock* sb = pool_.get_block(cand.gdp_state_block);
      if (sb == nullptr || !sb->allocated || sb->kind != BlockKind::GdpState) {
        res.error = "Invalid or unallocated GDP state block for hybrid snapshot.";
        return res;
      }
    }

    // Check if a node already exists at this exact prefix_hash.
    auto existing_it = hash_to_node_.find(cand.prefix_hash);
    if (existing_it != hash_to_node_.end()) {
      SnapshotNode& existing = nodes_.at(existing_it->second);
      if (existing.block_pos != block_pos) {
        res.error = "Hash collision with mismatched block_pos.";
        return res;
      }
      if (is_resumable(existing)) {
        // Pure duplicate commit: refresh LRU recency if in Queue 2.
        if (existing.pin_count == 0U && existing.queue_kind == EvictionQueueKind::EligibleLru) {
          remove_from_eviction_queue(existing);
          push_to_eligible_lru_mru(existing);
        }
        res.ok = true;
        res.node_id = existing.id;
        res.parent_id = existing.parent_id;
        res.was_duplicate = true;
        return res;
      }

      // Existing node is a KV-only ancestor whose GDP state was previously evicted.
      // Verify the supplied KV chain matches the existing node's chain before re-attaching GDP state.
      const auto existing_kv = assemble_kv_chain(existing.id);
      if (existing_kv != cand.full_kv_blocks) {
        res.error = "KV block chain mismatch when re-attaching GDP state to existing ancestor.";
        return res;
      }
      if (cand.gdp_state_block != kInvalidBlockId) {
        if (!pool_.retain_cache(cand.gdp_state_block)) {
          res.error = "Failed to retain GDP state block on existing KV-only ancestor.";
          return res;
        }
        existing.gdp_state_block = cand.gdp_state_block;
        existing.gdp_state_checksum = cand.gdp_state_checksum;
        res.newly_cached_state_blocks = 1U;
      }
      if (existing.pin_count == 0U && is_resumable(existing)) {
        if (existing.superseded) {
          push_to_superseded_fifo(existing);
        } else {
          push_to_eligible_lru_mru(existing);
        }
      }
      res.ok = true;
      res.node_id = existing.id;
      res.parent_id = existing.parent_id;
      res.reattached_gdp_state = true;
      return res;
    }

    // Resolve parent node (deepest ancestor with block_pos < this block_pos).
    NodeId parent_id = kSnapshotRootNodeId;
    if (cand.parent_hint_id != kInvalidNodeId) {
      const SnapshotNode* hint = get_node(cand.parent_hint_id);
      const bool hash_ok =
          (hint != nullptr) &&
          (hint->block_pos == 0U || prefix_hashes == nullptr ||
           (hint->block_pos <= prefix_hashes->size() &&
            hint->prefix_hash == (*prefix_hashes)[static_cast<size_t>(hint->block_pos - 1U)]));
      if (hint != nullptr && hint->block_pos < block_pos && hash_ok) {
        const auto hint_kv = assemble_kv_chain(hint->id);
        const bool kv_prefix_ok =
            hint_kv.size() <= cand.full_kv_blocks.size() &&
            std::equal(hint_kv.begin(), hint_kv.end(), cand.full_kv_blocks.begin());
        if (kv_prefix_ok) {
          parent_id = hint->id;
        }
      }
    }
    if (prefix_hashes != nullptr && prefix_hashes->size() >= static_cast<size_t>(block_pos)) {
      const uint32_t hint_pos = nodes_.at(parent_id).block_pos;
      for (uint32_t b = block_pos - 1U; b > hint_pos; --b) {
        auto pit = hash_to_node_.find((*prefix_hashes)[static_cast<size_t>(b - 1U)]);
        if (pit != hash_to_node_.end()) {
          const SnapshotNode& pnode = nodes_.at(pit->second);
          if (pnode.block_pos == b) {
            parent_id = pnode.id;
            break;
          }
        }
      }
    }

    SnapshotNode& parent = nodes_.at(parent_id);
    const uint32_t parent_blocks = parent.block_pos;
    const size_t inc_count = static_cast<size_t>(block_pos - parent_blocks);

    // Validate all incremental KV blocks before mutating pool state.
    for (size_t i = parent_blocks; i < static_cast<size_t>(block_pos); ++i) {
      const PoolBlock* kb = pool_.get_block(cand.full_kv_blocks[i]);
      if (kb == nullptr || !kb->allocated || kb->kind != BlockKind::DsaKv) {
        res.error = "Invalid or unallocated DSA KV block in snapshot candidate.";
        return res;
      }
    }

    // Retain incremental KV blocks and optional GDP state block in SnapshotBlockPool.
    std::vector<BlockId> inc_kv;
    inc_kv.reserve(inc_count);
    for (size_t i = parent_blocks; i < static_cast<size_t>(block_pos); ++i) {
      const BlockId bid = cand.full_kv_blocks[i];
      pool_.retain_cache(bid);
      inc_kv.push_back(bid);
    }

    uint32_t retained_state = 0;
    if (cand.gdp_state_block != kInvalidBlockId) {
      if (!pool_.retain_cache(cand.gdp_state_block)) {
        for (BlockId bid : inc_kv) {
          pool_.release_cache(bid);
        }
        res.error = "Failed to retain GDP state block in pool.";
        return res;
      }
      retained_state = 1U;
    }

    // Create and link the new SnapshotNode.
    const NodeId new_id = next_node_id_++;
    SnapshotNode node{};
    node.id = new_id;
    node.parent_id = parent_id;
    node.prefix_hash = cand.prefix_hash;
    node.token_pos = cand.token_pos;
    node.block_pos = block_pos;
    node.incremental_kv_blocks = std::move(inc_kv);
    node.gdp_state_block = cand.gdp_state_block;
    node.gdp_state_checksum = cand.gdp_state_checksum;

    auto [ins_it, inserted] = nodes_.emplace(new_id, std::move(node));
    (void)inserted;
    SnapshotNode& inserted_node = ins_it->second;
    parent.children.push_back(new_id);
    hash_to_node_.emplace(inserted_node.prefix_hash, new_id);

    // Put new resumable node at MRU end of Queue 2.
    if (is_resumable(inserted_node)) {
      push_to_eligible_lru_mru(inserted_node);
      // 2-Queue Superseded rule (vllm#74749):
      // When T3 extends T2 (whose parent is T1), T2 stays in Queue 2 (LRU fallback)
      // while grandparent T1 is demoted to Queue 1 (Superseded FIFO).
      maybe_mark_grandparent_superseded(parent);
    }

    res.ok = true;
    res.node_id = new_id;
    res.parent_id = parent_id;
    res.newly_cached_kv_blocks = static_cast<uint32_t>(inc_count);
    res.newly_cached_state_blocks = retained_state;
    return res;
  }

  // Evict a single eligible snapshot:
  //   Priority 1: Queue 1 (Superseded GDP recurrent states, FIFO).
  //   Priority 2: Queue 2 (Eligible snapshots, LRU).
  // If the victim has children, only its GDP state block is released while its KV blocks are
  // preserved for sibling/child branches. If the victim is a leaf, it is removed and any
  // now-childless, unpinned, KV-only ancestors are pruned recursively.
  EvictionStepResult evict_one() {
    EvictionStepResult step{};
    NodeId victim_id = kInvalidNodeId;

    auto pick_victim = [&](const std::list<NodeId>& q) -> NodeId {
      for (NodeId nid : q) {
        const SnapshotNode& n = nodes_.at(nid);
        if (!require_gdp_state_ && !n.children.empty() && n.gdp_state_block == kInvalidBlockId) {
          continue;
        }
        return nid;
      }
      return kInvalidNodeId;
    };
    victim_id = pick_victim(superseded_fifo_);
    if (victim_id != kInvalidNodeId) {
      step.from_queue = EvictionQueueKind::SupersededFifo;
    } else {
      victim_id = pick_victim(eligible_lru_);
      if (victim_id != kInvalidNodeId) {
        step.from_queue = EvictionQueueKind::EligibleLru;
      } else {
        return step;
      }
    }

    SnapshotNode& victim = nodes_.at(victim_id);
    remove_from_eviction_queue(victim);

    step.evicted = true;
    step.victim_node_id = victim_id;

    // Release victim's GDP state block if present.
    if (victim.gdp_state_block != kInvalidBlockId) {
      bool freed = false;
      pool_.release_cache(victim.gdp_state_block, &freed);
      victim.gdp_state_block = kInvalidBlockId;
      victim.gdp_state_checksum = 0;
      if (freed) {
        step.freed_state_blocks += 1U;
      }
    }

    // If victim has children, keep it as a KV-only ancestor so sibling/child branches retain
    // their shared KV blocks intact.
    if (!victim.children.empty()) {
      step.preserved_kv_for_children = true;
      if (victim.pin_count == 0U && is_resumable(victim)) {
        if (victim.superseded) {
          push_to_superseded_fifo(victim);
        } else {
          push_to_eligible_lru_mru(victim);
        }
      }
      return step;
    }

    // Victim is a leaf: remove it and prune any now-childless KV-only ancestors.
    prune_leaf_and_kv_only_ancestors(victim_id, step.freed_kv_blocks, step.pruned_nodes);
    return step;
  }

  // Evict until at least `blocks_needed` blocks of `target_kind` are freed (or queues exhaust).
  SnapshotEvictSummary evict(uint32_t blocks_needed, BlockKind target_kind = BlockKind::Any) {
    SnapshotEvictSummary sum{};
    if (blocks_needed == 0) return sum;

    uint32_t reclaimed = 0;
    while (reclaimed < blocks_needed) {
      const EvictionStepResult step = evict_one();
      if (!step.evicted) break;

      ++sum.steps;
      if (step.from_queue == EvictionQueueKind::SupersededFifo) {
        ++sum.evicted_from_superseded_fifo;
      } else if (step.from_queue == EvictionQueueKind::EligibleLru) {
        ++sum.evicted_from_eligible_lru;
      }
      sum.freed_kv_blocks += step.freed_kv_blocks;
      sum.freed_state_blocks += step.freed_state_blocks;
      sum.pruned_nodes += step.pruned_nodes;

      if (target_kind == BlockKind::DsaKv) {
        reclaimed += step.freed_kv_blocks;
      } else if (target_kind == BlockKind::GdpState) {
        reclaimed += step.freed_state_blocks;
      } else {
        reclaimed += step.freed_kv_blocks + step.freed_state_blocks;
      }
    }
    return sum;
  }

  // Self-audit verifying:
  //   1. Root and bidirectional parent/child tree integrity (acyclic, all reachable).
  //   2. Every resumable node has an intact parent KV chain of length `block_pos` with all
  //      blocks allocated in `SnapshotBlockPool`.
  //   3. No unpinned, childless, non-resumable orphan nodes exist.
  //   4. Exact 2-queue eviction membership (Queue 1 + Queue 2 == unpinned resumable nodes).
  //   5. Exact `cache_held` and `ref_cnt == 0 && !cache_held` invariants in `SnapshotBlockPool`.
  bool check_invariants(std::string* reason = nullptr) const {
    const SnapshotNode* root = get_node(kSnapshotRootNodeId);
    if (root == nullptr || !root->is_root() || root->parent_id != kInvalidNodeId ||
        root->token_pos != 0U || root->block_pos != 0U || !root->incremental_kv_blocks.empty() ||
        root->gdp_state_block != kInvalidBlockId || root->pin_count != 0U ||
        root->queue_kind != EvictionQueueKind::None) {
      if (reason) *reason = "Root SnapshotNode invariant violated";
      return false;
    }

    // Walk reachable tree from root and verify parent/child links and block_pos arithmetic.
    std::unordered_set<NodeId> visited;
    std::vector<NodeId> stack;
    stack.push_back(kSnapshotRootNodeId);
    visited.insert(kSnapshotRootNodeId);

    std::unordered_map<BlockId, uint32_t> expected_cache_held;
    size_t expected_q1 = 0;
    size_t expected_q2 = 0;

    while (!stack.empty()) {
      const NodeId nid = stack.back();
      stack.pop_back();
      const SnapshotNode* node = get_node(nid);
      if (node == nullptr) {
        if (reason) *reason = "Dangling child NodeId in SnapshotIndex";
        return false;
      }

      if (!node->is_root()) {
        const SnapshotNode* parent = get_node(node->parent_id);
        if (parent == nullptr) {
          if (reason) *reason = "Node has invalid parent_id";
          return false;
        }
        const uint32_t expected_bp =
            parent->block_pos + static_cast<uint32_t>(node->incremental_kv_blocks.size());
        if (node->block_pos != expected_bp ||
            node->token_pos != node->block_pos * block_size_tokens_) {
          if (reason) *reason = "Node block_pos / token_pos inconsistent with parent";
          return false;
        }

        auto hit = hash_to_node_.find(node->prefix_hash);
        if (hit == hash_to_node_.end() || hit->second != node->id) {
          if (reason) *reason = "hash_to_node_ out of sync with live SnapshotNode";
          return false;
        }

        for (BlockId kv_id : node->incremental_kv_blocks) {
          const PoolBlock* kb = pool_.get_block(kv_id);
          if (kb == nullptr || !kb->allocated || kb->kind != BlockKind::DsaKv ||
              kb->cache_held == 0U) {
            if (reason) *reason = "Node incremental KV block invalid or not cache_held";
            return false;
          }
          ++expected_cache_held[kv_id];
        }

        if (node->gdp_state_block != kInvalidBlockId) {
          const PoolBlock* sb = pool_.get_block(node->gdp_state_block);
          if (sb == nullptr || !sb->allocated || sb->kind != BlockKind::GdpState ||
              sb->cache_held == 0U) {
            if (reason) *reason = "Node GDP state block invalid or not cache_held";
            return false;
          }
          ++expected_cache_held[node->gdp_state_block];
        }

        const bool resumable = is_resumable(*node);
        if (resumable) {
          // Verify full parent KV chain is intact and matches block_pos.
          const std::vector<BlockId> chain = assemble_kv_chain(node->id);
          if (chain.size() != static_cast<size_t>(node->block_pos)) {
            if (reason) *reason = "Resumable node has broken parent KV chain";
            return false;
          }
          for (BlockId kv_id : chain) {
            const PoolBlock* kb = pool_.get_block(kv_id);
            if (kb == nullptr || !kb->allocated || kb->kind != BlockKind::DsaKv ||
                kb->cache_held == 0U) {
              if (reason) *reason = "Resumable node ancestor KV block invalid";
              return false;
            }
          }

          if (node->pin_count > 0U) {
            if (node->queue_kind != EvictionQueueKind::None) {
              if (reason) *reason = "Pinned node must not be in any eviction queue";
              return false;
            }
          } else {
            if (node->queue_kind == EvictionQueueKind::SupersededFifo) {
              ++expected_q1;
            } else if (node->queue_kind == EvictionQueueKind::EligibleLru) {
              ++expected_q2;
            } else {
              if (reason) *reason = "Unpinned resumable node missing from eviction queues";
              return false;
            }
          }
        } else {
          // Non-resumable node must not be in any eviction queue and must have children or a pin.
          if (node->queue_kind != EvictionQueueKind::None) {
            if (reason) *reason = "Non-resumable node must not be in any eviction queue";
            return false;
          }
          if (node->children.empty() && node->pin_count == 0U) {
            if (reason) *reason = "Orphan unpinned non-resumable leaf was not pruned";
            return false;
          }
        }
      }

      std::unordered_set<NodeId> child_seen;
      for (NodeId cid : node->children) {
        if (!child_seen.insert(cid).second) {
          if (reason) *reason = "Duplicate child NodeId in parent->children";
          return false;
        }
        const SnapshotNode* child = get_node(cid);
        if (child == nullptr || child->parent_id != node->id) {
          if (reason) *reason = "Child parent_id mismatch";
          return false;
        }
        if (!visited.insert(cid).second) {
          if (reason) *reason = "Cycle detected in SnapshotIndex tree";
          return false;
        }
        stack.push_back(cid);
      }
    }

    if (visited.size() != nodes_.size()) {
      if (reason) *reason = "Unreachable nodes present in SnapshotIndex";
      return false;
    }
    if (hash_to_node_.size() + 1U != nodes_.size()) {
      if (reason) *reason = "hash_to_node_ size mismatch";
      return false;
    }

    // Verify Queue 1 (Superseded FIFO) and Queue 2 (Eligible LRU) contents.
    if (superseded_fifo_.size() != expected_q1 || eligible_lru_.size() != expected_q2) {
      if (reason) *reason = "Eviction queue size mismatch";
      return false;
    }
    std::unordered_set<NodeId> seen_in_queues;
    for (auto it = superseded_fifo_.begin(); it != superseded_fifo_.end(); ++it) {
      const SnapshotNode* n = get_node(*it);
      if (n == nullptr || n->queue_kind != EvictionQueueKind::SupersededFifo ||
          n->queue_it != it || n->pin_count != 0U || !is_resumable(*n)) {
        if (reason) *reason = "Corrupt entry in Queue 1 (SupersededFifo)";
        return false;
      }
      if (!seen_in_queues.insert(*it).second) {
        if (reason) *reason = "Duplicate NodeId in eviction queues";
        return false;
      }
    }
    for (auto it = eligible_lru_.begin(); it != eligible_lru_.end(); ++it) {
      const SnapshotNode* n = get_node(*it);
      if (n == nullptr || n->queue_kind != EvictionQueueKind::EligibleLru ||
          n->queue_it != it || n->pin_count != 0U || !is_resumable(*n)) {
        if (reason) *reason = "Corrupt entry in Queue 2 (EligibleLru)";
        return false;
      }
      if (!seen_in_queues.insert(*it).second) {
        if (reason) *reason = "Duplicate NodeId in eviction queues";
        return false;
      }
    }

    // Verify SnapshotBlockPool exact cache_held and free invariants.
    return pool_.verify_pool_invariants(expected_cache_held, reason);
  }

 private:
  void init_root() {
    SnapshotNode root{};
    root.id = kSnapshotRootNodeId;
    root.parent_id = kInvalidNodeId;
    root.token_pos = 0;
    root.block_pos = 0;
    nodes_.emplace(kSnapshotRootNodeId, std::move(root));
  }

  void push_to_superseded_fifo(SnapshotNode& node) {
    if (node.queue_kind != EvictionQueueKind::None) {
      remove_from_eviction_queue(node);
    }
    superseded_fifo_.push_back(node.id);
    node.queue_it = std::prev(superseded_fifo_.end());
    node.queue_kind = EvictionQueueKind::SupersededFifo;
  }

  void push_to_eligible_lru_mru(SnapshotNode& node) {
    if (node.queue_kind != EvictionQueueKind::None) {
      remove_from_eviction_queue(node);
    }
    eligible_lru_.push_back(node.id);
    node.queue_it = std::prev(eligible_lru_.end());
    node.queue_kind = EvictionQueueKind::EligibleLru;
  }

  void remove_from_eviction_queue(SnapshotNode& node) {
    if (node.queue_kind == EvictionQueueKind::SupersededFifo) {
      superseded_fifo_.erase(node.queue_it);
    } else if (node.queue_kind == EvictionQueueKind::EligibleLru) {
      eligible_lru_.erase(node.queue_it);
    }
    node.queue_kind = EvictionQueueKind::None;
  }

  // If `parent` is non-root and has a non-root parent `grandparent` (e.g., T1 when T3 commits
  // under T2), mark `grandparent` superseded and move it to Queue 1 (Superseded FIFO) if unpinned.
  void maybe_mark_grandparent_superseded(const SnapshotNode& parent) {
    if (parent.is_root() || parent.parent_id == kInvalidNodeId ||
        parent.parent_id == kSnapshotRootNodeId) {
      return;
    }
    auto gp_it = nodes_.find(parent.parent_id);
    if (gp_it == nodes_.end()) return;
    SnapshotNode& gp = gp_it->second;
    if (!is_resumable(gp) || gp.superseded) return;

    gp.superseded = true;
    if (gp.pin_count == 0U && gp.queue_kind == EvictionQueueKind::EligibleLru) {
      remove_from_eviction_queue(gp);
      push_to_superseded_fifo(gp);
    }
  }

  void prune_leaf_and_kv_only_ancestors(NodeId leaf_id,
                                        uint32_t& freed_kv_blocks_out,
                                        uint32_t& pruned_nodes_out) {
    NodeId cur_id = leaf_id;
    while (cur_id != kInvalidNodeId && cur_id != kSnapshotRootNodeId) {
      auto it = nodes_.find(cur_id);
      if (it == nodes_.end()) break;
      SnapshotNode& node = it->second;
      if (!node.children.empty() || node.pin_count > 0U || is_resumable(node)) {
        break;
      }

      const NodeId parent_id = node.parent_id;
      for (BlockId kv_id : node.incremental_kv_blocks) {
        bool freed = false;
        pool_.release_cache(kv_id, &freed);
        if (freed) {
          ++freed_kv_blocks_out;
        }
      }

      hash_to_node_.erase(node.prefix_hash);
      if (parent_id != kInvalidNodeId) {
        auto pit = nodes_.find(parent_id);
        if (pit != nodes_.end()) {
          auto& siblings = pit->second.children;
          siblings.erase(std::remove(siblings.begin(), siblings.end(), cur_id), siblings.end());
        }
      }

      nodes_.erase(it);
      ++pruned_nodes_out;
      cur_id = parent_id;
    }
  }

  SnapshotBlockPool& pool_;
  uint32_t block_size_tokens_ = 64;
  bool require_gdp_state_ = true;

  std::unordered_map<NodeId, SnapshotNode> nodes_;
  std::unordered_map<PrefixHash128, NodeId, PrefixHash128Hash> hash_to_node_;
  std::list<NodeId> superseded_fifo_; // Queue 1 (front = oldest superseded)
  std::list<NodeId> eligible_lru_;    // Queue 2 (front = LRU, back = MRU)

  NodeId next_node_id_ = kSnapshotRootNodeId + 1U;
};

// ============================================================================
// SnapshotPrefixCache (Top-level manager for Block vs Snapshot mode)
// ============================================================================

class SnapshotPrefixCache {
 public:
  explicit SnapshotPrefixCache(const SnapshotPrefixCacheConfig& cfg = SnapshotPrefixCacheConfig{})
      : cfg_(cfg),
        pool_(cfg.max_kv_blocks, cfg.max_state_blocks),
        index_(pool_, cfg.block_size_tokens, cfg.require_gdp_state) {
    std::string err;
    config_valid_ = validate_snapshot_cache_config(cfg_, &err);
  }

  bool is_valid() const noexcept { return config_valid_; }
  const SnapshotPrefixCacheConfig& config() const noexcept { return cfg_; }
  PrefixCachingMode mode() const noexcept { return cfg_.mode; }
  uint32_t block_size_tokens() const noexcept { return cfg_.block_size_tokens; }
  const SnapshotCacheStats& stats() const noexcept { return stats_; }

  SnapshotBlockPool& pool() noexcept { return pool_; }
  const SnapshotBlockPool& pool() const noexcept { return pool_; }
  SnapshotIndex& index() noexcept { return index_; }
  const SnapshotIndex& index() const noexcept { return index_; }

  // Allocate a DSA KV block (auto-evicting from cache if pool is full).
  BlockId allocate_kv_block() {
    if (!config_valid_) return kInvalidBlockId;
    BlockId id = pool_.allocate(BlockKind::DsaKv);
    if (id != kInvalidBlockId) return id;
    evict(1U, BlockKind::DsaKv);
    return pool_.allocate(BlockKind::DsaKv);
  }

  // Allocate a GDP recurrent state block (auto-evicting from cache if pool is full).
  BlockId allocate_state_block() {
    if (!config_valid_) return kInvalidBlockId;
    BlockId id = pool_.allocate(BlockKind::GdpState);
    if (id != kInvalidBlockId) return id;
    evict(1U, BlockKind::GdpState);
    return pool_.allocate(BlockKind::GdpState);
  }

  // Match rightmost resumable snapshot at or before `max_allowed_pos` tokens.
  // Works with std::vector<PrefixHash128> or any custom random-access hash sequence.
  template <typename HashSequence>
  SnapshotMatchResult match(const HashSequence& prefix_hashes,
                            uint32_t max_allowed_pos = std::numeric_limits<uint32_t>::max()) {
    SnapshotMatchResult res{};
    if (!config_valid_) {
      ++stats_.match_misses;
      return res;
    }
    res = index_.match(prefix_hashes, max_allowed_pos);
    stats_.total_hashes_read += res.hashes_read;
    if (res.hit) {
      ++stats_.match_hits;
    } else {
      ++stats_.match_misses;
    }
    return res;
  }

  // Pin a matched snapshot node (removes from eviction queues, increments pin_count).
  bool pin_hit(NodeId node_id) {
    if (!config_valid_) return false;
    return index_.pin_hit(node_id);
  }

  // Release a pin on a snapshot node (returns to MRU end of Queue 2 when last pin leaves).
  bool release(NodeId node_id) {
    if (!config_valid_) return false;
    return index_.release(node_id);
  }

  // Commit a standalone snapshot candidate directly into the index.
  SnapshotCommitResult commit_snapshot(const SnapshotCandidate& cand,
                                       const std::vector<PrefixHash128>* prefix_hashes = nullptr) {
    SnapshotCommitResult res{};
    if (!config_valid_) {
      res.error = "SnapshotPrefixCache configuration is invalid.";
      return res;
    }
    res = index_.commit_snapshot(cand, prefix_hashes);
    if (res.ok) {
      if (res.was_duplicate) {
        ++stats_.duplicate_commits;
      } else {
        ++stats_.commits;
      }
    }
    return res;
  }

  // Commit prefill boundary snapshot AND (in PrefixCachingMode::Snapshot) the latest completed
  // decode-boundary candidate snapshot, then release request block refs and any pinned hit node.
  RequestCommitSummary commit(const RequestSnapshotState& request_state) {
    return cache_blocks_on_free(request_state);
  }

  // vllm#74749 `cache_blocks_on_free()`: called when a request finishes generation.
  // Commits prefill boundary snapshot (if present) and latest completed decode-boundary candidate
  // (when mode == PrefixCachingMode::Snapshot), releases request refs on active blocks, and
  // unpins the matched hit node.
  RequestCommitSummary cache_blocks_on_free(const RequestSnapshotState& request_state) {
    RequestCommitSummary sum{};
    if (!config_valid_) return sum;

    const std::vector<PrefixHash128>* hashes_ptr =
        request_state.prefix_hashes.empty() ? nullptr : &request_state.prefix_hashes;

    NodeId last_committed = request_state.pinned_hit_node_id;

    // 1. Release hit pin first (no eviction runs inside cache_blocks_on_free), so the matched
    //    ancestor re-enters Queue 2 (or Queue 1 if superseded) BEFORE newly committed child
    //    snapshots are pushed to the true MRU end of Queue 2.
    if (request_state.pinned_hit_node_id != kInvalidNodeId) {
      sum.released_hit_pin = index_.release(request_state.pinned_hit_node_id);
    }

    // 2. Commit prefill boundary snapshot (both Block and Snapshot modes).
    if (request_state.has_prefill_snapshot) {
      SnapshotCandidate prefill = request_state.prefill_snapshot;
      if (prefill.parent_hint_id == kInvalidNodeId && last_committed != kInvalidNodeId) {
        prefill.parent_hint_id = last_committed;
      }
      const SnapshotCommitResult r = commit_snapshot(prefill, hashes_ptr);
      if (r.ok) {
        sum.prefill_committed = true;
        sum.prefill_node_id = r.node_id;
        last_committed = r.node_id;
      }
    }

    // 3. Commit latest completed decode-boundary candidate (Snapshot mode only).
    if (cfg_.mode == PrefixCachingMode::Snapshot && request_state.has_decode_candidate) {
      SnapshotCandidate dec = request_state.decode_candidate;
      if (dec.parent_hint_id == kInvalidNodeId && last_committed != kInvalidNodeId) {
        dec.parent_hint_id = last_committed;
      }
      const SnapshotCommitResult r = commit_snapshot(dec, hashes_ptr);
      if (r.ok) {
        sum.decode_committed = true;
        sum.decode_node_id = r.node_id;
      }
    }

    // 4. Release active request ref_cnt on KV and state blocks.
    // Blocks held by committed snapshots (cache_held > 0) remain allocated; uncached tail blocks
    // and superseded working states (cache_held == 0) are freed immediately.
    for (BlockId kv_id : request_state.active_kv_blocks) {
      bool freed = false;
      if (pool_.dec_ref(kv_id, &freed) && freed) {
        ++sum.freed_request_kv_blocks;
      }
    }
    for (BlockId st_id : request_state.active_state_blocks) {
      bool freed = false;
      if (pool_.dec_ref(st_id, &freed) && freed) {
        ++sum.freed_request_state_blocks;
      }
    }

    return sum;
  }

  // 2-Queue Eviction: drains Queue 1 (Superseded FIFO) before Queue 2 (Eligible LRU).
  SnapshotEvictSummary evict(uint32_t blocks_needed, BlockKind target_kind = BlockKind::Any) {
    SnapshotEvictSummary sum{};
    if (!config_valid_ || blocks_needed == 0) return sum;

    uint32_t reclaimed = 0;
    while (reclaimed < blocks_needed) {
      const EvictionStepResult step = index_.evict_one();
      if (!step.evicted) break;

      ++sum.steps;
      if (step.from_queue == EvictionQueueKind::SupersededFifo) {
        ++sum.evicted_from_superseded_fifo;
        ++stats_.evictions_superseded_fifo;
      } else if (step.from_queue == EvictionQueueKind::EligibleLru) {
        ++sum.evicted_from_eligible_lru;
        ++stats_.evictions_eligible_lru;
      }
      if (step.preserved_kv_for_children) {
        ++stats_.kv_preserved_state_evictions;
      }
      if (step.pruned_nodes > 1U) {
        stats_.pruned_kv_only_ancestors += (step.pruned_nodes - 1U);
      }

      sum.freed_kv_blocks += step.freed_kv_blocks;
      sum.freed_state_blocks += step.freed_state_blocks;
      sum.pruned_nodes += step.pruned_nodes;

      if (target_kind == BlockKind::DsaKv) {
        reclaimed += step.freed_kv_blocks;
      } else if (target_kind == BlockKind::GdpState) {
        reclaimed += step.freed_state_blocks;
      } else {
        reclaimed += step.freed_kv_blocks + step.freed_state_blocks;
      }
    }
    return sum;
  }

  bool check_invariants(std::string* reason = nullptr) const {
    if (cfg_.allow_disk_spill) {
      if (reason) *reason = "0-SSD invariant violated";
      return false;
    }
    return index_.check_invariants(reason);
  }

  void clear() {
    index_.clear();
    if (pool_.allocated_count(BlockKind::Any) == 0U) {
      pool_.reset(cfg_.max_kv_blocks, cfg_.max_state_blocks);
    }
    stats_ = {};
  }

 private:
  SnapshotPrefixCacheConfig cfg_;
  bool config_valid_ = false;
  SnapshotBlockPool pool_;
  SnapshotIndex index_;
  SnapshotCacheStats stats_{};
};

} // namespace strata::nemochonk
