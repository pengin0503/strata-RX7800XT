#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#include "nemochonk_quant_codec.hpp"

#if defined(__has_include)
#if __has_include("strata/common/radix_cache_core.hpp")
#include "strata/common/radix_cache_core.hpp"
#else
#include "../../include/strata/common/radix_cache_core.hpp"
#endif
#else
#include "../../include/strata/common/radix_cache_core.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <span>

namespace strata::nemochonk {

// Coupled Hybrid Prefix Cache for NemoChonk-Nano-95B-A7B on RX 7800 XT (0-SSD):
// page-aligned radix tree coupling VRAM DSA KV pages with RAM/VRAM 32-layer GDP snapshots
// under strict global LRU leaf eviction, refcount pinning, and duplicate-insert safety.

using TokenId = uint32_t;
using NodeId = uint64_t;
using DsaPageId = uint64_t;
using GdpSnapshotId = uint64_t;

inline constexpr NodeId kInvalidNodeId = 0;
inline constexpr DsaPageId kInvalidDsaPageId = 0;
inline constexpr GdpSnapshotId kInvalidGdpSnapshotId = 0;

enum class StateTier : uint8_t {
  Vram = 0, // GPU VRAM (e.g., RX 7800 XT 16 GiB)
  Ram = 1,  // Host DDR5 RAM (0-SSD: never spills to disk)
};

struct PrefixCacheConfig {
  uint32_t page_size_tokens = 64;
  bool fp8_dsa_kv = true;
  uint64_t max_vram_bytes = 512ULL * 1024ULL * 1024ULL;
  uint64_t max_ram_bytes = 2048ULL * 1024ULL * 1024ULL;
  StateTier gdp_snapshot_tier = StateTier::Ram;
  uint32_t gdp_snapshot_stride_pages = 1;
  bool allow_disk_spill = false; // 0-SSD hard invariant: must remain false
};

inline uint64_t dsa_kv_bytes_per_page(uint32_t page_size_tokens, bool fp8_dsa_kv) {
  return static_cast<uint64_t>(page_size_tokens) *
         (fp8_dsa_kv ? kDsaFp8KvBytesPerToken : (kDsaFp8KvBytesPerToken * 2ULL));
}

inline bool validate_prefix_cache_config(const PrefixCacheConfig& cfg,
                                         std::string* reason = nullptr) {
  auto fail = [&](const char* msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (cfg.allow_disk_spill) {
    return fail("0-SSD policy violation: disk spill is forbidden for NemoChonk prefix cache.");
  }
  if (cfg.page_size_tokens == 0 || cfg.page_size_tokens > kMaxPositionEmbeddings) {
    return fail("page_size_tokens must be in [1, kMaxPositionEmbeddings].");
  }
  if (cfg.gdp_snapshot_stride_pages == 0) {
    return fail("gdp_snapshot_stride_pages must be >= 1.");
  }
  return true;
}

struct TokenChunkView {
  const TokenId* data;
  size_t size;
  uint64_t hash;
  TokenChunkView(const TokenId* p, size_t n) noexcept
    : data(p), size(n), hash(strata::common::hash_token_chunk_splitmix64(p,n)) {}
};

struct TokenChunkKey {
  std::vector<TokenId> tokens;
  uint64_t hash = 0;

  TokenChunkKey() = default;
  TokenChunkKey(const TokenId* data, size_t count) : tokens(data, data + count) {
    hash = compute_hash(tokens);
  }

  static uint64_t compute_hash(const std::vector<TokenId>& toks) noexcept {
    return strata::common::hash_token_chunk_splitmix64(toks.data(), toks.size());
  }

  bool operator==(const TokenChunkKey& other) const {
    return hash == other.hash && tokens == other.tokens;
  }
};

struct TokenChunkKeyHash {
  using is_transparent = void;
  size_t operator()(TokenChunkView key) const noexcept { return static_cast<size_t>(key.hash); }
  size_t operator()(const TokenChunkKey& key) const noexcept {
    return static_cast<size_t>(key.hash);
  }
};

struct TokenChunkEqual {
  using is_transparent = void;
  bool operator()(const TokenChunkKey& a, const TokenChunkKey& b) const noexcept { return a == b; }
  bool operator()(const TokenChunkKey& a, TokenChunkView b) const noexcept {
    return a.hash == b.hash && a.tokens.size() == b.size &&
      std::equal(a.tokens.begin(), a.tokens.end(), b.data);
  }
  bool operator()(TokenChunkView a, const TokenChunkKey& b) const noexcept { return (*this)(b,a); }
};

struct PrefixCacheStats {
  uint64_t vram_dsa_kv_bytes = 0;
  uint64_t vram_gdp_state_bytes = 0;
  uint64_t ram_gdp_state_bytes = 0;
  uint64_t live_nodes = 0;
  uint64_t live_dsa_pages = 0;
  uint64_t live_gdp_snapshots = 0;
  uint64_t pinned_nodes = 0;
  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;
  uint64_t evictions = 0;
  uint64_t duplicate_inserts = 0;
  uint64_t rejected_inserts = 0;

  uint64_t vram_used_bytes() const { return vram_dsa_kv_bytes + vram_gdp_state_bytes; }
  uint64_t ram_used_bytes() const { return ram_gdp_state_bytes; }
  uint64_t total_used_bytes() const { return vram_used_bytes() + ram_used_bytes(); }
};

struct PrefixInsertResult {
  bool ok = false;
  NodeId leaf_node_id = kInvalidNodeId;
  uint32_t aligned_pages = 0;
  uint32_t aligned_tokens = 0;
  uint32_t reused_pages = 0;
  uint32_t inserted_new_pages = 0;
  uint32_t attached_new_gdp_snapshots = 0;
  bool was_duplicate = false;
  std::vector<DsaPageId> dsa_kv_page_table;
  GdpSnapshotId gdp_snapshot_id = kInvalidGdpSnapshotId;
  StateTier gdp_snapshot_tier = StateTier::Ram;
  std::string error;
};

struct PrefixMatchResult {
  bool hit = false;
  NodeId matched_node_id = kInvalidNodeId;
  uint32_t matched_pages = 0;
  uint32_t matched_tokens = 0;
  std::vector<DsaPageId> dsa_kv_page_table;
  GdpSnapshotId gdp_snapshot_id = kInvalidGdpSnapshotId;
  StateTier gdp_snapshot_tier = StateTier::Ram;
  uint64_t gdp_state_checksum = 0;
  bool pinned = false;
};

class CoupledHybridPrefixCache {
 public:
  // Move-only RAII lease that unpins a matched prefix node on scope exit.
  class PrefixLease {
   public:
    PrefixLease() = default;
    PrefixLease(CoupledHybridPrefixCache* cache, NodeId node_id)
        : cache_(cache), node_id_(node_id) {}
    PrefixLease(const PrefixLease&) = delete;
    PrefixLease& operator=(const PrefixLease&) = delete;

    PrefixLease(PrefixLease&& other) noexcept
        : cache_(std::exchange(other.cache_, nullptr)),
          node_id_(std::exchange(other.node_id_, kInvalidNodeId)) {}

    PrefixLease& operator=(PrefixLease&& other) noexcept {
      if (this != &other) {
        release();
        cache_ = std::exchange(other.cache_, nullptr);
        node_id_ = std::exchange(other.node_id_, kInvalidNodeId);
      }
      return *this;
    }

    ~PrefixLease() { release(); }

    bool active() const { return cache_ != nullptr && node_id_ != kInvalidNodeId; }
    NodeId node_id() const { return node_id_; }

    void release() {
      if (active()) {
        cache_->release_pin(node_id_);
        cache_ = nullptr;
        node_id_ = kInvalidNodeId;
      }
    }

   private:
    CoupledHybridPrefixCache* cache_ = nullptr;
    NodeId node_id_ = kInvalidNodeId;
  };

  explicit CoupledHybridPrefixCache(const PrefixCacheConfig& cfg = PrefixCacheConfig{})
      : cfg_(cfg),
        dsa_page_bytes_(dsa_kv_bytes_per_page(cfg.page_size_tokens, cfg.fp8_dsa_kv)),
        gdp_snapshot_bytes_(kGdpTotalStateBytes) {
    config_valid_ = validate_prefix_cache_config(cfg_);
    root_ = std::make_unique<RadixNode>();
  }

  ~CoupledHybridPrefixCache() {
    // Borrowed release context belongs to the backend; it may already
    // have been destroyed. Explicit clear/evict notifies while it lives.
    release_snapshot_=nullptr;
    clear();
  }
  CoupledHybridPrefixCache(const CoupledHybridPrefixCache&) = delete;
  CoupledHybridPrefixCache& operator=(const CoupledHybridPrefixCache&) = delete;
  CoupledHybridPrefixCache(CoupledHybridPrefixCache&&) = delete;
  CoupledHybridPrefixCache& operator=(CoupledHybridPrefixCache&&) = delete;

  bool is_valid() const { return config_valid_; }
  const PrefixCacheConfig& config() const { return cfg_; }
  uint64_t dsa_page_bytes() const { return dsa_page_bytes_; }
  uint64_t gdp_snapshot_bytes() const { return gdp_snapshot_bytes_; }
  const PrefixCacheStats& stats() const { return stats_; }

  // Backend-owned snapshot storage can retire exactly with metadata. The
  // callback is nonthrowing, must not re-enter this cache, and its context
  // must outlive explicit cache operations (destruction never invokes it).
  using SnapshotReleaseFn=void(*)(void*,GdpSnapshotId) noexcept;
  void set_snapshot_release_callback(void* context,SnapshotReleaseFn fn) noexcept {
    release_context_=context;release_snapshot_=fn;
  }

  bool invalidate_snapshot(NodeId id,GdpSnapshotId snapshot) {
    const auto it=node_by_id_.find(id);
    if(it==node_by_id_.end())return false;
    auto* node=it->second;
    if(!node->has_gdp_snapshot||node->gdp_snapshot_id!=snapshot||node->ref_count!=0)return false;
    gdp_tier_bytes(node->gdp_tier)-=node->gdp_state_bytes;
    --stats_.live_gdp_snapshots;
    if(release_snapshot_)release_snapshot_(release_context_,snapshot);
    node->has_gdp_snapshot=false;
    node->gdp_snapshot_id=kInvalidGdpSnapshotId;
    node->gdp_state_bytes=0;
    node->gdp_state_checksum=0;
    return true;
  }


  // Legacy planner can materialize intermediate stride metadata. An
  // executing backend with only the terminal state must set
  // terminal_snapshot_only so imaginary intermediate states cannot hit.
  PrefixInsertResult insert_prefix(std::span<const TokenId> tokens,
                                   uint64_t terminal_gdp_checksum = 0,
                                   bool terminal_snapshot_only=false,
                                   bool include_page_table=true) {
    PrefixInsertResult res{};
    auto reject = [&](const char* msg) {
      ++stats_.rejected_inserts;
      res.error = msg;
      return res;
    };

    if (!config_valid_) {
      return reject("Prefix cache configuration is invalid (0-SSD or page size invariant violated).");
    }
    const size_t num_pages_sz = tokens.size() / static_cast<size_t>(cfg_.page_size_tokens);
    if (num_pages_sz == 0) return reject("Token sequence shorter than one DSA page (64 tokens).");
    if (num_pages_sz > static_cast<size_t>(kMaxPositionEmbeddings / cfg_.page_size_tokens)) {
      return reject("Token sequence exceeds maximum supported context length.");
    }
    const uint32_t num_pages = static_cast<uint32_t>(num_pages_sz);

    // Phase 1: Walk existing matching prefix.
    RadixNode* curr = root_.get();
    uint32_t matched_pages = 0;
    std::vector<RadixNode*> existing_path;
    existing_path.reserve(std::min<uint64_t>(num_pages,stats_.live_nodes));
    while (matched_pages < num_pages) {
      const size_t off = static_cast<size_t>(matched_pages) * cfg_.page_size_tokens;
      auto it = curr->children.find(TokenChunkView(tokens.data()+off, cfg_.page_size_tokens));
      if (it == curr->children.end()) break;
      curr = it->second.get();
      existing_path.push_back(curr);
      ++matched_pages;
    }

    const uint32_t new_pages = num_pages - matched_pages;
    uint32_t new_gdp_snapshots = 0;
    const bool need_gdp_on_existing_terminal = (new_pages == 0 && !curr->has_gdp_snapshot);
    if (need_gdp_on_existing_terminal) {
      new_gdp_snapshots = 1;
    } else if (new_pages > 0 && terminal_snapshot_only) {
      new_gdp_snapshots=1;
    } else if (new_pages > 0) {
      const uint32_t stride = cfg_.gdp_snapshot_stride_pages;
      new_gdp_snapshots = num_pages/stride - matched_pages/stride + (num_pages%stride != 0U);
    }

    if (new_pages == 0 && !need_gdp_on_existing_terminal) {
      touch_path(curr);
      ++stats_.duplicate_inserts;
      return build_insert_result(curr, num_pages, num_pages, 0, 0, true,include_page_table);
    }

    // Phase 2: Overflow-safe VRAM/RAM budget check.
    bool mul_ovf = false;
    const uint64_t needed_dsa_vram =
        checked_mul_u64(static_cast<uint64_t>(new_pages), dsa_page_bytes_, &mul_ovf);
    const uint64_t needed_gdp_bytes =
        checked_mul_u64(static_cast<uint64_t>(new_gdp_snapshots), gdp_snapshot_bytes_, &mul_ovf);
    if (mul_ovf) {
      return reject("Byte accounting overflow during insert_prefix.");
    }

    uint64_t needed_vram = needed_dsa_vram;
    uint64_t needed_ram = 0;
    if (cfg_.gdp_snapshot_tier == StateTier::Vram) {
      if (needed_vram > std::numeric_limits<uint64_t>::max() - needed_gdp_bytes) {
        return reject("VRAM byte accounting overflow during insert_prefix.");
      }
      needed_vram += needed_gdp_bytes;
    } else {
      needed_ram = needed_gdp_bytes;
    }

    if (needed_vram > cfg_.max_vram_bytes || needed_ram > cfg_.max_ram_bytes) {
      return reject("Prefix exceeds configured VRAM/RAM byte cap (0-SSD: no disk spill).");
    }

    // Temporarily pin anchor so eviction never removes the prefix being extended.
    const bool temp_pinned_anchor = (curr != root_.get());
    if (temp_pinned_anchor) pin_node_internal(curr);

    if (!can_fit_after_eviction(needed_vram, needed_ram)) {
      if (temp_pinned_anchor) unpin_node_internal(curr);
      return reject("Insufficient evictable VRAM/RAM capacity (active pinned leases hold budget).");
    }

    // Phase 3: Evict strictly LRU unpinned leaves until both budgets fit.
    auto exceeds_budget = [&]() -> bool {
      bool ovf = false;
      const uint64_t v = checked_add_u64(stats_.vram_used_bytes(), needed_vram, &ovf);
      const uint64_t r = checked_add_u64(stats_.ram_used_bytes(), needed_ram, &ovf);
      return ovf || v > cfg_.max_vram_bytes || r > cfg_.max_ram_bytes;
    };
    while (exceeds_budget()) {
      if (!evict_lru_one()) {
        if (temp_pinned_anchor) unpin_node_internal(curr);
        return reject("Internal eviction failure: unable to reclaim required bytes.");
      }
    }

    // Phase 4: Materialize new nodes and/or terminal GDP snapshot.
    const uint64_t now_tick = ++access_clock_;
    for (RadixNode* ancestor : existing_path) update_node_tick(ancestor, now_tick);
    if (need_gdp_on_existing_terminal) attach_gdp_snapshot(curr, terminal_gdp_checksum);

    for (uint32_t p = matched_pages; p < num_pages; ++p) {
      if (curr != root_.get()) remove_from_evictable(curr);

      auto child = std::make_unique<RadixNode>();
      child->node_id = next_node_id_++;
      child->parent = curr;
      const size_t off = static_cast<size_t>(p) * cfg_.page_size_tokens;
      TokenChunkKey key(tokens.data()+off, cfg_.page_size_tokens);
      child->depth_pages = p + 1U;
      child->dsa_page_id = next_dsa_page_id_++;
      child->dsa_kv_bytes = dsa_page_bytes_;
      child->last_access_tick = now_tick;

      stats_.vram_dsa_kv_bytes += child->dsa_kv_bytes;
      ++stats_.live_nodes;
      ++stats_.live_dsa_pages;

      const uint32_t depth = child->depth_pages;
      if (depth==num_pages || (!terminal_snapshot_only && depth%cfg_.gdp_snapshot_stride_pages==0U)) {
        attach_gdp_snapshot(child.get(), (depth == num_pages) ? terminal_gdp_checksum : 0ULL);
      }

      RadixNode* raw_child = child.get();
      node_by_id_[raw_child->node_id] = raw_child;
      auto [stored, inserted] = curr->children.emplace(std::move(key), std::move(child));
      (void)inserted; // new child of the previously unmatched branch
      raw_child->chunk_key=&stored->first;
      curr = raw_child;
    }

    if (temp_pinned_anchor) unpin_node_internal(existing_path.back());
    if (is_evictable_leaf(curr)) add_to_evictable(curr);

    return build_insert_result(curr, num_pages, matched_pages, new_pages, new_gdp_snapshots, false,include_page_table);
  }

  PrefixMatchResult match_prefix(std::span<const TokenId> tokens, bool pin = false,
                                 bool include_page_table=true) {
    PrefixMatchResult res{};
    const size_t num_pages_sz =
        config_valid_ ? (tokens.size() / static_cast<size_t>(cfg_.page_size_tokens)) : 0;
    if (num_pages_sz == 0) {
      ++stats_.cache_misses;
      return res;
    }

    RadixNode* curr = root_.get();
    RadixNode* best_coupled = nullptr;
    size_t best_coupled_pages = 0;
    std::vector<DsaPageId> dsa_pages;
    // Do not allocate for the entire request when only a short prefix exists.
    if(include_page_table)dsa_pages.reserve(std::min<uint64_t>(num_pages_sz, stats_.live_dsa_pages));

    for (size_t p = 0; p < num_pages_sz; ++p) {
      const size_t off = p * static_cast<size_t>(cfg_.page_size_tokens);
      auto it = curr->children.find(
          TokenChunkView(tokens.data() + off, static_cast<size_t>(cfg_.page_size_tokens)));
      if (it == curr->children.end()) break;
      curr = it->second.get();
      if(include_page_table)dsa_pages.push_back(curr->dsa_page_id);
      if (curr->has_gdp_snapshot) {
        best_coupled = curr;
        best_coupled_pages=curr->depth_pages;
      }
    }

    if (best_coupled == nullptr) {
      ++stats_.cache_misses;
      return res;
    }

    if(include_page_table)dsa_pages.resize(best_coupled_pages);
    touch_path(best_coupled);
    if (pin) pin_node_internal(best_coupled);

    ++stats_.cache_hits;
    res.hit = true;
    res.matched_node_id = best_coupled->node_id;
    res.matched_pages = best_coupled->depth_pages;
    res.matched_tokens = best_coupled->depth_pages * cfg_.page_size_tokens;
    res.dsa_kv_page_table = std::move(dsa_pages);
    res.gdp_snapshot_id = best_coupled->gdp_snapshot_id;
    res.gdp_snapshot_tier = best_coupled->gdp_tier;
    res.gdp_state_checksum = best_coupled->gdp_state_checksum;
    res.pinned = pin;
    return res;
  }

  std::pair<PrefixMatchResult, PrefixLease> acquire_prefix(std::span<const TokenId> tokens,
                                                            bool include_page_table=true) {
    PrefixMatchResult match = match_prefix(tokens, /*pin=*/true,include_page_table);
    if (!match.hit) return {std::move(match), PrefixLease{}};
    const NodeId nid = match.matched_node_id;
    return {std::move(match), PrefixLease(this, nid)};
  }

  bool pin_node(NodeId node_id) {
    auto it = node_by_id_.find(node_id);
    if (it == node_by_id_.end()) return false;
    pin_node_internal(it->second);
    return true;
  }

  bool release_pin(NodeId node_id) {
    auto it = node_by_id_.find(node_id);
    if (it == node_by_id_.end() || it->second->ref_count == 0U) return false;
    unpin_node_internal(it->second);
    return true;
  }

  uint32_t ref_count(NodeId node_id) const {
    auto it = node_by_id_.find(node_id);
    return (it == node_by_id_.end()) ? 0U : it->second->ref_count;
  }

  bool evict_lru_one() {
    const auto victim_entry = evictable_lru_.oldest();
    if (!victim_entry.has_value()) return false;
    const NodeId victim_id = victim_entry->second;
    evictable_lru_.erase(victim_entry->first, victim_entry->second);

    auto map_it = node_by_id_.find(victim_id);
    if (map_it == node_by_id_.end()) return false;
    RadixNode* victim = map_it->second;
    victim->in_evictable_lru = false;
    RadixNode* parent = victim->parent;

    stats_.vram_dsa_kv_bytes -= victim->dsa_kv_bytes;
    --stats_.live_dsa_pages;
    --stats_.live_nodes;
    if (victim->has_gdp_snapshot) {
      gdp_tier_bytes(victim->gdp_tier) -= victim->gdp_state_bytes;
      --stats_.live_gdp_snapshots;
      if(release_snapshot_)release_snapshot_(release_context_,victim->gdp_snapshot_id);
    }
    ++stats_.evictions;

    node_by_id_.erase(map_it);
    auto child_it = parent->children.find(*victim->chunk_key);
    if (child_it != parent->children.end()) {
      parent->children.erase(child_it);
    }
    if (is_evictable_leaf(parent)) add_to_evictable(parent);
    return true;
  }

  uint64_t evict_all_unpinned() {
    uint64_t count = 0;
    while (evict_lru_one()) ++count;
    return count;
  }

  void clear() {
    evictable_lru_.clear();
    node_by_id_.clear();
    // Erase leaves iteratively so a native 1M-token path cannot recurse
    // thousands of frames during cache teardown. Keys belong to map nodes;
    // rehash does not relocate them while the child is alive.
    RadixNode* node=root_.get();
    while(node) {
      if(!node->children.empty()) {node=node->children.begin()->second.get();continue;}
      if(node==root_.get())break;
      if(node->has_gdp_snapshot&&release_snapshot_)release_snapshot_(release_context_,node->gdp_snapshot_id);
      RadixNode* parent=node->parent;
      auto it=parent->children.find(*node->chunk_key);
      parent->children.erase(it);
      node=parent;
    }
    stats_.vram_dsa_kv_bytes = 0;
    stats_.vram_gdp_state_bytes = 0;
    stats_.ram_gdp_state_bytes = 0;
    stats_.live_nodes = 0;
    stats_.live_dsa_pages = 0;
    stats_.live_gdp_snapshots = 0;
    stats_.pinned_nodes = 0;
  }

  bool verify_invariants(std::string* reason = nullptr) const {
    auto fail = [&](const char* msg) {
      if (reason) *reason = msg;
      return false;
    };
    if (stats_.vram_used_bytes() > cfg_.max_vram_bytes) return fail("vram_used_bytes exceeds max_vram_bytes");
    if (stats_.ram_used_bytes() > cfg_.max_ram_bytes) return fail("ram_used_bytes exceeds max_ram_bytes");

    uint64_t walked_nodes = 0, walked_dsa_vram = 0, walked_gdp_vram = 0, walked_gdp_ram = 0;
    uint64_t walked_gdp_snaps = 0, walked_pinned = 0, walked_evictable = 0;

    std::vector<const RadixNode*> stack;
    for (const auto& kv : root_->children) {
      if(kv.second->parent!=root_.get() || kv.second->chunk_key!=&kv.first)return fail("broken root child key");
      stack.push_back(kv.second.get());
    }

    while (!stack.empty()) {
      const RadixNode* n = stack.back();
      stack.pop_back();
      ++walked_nodes;
      walked_dsa_vram += n->dsa_kv_bytes;

      if (n->has_gdp_snapshot) {
        ++walked_gdp_snaps;
        (n->gdp_tier == StateTier::Vram ? walked_gdp_vram : walked_gdp_ram) += n->gdp_state_bytes;
      }
      if (n->ref_count > 0U) ++walked_pinned;

      const bool should_be_evictable = (n->children.empty() && n->ref_count == 0U);
      if (n->in_evictable_lru != should_be_evictable) {
        return fail("in_evictable_lru flag disagrees with leaf/ref_count state");
      }
      if (should_be_evictable) {
        ++walked_evictable;
        if (!evictable_lru_.contains(n->last_access_tick, n->node_id)) {
          return fail("evictable leaf missing from evictable_lru_");
        }
      }

      auto id_it = node_by_id_.find(n->node_id);
      if (id_it == node_by_id_.end() || id_it->second != n) {
        return fail("node_by_id_ out of sync with radix tree");
      }
      for (const auto& kv : n->children) {
        if (kv.second->parent != n || kv.second->chunk_key != &kv.first) return fail("broken parent/key pointer in radix tree");
        stack.push_back(kv.second.get());
      }
    }

    if (walked_nodes != stats_.live_nodes || walked_nodes != stats_.live_dsa_pages ||
        walked_nodes != node_by_id_.size()) {
      return fail("live_nodes / live_dsa_pages / node_by_id_ mismatch");
    }
    if (walked_dsa_vram != stats_.vram_dsa_kv_bytes ||
        walked_gdp_vram != stats_.vram_gdp_state_bytes ||
        walked_gdp_ram != stats_.ram_gdp_state_bytes) {
      return fail("byte accounting mismatch against radix tree walk");
    }
    if (walked_gdp_snaps != stats_.live_gdp_snapshots) return fail("live_gdp_snapshots count mismatch");
    if (walked_pinned != stats_.pinned_nodes) return fail("pinned_nodes count mismatch");
    if (walked_evictable != evictable_lru_.size()) return fail("evictable_lru_ size mismatch");
    return true;
  }

 private:
  struct RadixNode {
    NodeId node_id = kInvalidNodeId;
    RadixNode* parent = nullptr;
    // Non-owning pointer to stable unordered_map key; one owning token buffer per page.
    const TokenChunkKey* chunk_key = nullptr;
    uint32_t depth_pages = 0;
    DsaPageId dsa_page_id = kInvalidDsaPageId;
    uint64_t dsa_kv_bytes = 0;
    bool has_gdp_snapshot = false;
    GdpSnapshotId gdp_snapshot_id = kInvalidGdpSnapshotId;
    uint64_t gdp_state_bytes = 0;
    StateTier gdp_tier = StateTier::Ram;
    uint64_t gdp_state_checksum = 0;
    uint32_t ref_count = 0;
    uint64_t last_access_tick = 0;
    bool in_evictable_lru = false;
    std::unordered_map<TokenChunkKey, std::unique_ptr<RadixNode>, TokenChunkKeyHash, TokenChunkEqual> children;
  };

  struct EvictableSubtreeSummary {
    bool has_pin = false;
    uint64_t evictable_vram = 0;
    uint64_t evictable_ram = 0;
  };

  uint64_t& gdp_tier_bytes(StateTier tier) {
    return (tier == StateTier::Vram) ? stats_.vram_gdp_state_bytes : stats_.ram_gdp_state_bytes;
  }

  bool is_evictable_leaf(const RadixNode* node) const {
    return node != root_.get() && node->children.empty() && node->ref_count == 0U;
  }

  PrefixInsertResult build_insert_result(const RadixNode* leaf, uint32_t aligned_pages,
                                         uint32_t reused_pages, uint32_t inserted_new_pages,
                                         uint32_t attached_new_gdp_snapshots,
                                         bool was_duplicate,bool include_page_table) const {
    PrefixInsertResult res{};
    res.ok = true;
    res.leaf_node_id = leaf->node_id;
    res.aligned_pages = aligned_pages;
    res.aligned_tokens = aligned_pages * cfg_.page_size_tokens;
    res.reused_pages = reused_pages;
    res.inserted_new_pages = inserted_new_pages;
    res.attached_new_gdp_snapshots = attached_new_gdp_snapshots;
    res.was_duplicate = was_duplicate;
    if(include_page_table)res.dsa_kv_page_table = collect_dsa_pages(leaf);
    res.gdp_snapshot_id = leaf->gdp_snapshot_id;
    res.gdp_snapshot_tier = leaf->gdp_tier;
    return res;
  }

  void attach_gdp_snapshot(RadixNode* node, uint64_t checksum) {
    if (node->has_gdp_snapshot) return;
    node->has_gdp_snapshot = true;
    node->gdp_snapshot_id = next_gdp_snapshot_id_++;
    node->gdp_state_bytes = gdp_snapshot_bytes_;
    node->gdp_tier = cfg_.gdp_snapshot_tier;
    node->gdp_state_checksum = checksum;
    gdp_tier_bytes(node->gdp_tier) += node->gdp_state_bytes;
    ++stats_.live_gdp_snapshots;
  }

  void add_to_evictable(RadixNode* node) {
    if (node->in_evictable_lru) return;
    evictable_lru_.insert(node->last_access_tick, node->node_id);
    node->in_evictable_lru = true;
  }

  void remove_from_evictable(RadixNode* node) {
    if (!node->in_evictable_lru) return;
    evictable_lru_.erase(node->last_access_tick, node->node_id);
    node->in_evictable_lru = false;
  }

  void update_node_tick(RadixNode* node, uint64_t new_tick) {
    if (node->in_evictable_lru) {
      evictable_lru_.update_tick(node->last_access_tick, new_tick, node->node_id);
    }
    node->last_access_tick = new_tick;
  }

  void touch_path(RadixNode* node) {
    const uint64_t new_tick = ++access_clock_;
    for (RadixNode* cur = node; cur != nullptr && cur != root_.get(); cur = cur->parent) {
      update_node_tick(cur, new_tick);
    }
  }

  void pin_node_internal(RadixNode* node) {
    if (node->ref_count == 0U) {
      remove_from_evictable(node);
      ++stats_.pinned_nodes;
    }
    ++node->ref_count;
  }

  void unpin_node_internal(RadixNode* node) {
    --node->ref_count;
    if (node->ref_count == 0U) {
      --stats_.pinned_nodes;
      if (node->children.empty()) add_to_evictable(node);
    }
  }

  std::vector<DsaPageId> collect_dsa_pages(const RadixNode* node) const {
    std::vector<DsaPageId> pages;
    pages.reserve(node->depth_pages);
    for (const RadixNode* cur = node; cur != nullptr && cur != root_.get(); cur = cur->parent) {
      pages.push_back(cur->dsa_page_id);
    }
    std::reverse(pages.begin(), pages.end());
    return pages;
  }

  EvictableSubtreeSummary summarize_evictable_subtree(const RadixNode* root_node) const {
    if (!root_node) return {};
    // Explicit postorder stack; a child summary is folded into its parent
    // immediately, not stored in a temporary hash table for every subtree.
    using ChildIter = decltype(RadixNode::children)::const_iterator;
    struct Frame { const RadixNode* node; ChildIter next; EvictableSubtreeSummary sum; };
    auto frame = [](const RadixNode* n) { return Frame{n,n->children.begin(),{n->ref_count>0U,0,0}}; };
    std::vector<Frame> stack;
    stack.push_back(frame(root_node));
    while (!stack.empty()) {
      Frame& f = stack.back();
      if (f.next != f.node->children.end()) {
        const RadixNode* child = (f.next++)->second.get();
        stack.push_back(frame(child));
        continue;
      }
      auto sum = f.sum;
      if (!sum.has_pin && f.node != root_.get()) {
        sum.evictable_vram += f.node->dsa_kv_bytes;
        if (f.node->has_gdp_snapshot)
          (f.node->gdp_tier == StateTier::Vram ? sum.evictable_vram : sum.evictable_ram) += f.node->gdp_state_bytes;
      }
      stack.pop_back();
      if (stack.empty()) return sum;
      auto& parent = stack.back().sum;
      parent.has_pin = parent.has_pin || sum.has_pin;
      parent.evictable_vram += sum.evictable_vram;
      parent.evictable_ram += sum.evictable_ram;
    }
    return {};
  }

  bool can_fit_after_eviction(uint64_t needed_vram, uint64_t needed_ram) const {
    bool ovf = false;
    const uint64_t cur_v = checked_add_u64(stats_.vram_used_bytes(), needed_vram, &ovf);
    const uint64_t cur_r = checked_add_u64(stats_.ram_used_bytes(), needed_ram, &ovf);
    if (!ovf && cur_v <= cfg_.max_vram_bytes && cur_r <= cfg_.max_ram_bytes) {
      return true;
    }
    const auto sum = summarize_evictable_subtree(root_.get());
    const uint64_t rem_v = (stats_.vram_used_bytes() >= sum.evictable_vram)
                               ? (stats_.vram_used_bytes() - sum.evictable_vram)
                               : 0ULL;
    const uint64_t rem_r = (stats_.ram_used_bytes() >= sum.evictable_ram)
                               ? (stats_.ram_used_bytes() - sum.evictable_ram)
                               : 0ULL;
    bool ovf2 = false;
    const uint64_t after_v = checked_add_u64(rem_v, needed_vram, &ovf2);
    const uint64_t after_r = checked_add_u64(rem_r, needed_ram, &ovf2);
    return !ovf2 && (after_v <= cfg_.max_vram_bytes) && (after_r <= cfg_.max_ram_bytes);
  }

  PrefixCacheConfig cfg_;
  bool config_valid_ = false;
  uint64_t dsa_page_bytes_ = 0;
  uint64_t gdp_snapshot_bytes_ = 0;
  std::unique_ptr<RadixNode> root_;
  std::unordered_map<NodeId, RadixNode*> node_by_id_;
  strata::common::LruLeafIndex evictable_lru_;
  NodeId next_node_id_ = 1;
  DsaPageId next_dsa_page_id_ = 1;
  GdpSnapshotId next_gdp_snapshot_id_ = 1;
  uint64_t access_clock_ = 0;
  PrefixCacheStats stats_{};
  void* release_context_=nullptr;
  SnapshotReleaseFn release_snapshot_=nullptr;
};

// Prompt Stability Lint Helper: detects timestamps, dates, UUIDs, Unix epochs, and dynamic IDs.
enum class StabilityIssueKind : uint8_t {
  IsoTimestamp = 0,
  DateLiteral = 1,
  TimeOfDay = 2,
  UnixEpochTimestamp = 3,
  Uuid = 4,
  RequestOrSessionId = 5,
};

struct StabilityWarning {
  StabilityIssueKind kind = StabilityIssueKind::IsoTimestamp;
  size_t byte_offset = 0;
  size_t byte_length = 0;
  std::string matched_snippet;
  std::string message;
};

struct PromptStabilityReport {
  bool stable = true;
  std::vector<StabilityWarning> warnings;
};

namespace detail {

inline bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_hex(char c) {
  return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool is_ascii_alnum(char c) {
  return is_ascii_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
inline char to_ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
inline uint32_t parse_u32(std::string_view s, size_t pos, size_t len) {
  uint32_t v = 0;
  for (size_t i = 0; i < len; ++i) v = v * 10U + static_cast<uint32_t>(s[pos + i] - '0');
  return v;
}

inline bool match_uuid_at(std::string_view s, size_t pos, size_t* out_len) {
  if (pos + 36 > s.size()) return false;
  if (pos > 0 && is_ascii_hex(s[pos - 1])) return false;
  if (pos + 36 < s.size() && is_ascii_hex(s[pos + 36])) return false;
  for (size_t i = 0; i < 36; ++i) {
    const bool dash = (i == 8 || i == 13 || i == 18 || i == 23);
    if (dash ? (s[pos + i] != '-') : !is_ascii_hex(s[pos + i])) return false;
  }
  *out_len = 36;
  return true;
}

inline bool match_date_at(std::string_view s, size_t pos, size_t* out_len) {
  if (pos + 10 > s.size() || (pos > 0 && is_ascii_digit(s[pos - 1]))) return false;
  for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{3},
                   size_t{5}, size_t{6}, size_t{8}, size_t{9}}) {
    if (!is_ascii_digit(s[pos + i])) return false;
  }
  const char sep = s[pos + 4];
  if ((sep != '-' && sep != '/') || s[pos + 7] != sep) return false;
  if (pos + 10 < s.size() && is_ascii_digit(s[pos + 10])) return false;
  const uint32_t y = parse_u32(s, pos, 4), m = parse_u32(s, pos + 5, 2), d = parse_u32(s, pos + 8, 2);
  if (y < 1970U || y > 2099U || m < 1U || m > 12U || d < 1U || d > 31U) return false;
  *out_len = 10;
  return true;
}

inline bool match_time_at(std::string_view s, size_t pos, bool require_seconds, size_t* out_len) {
  if (pos + 5 > s.size() || !is_ascii_digit(s[pos]) || !is_ascii_digit(s[pos + 1]) ||
      s[pos + 2] != ':' || !is_ascii_digit(s[pos + 3]) || !is_ascii_digit(s[pos + 4])) {
    return false;
  }
  if (parse_u32(s, pos, 2) > 23U || parse_u32(s, pos + 3, 2) > 59U) return false;

  size_t len = 5;
  if (pos + 8 <= s.size() && s[pos + 5] == ':' &&
      is_ascii_digit(s[pos + 6]) && is_ascii_digit(s[pos + 7])) {
    if (parse_u32(s, pos + 6, 2) > 60U) return false;
    len = 8;
  } else if (require_seconds) {
    return false;
  }

  if (pos + len + 1 < s.size() && s[pos + len] == '.' && is_ascii_digit(s[pos + len + 1])) {
    ++len;
    while (pos + len < s.size() && is_ascii_digit(s[pos + len])) ++len;
  }
  if (pos + len < s.size()) {
    const char tz = s[pos + len];
    if (tz == 'Z' || tz == 'z') {
      ++len;
    } else if ((tz == '+' || tz == '-') && pos + len + 5 <= s.size() &&
               is_ascii_digit(s[pos + len + 1]) && is_ascii_digit(s[pos + len + 2])) {
      if (s[pos + len + 3] == ':' && pos + len + 6 <= s.size() &&
          is_ascii_digit(s[pos + len + 4]) && is_ascii_digit(s[pos + len + 5])) {
        len += 6;
      } else if (is_ascii_digit(s[pos + len + 3]) && is_ascii_digit(s[pos + len + 4])) {
        len += 5;
      }
    }
  }
  if (pos + len < s.size() && is_ascii_digit(s[pos + len])) return false;
  *out_len = len;
  return true;
}

inline bool match_iso_timestamp_at(std::string_view s, size_t pos, size_t* out_len) {
  size_t date_len = 0, time_len = 0;
  if (!match_date_at(s, pos, &date_len) || pos + date_len + 6 > s.size()) return false;
  const char sep = s[pos + date_len];
  if (sep != 'T' && sep != 't' && sep != ' ') return false;
  if (!match_time_at(s, pos + date_len + 1, /*require_seconds=*/false, &time_len)) return false;
  *out_len = date_len + 1 + time_len;
  return true;
}

inline bool match_unix_epoch_at(std::string_view s, size_t pos, size_t* out_len) {
  if (!is_ascii_digit(s[pos])) return false;
  if (pos > 0 && (is_ascii_alnum(s[pos - 1]) || s[pos - 1] == '_')) return false;
  size_t len = 0;
  while (pos + len < s.size() && is_ascii_digit(s[pos + len])) ++len;
  if (pos + len < s.size() && (is_ascii_alnum(s[pos + len]) || s[pos + len] == '_')) return false;
  if (len != 10 && len != 13) return false;
  const uint32_t prefix2 = parse_u32(s, pos, 2);
  if (prefix2 < 15U || prefix2 > 21U) return false;
  *out_len = len;
  return true;
}

inline bool match_dynamic_id_field_at(std::string_view s, size_t pos, size_t* out_len) {
  if (pos > 0 && (is_ascii_alnum(s[pos - 1]) || s[pos - 1] == '_')) return false;
  static constexpr std::string_view kKeys[] = {
      "request_id", "req_id", "session_id", "trace_id", "correlation_id", "nonce",
  };
  for (std::string_view key : kKeys) {
    if (pos + key.size() >= s.size()) continue;
    bool key_match = true;
    for (size_t i = 0; i < key.size(); ++i) {
      if (to_ascii_lower(s[pos + i]) != key[i]) { key_match = false; break; }
    }
    if (!key_match) continue;

    size_t cur = pos + key.size();
    if (cur < s.size() && (s[cur] == '"' || s[cur] == '\'')) ++cur;
    while (cur < s.size() && (s[cur] == ' ' || s[cur] == '\t')) ++cur;
    if (cur >= s.size() || (s[cur] != ':' && s[cur] != '=')) continue;
    ++cur;
    while (cur < s.size() && (s[cur] == ' ' || s[cur] == '\t')) ++cur;
    const bool quoted = (cur < s.size() && (s[cur] == '"' || s[cur] == '\''));
    if (quoted) ++cur;

    const size_t val_start = cur;
    while (cur < s.size() && (is_ascii_alnum(s[cur]) || s[cur] == '-' || s[cur] == '_')) ++cur;
    if (cur - val_start >= 8) {
      if (quoted && cur < s.size() && (s[cur] == '"' || s[cur] == '\'')) ++cur;
      *out_len = cur - pos;
      return true;
    }
  }
  return false;
}

} // namespace detail

inline PromptStabilityReport lint_prompt_prefix_stability(
    std::string_view prompt_text, size_t max_prefix_bytes = std::string_view::npos) {
  PromptStabilityReport report{};
  const std::string_view prefix =
      (max_prefix_bytes < prompt_text.size()) ? prompt_text.substr(0, max_prefix_bytes) : prompt_text;

  size_t i = 0;
  auto emit = [&](StabilityIssueKind kind, size_t len, const char* msg) {
    report.warnings.push_back(
        StabilityWarning{kind, i, len, std::string(prefix.substr(i, len)), msg});
    i += len;
  };

  while (i < prefix.size()) {
    size_t len = 0;
    if (detail::match_uuid_at(prefix, i, &len)) {
      emit(StabilityIssueKind::Uuid, len,
           "Dynamic UUID in prompt prefix invalidates radix prefix-cache reuse; move after cached prefix.");
    } else if (detail::match_iso_timestamp_at(prefix, i, &len)) {
      emit(StabilityIssueKind::IsoTimestamp, len,
           "Dynamic ISO-8601 timestamp in prompt prefix busts prefix cache; omit or place at prompt suffix.");
    } else if (detail::match_date_at(prefix, i, &len)) {
      emit(StabilityIssueKind::DateLiteral, len,
           "Date literal in prompt prefix can invalidate cross-day prefix-cache hits.");
    } else if (detail::is_ascii_digit(prefix[i]) &&
               (i == 0 || !detail::is_ascii_digit(prefix[i - 1])) &&
               detail::match_time_at(prefix, i, /*require_seconds=*/true, &len)) {
      emit(StabilityIssueKind::TimeOfDay, len,
           "Dynamic time-of-day literal in prompt prefix busts prefix-cache hits.");
    } else if (detail::match_unix_epoch_at(prefix, i, &len)) {
      emit(StabilityIssueKind::UnixEpochTimestamp, len,
           "Unix epoch timestamp in prompt prefix busts prefix-cache hits.");
    } else if (detail::match_dynamic_id_field_at(prefix, i, &len)) {
      emit(StabilityIssueKind::RequestOrSessionId, len,
           "Dynamic request/session/trace/nonce identifier in prompt prefix busts prefix-cache hits.");
    } else {
      ++i;
    }
  }
  report.stable = report.warnings.empty();
  return report;
}

} // namespace strata::nemochonk
