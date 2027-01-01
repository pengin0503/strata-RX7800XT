#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — SGLang RadixAttention Prefix KV Cache
// Drop-in C++20 header (namespace strata::glimmer::radix)
//
// Features:
//   - Page-aligned (64-token KV page) radix prefix tree for 13 Global NoPE layers
//   - Collision-safe first-page hash child lookup (SplitMix64 + exact verify)
//   - Automatic node splitting on partial page-chain matches
//   - Path refcounting (pin_prefix / unpin_prefix) protecting active requests
//   - Strict O(1) intrusive doubly-linked LRU leaf eviction on page capacity
//   - Zero-copy Cascade Attention bridge feeding glimmer_cascade_attention.hpp
//   - Multi-turn agentic coding / system-prompt reuse TTFT simulator
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with:
//   -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_cascade_attention.hpp"
#include "glimmer_config.hpp"
#include "glimmer_hybrid_kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::radix {

using NodeId = uint32_t;
inline constexpr NodeId kInvalidNode = std::numeric_limits<NodeId>::max();
inline constexpr uint32_t kDefaultPageTokens = kv::kGlobalPageTokens;      // 64 tokens/page
inline constexpr uint32_t kGlobalNoPeLayers = GlimmerConfig::kNumGlobalLayers;  // 13 layers

// ============================================================================
// TTFT Cost Model Helper (prefill linear + attention-scaled cost estimate)
// ============================================================================
[[nodiscard]] inline constexpr double estimate_ttft_ms(
    size_t total_tokens,
    size_t cached_prefix_tokens,
    double prefill_ms_per_token = 0.045,
    double attn_quad_coeff = 1.2e-6,
    double fixed_overhead_ms = 0.35) noexcept {
  if (total_tokens == 0U) return fixed_overhead_ms;
  const size_t clamped_prefix = std::min(cached_prefix_tokens, total_tokens);
  const size_t suffix_tokens = total_tokens - clamped_prefix;
  if (suffix_tokens == 0U) return fixed_overhead_ms;

  // Dynamic suffix pays FFN/QKV linear cost on suffix tokens plus cross-attention
  // against cached prefix and self-attention on the suffix.
  const double suf_d = static_cast<double>(suffix_tokens);
  const double pre_d = static_cast<double>(clamped_prefix);
  const double linear_ms = suf_d * prefill_ms_per_token;
  const double attn_ms = attn_quad_coeff * (suf_d * suf_d * 0.5 + suf_d * pre_d * 0.35);
  return fixed_overhead_ms + linear_ms + attn_ms;
}

[[nodiscard]] inline constexpr double estimate_ttft_speedup(
    size_t total_tokens,
    size_t cached_prefix_tokens) noexcept {
  if (total_tokens == 0U || cached_prefix_tokens == 0U) return 1.0;
  const double baseline = estimate_ttft_ms(total_tokens, 0U);
  const double cached = estimate_ttft_ms(total_tokens, cached_prefix_tokens);
  return (cached > 0.0) ? (baseline / cached) : 1.0;
}

// ============================================================================
// Configuration & Result Types
// ============================================================================
struct RadixCacheConfig {
  uint32_t page_tokens = kDefaultPageTokens;     // 64 tokens per Global KV page
  uint32_t num_global_layers = kGlobalNoPeLayers;  // 13 Global NoPE layers
  size_t max_pages = 8192U;                      // Wave s11p64: 512K-safe page capacity (was 4096=256K cliff)
  size_t max_nodes = 16384U;                     // Wave s11p64: node cap matched to 8192 pages
  uint64_t lora_epoch = 0ULL;                    // Wave s11p64: LoRA epoch fence salt
};

struct PrefixMatchResult {
  size_t matched_tokens = 0U;
  std::vector<kv::BlockId> matched_page_ids;
  size_t suffix_start_offset = 0U;
  double estimated_ttft_speedup = 1.0;
  NodeId matched_node_id = kInvalidNode;
  bool cache_hit = false;
  bool partial_edge = false;
};

struct InsertResult {
  bool ok = false;
  bool did_split = false;
  size_t inserted_pages = 0U;
  size_t evicted_pages = 0U;
  size_t evicted_nodes = 0U;
  NodeId leaf_node_id = kInvalidNode;
  std::vector<kv::BlockId> freed_page_ids;
};

struct CacheStats {
  size_t used_pages = 0U;
  size_t max_pages = 0U;
  size_t alive_nodes = 1U;
  size_t evictable_leaves = 0U;
  uint64_t hits = 0ULL;
  uint64_t misses = 0ULL;
  uint64_t splits = 0ULL;
  uint64_t evicted_pages = 0ULL;
  uint64_t evicted_nodes = 0ULL;
};

// ============================================================================
// RadixPrefixCache — Page-aligned Radix Tree with O(1) Intrusive LRU Eviction
// ============================================================================
class RadixPrefixCache {
 public:
  explicit RadixPrefixCache(RadixCacheConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.page_tokens == 0U) cfg_.page_tokens = kDefaultPageTokens;
    if (cfg_.max_nodes < 2U) cfg_.max_nodes = 2U;
    if (cfg_.num_global_layers == 0U) cfg_.num_global_layers = kGlobalNoPeLayers;

    nodes_.reserve(std::min<size_t>(cfg_.max_nodes, 256U));
    Node root{};
    root.id = 0U;
    root.parent = kInvalidNode;
    root.alive = true;
    root.ref_count = 1U;  // Root is permanently pinned
    nodes_.push_back(std::move(root));
  }

  // Matches the longest page-aligned prefix of `tokens`.
  // Updates O(1) LRU recency when matching a currently-evictable leaf.
  [[nodiscard]] PrefixMatchResult match_prefix(std::span<const int32_t> tokens) {
    PrefixMatchResult out{};
    const size_t usable_pages = tokens.size() / cfg_.page_tokens;
    if (usable_pages == 0U) {
      ++misses_;
      return out;
    }

    NodeId curr = 0U;
    size_t pos = 0U;
    NodeId deepest_match = 0U;
    const size_t usable_tokens = usable_pages * cfg_.page_tokens;
    // Do not allocate a full model-context result on a cold lookup.
    if (!used_pages_) { ++misses_; return out; }

    while (pos < usable_tokens) {
      const uint64_t key = hash_first_page(tokens.subspan(pos, cfg_.page_tokens));
      const NodeId child_id = find_child_matching_first_page(curr, key, tokens.subspan(pos, cfg_.page_tokens));
      if (child_id == kInvalidNode) break;

      Node& child = nodes_[child_id];
      // Wave s11p34: first cfg_.page_tokens already verified by find_child_matching_first_page.
      const size_t skip = std::min<size_t>(cfg_.page_tokens, child.edge_tokens.size());
      const size_t raw_lcp = skip + strata::common::common_prefix_length(
          child.edge_tokens.data() + skip, child.edge_tokens.size() - skip,
          tokens.data() + pos + skip, (usable_tokens - pos) - skip);
      const size_t aligned_lcp = align_down_page(raw_lcp);
      if (aligned_lcp == 0U) break;

      const size_t matched_child_pages = aligned_lcp / cfg_.page_tokens;
      out.matched_page_ids.insert(
          out.matched_page_ids.end(),
          child.page_ids.begin(),
          child.page_ids.begin() + static_cast<std::ptrdiff_t>(matched_child_pages));
      out.matched_tokens += aligned_lcp;
      deepest_match = child_id;
      child.last_access_tick = ++tick_;

      if (aligned_lcp < child.edge_tokens.size()) {
        // Partial match within this compressed edge.
        out.partial_edge = true;
        break;
      }

      pos += child.edge_tokens.size();
      curr = child_id;
    }

    if (deepest_match != 0U && out.matched_tokens > 0U) {
      out.suffix_start_offset = out.matched_tokens;
      out.matched_node_id = deepest_match;
      out.cache_hit = true;
      out.estimated_ttft_speedup = estimate_ttft_speedup(tokens.size(), out.matched_tokens);
      if (nodes_[deepest_match].in_lru) {
        lru_touch(deepest_match);
      }
      ++hits_;
    } else {
      ++misses_;
    }
    return out;
  }

  // Inserts a page-aligned token prefix mapped to Global KV page IDs.
  // Automatically splits compressed edges on partial page-chain matches and
  // evicts unpinned LRU leaves in O(1) when page or node capacity is reached.
  [[nodiscard]] InsertResult insert_prefix(std::span<const int32_t> tokens,
                                           std::span<const kv::BlockId> page_ids) {
    InsertResult res{};
    const size_t usable_pages = tokens.size() / cfg_.page_tokens;
    const size_t usable_tokens = usable_pages * cfg_.page_tokens;
    if (usable_pages == 0U || usable_pages > cfg_.max_pages || page_ids.size() < usable_pages) {
      return res;
    }

    NodeId curr = 0U;
    size_t pos = 0U;
    size_t page_pos = 0U;

    try {
    while (pos < usable_tokens) {
      const uint64_t key = hash_first_page(tokens.subspan(pos, cfg_.page_tokens));
      const NodeId child_id =
          find_child_matching_first_page(curr, key, tokens.subspan(pos, cfg_.page_tokens));

      if (child_id == kInvalidNode) {
        const size_t new_pages = usable_pages - page_pos;
        // Evicting a sibling can turn curr into a leaf during reclamation.
        // Keep it protected until the new edge is published, not just until
        // its initial removal from the LRU.
        PreserveNode preserve(*this,curr);
        if (!can_extend(curr,new_pages) || !ensure_page_capacity(new_pages,res)) return res;
        const NodeId new_id=allocate_node(res);
        if (new_id==kInvalidNode) return res;

        Node& n = nodes_[new_id];
        n.parent = curr;
        try {
          n.edge_tokens.assign(tokens.begin()+static_cast<std::ptrdiff_t>(pos),
                               tokens.begin()+static_cast<std::ptrdiff_t>(usable_tokens));
          n.page_ids.assign(page_ids.begin()+static_cast<std::ptrdiff_t>(page_pos),
                            page_ids.begin()+static_cast<std::ptrdiff_t>(usable_pages));
          auto [bucket,inserted]=nodes_[curr].children.try_emplace(key);
          try { bucket->second.push_back(new_id); }
          catch (...) { if(inserted) nodes_[curr].children.erase(bucket); throw; }
        } catch (...) { recycle_node(new_id); throw; }
        n.last_access_tick=++tick_;
        used_pages_ += new_pages;
        sync_lru_membership(new_id);

        res.ok = true;
        res.inserted_pages += new_pages;
        res.leaf_node_id = new_id;
        return res;
      }

      const size_t child_edge_len = nodes_[child_id].edge_tokens.size();
      const size_t skip = std::min<size_t>(cfg_.page_tokens, std::min(child_edge_len, usable_tokens - pos));
      const size_t raw_lcp = skip + strata::common::common_prefix_length(
          nodes_[child_id].edge_tokens.data() + skip, child_edge_len - skip,
          tokens.data() + pos + skip, (usable_tokens - pos) - skip);
      const size_t aligned_lcp = align_down_page(raw_lcp);
      if (aligned_lcp == 0U) {
        return res;
      }

      if (aligned_lcp < child_edge_len) {
        // Split existing edge at `aligned_lcp` (page boundary).
        // `split_id` becomes the new parent holding [0, aligned_lcp).
        // `child_id` keeps [aligned_lcp, child_edge_len) and its existing children/refs.
        const size_t split_pages = aligned_lcp / cfg_.page_tokens;
        // Allocate only the node for the split here. The old suffix can
        // become a valid eviction victim when we subsequently attach the new one.
        PreserveNode preserve(*this,child_id);
        if (!can_extend(child_id,0)) return res;
        const NodeId split_id=allocate_node(res);
        if (split_id==kInvalidNode) return res;

        // Preserve child state safely before mutating vectors/maps.
        Node& child = nodes_[child_id];

        Node& split = nodes_[split_id];
        split.parent = curr;
        split.ref_count = child.ref_count;  // Ancestor inherits active pin count from child
        split.last_access_tick = ++tick_;
        // All allocation completes before trimming the old edge or replacing
        // its parent pointer. A failed split leaves its pinned child usable.
        try {
          split.edge_tokens.assign(child.edge_tokens.begin(),
                                   child.edge_tokens.begin()+static_cast<std::ptrdiff_t>(aligned_lcp));
          split.page_ids.assign(child.page_ids.begin(),
                                child.page_ids.begin()+static_cast<std::ptrdiff_t>(split_pages));
          const auto child_key=hash_first_page(
              std::span<const int32_t>(child.edge_tokens).subspan(aligned_lcp,cfg_.page_tokens));
          split.children[child_key].push_back(child_id);
        } catch(...) { recycle_node(split_id); throw; }
        if (child.ref_count) ++pinned_nodes_; // split partitions, but never adds, pinned pages

        // Trim child to its remaining suffix.
        child.edge_tokens.erase(child.edge_tokens.begin(),
                                child.edge_tokens.begin() + static_cast<std::ptrdiff_t>(aligned_lcp));
        child.page_ids.erase(child.page_ids.begin(),
                             child.page_ids.begin() + static_cast<std::ptrdiff_t>(split_pages));
        child.parent = split_id;

        // Replace `child_id` with `split_id` in `curr`'s bucket for `key`.
        replace_child_id(curr, key, child_id, split_id);

        // Restore child LRU membership if still unpinned leaf.
        sync_lru_membership(child_id);
        ++splits_;
        res.did_split = true;

        pos += aligned_lcp;
        page_pos += split_pages;
        curr = split_id;

        if (pos == usable_tokens) {
          res.ok = true;
          res.leaf_node_id = split_id;
          return res;
        }
        continue;
      }

      // Full match along `child_id`.
      nodes_[child_id].last_access_tick = ++tick_;
      if (nodes_[child_id].in_lru) {
        lru_touch(child_id);
      }
      pos += child_edge_len;
      page_pos += nodes_[child_id].page_ids.size();
      curr = child_id;
    }

    } catch(const std::bad_alloc&) { return res; }
    res.ok = true;
    res.leaf_node_id = curr;
    return res;
  }

  // Pins the path from `node_id` up to root so active requests cannot be evicted.
  // Returns false if `node_id` is invalid or dead.
  [[nodiscard]] bool pin_prefix(NodeId node_id) noexcept {
    if (!is_valid_nonroot(node_id)) return false;
    for (NodeId id=node_id; id!=0; id=nodes_[id].parent)
      if (nodes_[id].ref_count==std::numeric_limits<uint32_t>::max()) return false;
    ++nodes_[node_id].direct_pins;
    for (NodeId id=node_id; id!=0; id=nodes_[id].parent) {
      if (!nodes_[id].ref_count++) {
        ++pinned_nodes_; pinned_pages_+=nodes_[id].page_ids.size();
      }
      nodes_[id].last_access_tick=++tick_;
      lru_remove(id);
    }
    return true;
  }

  // Unpins the path from `node_id` up to root. Leaves whose ref_count hits 0
  // immediately re-enter the O(1) LRU eviction list.
  [[nodiscard]] bool unpin_prefix(NodeId node_id) noexcept {
    if (!is_valid_nonroot(node_id) || !nodes_[node_id].direct_pins) return false;
    --nodes_[node_id].direct_pins;
    for (NodeId id=node_id; id!=0; id=nodes_[id].parent) {
      if (!--nodes_[id].ref_count) {
        --pinned_nodes_; pinned_pages_-=nodes_[id].page_ids.size();
      }
      sync_lru_membership(id);
    }
    return true;
  }

  // Evicts the single least-recently-used unpinned leaf in O(1).
  // Returns false if no evictable leaves exist (e.g., all pages pinned or tree empty).
  [[nodiscard]] bool evict_lru_leaf(std::vector<kv::BlockId>* freed_pages = nullptr) {
    if (lru_head_ == kInvalidNode) return false;
    const NodeId victim_id = lru_head_;
    Node& victim = nodes_[victim_id];
    if (!victim.alive || victim_id == 0U || victim.ref_count > 0U || !victim.children.empty()) {
      return false;
    }

    if (victim.edge_tokens.size() < cfg_.page_tokens) {
      return false;
    }
    const size_t pages_freed = victim.page_ids.size();
    // Grow the caller's receipt before unlinking the node. No allocation
    // remains after publication, including the intrusive free-list update.
    if (freed_pages)
      freed_pages->insert(freed_pages->end(),victim.page_ids.begin(),victim.page_ids.end());
    lru_remove(victim_id);
    const NodeId parent_id = victim.parent;
    const uint64_t key=hash_first_page(std::span<const int32_t>(victim.edge_tokens.data(),cfg_.page_tokens));
    erase_child_id(parent_id,key,victim_id);
    used_pages_ = (used_pages_ >= pages_freed) ? (used_pages_ - pages_freed) : 0U;
    evicted_pages_ += pages_freed;
    ++evicted_nodes_;

    recycle_node(victim_id);

    // If parent just became an unpinned leaf, add it to the LRU list in O(1).
    if (parent_id != 0U && parent_id != kInvalidNode) {
      sync_lru_membership(parent_id);
    }
    return true;
  }

  [[nodiscard]] uint32_t ref_count(NodeId node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id].alive) return 0U;
    return nodes_[node_id].ref_count;
  }

  [[nodiscard]] bool is_evictable_leaf(NodeId node_id) const noexcept {
    return node_id != 0U && node_id < nodes_.size() && nodes_[node_id].alive &&
           nodes_[node_id].in_lru;
  }

  [[nodiscard]] const RadixCacheConfig& config() const noexcept { return cfg_; }

  [[nodiscard]] CacheStats stats() const noexcept {
    CacheStats s{};
    s.used_pages = used_pages_;
    s.max_pages = cfg_.max_pages;
    s.alive_nodes = alive_nodes_;
    s.evictable_leaves = lru_size_;
    s.hits = hits_;
    s.misses = misses_;
    s.splits = splits_;
    s.evicted_pages = evicted_pages_;
    s.evicted_nodes = evicted_nodes_;
    return s;
  }

 private:
  struct Node {
    NodeId id = kInvalidNode;
    NodeId parent = kInvalidNode;
    std::vector<int32_t> edge_tokens;
    std::vector<kv::BlockId> page_ids;
    std::unordered_map<uint64_t, std::vector<NodeId>> children;
    uint32_t ref_count = 0U;
    uint32_t direct_pins = 0U;
    uint64_t last_access_tick = 0ULL;
    // Intrusive O(1) doubly-linked LRU list pointers (valid only when in_lru == true)
    NodeId lru_prev = kInvalidNode;
    NodeId lru_next = kInvalidNode;
    bool in_lru = false;
    bool alive = false;
  };

  [[nodiscard]] constexpr size_t align_down_page(size_t n) const noexcept {
    return (n / cfg_.page_tokens) * cfg_.page_tokens;
  }

  [[nodiscard]] static uint64_t hash_first_page(std::span<const int32_t> page_tokens) noexcept {
    return strata::common::hash_token_chunk_splitmix64(page_tokens.data(), page_tokens.size());
  }

  [[nodiscard]] bool is_valid_nonroot(NodeId id) const noexcept {
    return id != 0U && id < nodes_.size() && nodes_[id].alive;
  }

  [[nodiscard]] NodeId find_child_matching_first_page(
      NodeId parent_id,
      uint64_t key,
      std::span<const int32_t> first_page) const noexcept {
    const auto it = nodes_[parent_id].children.find(key);
    if (it == nodes_[parent_id].children.end()) return kInvalidNode;
    for (const NodeId cid : it->second) {
      const Node& c = nodes_[cid];
      if (!c.alive || c.edge_tokens.size() < cfg_.page_tokens) continue;
      if (strata::common::common_prefix_length(
              c.edge_tokens.data(), cfg_.page_tokens,
              first_page.data(), cfg_.page_tokens) == cfg_.page_tokens) {
        return cid;
      }
    }
    return kInvalidNode;
  }

  void replace_child_id(NodeId parent_id, uint64_t key, NodeId old_id, NodeId new_id) noexcept {
    auto it = nodes_[parent_id].children.find(key);
    if (it == nodes_[parent_id].children.end()) return;
    for (NodeId& cid : it->second) {
      if (cid == old_id) {
        cid = new_id;
        return;
      }
    }
  }

  void erase_child_id(NodeId parent_id, uint64_t key, NodeId target_id) {
    auto& map = nodes_[parent_id].children;
    auto it = map.find(key);
    if (it == map.end()) return;
    auto& vec = it->second;
    for (size_t i = 0U; i < vec.size(); ++i) {
      if (vec[i] == target_id) {
        vec[i] = vec.back();
        vec.pop_back();
        break;
      }
    }
    if (vec.empty()) {
      map.erase(it);
    }
  }

  // O(1) intrusive doubly-linked list helpers.
  // lru_head_ = oldest (evict next), lru_tail_ = newest.
  void lru_add_tail(NodeId id) noexcept {
    Node& n = nodes_[id];
    if (n.in_lru) return;
    n.lru_prev = lru_tail_;
    n.lru_next = kInvalidNode;
    if (lru_tail_ != kInvalidNode) {
      nodes_[lru_tail_].lru_next = id;
    } else {
      lru_head_ = id;
    }
    lru_tail_ = id;
    n.in_lru = true;
    ++lru_size_;
  }

  void lru_remove(NodeId id) noexcept {
    Node& n = nodes_[id];
    if (!n.in_lru) return;
    if (n.lru_prev != kInvalidNode) {
      nodes_[n.lru_prev].lru_next = n.lru_next;
    } else {
      lru_head_ = n.lru_next;
    }
    if (n.lru_next != kInvalidNode) {
      nodes_[n.lru_next].lru_prev = n.lru_prev;
    } else {
      lru_tail_ = n.lru_prev;
    }
    n.lru_prev = kInvalidNode;
    n.lru_next = kInvalidNode;
    n.in_lru = false;
    if (lru_size_ > 0U) --lru_size_;
  }

  void lru_touch(NodeId id) noexcept {
    if (!nodes_[id].in_lru || lru_tail_ == id) return;
    lru_remove(id);
    lru_add_tail(id);
  }

  void sync_lru_membership(NodeId id) noexcept {
    if (id == 0U || id >= nodes_.size()) return;
    const Node& n = nodes_[id];
    const bool should_be_in_lru = id != protected_id_ && n.alive && n.children.empty() && (n.ref_count == 0U);
    if (should_be_in_lru && !n.in_lru) {
      lru_add_tail(id);
    } else if (!should_be_in_lru && n.in_lru) {
      lru_remove(id);
    }
  }

  // Check the true eviction floor on pressure only. A pinned subtree and
  // the insertion path can overlap; charge each edge exactly once.
  [[nodiscard]] bool can_extend(NodeId parent,size_t additional_pages) const noexcept {
    if (used_pages_<=cfg_.max_pages-additional_pages && alive_nodes_<cfg_.max_nodes) return true;
    size_t nodes=1+pinned_nodes_, pages=pinned_pages_;
    for (auto id=parent; id && !nodes_[id].ref_count; id=nodes_[id].parent) {
      ++nodes; pages+=nodes_[id].page_ids.size();
    }
    return nodes<cfg_.max_nodes && pages<=cfg_.max_pages-additional_pages;
  }

  [[nodiscard]] bool ensure_page_capacity(size_t needed_pages, InsertResult& res) {
    if (needed_pages > cfg_.max_pages) return false;
    // Wave s11p39: Overflow-safe subtraction check.
    while (used_pages_ > cfg_.max_pages - needed_pages) {
      const size_t before = used_pages_;
      if (!evict_lru_leaf(&res.freed_page_ids)) {
        return false;
      }
      const size_t freed = (before >= used_pages_) ? (before - used_pages_) : 0U;
      res.evicted_pages += freed;
      ++res.evicted_nodes;
    }
    return true;
  }

  [[nodiscard]] NodeId allocate_node(InsertResult& res) {
    while (alive_nodes_ >= cfg_.max_nodes) {
      const size_t before = used_pages_;
      if (!evict_lru_leaf(&res.freed_page_ids)) {
        return kInvalidNode;
      }
      const size_t freed = (before >= used_pages_) ? (before - used_pages_) : 0U;
      res.evicted_pages += freed;
      ++res.evicted_nodes;
    }

    NodeId id = kInvalidNode;
    if (free_head_!=kInvalidNode) {
      id = free_head_;
      free_head_ = nodes_[id].parent;
      // Wave s11p38: reset scalar fields and .clear() containers to preserve heap capacity.
      Node& n = nodes_[id];
      n.id = id;
      n.parent = kInvalidNode;
      n.edge_tokens.clear();
      n.page_ids.clear();
      n.children.clear();
      n.ref_count = 0U;
      n.last_access_tick = 0ULL;
      n.lru_prev = kInvalidNode;
      n.lru_next = kInvalidNode;
      n.in_lru = false;
      n.alive = true;
    } else {
      if (nodes_.size() >= cfg_.max_nodes || nodes_.size() >= kInvalidNode) return kInvalidNode;
      id = static_cast<NodeId>(nodes_.size());
      Node n{};
      n.id = id;
      n.alive = true;
      nodes_.push_back(std::move(n));
    }
    ++alive_nodes_;
    return id;
  }

  void recycle_node(NodeId id) noexcept {
    Node& n = nodes_[id];
    n.edge_tokens.clear();
    n.page_ids.clear();
    n.children.clear();
    n.parent = kInvalidNode;
    n.ref_count = 0U;
    n.direct_pins = 0U;
    n.lru_prev = kInvalidNode;
    n.lru_next = kInvalidNode;
    n.in_lru = false;
    n.alive = false;
    n.parent=free_head_;
    free_head_=id;
    if (alive_nodes_ > 0U) --alive_nodes_;
  }

  // A transient topology guard, separate from request pin ownership.
  struct PreserveNode {
    RadixPrefixCache& c;
    NodeId id;
    PreserveNode(RadixPrefixCache& cache, NodeId n) : c(cache), id(n) {
      c.protected_id_=id;
      c.lru_remove(id);
    }
    ~PreserveNode() { c.protected_id_=kInvalidNode; c.sync_lru_membership(id); }
  };
  NodeId protected_id_=kInvalidNode;
  RadixCacheConfig cfg_{};
  std::vector<Node> nodes_;
  NodeId free_head_=kInvalidNode; // dead slots use their parent as the free link
  NodeId lru_head_ = kInvalidNode;
  NodeId lru_tail_ = kInvalidNode;
  size_t lru_size_ = 0U;
  size_t alive_nodes_ = 1U;
  size_t used_pages_ = 0U;
  size_t pinned_pages_=0, pinned_nodes_=0;
  uint64_t tick_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t splits_ = 0ULL;
  uint64_t evicted_pages_ = 0ULL;
  uint64_t evicted_nodes_ = 0ULL;
};

// ============================================================================
// Direct Zero-Copy Bridge to glimmer_cascade_attention.hpp
// ============================================================================
struct CascadeRadixBridgePlan {
  cascade::CascadeAttentionSplit split{};
  size_t shared_page_count = 0U;
  size_t suffix_tokens = 0U;
  uint32_t num_global_layers = kGlobalNoPeLayers;
  double estimated_ttft_speedup = 1.0;
};

[[nodiscard]] inline constexpr CascadeRadixBridgePlan build_cascade_split_plan(
    const PrefixMatchResult& match,
    size_t total_tokens,
    size_t min_prefix_tokens = kDefaultPageTokens) noexcept {
  CascadeRadixBridgePlan plan{};
  plan.split = cascade::plan_cascade_split(total_tokens, match.matched_tokens, min_prefix_tokens);
  plan.shared_page_count = match.matched_page_ids.size();
  plan.suffix_tokens = plan.split.suffix_len();
  plan.num_global_layers = kGlobalNoPeLayers;
  plan.estimated_ttft_speedup =
      plan.split.use_cascade ? estimate_ttft_speedup(total_tokens, plan.split.prefix_end) : 1.0;
  return plan;
}

// ============================================================================
// Multi-Turn Agentic Coding / System-Prompt Reuse Simulator
// ============================================================================
struct SimulationTurnMetrics {
  size_t turn_index = 0U;
  size_t total_tokens = 0U;
  size_t matched_tokens = 0U;
  size_t suffix_tokens = 0U;
  double hit_rate = 0.0;
  double baseline_ttft_ms = 0.0;
  double cached_ttft_ms = 0.0;
  double speedup = 1.0;
  bool used_cascade = false;
};

struct SimulationSummary {
  size_t turns = 0U;
  size_t total_prompt_tokens = 0U;
  size_t total_matched_tokens = 0U;
  double overall_hit_rate = 0.0;
  double total_baseline_ttft_ms = 0.0;
  double total_cached_ttft_ms = 0.0;
  double overall_ttft_speedup = 1.0;
  std::vector<SimulationTurnMetrics> per_turn;
};

[[nodiscard]] inline SimulationSummary simulate_agentic_coding_reuse(
    RadixPrefixCache& cache,
    std::span<const std::vector<int32_t>> turn_prompts,
    kv::BlockId first_page_id = 1000U) {
  SimulationSummary summary{};
  summary.turns = turn_prompts.size();
  summary.per_turn.reserve(turn_prompts.size());

  kv::BlockId next_page_id = first_page_id;
  const uint32_t page_tokens = cache.config().page_tokens;

  for (size_t i = 0U; i < turn_prompts.size(); ++i) {
    const auto& prompt = turn_prompts[i];
    const PrefixMatchResult match = cache.match_prefix(prompt);
    const CascadeRadixBridgePlan plan = build_cascade_split_plan(match, prompt.size(), page_tokens);

    SimulationTurnMetrics tm{};
    tm.turn_index = i;
    tm.total_tokens = prompt.size();
    tm.matched_tokens = match.matched_tokens;
    tm.suffix_tokens = prompt.size() - match.matched_tokens;
    tm.hit_rate = prompt.empty() ? 0.0
                                 : (static_cast<double>(match.matched_tokens) /
                                    static_cast<double>(prompt.size()));
    tm.baseline_ttft_ms = estimate_ttft_ms(prompt.size(), 0U);
    tm.cached_ttft_ms = estimate_ttft_ms(prompt.size(), match.matched_tokens);
    tm.speedup = (tm.cached_ttft_ms > 0.0) ? (tm.baseline_ttft_ms / tm.cached_ttft_ms) : 1.0;
    tm.used_cascade = plan.split.use_cascade;

    summary.total_prompt_tokens += tm.total_tokens;
    summary.total_matched_tokens += tm.matched_tokens;
    summary.total_baseline_ttft_ms += tm.baseline_ttft_ms;
    summary.total_cached_ttft_ms += tm.cached_ttft_ms;
    summary.per_turn.push_back(tm);

    // Insert full page-aligned prompt into the cache, reusing existing matched page IDs.
    const size_t full_pages = prompt.size() / page_tokens;
    if (full_pages > 0U) {
      std::vector<kv::BlockId> page_ids = match.matched_page_ids;
      while (page_ids.size() < full_pages) {
        page_ids.push_back(next_page_id++);
      }
      const auto ins = cache.insert_prefix(prompt, page_ids);
      (void)ins;
    }
  }

  summary.overall_hit_rate =
      (summary.total_prompt_tokens > 0U)
          ? (static_cast<double>(summary.total_matched_tokens) /
             static_cast<double>(summary.total_prompt_tokens))
          : 0.0;
  summary.overall_ttft_speedup =
      (summary.total_cached_ttft_ms > 0.0)
          ? (summary.total_baseline_ttft_ms / summary.total_cached_ttft_ms)
          : 1.0;
  return summary;
}

}  // namespace strata::glimmer::radix
