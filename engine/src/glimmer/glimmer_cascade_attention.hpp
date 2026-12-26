#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Cascade Prefix Attention & SWA Dual-Input Sink
// Drop-in C++20 header (namespace strata::glimmer::cascade)
//
// Integrates seamlessly with:
//   - glimmer_config.hpp           (GlimmerConfig geometry & attention scale)
//   - glimmer_hybrid_kv_cache.hpp  (BlockId, GlobalKvDtype, MALL constants)
//   - glimmer_rx7800xt_guard.hpp   (GlimmerMall64MiBManager, align_up_256)
//   - strata/common/radix_cache_core.hpp (common_prefix_length, LruLeafIndex)
//
// Components:
//   1. RadixPrefixTree              — Bounded (DoS-capped nodes/depth), O(1)-amortized
//                                     edge-lookup token-prefix radix tree with LRU
//                                     eviction and path refcounting.
//   2. MallPrefixPinBudget          — Coordinates with the 64 MiB RX 7800 XT MALL
//                                     budget (4.5 MiB Global Sink region) to split
//                                     shared prefix tokens across MALL vs GDDR6.
//   3. CascadeAttentionSplit &      — FlashInfer/vLLM-style 2-stage Cascade Attention
//      combine_cascade_lse_f32        with numerically stable online-softmax LSE-merge
//                                     and empty-stage / non-finite guards.
//   4. SwaDualInputRange &          — ExLlamaV3-style SWA Dual-Input Attention Sink
//      combine_swa_sink_and_window_f32 combiner (sink [0..3] + ring window [pos-2048..pos]).
//
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under C++20 with
//   -Wall -Wextra -Wconversion -Werror.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_hybrid_kv_cache.hpp"
#include "glimmer_rx7800xt_guard.hpp"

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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_GLIMMER_CASCADE_HAS_EXT_WAVE2 1
#else
#define STRATA_GLIMMER_CASCADE_HAS_EXT_WAVE2 0
#endif
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace strata::glimmer::cascade {

using NodeId = uint32_t;
inline constexpr NodeId kInvalidNode = std::numeric_limits<NodeId>::max();

// ============================================================================
// 1. Bounded Token-Prefix Radix Tree (O(1)-amortized edge lookup, LRU, Refcount)
// ============================================================================
struct RadixPrefixConfig {
  uint32_t max_nodes = 4096U;                        // Hard DoS cap on allocated nodes
  uint32_t max_depth = 256U;                         // Hard DoS cap on tree depth
  uint32_t page_tokens = kv::kGlobalPageTokens;      // 64 tokens/Global KV page (use 1 for token-level)
  bool allow_partial_token_match = false;            // If true, matches within an edge beyond page boundary
};

struct PrefixMatch {
  size_t matched_tokens = 0U;
  size_t matched_pages = 0U;
  uint32_t depth = 0U;
  NodeId leaf_node_id = kInvalidNode;
  bool cache_hit = false;
  std::vector<kv::BlockId> block_ids;
};

struct RadixInsertResult {
  bool ok = false;
  bool evicted_any = false;
  size_t inserted_tokens = 0U;
  size_t inserted_pages = 0U;
  NodeId leaf_node_id = kInvalidNode;
};

class RadixPrefixTree {
 public:
  explicit RadixPrefixTree(RadixPrefixConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.max_nodes < 2U) cfg_.max_nodes = 2U;
    if (cfg_.max_depth < 1U) cfg_.max_depth = 1U;
    if (cfg_.page_tokens == 0U) cfg_.page_tokens = 1U;

    nodes_.reserve(std::min<size_t>(cfg_.max_nodes, 256U));
    // Node 0 is always the sentinel root (never evicted).
    Node root{};
    root.id = 0U;
    root.parent = kInvalidNode;
    root.pinned = true;
    root.alive = true;
    nodes_.push_back(std::move(root));
  }

  // Matches the longest cached prefix of `tokens`, increments ref_count along
  // the entire matched path (preventing ancestor eviction while in flight), and
  // updates LRU ticks. Caller must pair non-empty hits with release(match.leaf_node_id).
  [[nodiscard]] PrefixMatch match_and_acquire(std::span<const int32_t> tokens) {
    PrefixMatch out{};
    if (tokens.empty()) return out;

    NodeId curr = 0U;
    size_t pos = 0U;
    uint32_t depth = 0U;
    NodeId last_full_node = 0U;

    while (pos < tokens.size() && depth < cfg_.max_depth) {
      auto& node = nodes_[curr];
      auto it = node.children.find(tokens[pos]);
      if (it == node.children.end()) break;

      const NodeId child_id = it->second;
      auto& child = nodes_[child_id];
      const size_t lcp = strata::common::common_prefix_length(
          child.edge_tokens.data(), child.edge_tokens.size(),
          tokens.data() + pos, tokens.size() - pos);

      if (lcp == 0U) break;

      const size_t aligned_lcp = align_down_page(lcp);
      if (lcp < child.edge_tokens.size()) {
        // Partial match inside compressed edge: only credit whole pages aligned
        // with Global KV block IDs (unless caller explicitly requested token-level).
        if (aligned_lcp > 0U) {
          const size_t pages = aligned_lcp / cfg_.page_tokens;
          out.block_ids.insert(
              out.block_ids.end(),
              child.block_ids.begin(),
              child.block_ids.begin() + static_cast<std::ptrdiff_t>(std::min(pages, child.block_ids.size())));
          out.matched_pages += std::min(pages, child.block_ids.size());
          out.matched_tokens += aligned_lcp;
          last_full_node = child_id;
          ++depth;
        } else if (cfg_.allow_partial_token_match) {
          out.matched_tokens += lcp;
        }
        break;
      }

      // Full edge matched.
      pos += child.edge_tokens.size();
      out.matched_tokens += child.edge_tokens.size();
      out.matched_pages += child.block_ids.size();
      out.block_ids.insert(out.block_ids.end(), child.block_ids.begin(), child.block_ids.end());
      curr = child_id;
      last_full_node = child_id;
      ++depth;
    }

    out.depth = depth;
    if (last_full_node != 0U && out.matched_tokens > 0U) {
      out.leaf_node_id = last_full_node;
      out.cache_hit = true;
      const uint64_t new_tick = ++tick_;
      acquire_path(last_full_node, new_tick);
    }
    return out;
  }

  // Decrements ref_count along the path from `leaf_node_id` to root.
  // Any unpinned leaf whose ref_count reaches 0 becomes eligible for LRU eviction.
  void release(NodeId leaf_node_id) noexcept {
    NodeId curr = leaf_node_id;
    while (curr != 0U && curr != kInvalidNode && curr < nodes_.size()) {
      auto& n = nodes_[curr];
      if (!n.alive) break;
      if (n.ref_count > 0U) --n.ref_count;
      maybe_update_lru_membership(curr);
      curr = n.parent;
    }
  }

  // Pins or unpins a node (pinned nodes are never evicted by evict_lru).
  [[nodiscard]] bool set_pinned(NodeId node_id, bool pinned) noexcept {
    if (node_id == 0U || node_id >= nodes_.size() || !nodes_[node_id].alive) return false;
    nodes_[node_id].pinned = pinned;
    maybe_update_lru_membership(node_id);
    return true;
  }

  // Inserts a token prefix mapped to Global KV block IDs.
  // Splits edges only on `page_tokens` boundaries to guarantee zero partial-page aliasing.
  // Automatically evicts unreferenced, unpinned LRU leaves when max_nodes is reached.
  [[nodiscard]] RadixInsertResult insert(std::span<const int32_t> tokens,
                                         std::span<const kv::BlockId> block_ids,
                                         bool pinned = false) {
    RadixInsertResult res{};
    if (tokens.empty()) return res;

    const size_t usable_pages = tokens.size() / cfg_.page_tokens;
    const size_t usable_tokens = usable_pages * cfg_.page_tokens;
    if (usable_tokens == 0U || block_ids.size() < usable_pages) return res;

    NodeId curr = 0U;
    size_t pos = 0U;
    size_t page_pos = 0U;
    uint32_t depth = 0U;

    while (pos < usable_tokens) {
      if (depth >= cfg_.max_depth) return res;

      auto it = nodes_[curr].children.find(tokens[pos]);
      if (it == nodes_[curr].children.end()) {
        // Need 1 new leaf node for the remaining suffix.
        NodeId new_id = allocate_node(res.evicted_any);
        if (new_id == kInvalidNode) return res;

        Node& n = nodes_[new_id];
        n.parent = curr;
        n.edge_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                             tokens.begin() + static_cast<std::ptrdiff_t>(usable_tokens));
        n.block_ids.assign(block_ids.begin() + static_cast<std::ptrdiff_t>(page_pos),
                           block_ids.begin() + static_cast<std::ptrdiff_t>(usable_pages));
        n.pinned = pinned;
        n.ref_count = 0U;
        n.last_use_tick = ++tick_;
        n.in_lru = false;

        nodes_[curr].children[n.edge_tokens[0]] = new_id;
        remove_from_lru(curr);  // Parent is no longer a leaf.
        maybe_update_lru_membership(new_id);

        res.ok = true;
        res.inserted_tokens = usable_tokens - pos;
        res.inserted_pages = usable_pages - page_pos;
        res.leaf_node_id = new_id;
        return res;
      }

      const NodeId child_id = it->second;
      const size_t edge_len = nodes_[child_id].edge_tokens.size();
      const size_t raw_lcp = strata::common::common_prefix_length(
          nodes_[child_id].edge_tokens.data(), edge_len,
          tokens.data() + pos, usable_tokens - pos);
      const size_t lcp = align_down_page(raw_lcp);

      if (lcp == 0U) {
        // Conflict inside the first page (cannot split sub-page without aliasing).
        return res;
      }

      if (lcp < edge_len) {
        // Split `child_id` at page-aligned `lcp`.
        const size_t split_pages = lcp / cfg_.page_tokens;
        const bool need_new_sibling = (pos + lcp < usable_tokens);
        if (depth + 1U + (need_new_sibling ? 1U : 0U) > cfg_.max_depth) return res;

        NodeId mid_id = allocate_node(res.evicted_any);
        if (mid_id == kInvalidNode) return res;

        // Child may have been unaffected by eviction because it's being split
        // (and allocate_node only evicts unreferenced leaves — guard against self-eviction
        // by verifying `child_id` is still alive).
        if (!nodes_[child_id].alive) {
          recycle_node(mid_id);
          return res;
        }

        // Move prefix [0, lcp) into mid_id, keep suffix [lcp, edge_len) in child_id.
        remove_from_lru(child_id);
        Node& mid = nodes_[mid_id];
        Node& child = nodes_[child_id];
        mid.parent = curr;
        mid.edge_tokens.assign(child.edge_tokens.begin(),
                               child.edge_tokens.begin() + static_cast<std::ptrdiff_t>(lcp));
        mid.block_ids.assign(child.block_ids.begin(),
                             child.block_ids.begin() + static_cast<std::ptrdiff_t>(split_pages));
        mid.ref_count = child.ref_count;
        mid.pinned = child.pinned;
        mid.last_use_tick = ++tick_;

        child.edge_tokens.erase(child.edge_tokens.begin(),
                                child.edge_tokens.begin() + static_cast<std::ptrdiff_t>(lcp));
        child.block_ids.erase(child.block_ids.begin(),
                              child.block_ids.begin() + static_cast<std::ptrdiff_t>(split_pages));
        child.parent = mid_id;

        const int32_t first_mid_tok = mid.edge_tokens[0];
        const int32_t first_child_tok = child.edge_tokens[0];
        mid.children[first_child_tok] = child_id;
        nodes_[curr].children[first_mid_tok] = mid_id;
        if (!need_new_sibling) {
          maybe_update_lru_membership(child_id);
          if (pinned) mid.pinned = true;
          res.ok = true;
          res.inserted_tokens = 0U;
          res.inserted_pages = 0U;
          res.leaf_node_id = mid_id;
          return res;
        }

        // Keep child_id out of LRU until sib_id allocation completes so it cannot be self-evicted.
        NodeId sib_id = allocate_node(res.evicted_any);
        maybe_update_lru_membership(child_id);
        if (sib_id == kInvalidNode) {
          // mid_id remains a valid split node preserving existing data.
          return res;
        }

        const size_t sib_pos = pos + lcp;
        const size_t sib_page_pos = page_pos + split_pages;
        Node& sib = nodes_[sib_id];
        sib.parent = mid_id;
        sib.edge_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(sib_pos),
                               tokens.begin() + static_cast<std::ptrdiff_t>(usable_tokens));
        sib.block_ids.assign(block_ids.begin() + static_cast<std::ptrdiff_t>(sib_page_pos),
                             block_ids.begin() + static_cast<std::ptrdiff_t>(usable_pages));
        sib.pinned = pinned;
        sib.ref_count = 0U;
        sib.last_use_tick = ++tick_;

        nodes_[mid_id].children[sib.edge_tokens[0]] = sib_id;
        maybe_update_lru_membership(sib_id);

        res.ok = true;
        res.inserted_tokens = usable_tokens - sib_pos;
        res.inserted_pages = usable_pages - sib_page_pos;
        res.leaf_node_id = sib_id;
        return res;
      }

      // Full edge matched; descend into child_id.
      pos += edge_len;
      page_pos += nodes_[child_id].block_ids.size();
      curr = child_id;
      ++depth;
      nodes_[curr].last_use_tick = ++tick_;
    }

    // Exact match with existing node.
    if (pinned && curr != 0U) nodes_[curr].pinned = true;
    maybe_update_lru_membership(curr);
    res.ok = true;
    res.inserted_tokens = 0U;
    res.inserted_pages = 0U;
    res.leaf_node_id = curr;
    return res;
  }

  // Evicts the least-recently-used unreferenced, unpinned leaf node.
  // Returns false if no evictable leaf exists.
  bool evict_lru(std::vector<kv::BlockId>* out_evicted_blocks = nullptr) {
    const auto oldest = lru_leaves_.oldest();
    if (!oldest.has_value()) return false;

    const uint64_t tick = oldest->first;
    const NodeId id = static_cast<NodeId>(oldest->second);
    if (id == 0U || id >= nodes_.size()) {
      lru_leaves_.erase(tick, id);
      return false;
    }
    Node& n = nodes_[id];
    if (!n.alive || n.pinned || n.ref_count > 0U || !n.children.empty()) {
      lru_leaves_.erase(tick, id);
      n.in_lru = false;
      return false;
    }

    lru_leaves_.erase(tick, id);
    n.in_lru = false;

    if (out_evicted_blocks != nullptr) {
      out_evicted_blocks->insert(out_evicted_blocks->end(),
                                 n.block_ids.begin(), n.block_ids.end());
    }

    const NodeId parent = n.parent;
    if (parent != kInvalidNode && parent < nodes_.size() && !n.edge_tokens.empty()) {
      nodes_[parent].children.erase(n.edge_tokens[0]);
      maybe_update_lru_membership(parent);
    }

    recycle_node(id);
    return true;
  }

  [[nodiscard]] size_t alive_node_count() const noexcept { return alive_count_; }
  [[nodiscard]] size_t evictable_leaf_count() const noexcept { return lru_leaves_.size(); }
  [[nodiscard]] uint32_t max_nodes() const noexcept { return cfg_.max_nodes; }
  [[nodiscard]] uint32_t max_depth() const noexcept { return cfg_.max_depth; }
  [[nodiscard]] uint32_t page_tokens() const noexcept { return cfg_.page_tokens; }
  [[nodiscard]] uint32_t ref_count(NodeId id) const noexcept {
    return (id < nodes_.size() && nodes_[id].alive) ? nodes_[id].ref_count : 0U;
  }

 private:
  struct Node {
    NodeId id = kInvalidNode;
    NodeId parent = kInvalidNode;
    std::vector<int32_t> edge_tokens;
    std::vector<kv::BlockId> block_ids;
    std::unordered_map<int32_t, NodeId> children;
    uint32_t ref_count = 0U;
    uint64_t last_use_tick = 0ULL;
    bool pinned = false;
    bool in_lru = false;
    bool alive = false;
  };

  [[nodiscard]] size_t align_down_page(size_t n) const noexcept {
    return (n / cfg_.page_tokens) * cfg_.page_tokens;
  }

  void acquire_path(NodeId leaf, uint64_t new_tick) {
    NodeId curr = leaf;
    while (curr != 0U && curr != kInvalidNode && curr < nodes_.size()) {
      Node& n = nodes_[curr];
      if (!n.alive) break;
      ++n.ref_count;
      const uint64_t old_tick = n.last_use_tick;
      n.last_use_tick = new_tick;
      if (n.in_lru) {
        lru_leaves_.erase(old_tick, curr);
        n.in_lru = false;
      }
      curr = n.parent;
    }
  }

  void remove_from_lru(NodeId id) noexcept {
    if (id == 0U || id >= nodes_.size()) return;
    Node& n = nodes_[id];
    if (n.in_lru) {
      lru_leaves_.erase(n.last_use_tick, id);
      n.in_lru = false;
    }
  }

  void maybe_update_lru_membership(NodeId id) noexcept {
    if (id == 0U || id >= nodes_.size()) return;
    Node& n = nodes_[id];
    const bool should_be_in_lru =
        n.alive && !n.pinned && (n.ref_count == 0U) && n.children.empty();
    if (should_be_in_lru && !n.in_lru) {
      lru_leaves_.insert(n.last_use_tick, id);
      n.in_lru = true;
    } else if (!should_be_in_lru && n.in_lru) {
      lru_leaves_.erase(n.last_use_tick, id);
      n.in_lru = false;
    }
  }

  NodeId allocate_node(bool& evicted_any) {
    if (alive_count_ >= cfg_.max_nodes) {
      if (!evict_lru(nullptr)) return kInvalidNode;
      evicted_any = true;
    }
    NodeId id = kInvalidNode;
    if (!free_list_.empty()) {
      id = free_list_.back();
      free_list_.pop_back();
      nodes_[id] = Node{};
      nodes_[id].id = id;
      nodes_[id].alive = true;
    } else {
      if (nodes_.size() >= cfg_.max_nodes) return kInvalidNode;
      id = static_cast<NodeId>(nodes_.size());
      Node n{};
      n.id = id;
      n.alive = true;
      nodes_.push_back(std::move(n));
    }
    ++alive_count_;
    return id;
  }

  void recycle_node(NodeId id) noexcept {
    if (id == 0U || id >= nodes_.size()) return;
    Node& n = nodes_[id];
    n.edge_tokens.clear();
    n.block_ids.clear();
    n.children.clear();
    n.parent = kInvalidNode;
    n.ref_count = 0U;
    n.pinned = false;
    n.in_lru = false;
    n.alive = false;
    free_list_.push_back(id);
    if (alive_count_ > 0U) --alive_count_;
  }

  RadixPrefixConfig cfg_{};
  std::vector<Node> nodes_;
  std::vector<NodeId> free_list_;
  strata::common::LruLeafIndex lru_leaves_;
  size_t alive_count_ = 1U;  // Root always alive
  uint64_t tick_ = 0ULL;
};

// ============================================================================
// 2. 64 MiB MALL Prefix Pinning Budget Coordinator
// ============================================================================
struct MallPrefixPinConfig {
  kv::GlobalKvDtype global_dtype = kv::GlobalKvDtype::kQ4_1;
  uint32_t num_global_layers = GlimmerConfig::kNumGlobalLayers;  // 13
  uint32_t num_kv_heads = GlimmerConfig::kNumKvHeads;            // Default: repo GlimmerConfig (2); overrideable (e.g. 8)
  uint32_t head_dim = GlimmerConfig::kHeadDim;                   // 128
  uint32_t page_tokens = kv::kGlobalPageTokens;                  // 64
  uint64_t mall_sink_budget_bytes = guard::kBudgetGlobalSinkBytes;  // 4.50 MiB exact
  uint64_t extra_mall_prefix_bytes = 0ULL;                       // Optional slack reassigned from other regions
};

struct PrefixResidencyPlan {
  uint32_t requested_sink_tokens = 0U;
  uint32_t requested_prefix_tokens = 0U;
  uint32_t mall_pinned_sink_tokens = 0U;
  uint32_t mall_pinned_prefix_tokens = 0U;
  uint32_t mall_pinned_pages = 0U;
  uint64_t mall_pinned_bytes = 0ULL;
  uint32_t gddr6_resident_prefix_tokens = 0U;
  uint32_t gddr6_resident_pages = 0U;
  uint64_t gddr6_resident_bytes = 0ULL;
  uint64_t budget_bytes = 0ULL;
  bool fits_entirely_in_mall = true;
};

class MallPrefixPinBudget {
 public:
  constexpr explicit MallPrefixPinBudget(MallPrefixPinConfig cfg = {}) noexcept : cfg_(cfg) {
    if (cfg_.page_tokens == 0U) cfg_.page_tokens = 1U;
    if (cfg_.head_dim < kv::kQuantBlockElems) cfg_.head_dim = kv::kQuantBlockElems;
  }

  [[nodiscard]] constexpr uint64_t bytes_per_token_all_global_layers() const noexcept {
    const uint64_t blocks_per_head = cfg_.head_dim / kv::kQuantBlockElems;
    const uint64_t per_tok_per_layer =
        (cfg_.global_dtype == kv::GlobalKvDtype::kK8V4)
            ? (uint64_t{cfg_.num_kv_heads} * blocks_per_head *
               (sizeof(kv::BlockQ8_0) + sizeof(kv::BlockQ4_0)))
            : (2ULL * uint64_t{cfg_.num_kv_heads} * blocks_per_head *
               kv::global_block_bytes(cfg_.global_dtype));
    return uint64_t{cfg_.num_global_layers} * per_tok_per_layer;
  }

  [[nodiscard]] constexpr uint64_t bytes_per_page_all_global_layers() const noexcept {
    return uint64_t{cfg_.page_tokens} * bytes_per_token_all_global_layers();
  }

  [[nodiscard]] constexpr uint64_t total_prefix_budget_bytes() const noexcept {
    if (cfg_.mall_sink_budget_bytes >= guard::kMallTotalBytes) {
      return guard::align_down_256(guard::kMallTotalBytes);
    }
    const uint64_t sum = (cfg_.extra_mall_prefix_bytes >
                          guard::kMallTotalBytes - cfg_.mall_sink_budget_bytes)
                             ? guard::kMallTotalBytes
                             : (cfg_.mall_sink_budget_bytes + cfg_.extra_mall_prefix_bytes);
    return guard::align_down_256(std::min(sum, guard::kMallTotalBytes));
  }

  [[nodiscard]] constexpr uint32_t max_mall_pinned_pages() const noexcept {
    const uint64_t page_b = bytes_per_page_all_global_layers();
    if (page_b == 0ULL) return 0U;
    return static_cast<uint32_t>(total_prefix_budget_bytes() / page_b);
  }

  [[nodiscard]] constexpr uint32_t max_mall_pinned_tokens() const noexcept {
    return max_mall_pinned_pages() * cfg_.page_tokens;
  }

  // Plans exact MALL vs GDDR6 residency for Global Sink + hot shared prefix.
  // Sink tokens take strict priority over shared prefix tokens.
  [[nodiscard]] constexpr PrefixResidencyPlan plan_residency(
      uint32_t sink_tokens,
      uint32_t shared_prefix_tokens) const noexcept {
    PrefixResidencyPlan p{};
    p.requested_sink_tokens = sink_tokens;
    p.requested_prefix_tokens = shared_prefix_tokens;
    p.budget_bytes = total_prefix_budget_bytes();

    const uint32_t max_pages = max_mall_pinned_pages();
    const uint64_t page_b = bytes_per_page_all_global_layers();
    if (page_b == 0ULL || max_pages == 0U) {
      const uint64_t total_pages_u64 =
          (uint64_t{sink_tokens} + uint64_t{shared_prefix_tokens} + cfg_.page_tokens - 1ULL) /
          cfg_.page_tokens;
      p.gddr6_resident_prefix_tokens = sink_tokens + shared_prefix_tokens;
      p.gddr6_resident_pages = static_cast<uint32_t>(total_pages_u64);
      p.gddr6_resident_bytes = total_pages_u64 * page_b;
      p.fits_entirely_in_mall = false;
      return p;
    }

    const uint32_t sink_pages =
        static_cast<uint32_t>((uint64_t{sink_tokens} + cfg_.page_tokens - 1ULL) / cfg_.page_tokens);
    const uint32_t pinned_sink_pages = std::min(sink_pages, max_pages);
    p.mall_pinned_sink_tokens = std::min(sink_tokens, pinned_sink_pages * cfg_.page_tokens);

    const uint32_t rem_pages = max_pages - pinned_sink_pages;
    const uint32_t prefix_pages =
        static_cast<uint32_t>((uint64_t{shared_prefix_tokens} + cfg_.page_tokens - 1ULL) / cfg_.page_tokens);
    const uint32_t pinned_prefix_pages = std::min(prefix_pages, rem_pages);

    // If sink occupied only part of its last page, credit the remainder to prefix cleanly.
    const uint32_t sink_page_slack_toks =
        (pinned_sink_pages * cfg_.page_tokens > p.mall_pinned_sink_tokens)
            ? (pinned_sink_pages * cfg_.page_tokens - p.mall_pinned_sink_tokens)
            : 0U;
    const uint32_t pinned_prefix_tok_cap =
        pinned_prefix_pages * cfg_.page_tokens + sink_page_slack_toks;
    p.mall_pinned_prefix_tokens = std::min(shared_prefix_tokens, pinned_prefix_tok_cap);

    const uint32_t total_pinned_tokens = p.mall_pinned_sink_tokens + p.mall_pinned_prefix_tokens;
    p.mall_pinned_pages =
        static_cast<uint32_t>((uint64_t{total_pinned_tokens} + cfg_.page_tokens - 1ULL) / cfg_.page_tokens);
    p.mall_pinned_bytes = guard::align_up_256(uint64_t{p.mall_pinned_pages} * page_b);

    const uint32_t unpinned_sink = sink_tokens - p.mall_pinned_sink_tokens;
    const uint32_t unpinned_prefix = shared_prefix_tokens - p.mall_pinned_prefix_tokens;
    p.gddr6_resident_prefix_tokens = unpinned_sink + unpinned_prefix;
    p.gddr6_resident_pages =
        static_cast<uint32_t>((uint64_t{p.gddr6_resident_prefix_tokens} + cfg_.page_tokens - 1ULL) /
                              cfg_.page_tokens);
    p.gddr6_resident_bytes = uint64_t{p.gddr6_resident_pages} * page_b;
    p.fits_entirely_in_mall = (p.gddr6_resident_prefix_tokens == 0U);
    return p;
  }

  // Applies the planned MALL footprint to the live RX 7800 XT 64 MiB manager.
  [[nodiscard]] static bool apply_to_mall_manager(guard::GlimmerMall64MiBManager& mall,
                                                    const PrefixResidencyPlan& plan) noexcept {
    if (!mall.set_global_sink_used(plan.mall_pinned_bytes)) return false;
    return mall.verify_invariants();
  }

  [[nodiscard]] constexpr const MallPrefixPinConfig& config() const noexcept { return cfg_; }

 private:
  MallPrefixPinConfig cfg_{};
};

// ============================================================================
// 3. FlashInfer / vLLM-style 2-Stage Cascade Attention & LSE Combiner
// ============================================================================
struct CascadeAttentionSplit {
  size_t prefix_begin = 0U;
  size_t prefix_end = 0U;
  size_t suffix_begin = 0U;
  size_t suffix_end = 0U;
  bool use_cascade = false;

  [[nodiscard]] constexpr size_t prefix_len() const noexcept { return prefix_end - prefix_begin; }
  [[nodiscard]] constexpr size_t suffix_len() const noexcept { return suffix_end - suffix_begin; }
  [[nodiscard]] constexpr size_t total_len() const noexcept { return prefix_len() + suffix_len(); }
};

[[nodiscard]] inline constexpr CascadeAttentionSplit plan_cascade_split(
    size_t total_kv_len,
    size_t shared_prefix_len,
    size_t min_prefix_tokens = kv::kGlobalPageTokens) noexcept {
  CascadeAttentionSplit s{};
  const size_t clamped_pre = std::min(shared_prefix_len, total_kv_len);
  if (clamped_pre >= min_prefix_tokens && clamped_pre > 0U && clamped_pre < total_kv_len) {
    s.prefix_begin = 0U;
    s.prefix_end = clamped_pre;
    s.suffix_begin = clamped_pre;
    s.suffix_end = total_kv_len;
    s.use_cascade = true;
  } else {
    s.prefix_begin = 0U;
    s.prefix_end = 0U;
    s.suffix_begin = 0U;
    s.suffix_end = total_kv_len;
    s.use_cascade = false;
  }
  return s;
}

// Numerically stable online-softmax LSE combiner (natural-log LSE):
//   m       = max(lse_pre, lse_suf)
//   w_pre   = exp(lse_pre - m)
//   w_suf   = exp(lse_suf - m)
//   lse_out = m + log(w_pre + w_suf)
//   o_out   = (w_pre * o_pre + w_suf * o_suf) / (w_pre + w_suf)
//
// Guards:
//   - Empty stage signaled by non-finite LSE (e.g. -inf or NaN).
//   - Non-finite elements in an active stage output are sanitized to 0.0f.
//   - Returns false if both stages are empty/invalid or output buffers are null.
[[nodiscard]] inline bool combine_cascade_lse_f32(
    const float* o_pre,
    float lse_pre,
    const float* o_suf,
    float lse_suf,
    float* o_out,
    float* lse_out,
    size_t head_dim) noexcept {
  if (o_out == nullptr || head_dim == 0U) return false;

  const bool pre_valid = (o_pre != nullptr) && std::isfinite(lse_pre);
  const bool suf_valid = (o_suf != nullptr) && std::isfinite(lse_suf);

  if (!pre_valid && !suf_valid) {
    for (size_t d = 0U; d < head_dim; ++d) o_out[d] = 0.0f;
    if (lse_out != nullptr) *lse_out = -std::numeric_limits<float>::infinity();
    return false;
  }

  if (pre_valid && !suf_valid) {
    for (size_t d = 0U; d < head_dim; ++d) {
      o_out[d] = std::isfinite(o_pre[d]) ? o_pre[d] : 0.0f;
    }
    if (lse_out != nullptr) *lse_out = lse_pre;
    return true;
  }

  if (!pre_valid && suf_valid) {
    for (size_t d = 0U; d < head_dim; ++d) {
      o_out[d] = std::isfinite(o_suf[d]) ? o_suf[d] : 0.0f;
    }
    if (lse_out != nullptr) *lse_out = lse_suf;
    return true;
  }

#if STRATA_GLIMMER_CASCADE_HAS_EXT_WAVE2
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kLn2 = 0.69314718055994530942f;
  const auto w2 = strata::core::ext_wave2::flashinfer_base2_lse_merge(lse_pre * kLog2E, lse_suf * kLog2E);
  const float merged_lse = w2.lse_out_log2 * kLn2;
  if (!std::isfinite(merged_lse) || (w2.w_a + w2.w_b) <= 0.0f) {
    for (size_t d = 0U; d < head_dim; ++d) o_out[d] = 0.0f;
    if (lse_out != nullptr) *lse_out = -std::numeric_limits<float>::infinity();
    return false;
  }
  for (size_t d = 0U; d < head_dim; ++d) {
    const float vp = std::isfinite(o_pre[d]) ? o_pre[d] : 0.0f;
    const float vs = std::isfinite(o_suf[d]) ? o_suf[d] : 0.0f;
    o_out[d] = w2.w_a * vp + w2.w_b * vs;
  }
  if (lse_out != nullptr) {
    *lse_out = merged_lse;
  }
#else
  // Both stages valid — accumulate weights in double for maximal precision.
  const double lp = static_cast<double>(lse_pre);
  const double ls = static_cast<double>(lse_suf);
  const double m = std::max(lp, ls);
  const double w_pre = std::exp(lp - m);
  const double w_suf = std::exp(ls - m);
  const double denom = w_pre + w_suf;
  if (!(denom > 0.0) || !std::isfinite(denom)) {
    for (size_t d = 0U; d < head_dim; ++d) o_out[d] = 0.0f;
    if (lse_out != nullptr) *lse_out = -std::numeric_limits<float>::infinity();
    return false;
  }

  const double alpha = w_pre / denom;
  const double beta = w_suf / denom;
  for (size_t d = 0U; d < head_dim; ++d) {
    const double vp = std::isfinite(o_pre[d]) ? static_cast<double>(o_pre[d]) : 0.0;
    const double vs = std::isfinite(o_suf[d]) ? static_cast<double>(o_suf[d]) : 0.0;
    o_out[d] = static_cast<float>(alpha * vp + beta * vs);
  }
  if (lse_out != nullptr) {
    *lse_out = static_cast<float>(m + std::log(denom));
  }
#endif
  return true;
}

// Reference single-stage scaled dot-product attention producing (O, LSE).
// K and V are row-major [kv_len, head_dim]. Uses online softmax (single pass
// over K/V scores) in double accumulation for numerical accuracy.
inline void attention_stage_f32(
    const float* q,
    const float* k_base,
    const float* v_base,
    size_t kv_len,
    size_t head_dim,
    float scale,
    float* o_out,
    float* lse_out) noexcept {
  if (o_out == nullptr || head_dim == 0U) return;
  if (kv_len == 0U || q == nullptr || k_base == nullptr || v_base == nullptr) {
    for (size_t d = 0U; d < head_dim; ++d) o_out[d] = 0.0f;
    if (lse_out != nullptr) *lse_out = -std::numeric_limits<float>::infinity();
    return;
  }

  alignas(32) double stack_acc[256] = {};
  std::vector<double> heap_acc;
  double* acc = stack_acc;
  if (head_dim > 256U) {
    heap_acc.assign(head_dim, 0.0);
    acc = heap_acc.data();
  }
  double m = -std::numeric_limits<double>::infinity();
  double l = 0.0;

#if defined(__AVX2__) && defined(__FMA__)
  const size_t vec8_end = head_dim & ~size_t{7U};
  const size_t vec4_end = head_dim & ~size_t{3U};
  const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
  auto load4_finite_pd = [&](const float* ptr) noexcept -> __m256d {
    const __m128 raw = _mm_loadu_ps(ptr);
    const __m128i nf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(raw), exp_mask), exp_mask);
    return _mm256_cvtps_pd(_mm_andnot_ps(_mm_castsi128_ps(nf), raw));
  };
  for (size_t t = 0U; t < kv_len; ++t) {
    const float* kt = k_base + t * head_dim;
    const float* vt = v_base + t * head_dim;
    __m256d dot0 = _mm256_setzero_pd();
    __m256d dot1 = _mm256_setzero_pd();
    size_t d = 0U;
    for (; d < vec8_end; d += 8U) {
      dot0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + d)),
                             _mm256_cvtps_pd(_mm_loadu_ps(kt + d)), dot0);
      dot1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + d + 4U)),
                             _mm256_cvtps_pd(_mm_loadu_ps(kt + d + 4U)), dot1);
    }
    const __m256d dsum = _mm256_add_pd(dot0, dot1);
    __m128d d128 = _mm_add_pd(_mm256_castpd256_pd128(dsum), _mm256_extractf128_pd(dsum, 1));
    d128 = _mm_add_sd(d128, _mm_unpackhi_pd(d128, d128));
    double dot = _mm_cvtsd_f64(d128);
    for (; d < head_dim; ++d) {
      dot += static_cast<double>(q[d]) * static_cast<double>(kt[d]);
    }
    const double s = dot * static_cast<double>(scale);
    if (!std::isfinite(s)) continue;

    if (s > m) {
      const double rescale = (l > 0.0) ? std::exp(m - s) : 0.0;
      const __m256d v_rescale = _mm256_set1_pd(rescale);
      size_t dv = 0U;
      for (; dv < vec4_end; dv += 4U) {
        const __m256d ad = _mm256_loadu_pd(acc + dv);
        _mm256_storeu_pd(acc + dv, _mm256_fmadd_pd(ad, v_rescale, load4_finite_pd(vt + dv)));
      }
      for (; dv < head_dim; ++dv) {
        const double vd = std::isfinite(vt[dv]) ? static_cast<double>(vt[dv]) : 0.0;
        acc[dv] = acc[dv] * rescale + vd;
      }
      l = l * rescale + 1.0;
      m = s;
    } else {
      const double w = std::exp(s - m);
      const __m256d v_w = _mm256_set1_pd(w);
      size_t dv = 0U;
      for (; dv < vec4_end; dv += 4U) {
        const __m256d ad = _mm256_loadu_pd(acc + dv);
        _mm256_storeu_pd(acc + dv, _mm256_fmadd_pd(v_w, load4_finite_pd(vt + dv), ad));
      }
      for (; dv < head_dim; ++dv) {
        const double vd = std::isfinite(vt[dv]) ? static_cast<double>(vt[dv]) : 0.0;
        acc[dv] += w * vd;
      }
      l += w;
    }
  }
#else
  for (size_t t = 0U; t < kv_len; ++t) {
    const float* kt = k_base + t * head_dim;
    const float* vt = v_base + t * head_dim;
    double dot = 0.0;
    for (size_t d = 0U; d < head_dim; ++d) {
      dot += static_cast<double>(q[d]) * static_cast<double>(kt[d]);
    }
    const double s = dot * static_cast<double>(scale);
    if (!std::isfinite(s)) continue;

    if (s > m) {
      const double rescale = (l > 0.0) ? std::exp(m - s) : 0.0;
      for (size_t d = 0U; d < head_dim; ++d) {
        const double vd = std::isfinite(vt[d]) ? static_cast<double>(vt[d]) : 0.0;
        acc[d] = acc[d] * rescale + vd;
      }
      l = l * rescale + 1.0;
      m = s;
    } else {
      const double w = std::exp(s - m);
      for (size_t d = 0U; d < head_dim; ++d) {
        const double vd = std::isfinite(vt[d]) ? static_cast<double>(vt[d]) : 0.0;
        acc[d] += w * vd;
      }
      l += w;
    }
  }
#endif

  if (l > 0.0 && std::isfinite(l)) {
    const double inv_l = 1.0 / l;
    for (size_t d = 0U; d < head_dim; ++d) {
      o_out[d] = static_cast<float>(acc[d] * inv_l);
    }
    if (lse_out != nullptr) {
      *lse_out = static_cast<float>(m + std::log(l));
    }
  } else {
    for (size_t d = 0U; d < head_dim; ++d) o_out[d] = 0.0f;
    if (lse_out != nullptr) *lse_out = -std::numeric_limits<float>::infinity();
  }
}

// ============================================================================
// 4. ExLlamaV3-style SWA Dual-Input Attention Sink Combiner
//    Sink tokens [0..sink_count-1] + Ring-buffer local window [pos-window..pos]
//    with zero double-counting when sequence position is inside the window.
// ============================================================================
inline constexpr uint32_t kDefaultSwaSinkTokens = 4U;  // [0..3]

struct SwaDualInputRange {
  uint64_t sink_begin = 0ULL;
  uint64_t sink_end = 0ULL;        // exclusive
  uint64_t window_begin = 0ULL;
  uint64_t window_end = 0ULL;      // exclusive
  bool overlap_removed = false;

  [[nodiscard]] constexpr uint64_t sink_len() const noexcept { return sink_end - sink_begin; }
  [[nodiscard]] constexpr uint64_t window_len() const noexcept { return window_end - window_begin; }
  [[nodiscard]] constexpr uint64_t total_len() const noexcept { return sink_len() + window_len(); }

  // Maps logical token position into the SWA ring buffer slot.
  [[nodiscard]] static constexpr uint32_t ring_slot(
      uint64_t logical_pos,
      uint32_t ring_capacity = kv::kSwaRingCapacity) noexcept {
    return static_cast<uint32_t>(logical_pos % uint64_t{ring_capacity});
  }
};

[[nodiscard]] inline constexpr SwaDualInputRange compute_swa_dual_input_range(
    uint64_t current_pos,
    uint32_t sink_tokens = kDefaultSwaSinkTokens,
    uint32_t window_size = GlimmerConfig::kSwaWindow) noexcept {
  SwaDualInputRange r{};
  const uint64_t seq_len = current_pos + 1ULL;

  // Sink: [0, min(sink_tokens, seq_len))
  r.sink_begin = 0ULL;
  r.sink_end = std::min<uint64_t>(uint64_t{sink_tokens}, seq_len);

  // Raw local window: [max(0, seq_len - window_size), seq_len)
  const uint64_t raw_win_begin =
      (seq_len > uint64_t{window_size}) ? (seq_len - uint64_t{window_size}) : 0ULL;

  // Exclude any overlap with sink tokens to prevent double-counting.
  if (raw_win_begin < r.sink_end) {
    r.window_begin = r.sink_end;
    r.overlap_removed = true;
  } else {
    r.window_begin = raw_win_begin;
    r.overlap_removed = false;
  }
  r.window_end = seq_len;
  return r;
}

// Combines Attention Sink stage (O_sink, LSE_sink) and Ring-Buffer SWA Window
// stage (O_win, LSE_win) via exact online-softmax LSE combination.
[[nodiscard]] inline bool combine_swa_sink_and_window_f32(
    const float* o_sink,
    float lse_sink,
    const float* o_win,
    float lse_win,
    float* o_out,
    float* lse_out,
    size_t head_dim) noexcept {
  return combine_cascade_lse_f32(o_sink, lse_sink, o_win, lse_win, o_out, lse_out, head_dim);
}

[[nodiscard]] inline bool combine_swa_sink_and_window_f32(
    std::span<const float> o_sink,
    float lse_sink,
    std::span<const float> o_win,
    float lse_win,
    std::span<float> o_out,
    float* lse_out = nullptr) noexcept {
  if (o_out.empty() || (!o_sink.empty() && o_sink.size() != o_out.size()) ||
      (!o_win.empty() && o_win.size() != o_out.size())) {
    return false;
  }
  return combine_cascade_lse_f32(
      o_sink.empty() ? nullptr : o_sink.data(), lse_sink,
      o_win.empty() ? nullptr : o_win.data(), lse_win,
      o_out.data(), lse_out, o_out.size());
}

}  // namespace strata::glimmer::cascade
