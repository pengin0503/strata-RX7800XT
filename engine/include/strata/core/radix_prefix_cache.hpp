#pragma once
// SGLang RadixAttention compressed token-sequence prefix tree + HiCache two-tier
// VRAM + Pinned DDR5 RAM hierarchical KV prefix cache. Strictly 0-SSD PASS.

#include "sota_common_primitives.hpp"
#include "strata/common/radix_cache_core.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvRadixPrefixCache = "STRATA_RADIX_PREFIX_CACHE";
inline constexpr bool kRadixPrefixCacheZeroSsdPass = true;
inline constexpr std::uint32_t kRadixSingleGpuVramGiB = 16u;
inline constexpr std::uint32_t kRadixDualGpuVramGiB = 28u;

using TokenId = std::int32_t;
using BlockId = std::uint64_t;
using NodeId = std::uint64_t;

inline constexpr NodeId kInvalidNodeId = 0u;
inline constexpr NodeId kRootNodeId = 1u;

inline bool radix_prefix_cache_enabled() noexcept {
    return sota_common::env_flag_enabled(kEnvRadixPrefixCache);
}

enum class CacheTier : std::uint8_t {
    Vram = 0,
    PinnedRam = 1,
};

inline constexpr const char* cache_tier_name(CacheTier tier) noexcept {
    switch (tier) {
        case CacheTier::Vram:      return "VRAM";
        case CacheTier::PinnedRam: return "PinnedDDR5RAM";
    }
    return "Unknown";
}

struct RadixPrefixCacheConfig {
    std::size_t vram_block_capacity = 4096u;
    std::size_t ram_block_capacity = 16384u;
    bool respect_env_toggle = false;
    std::uint32_t prefix_chunk_tokens = 64u;  // Wave s11p74: incremental chunk prefix granularity
    std::uint64_t prefetch_cooldown_us = 250000u;

    static RadixPrefixCacheConfig from_env(
        std::size_t vram_cap = 4096u, std::size_t ram_cap = 16384u) noexcept {
        return RadixPrefixCacheConfig{vram_cap, ram_cap, true, 64u, 250000u};
    }
};

struct RadixInsertResult {
    bool ok = false;
    NodeId node_id = kInvalidNodeId;
    std::size_t already_present_tokens = 0u;
    std::size_t inserted_tokens = 0u;
    CacheTier inserted_tier = CacheTier::Vram;
};

struct RadixMatchResult {
    std::size_t matched_tokens = 0u;
    std::size_t vram_matched_tokens = 0u;
    std::size_t ram_matched_tokens = 0u;
    NodeId last_node_id = kRootNodeId;
    ::strata::gfx1101::ext_wave3::ChunkPrefixState chunk_prefix{};
    ::strata::gfx1101::ext_wave3::ContiguousHitBitmap hit_bitmap{};
    int leading_hit_chunks = 0;
    std::vector<BlockId> kv_blocks;
    std::vector<BlockId> vram_blocks;
    std::vector<BlockId> ram_blocks;
};

struct RadixPromoteResult {
    bool ok = false;
    std::size_t promoted_blocks = 0u;
    std::size_t promoted_nodes = 0u;
    std::size_t evicted_vram_blocks = 0u;
};

struct RadixCacheTelemetry {
    std::uint64_t total_lookups = 0u;
    std::uint64_t total_hits = 0u;
    std::uint64_t total_misses = 0u;
    std::uint64_t vram_hits = 0u;
    std::uint64_t ram_hits = 0u;
    std::uint64_t evictions_to_ram = 0u;
    std::uint64_t evictions_dropped = 0u;
    std::uint64_t promotions_to_vram = 0u;
    std::uint64_t prefix_tokens_reused = 0u;
    std::uint64_t vram_tokens_reused = 0u;
    std::uint64_t ram_tokens_reused = 0u;

    [[nodiscard]] double hit_rate() const noexcept {
        return (total_lookups == 0u) ? 0.0 : (static_cast<double>(total_hits) / static_cast<double>(total_lookups));
    }
};

class RadixPrefixCache {
public:
    explicit RadixPrefixCache(RadixPrefixCacheConfig config = {}) : config_(config) { init_root(); }

    RadixPrefixCache(std::size_t vram_block_capacity,
                     std::size_t ram_block_capacity,
                     bool respect_env_toggle = false)
        : config_{vram_block_capacity, ram_block_capacity, respect_env_toggle} {
        init_root();
    }

    [[nodiscard]] const RadixPrefixCacheConfig& config() const noexcept { return config_; }
    [[nodiscard]] const RadixCacheTelemetry& telemetry() const noexcept { return telemetry_; }
    [[nodiscard]] std::size_t vram_used_blocks() const noexcept { return vram_used_blocks_; }
    [[nodiscard]] std::size_t ram_used_blocks() const noexcept { return ram_used_blocks_; }
    [[nodiscard]] std::size_t total_used_blocks() const noexcept { return vram_used_blocks_ + ram_used_blocks_; }
    [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] bool is_active() const noexcept {
        return !config_.respect_env_toggle || radix_prefix_cache_enabled();
    }

    void clear() {
        // Preserve the already allocated root. Reset cannot strand an empty
        // node table on a failed allocation (even under host memory pressure).
        if (nodes_.empty()) init_root(); // also reusable after a move
        auto root=nodes_.find(kRootNodeId);
        root->second.children.clear();
        for (auto it=nodes_.begin();it!=nodes_.end();) {
            if (it==root) ++it;
            else it=nodes_.erase(it);
        }
        vram_used_blocks_ = 0u;
        ram_used_blocks_ = 0u;
        // Do not reuse handles held by requests from before clear().
        access_tick_ = 0u;
        ++put_fence_.epoch;
        put_fence_.generation = 0u;
        cms_table_.fill(0u);
        cms_ops_ = 0u;
        last_prefetch_us_ = 0u;
    }

    void reset_telemetry() noexcept { telemetry_ = RadixCacheTelemetry{}; }

    RadixInsertResult insert(std::span<const TokenId> tokens,
                             std::span<const BlockId> kv_blocks,
                             CacheTier tier = CacheTier::Vram) {
        RadixInsertResult res{};
        if (!is_active() || tokens.size() != kv_blocks.size()) return res;
        if (tokens.empty()) {
            res.ok = true;
            res.node_id = kRootNodeId;
            res.inserted_tier = tier;
            return res;
        }

        NodeId curr_id = kRootNodeId;
        NodeId split_mid_id = kInvalidNodeId;
        NodeId split_child_id = kInvalidNodeId;
        struct RollbackOnThrow {
            RadixPrefixCache& cache;
            const NodeId& mid; const NodeId& child;
            int depth=std::uncaught_exceptions();
            ~RollbackOnThrow() {
                if (mid!=kInvalidNodeId && std::uncaught_exceptions()>depth)
                    cache.rollback_split_if_possible(mid,child);
            }
        } rollback{*this,split_mid_id,split_child_id};
        std::size_t pos = 0u;
        while (pos < tokens.size()) {
            auto& curr = nodes_.at(curr_id);
            auto child_it = curr.children.find(tokens[pos]);
            if (child_it == curr.children.end()) break;
            const NodeId child_id = child_it->second;
            auto& child = nodes_.at(child_id);
            const std::size_t lcp = common_prefix_len(tokens.subspan(pos), child.edge_tokens);
            child.last_access_tick = next_tick();
            child.slru.record_hit();
            cms_record(child_id);

            if (lcp == child.edge_tokens.size()) {
                pos += lcp;
                curr_id = child_id;
            } else {
                const std::size_t remaining = tokens.size() - (pos + lcp);
                if (remaining > 0u && !can_ever_fit(remaining, tier)) {
                    res.node_id = curr_id;
                    res.already_present_tokens = pos;
                    return res;
                }
                const NodeId mid_id = split_node(child_id, lcp);
                if (mid_id == kInvalidNodeId) return res;
                split_mid_id = mid_id;
                split_child_id = child_id;
                pos += lcp;
                curr_id = mid_id;
                break;
            }
        }

        res.already_present_tokens = pos;
        if (pos == tokens.size()) {
            res.ok = true;
            res.node_id = curr_id;
            res.inserted_tier = (curr_id == kRootNodeId) ? tier : nodes_.at(curr_id).tier;
            return res;
        }

        auto fail_with_rollback = [&]() {
            rollback_split_if_possible(split_mid_id, split_child_id);
            res.ok = false;
            res.node_id = (split_mid_id != kInvalidNodeId && !has_node(split_mid_id)) ? kInvalidNodeId : curr_id;
            return res;
        };

        const std::size_t rem = tokens.size() - pos;
        if (!can_ever_fit(rem, tier)) return fail_with_rollback();

        // Lazily compute protected ancestor set only when eviction is actually needed.
        std::unordered_set<NodeId> protected_path;
        bool protected_ready = false;
        auto get_protected = [&]() -> const std::unordered_set<NodeId>* {
            if (!protected_ready) {
                protected_path = collect_ancestor_set(curr_id);
                protected_ready = true;
            }
            return &protected_path;
        };

        CacheTier actual_tier = tier;
        if (tier == CacheTier::Vram) {
            bool vram_ready = false;
            if (rem <= config_.vram_block_capacity) {
                const std::size_t headroom = sat_sub(config_.vram_block_capacity, vram_used_blocks_);
                if (rem > headroom) (void)evict_vram_to_ram_internal(rem - headroom, get_protected());
                vram_ready = (rem <= sat_sub(config_.vram_block_capacity, vram_used_blocks_));
            }
            if (!vram_ready) actual_tier = CacheTier::PinnedRam;
        }

        if (actual_tier == CacheTier::PinnedRam) {
            if (rem > config_.ram_block_capacity) return fail_with_rollback();
            const std::size_t headroom = sat_sub(config_.ram_block_capacity, ram_used_blocks_);
            if (rem > headroom) (void)evict_ram_internal(rem - headroom, get_protected());
            if (rem > sat_sub(config_.ram_block_capacity, ram_used_blocks_)) {
                return fail_with_rollback();
            }
        }

        const NodeId new_id = allocate_node_id();
        if (new_id == kInvalidNodeId) {
            rollback_split_if_possible(split_mid_id, split_child_id);
            return res;
        }

        Node leaf{};
        leaf.id = new_id;
        leaf.parent = curr_id;
        leaf.edge_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos), tokens.end());
        leaf.kv_blocks.assign(kv_blocks.begin() + static_cast<std::ptrdiff_t>(pos), kv_blocks.end());
        leaf.tier = actual_tier;
        leaf.last_access_tick = next_tick();
        const TokenId first_tok = leaf.edge_tokens.front();
        auto at = nodes_.emplace(new_id, std::move(leaf)).first;
        try {
            nodes_.at(curr_id).children.emplace(first_tok, new_id);
        } catch (...) {
            nodes_.erase(at); // no unlinked node or phantom block charge on host OOM
            throw;
        }
        ++put_fence_.generation;
        at->second.put_fence=put_fence_;
        cms_record(new_id);

        if (actual_tier == CacheTier::Vram) vram_used_blocks_ += rem;
        else ram_used_blocks_ += rem;

        res.ok = true;
        res.node_id = new_id;
        res.inserted_tokens = rem;
        res.inserted_tier = actual_tier;
        return res;
    }

    RadixInsertResult insert(const std::vector<TokenId>& tokens,
                             const std::vector<BlockId>& kv_blocks,
                             CacheTier tier = CacheTier::Vram) {
        return insert(std::span<const TokenId>(tokens), std::span<const BlockId>(kv_blocks), tier);
    }

    RadixMatchResult match_prefix(std::span<const TokenId> tokens,
                                  bool auto_promote_to_vram = false) {
        RadixMatchResult res{};
        ++telemetry_.total_lookups;
        if (!is_active() || tokens.empty()) {
            ++telemetry_.total_misses;
            return res;
        }

        NodeId curr_id = kRootNodeId;
        std::size_t pos = 0u;
        while (pos < tokens.size()) {
            auto& curr = nodes_.at(curr_id);
            auto child_it = curr.children.find(tokens[pos]);
            if (child_it == curr.children.end()) break;
            const NodeId child_id = child_it->second;
            auto& child = nodes_.at(child_id);
            const std::size_t lcp = common_prefix_len(tokens.subspan(pos), child.edge_tokens);
            child.last_access_tick = next_tick();
            child.slru.record_hit();
            cms_record(child_id);

            const auto blk_end = child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(lcp);
            res.kv_blocks.insert(res.kv_blocks.end(), child.kv_blocks.begin(), blk_end);
            if (child.tier == CacheTier::Vram) {
                res.vram_matched_tokens += lcp;
                res.vram_blocks.insert(res.vram_blocks.end(), child.kv_blocks.begin(), blk_end);
            } else {
                res.ram_matched_tokens += lcp;
                res.ram_blocks.insert(res.ram_blocks.end(), child.kv_blocks.begin(), blk_end);
            }

            res.matched_tokens += lcp;
            pos += lcp;

            if (lcp < child.edge_tokens.size()) {
                const NodeId mid_id = split_node(child_id, lcp);
                res.last_node_id = mid_id;
                break;
            }
            curr_id = child_id;
            res.last_node_id = child_id;
        }

        if (res.matched_tokens > 0u) {
            ++telemetry_.total_hits;
            if (res.vram_matched_tokens > 0u) ++telemetry_.vram_hits;
            if (res.ram_matched_tokens > 0u) ++telemetry_.ram_hits;
            telemetry_.vram_tokens_reused += res.vram_matched_tokens;
            telemetry_.ram_tokens_reused += res.ram_matched_tokens;
            telemetry_.prefix_tokens_reused += res.matched_tokens;
            if (auto_promote_to_vram && res.ram_matched_tokens > 0u &&
                res.last_node_id != kRootNodeId && res.last_node_id != kInvalidNodeId) {
                // Access ticks order LRU entries; they are not microseconds.
                const auto now=static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
                if (!last_prefetch_us_ || !gfx1101::ext_wave4::prefetch_in_cooldown(
                        now,last_prefetch_us_,config_.prefetch_cooldown_us)) {
                    last_prefetch_us_=now;
                    (void)promote_to_vram(res.last_node_id);
                }
            }
        } else {
            ++telemetry_.total_misses;
        }
        if (!res.matched_tokens) return res;
        // A live node ID identifies its complete root-relative token path, even
        // after an edge split. Never use the summary itself to establish a hit.
        if (res.last_node_id!=kInvalidNodeId && summary_node_==res.last_node_id &&
            summary_size_==res.matched_tokens) {
            res.chunk_prefix=summary_;
        } else {
            const std::size_t width=std::max<std::uint32_t>(config_.prefix_chunk_tokens,1u);
            const std::size_t full=res.matched_tokens/width, tail=res.matched_tokens%width;
            constexpr std::uint64_t seed=0x9E3779B97F4A7C15ULL;
            std::uint64_t h=seed;
            auto p=tokens.begin();
            for (std::size_t c=0;c<full;++c) {
                for (std::size_t k=0;k<width;++k,++p)
                    h=strata::common::splitmix64_mix(h^static_cast<std::uint64_t>(*p));
                res.chunk_prefix.push_full_chunk(h);
            }
            if(tail) {
                h=seed; // disjoint tail: the rolling field already covers every complete chunk
                for (std::size_t k=0;k<tail;++k,++p)
                    h=strata::common::splitmix64_mix(h^static_cast<std::uint64_t>(*p));
                res.chunk_prefix.set_partial_tail(h,static_cast<std::uint32_t>(tail));
            }
            summary_node_=res.last_node_id; summary_size_=res.matched_tokens; summary_=res.chunk_prefix;
        }
        const auto full=res.chunk_prefix.full_chunks;
        res.hit_bitmap.bits=full>=64 ? UINT64_MAX : (UINT64_C(1)<<full)-1;
        res.leading_hit_chunks=res.hit_bitmap.leading_contiguous_hits();
        return res;
    }

    RadixMatchResult match_prefix(const std::vector<TokenId>& tokens,
                                  bool auto_promote_to_vram = false) {
        return match_prefix(std::span<const TokenId>(tokens), auto_promote_to_vram);
    }

    bool pin(NodeId node_id) noexcept {
        if (node_id == kInvalidNodeId || node_id == kRootNodeId) return false;
        auto it = nodes_.find(node_id);
        constexpr std::uint32_t kMaxPin = (std::numeric_limits<std::uint32_t>::max)();
        if (it == nodes_.end() || it->second.self_pin_count == kMaxPin) return false;

        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            const auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end() || cur_it->second.subtree_pin_count == kMaxPin) return false;
            cur = cur_it->second.parent;
        }

        ++it->second.self_pin_count;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end()) break;
            ++cur_it->second.subtree_pin_count;
            cur_it->second.last_access_tick = next_tick();
            cur = cur_it->second.parent;
        }
        return true;
    }

    bool unpin(NodeId node_id) noexcept {
        if (node_id == kInvalidNodeId || node_id == kRootNodeId) return false;
        auto it = nodes_.find(node_id);
        if (it == nodes_.end() || it->second.self_pin_count == 0u) return false;

        --it->second.self_pin_count;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end()) break;
            if (cur_it->second.subtree_pin_count > 0u) --cur_it->second.subtree_pin_count;
            cur = cur_it->second.parent;
        }
        return true;
    }

    [[nodiscard]] std::uint32_t pin_count(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? 0u : it->second.self_pin_count;
    }

    [[nodiscard]] std::uint32_t subtree_pin_count(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? 0u : it->second.subtree_pin_count;
    }

    [[nodiscard]] bool has_node(NodeId node_id) const noexcept {
        return nodes_.find(node_id) != nodes_.end();
    }

    [[nodiscard]] CacheTier node_tier(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? CacheTier::Vram : it->second.tier;
    }

    std::size_t evict_vram_to_ram(std::size_t needed_blocks) {
        return evict_vram_to_ram_internal(needed_blocks, nullptr);
    }

    std::size_t evict_ram(std::size_t needed_blocks) {
        return evict_ram_internal(needed_blocks, nullptr);
    }

    RadixPromoteResult promote_to_vram(NodeId node_id) {
        RadixPromoteResult res{};
        if (node_id == kInvalidNodeId || node_id == kRootNodeId || nodes_.find(node_id) == nodes_.end()) return res;

        std::vector<NodeId> ram_nodes;
        std::size_t blocks_needed=0;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) return res;
            const auto& node=it->second;
            if (node.tier==CacheTier::PinnedRam) {
                if (node.kv_blocks.size()>config_.vram_block_capacity-blocks_needed) return res;
                blocks_needed+=node.kv_blocks.size();
                ram_nodes.push_back(cur);
            }
            cur = node.parent;
        }
        if (ram_nodes.empty()) { res.ok = true; return res; }
        const std::size_t headroom = sat_sub(config_.vram_block_capacity, vram_used_blocks_);
        if (blocks_needed > headroom) {
            const auto protected_path=collect_ancestor_set(node_id);
            res.evicted_vram_blocks = evict_vram_to_ram_internal(blocks_needed - headroom, &protected_path);
        }
        if (blocks_needed > sat_sub(config_.vram_block_capacity, vram_used_blocks_)) {
            return res;
        }

        for (auto it=ram_nodes.rbegin();it!=ram_nodes.rend();++it) {
            auto& n = nodes_.at(*it);
            const std::size_t nb = n.kv_blocks.size();
            n.tier = CacheTier::Vram;
            n.last_access_tick = next_tick();
            ram_used_blocks_ -= nb;
            vram_used_blocks_ += nb;
            res.promoted_blocks += nb;
            ++res.promoted_nodes;
        }
        telemetry_.promotions_to_vram += res.promoted_blocks;
        res.ok = true;
        return res;
    }

private:
    struct Node {
        NodeId id = kInvalidNodeId;
        NodeId parent = kInvalidNodeId;
        std::vector<TokenId> edge_tokens;
        std::vector<BlockId> kv_blocks;
        CacheTier tier = CacheTier::Vram;
        std::uint32_t self_pin_count = 0u;
        std::uint32_t subtree_pin_count = 0u;
        std::uint64_t last_access_tick = 0u;
        ext_sched::SlruEntry slru{};
        std::size_t branch_high_water = 0u;
        gfx1101::ext_wave4::PutFenceToken put_fence{};
        std::map<TokenId, NodeId> children;
    };

    [[nodiscard]] static constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
        return strata::common::sat_sub_size(a, b);
    }

    void init_root() {
        Node root{};
        root.id = kRootNodeId;
        root.parent = kInvalidNodeId;
        root.tier = CacheTier::Vram;
        nodes_.emplace(kRootNodeId, std::move(root));
    }

    [[nodiscard]] NodeId allocate_node_id() noexcept {
        return (next_node_id_ == (std::numeric_limits<NodeId>::max)()) ? kInvalidNodeId : next_node_id_++;
    }

    [[nodiscard]] std::uint64_t next_tick() noexcept {
        if (access_tick_ < (std::numeric_limits<std::uint64_t>::max)()) ++access_tick_;
        return access_tick_;
    }

    [[nodiscard]] static std::size_t common_prefix_len(
        std::span<const TokenId> a, const std::vector<TokenId>& b) noexcept {
        return strata::common::common_prefix_length(a.data(), a.size(), b.data(), b.size());
    }

    [[nodiscard]] bool can_ever_fit(std::size_t blocks, CacheTier tier) const noexcept {
        return (tier == CacheTier::Vram)
                   ? (blocks <= config_.vram_block_capacity || blocks <= config_.ram_block_capacity)
                   : (blocks <= config_.ram_block_capacity);
    }

    [[nodiscard]] std::unordered_set<NodeId> collect_ancestor_set(NodeId node_id) const {
        std::unordered_set<NodeId> ancestors;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            ancestors.insert(cur);
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) break;
            cur = it->second.parent;
        }
        return ancestors;
    }

    NodeId split_node(NodeId child_id, std::size_t split_offset) {
        auto child_it = nodes_.find(child_id);
        if (child_it == nodes_.end()) return kInvalidNodeId;
        auto& child = child_it->second;
        if (split_offset == 0u || split_offset >= child.edge_tokens.size()) return kInvalidNodeId;
        const NodeId mid_id = allocate_node_id();
        if (mid_id == kInvalidNodeId) return kInvalidNodeId;

        const NodeId parent_id = child.parent;
        const TokenId first_tok = child.edge_tokens.front();
        const TokenId suffix_first_tok = child.edge_tokens[split_offset];
        const auto off = static_cast<std::ptrdiff_t>(split_offset);

        Node mid{};
        mid.id = mid_id;
        mid.parent = parent_id;
        mid.edge_tokens.assign(child.edge_tokens.begin(), child.edge_tokens.begin() + off);
        mid.kv_blocks.assign(child.kv_blocks.begin(), child.kv_blocks.begin() + off);
        mid.tier = child.tier;
        mid.subtree_pin_count = child.subtree_pin_count;
        mid.last_access_tick = child.last_access_tick;
        mid.slru = child.slru;
        mid.branch_high_water = std::max<std::size_t>(child.branch_high_water, 1u);
        mid.children.emplace(suffix_first_tok, child_id);

        // Allocation may rehash, but references remain valid. Publish BEFORE
        // changing the old edge: failed insertion leaves the tree traversable.
        nodes_.emplace(mid_id, std::move(mid));
        child.edge_tokens.erase(child.edge_tokens.begin(), child.edge_tokens.begin() + off);
        child.kv_blocks.erase(child.kv_blocks.begin(), child.kv_blocks.begin() + off);
        child.parent = mid_id;
        nodes_.at(parent_id).children[first_tok] = mid_id;
        return mid_id;
    }

    void rollback_split_if_possible(NodeId mid_id, NodeId child_id) {
        if (mid_id == kInvalidNodeId || child_id == kInvalidNodeId) return;
        auto mid_it = nodes_.find(mid_id);
        auto child_it = nodes_.find(child_id);
        if (mid_it == nodes_.end() || child_it == nodes_.end()) return;
        Node& mid = mid_it->second;
        Node& child = child_it->second;
        if (mid.self_pin_count != 0u || mid.children.size() != 1u ||
            child.parent != mid_id || mid.tier != child.tier || mid.edge_tokens.empty()) return;
        auto parent_it = nodes_.find(mid.parent);
        if (parent_it == nodes_.end()) return;

        const TokenId first_tok = mid.edge_tokens.front();
        // split_node erased the prefix without shrinking the original
        // vectors. Their capacity still fits the unsplit data; rollback
        // therefore never allocates or loses either half under OOM.
        child.edge_tokens.insert(child.edge_tokens.begin(),mid.edge_tokens.begin(),mid.edge_tokens.end());
        child.kv_blocks.insert(child.kv_blocks.begin(),mid.kv_blocks.begin(),mid.kv_blocks.end());
        child.parent = mid.parent;
        parent_it->second.children[first_tok] = child_id;
        nodes_.erase(mid_it);
    }

    [[nodiscard]] bool has_vram_child(const Node& node) const noexcept {
        for (const auto& kv : node.children) {
            auto it = nodes_.find(kv.second);
            if (it != nodes_.end() && it->second.tier == CacheTier::Vram) return true;
        }
        return false;
    }

    template <typename EligiblePred>
    [[nodiscard]] NodeId select_lru_victim(EligiblePred&& eligible) const noexcept {
        // Wave s11p72: S3-FIFO / SLRU scan-resistant victim selection (probationary before protected).
        NodeId victim_id = kInvalidNodeId;
        bool victim_is_protected = true;
        float victim_keep_score = std::numeric_limits<float>::infinity();
        std::uint64_t best_tick = (std::numeric_limits<std::uint64_t>::max)();
        for (const auto& kv : nodes_) {
            const Node& n = kv.second;
            if (!eligible(n)) continue;
            const bool is_prot = (n.slru.segment == ext_sched::SlruSegment::kProtected);
            const auto w4_tier = (n.tier == CacheTier::Vram)
                                     ? gfx1101::ext_wave4::KvTierKind::kVram
                                     : gfx1101::ext_wave4::KvTierKind::kPinnedRam;
            const float keep_score = gfx1101::ext_wave4::prefix_eviction_keep_score(
                w4_tier, static_cast<float>(cms_estimate(n.id)));
            const bool better_tier = (!is_prot && victim_is_protected);
            const bool same_tier = (is_prot == victim_is_protected);
            if (victim_id == kInvalidNodeId || better_tier ||
                (same_tier && (keep_score < victim_keep_score ||
                               (keep_score == victim_keep_score &&
                                (n.last_access_tick < best_tick ||
                                 (n.last_access_tick == best_tick && n.id < victim_id)))))) {
                victim_id = n.id;
                victim_is_protected = is_prot;
                victim_keep_score = keep_score;
                best_tick = n.last_access_tick;
            }
        }
        return victim_id;
    }

    void detach_and_erase_leaf(NodeId victim_id) {
        auto vit = nodes_.find(victim_id);
        if (vit == nodes_.end()) return;
        auto pit = nodes_.find(vit->second.parent);
        if (pit != nodes_.end() && !vit->second.edge_tokens.empty()) {
            pit->second.children.erase(vit->second.edge_tokens.front());
        }
        nodes_.erase(vit);
    }

    std::size_t evict_vram_to_ram_internal(
        std::size_t needed_blocks, const std::unordered_set<NodeId>* protected_nodes) {
        if (needed_blocks == 0u || vram_used_blocks_ == 0u) return 0u;
        std::size_t freed = 0u;
        std::unordered_set<NodeId> skipped_victims;
        while (freed < needed_blocks && vram_used_blocks_ > 0u) {
            const NodeId victim_id = select_lru_victim([&](const Node& n) noexcept {
                return n.id != kRootNodeId && n.tier == CacheTier::Vram && n.subtree_pin_count == 0u &&
                       (protected_nodes == nullptr || protected_nodes->count(n.id) == 0u) &&
                       skipped_victims.count(n.id) == 0u && !has_vram_child(n);
            });
            if (victim_id == kInvalidNodeId) break;

            auto& victim = nodes_.at(victim_id);
            const std::size_t nb = victim.kv_blocks.size();
            bool can_demote_to_ram = false;
            if (nb <= config_.ram_block_capacity) {
                const std::size_t ram_headroom = sat_sub(config_.ram_block_capacity, ram_used_blocks_);
                if (nb > ram_headroom) (void)evict_ram_internal(nb - ram_headroom, protected_nodes);
                can_demote_to_ram = (nb <= sat_sub(config_.ram_block_capacity, ram_used_blocks_));
            }
            if (can_demote_to_ram) {
                victim.tier = CacheTier::PinnedRam;
                vram_used_blocks_ -= nb;
                ram_used_blocks_ += nb;
                telemetry_.evictions_to_ram += nb;
                freed += nb;
            } else {
                if (!victim.children.empty()) {
                    skipped_victims.insert(victim_id);
                    continue;
                }
                vram_used_blocks_ -= nb;
                telemetry_.evictions_dropped += nb;
                freed += nb;
                detach_and_erase_leaf(victim_id);
            }
        }
        return freed;
    }

    std::size_t evict_ram_internal(
        std::size_t needed_blocks, const std::unordered_set<NodeId>* protected_nodes) {
        if (needed_blocks == 0u || ram_used_blocks_ == 0u) return 0u;
        std::size_t freed = 0u;
        while (freed < needed_blocks && ram_used_blocks_ > 0u) {
            const NodeId victim_id = select_lru_victim([&](const Node& n) noexcept {
                return n.id != kRootNodeId && n.tier == CacheTier::PinnedRam && n.subtree_pin_count == 0u &&
                       n.children.empty() && (protected_nodes == nullptr || protected_nodes->count(n.id) == 0u);
            });
            if (victim_id == kInvalidNodeId) break;

            const std::size_t nb = nodes_.at(victim_id).kv_blocks.size();
            ram_used_blocks_ -= nb;
            telemetry_.evictions_dropped += nb;
            freed += nb;
            detach_and_erase_leaf(victim_id);
        }
        return freed;
    }

    RadixPrefixCacheConfig config_{};
    RadixCacheTelemetry telemetry_{};
    std::unordered_map<NodeId, Node> nodes_;
    std::size_t vram_used_blocks_ = 0u;
    std::size_t ram_used_blocks_ = 0u;
    NodeId summary_node_=kInvalidNodeId;
    std::size_t summary_size_=0;
    gfx1101::ext_wave3::ChunkPrefixState summary_{};
    NodeId next_node_id_ = kRootNodeId + 1u;
    std::uint64_t access_tick_ = 0u;
    static constexpr std::uint32_t kCmsRows = 4u;
    static constexpr std::uint32_t kCmsWidth = 256u;
    static constexpr std::uint32_t kCmsWidthMask = kCmsWidth - 1u;
    std::array<std::uint8_t, kCmsRows * kCmsWidth> cms_table_{};
    std::uint64_t cms_ops_ = 0u;
    std::uint64_t last_prefetch_us_ = 0u;
    gfx1101::ext_wave4::PutFenceToken put_fence_{1u, 0u};

    void cms_record(NodeId id) noexcept {
        for (std::uint32_t r = 0u; r < kCmsRows; ++r) {
            const std::uint32_t idx = r * kCmsWidth + gfx1101::ext_wave4::cms_row_hash(id, r, kCmsWidthMask);
            if (cms_table_[idx] < 255u) ++cms_table_[idx];
        }
        if ((++cms_ops_ & 0xFFFu) == 0u) cms_decay();
    }

    [[nodiscard]] std::uint8_t cms_estimate(NodeId id) const noexcept {
        std::uint8_t mn = 255u;
        for (std::uint32_t r = 0u; r < kCmsRows; ++r) {
            const std::uint32_t idx = r * kCmsWidth + gfx1101::ext_wave4::cms_row_hash(id, r, kCmsWidthMask);
            if (cms_table_[idx] < mn) mn = cms_table_[idx];
        }
        return mn;
    }

    void cms_decay() noexcept {
        for (std::size_t i = 0u; i < cms_table_.size(); i += 8u) {
            std::uint64_t packed = 0u;
            std::memcpy(&packed, &cms_table_[i], sizeof(packed));
            packed = gfx1101::ext_wave4::cms_swar_halve_u8x8(packed);
            std::memcpy(&cms_table_[i], &packed, sizeof(packed));
        }
    }
};

}  // namespace strata::core
