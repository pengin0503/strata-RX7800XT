// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/paged_kv_block_manager.hpp
// vLLM V1 PagedAttention physical KV block allocator with CoW, content-hash
// prefix dedup, O(1) LRU cache, and 0-SSD PASS multi-tier placement.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sota_common_primitives.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::core {

inline constexpr bool kPagedKvZeroSsdPass = true;
inline constexpr uint32_t kPagedKvInvalidBlockId = std::numeric_limits<uint32_t>::max();
inline constexpr uint64_t kPagedKvInvalidSeqId = std::numeric_limits<uint64_t>::max();

inline bool paged_kv_manager_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_PAGED_KV_MANAGER");
}

inline bool paged_kv_dynamic_demotion_enabled() noexcept {
    return !sota_common::runtime_invariants_violated() &&
           sota_common::env_flag_enabled("STRATA_KV_DYNAMIC_DEMOTION");
}

// Physical KV placement tiers (strictly 0-SSD PASS; no SSD/NVMe tier).
enum class PagedKvTier : uint8_t {
    PrimaryGpu   = 0,  // RX 7800 XT (gfx1101)
    SecondaryGpu = 1,  // Optional RTX 3060 (sm_86; 0 blocks in single-GPU mode)
    PinnedRam    = 2,  // Pinned DDR5 host RAM
};

inline constexpr size_t kPagedKvTierCount = 3;

inline constexpr size_t paged_kv_tier_index(PagedKvTier tier) noexcept {
    return static_cast<size_t>(tier);
}

inline constexpr const char* paged_kv_tier_name(PagedKvTier tier) noexcept {
    switch (tier) {
        case PagedKvTier::PrimaryGpu:   return "PrimaryGpu";
        case PagedKvTier::SecondaryGpu: return "SecondaryGpu";
        case PagedKvTier::PinnedRam:    return "PinnedRam";
    }
    return "Unknown";
}

enum class PagedKvStatus : uint8_t {
    Ok                    = 0,
    InvalidConfig         = 1,
    InvalidSequenceId     = 2,
    SequenceAlreadyExists = 3,
    SequenceNotFound      = 4,
    InvalidBlockIndex     = 5,
    OutOfMemory           = 6,
    Overflow              = 7,
    InvalidArgument       = 8,
    CacheMiss             = 9,
};

struct PagedKvBlockConfig {
    uint32_t block_tokens          = 16;
    uint32_t primary_gpu_blocks    = 0;
    uint32_t secondary_gpu_blocks  = 0;
    uint32_t pinned_ram_blocks     = 0;
    double   watermark_ratio       = 0.05;
    bool     enable_prefix_caching = true;
    bool     allow_ram_spillover   = true;
};

struct PagedKvBlockMeta {
    uint32_t    block_id           = kPagedKvInvalidBlockId;
    uint32_t    tier_local_id      = 0;
    PagedKvTier tier               = PagedKvTier::PrimaryGpu;
    uint32_t    ref_count          = 0;
    uint32_t    num_filled_tokens  = 0;
    uint64_t    content_hash       = 0;
    bool        has_content_hash   = false;
    float       attention_score_ema = 0.0f;
    uint64_t    last_access_step   = 0;
    bool        pinned_hot         = false;  // Sink / needle / local-window pin
    gfx1101::ext_wave4::PutFenceToken put_fence{};
};

struct PagedKvCowResult {
    bool        copied       = false;
    uint32_t    old_block_id = kPagedKvInvalidBlockId;
    uint32_t    new_block_id = kPagedKvInvalidBlockId;
    PagedKvTier old_tier     = PagedKvTier::PrimaryGpu;
    PagedKvTier new_tier     = PagedKvTier::PrimaryGpu;
};

struct PagedKvTierStats {
    uint32_t capacity_blocks         = 0;
    uint32_t used_blocks             = 0;
    uint32_t free_blocks             = 0;
    uint32_t uncached_free_blocks    = 0;
    uint32_t evictable_cached_blocks = 0;
};

struct PagedKvManagerStats {
    uint32_t total_blocks           = 0;
    uint32_t used_blocks            = 0;
    uint32_t free_blocks            = 0;
    uint32_t watermark_blocks       = 0;
    uint32_t active_sequences       = 0;
    uint32_t cached_hash_entries    = 0;
    uint64_t total_allocations      = 0;
    uint64_t total_frees            = 0;
    uint64_t total_forks            = 0;
    uint64_t total_cow_copies       = 0;
    uint64_t prefix_cache_hits      = 0;
    uint64_t prefix_cache_evictions = 0;
    uint64_t oom_rollbacks          = 0;
    std::array<PagedKvTierStats, kPagedKvTierCount> tiers{};
};

// Deterministic 64-bit chained block hash (FNV-1a + SplitMix64 avalanche).
inline uint64_t paged_kv_hash_block(const int32_t* tokens,
                                    size_t count,
                                    uint64_t parent_hash = 0) noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime  = 1099511628211ULL;
    if (tokens == nullptr) count = 0;
    uint64_t h = (kFnvOffset ^ parent_hash) * kFnvPrime;
    for (size_t i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h *= kFnvPrime;
    }
    h = (h ^ static_cast<uint64_t>(count)) * kFnvPrime;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

class PagedKvBlockManager {
public:
    explicit PagedKvBlockManager(const PagedKvBlockConfig& config)
        : config_(config) {
        init_pools();
    }

    bool valid() const noexcept { return valid_; }
    uint32_t block_tokens() const noexcept { return config_.block_tokens; }
    const PagedKvBlockConfig& config() const noexcept { return config_; }

    uint32_t total_blocks() const noexcept { return total_blocks_; }
    uint32_t used_blocks() const noexcept { return total_used_blocks_; }
    uint32_t free_blocks() const noexcept { return total_blocks_ - total_used_blocks_; }
    uint32_t watermark_blocks() const noexcept { return watermark_blocks_; }
    size_t active_sequence_count() const noexcept { return sequences_.size(); }
    gfx1101::ext_wave4::PutFenceToken current_put_fence() const noexcept { return put_fence_; }

    /// Max PinnedRam blocks allowed under 0-SSD (32 GiB host RAM - 2 GiB OS headroom).
    static constexpr uint32_t max_pinned_ram_blocks_for_host_budget(
        uint64_t block_bytes,
        uint64_t active_process_bytes = 0ull,
        uint64_t host_ram_bytes = gfx1101::ext_wave4::kHostRamBytes,
        uint64_t os_headroom_bytes = gfx1101::ext_wave4::kOsHeadroomSwapZeroBytes) noexcept {
        if (block_bytes == 0ull) return 0u;
        const uint64_t cap = gfx1101::ext_wave4::ring_slab_capacity(
            host_ram_bytes, os_headroom_bytes, active_process_bytes);
        const uint64_t max_b = cap / block_bytes;
        return (max_b > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
                   ? std::numeric_limits<uint32_t>::max()
                   : static_cast<uint32_t>(max_b);
    }

    uint32_t count_loadable_prefix_blocks(const std::vector<uint32_t>& sorted_block_ids) const noexcept {
        if (sorted_block_ids.empty()) return 0u;
        return gfx1101::ext_wave4::loadable_prefix_blocks(
            sorted_block_ids.data(), static_cast<uint32_t>(sorted_block_ids.size()));
    }

    PagedKvTierStats tier_stats(PagedKvTier tier) const noexcept {
        const size_t idx = paged_kv_tier_index(tier);
        if (idx >= kPagedKvTierCount) return PagedKvTierStats{};
        const auto& pool = tiers_[idx];
        return PagedKvTierStats{
            pool.capacity,
            pool.used,
            pool.capacity - pool.used,
            pool.free_count,
            pool.cached_count,
        };
    }

    PagedKvManagerStats stats() const noexcept {
        PagedKvManagerStats s{};
        s.total_blocks = total_blocks_;
        s.used_blocks = total_used_blocks_;
        s.free_blocks = total_blocks_ - total_used_blocks_;
        s.watermark_blocks = watermark_blocks_;
        s.active_sequences = static_cast<uint32_t>(sequences_.size());
        s.cached_hash_entries = static_cast<uint32_t>(hash_to_block_.size());
        s.total_allocations = total_allocations_;
        s.total_frees = total_frees_;
        s.total_forks = total_forks_;
        s.total_cow_copies = total_cow_copies_;
        s.prefix_cache_hits = prefix_cache_hits_;
        s.prefix_cache_evictions = prefix_cache_evictions_;
        s.oom_rollbacks = oom_rollbacks_;
        for (size_t i = 0; i < kPagedKvTierCount; ++i) {
            s.tiers[i] = tier_stats(static_cast<PagedKvTier>(i));
        }
        return s;
    }

    bool can_allocate_without_eviction(uint32_t num_blocks) const noexcept {
        if (!valid_) return false;
        const uint32_t avail = available_blocks_for_allocation();
        if (num_blocks > avail || avail-num_blocks < watermark_blocks_) return false;
        // Allocation consumes the preferred tier's uncached LIFO and then its
        // cache, before moving to the next tier. A free page on the later GPU
        // cannot make a promised no-eviction allocation true on this route.
        for (size_t i=0;i<(config_.allow_ram_spillover ? kPagedKvTierCount : 2);++i) {
            if (num_blocks <= tiers_[i].free_count) return true;
            num_blocks-=tiers_[i].free_count;
            if (tiers_[i].cached_count) return false;
        }
        return num_blocks==0;
    }

    bool can_allocate_tokens_without_eviction(uint64_t num_tokens) const noexcept {
        uint32_t needed = 0;
        return valid_ && tokens_to_blocks_checked(num_tokens, needed) &&
               can_allocate_without_eviction(needed);
    }

    PagedKvStatus allocate_sequence(uint64_t seq_id, uint64_t initial_tokens = 0) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        if (sequences_.find(seq_id) != sequences_.end()) return PagedKvStatus::SequenceAlreadyExists;

        uint32_t blocks_needed = 0;
        if (!tokens_to_blocks_checked(initial_tokens, blocks_needed)) {
            ++oom_rollbacks_;
            return PagedKvStatus::Overflow;
        }
        if (blocks_needed > available_blocks_for_allocation()) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        std::vector<uint32_t> allocated;
        allocated.reserve(blocks_needed);
        // A hash-table allocation can throw even after moving its argument.
        // Publish the empty logical directory before checking out physical pages.
        auto [owner, inserted] = sequences_.try_emplace(seq_id);
        if (!inserted) return PagedKvStatus::SequenceAlreadyExists;
        const uint32_t rem = static_cast<uint32_t>(initial_tokens % config_.block_tokens);
        for (uint32_t i = 0; i < blocks_needed; ++i) {
            const uint32_t bid = acquire_block_any_tier();
            if (bid == kPagedKvInvalidBlockId) {
                rollback_acquired_blocks(allocated);
                sequences_.erase(owner);
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
            const bool is_last = (i + 1 == blocks_needed);
            blocks_[bid].meta.num_filled_tokens = (is_last && rem != 0) ? rem : config_.block_tokens;
            allocated.push_back(bid);
        }

        owner->second = SequenceState{initial_tokens, std::move(allocated)};
        return PagedKvStatus::Ok;
    }

    PagedKvStatus append_slots(uint64_t seq_id, uint64_t num_tokens) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;
        if (num_tokens == 0) return PagedKvStatus::Ok;

        SequenceState& seq = it->second;
        uint64_t new_total_tokens = 0;
        if (!sota_common::checked_add_u64(seq.num_tokens, num_tokens, new_total_tokens)) {
            return PagedKvStatus::Overflow;
        }

        uint32_t total_blocks_needed = 0;
        if (!tokens_to_blocks_checked(new_total_tokens, total_blocks_needed)) {
            ++oom_rollbacks_;
            return PagedKvStatus::Overflow;
        }

        const size_t cur_blocks = seq.block_table.size();
        const uint32_t extra_blocks = (total_blocks_needed > cur_blocks)
                                          ? static_cast<uint32_t>(total_blocks_needed - cur_blocks)
                                          : 0;
        const bool tail_is_partial = (seq.num_tokens % config_.block_tokens != 0) && !seq.block_table.empty();
        const bool need_tail_cow = tail_is_partial && !ext_sched::is_kv_page_writable(
            blocks_[seq.block_table.back()].meta.ref_count,
            blocks_[seq.block_table.back()].meta.has_content_hash);

        const uint64_t total_new_phys = static_cast<uint64_t>(extra_blocks) + (need_tail_cow ? 1ULL : 0ULL);
        if (total_new_phys > available_blocks_for_allocation()) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        // Reserve geometrically, and BEFORE acquiring any page or changing a
        // shared tail. Incremental decode must not recopy its whole block table
        // for each new page. This is the only potentially throwing operation.
        reserve_table(seq.block_table, total_blocks_needed);
        const uint32_t old_tail = tail_is_partial ? seq.block_table.back() : kPagedKvInvalidBlockId;
        uint32_t new_tail = old_tail;
        if (need_tail_cow) {
            new_tail = acquire_block_any_tier();
            if (new_tail == kPagedKvInvalidBlockId) {
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
        }
        const uint32_t rem = static_cast<uint32_t>(new_total_tokens % config_.block_tokens);
        for (uint32_t i = 0; i < extra_blocks; ++i) {
            const uint32_t bid = acquire_block_any_tier();
            if (bid == kPagedKvInvalidBlockId) {
                while (seq.block_table.size() > cur_blocks) {
                    release_block_ref(seq.block_table.back());
                    seq.block_table.pop_back();
                }
                if (need_tail_cow) release_block_ref(new_tail);
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
            blocks_[bid].meta.num_filled_tokens = (i + 1 == extra_blocks && rem) ? rem : config_.block_tokens;
            seq.block_table.push_back(bid); // reserved: final table doubles as rollback log
        }
        if (tail_is_partial) {
            if (need_tail_cow) {
                release_block_ref(old_tail);
                seq.block_table[cur_blocks - 1] = new_tail;
                ++total_cow_copies_;
            }
            blocks_[new_tail].meta.num_filled_tokens = (extra_blocks || !rem) ? config_.block_tokens : rem;
        }

        seq.num_tokens = new_total_tokens;
        return PagedKvStatus::Ok;
    }

    PagedKvStatus fork_sequence(uint64_t src_seq_id, uint64_t dst_seq_id) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (src_seq_id == kPagedKvInvalidSeqId || dst_seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        if (src_seq_id == dst_seq_id) return PagedKvStatus::SequenceAlreadyExists;
        auto src_it = sequences_.find(src_seq_id);
        if (src_it == sequences_.end()) return PagedKvStatus::SequenceNotFound;
        if (sequences_.find(dst_seq_id) != sequences_.end()) return PagedKvStatus::SequenceAlreadyExists;

        const SequenceState& src = src_it->second;
        for (uint32_t bid : src.block_table) {
            if (blocks_[bid].meta.ref_count == std::numeric_limits<uint32_t>::max()) {
                return PagedKvStatus::Overflow;
            }
        }

        SequenceState dst{src.num_tokens, src.block_table};
        auto [inserted_it, inserted] = sequences_.emplace(dst_seq_id, std::move(dst));
        (void)inserted;
        for (uint32_t bid : inserted_it->second.block_table) ++blocks_[bid].meta.ref_count;
        ++total_forks_;
        return PagedKvStatus::Ok;
    }

    PagedKvStatus cow_on_write(uint64_t seq_id,
                               size_t logical_block_idx,
                               PagedKvCowResult* out_result = nullptr) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;

        SequenceState& seq = it->second;
        if (logical_block_idx >= seq.block_table.size()) return PagedKvStatus::InvalidBlockIndex;

        const uint32_t old_bid = seq.block_table[logical_block_idx];
        BlockSlot& old_slot = blocks_[old_bid];

        if (ext_sched::is_kv_page_writable(old_slot.meta.ref_count, false)) {
            invalidate_block_hash(old_bid);
            if (out_result != nullptr) {
                *out_result = PagedKvCowResult{false, old_bid, old_bid, old_slot.meta.tier, old_slot.meta.tier};
            }
            return PagedKvStatus::Ok;
        }

        const uint32_t new_bid = acquire_block_any_tier();
        if (new_bid == kPagedKvInvalidBlockId) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        blocks_[new_bid].meta.num_filled_tokens = old_slot.meta.num_filled_tokens;
        --old_slot.meta.ref_count;
        seq.block_table[logical_block_idx] = new_bid;
        ++total_cow_copies_;

        if (out_result != nullptr) {
            *out_result = PagedKvCowResult{true, old_bid, new_bid, old_slot.meta.tier, blocks_[new_bid].meta.tier};
        }
        return PagedKvStatus::Ok;
    }

    PagedKvStatus free_sequence(uint64_t seq_id) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;

        for (uint32_t bid : it->second.block_table) release_block_ref(bid);
        sequences_.erase(it);
        return PagedKvStatus::Ok;
    }

    PagedKvStatus register_full_block_hash(uint64_t seq_id,
                                           size_t logical_block_idx,
                                           uint64_t content_hash) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;

        SequenceState& seq = it->second;
        if (logical_block_idx >= seq.block_table.size()) return PagedKvStatus::InvalidBlockIndex;

        const uint32_t cur_bid = seq.block_table[logical_block_idx];
        BlockSlot& cur_slot = blocks_[cur_bid];
        if (cur_slot.meta.num_filled_tokens < config_.block_tokens) return PagedKvStatus::InvalidArgument;
        if (!config_.enable_prefix_caching) return PagedKvStatus::Ok;

        // Shared immutable bytes cannot be relabelled, including when the
        // requested hash already exists elsewhere in the cache.
        if (cur_slot.meta.has_content_hash && cur_slot.meta.content_hash != content_hash &&
            cur_slot.meta.ref_count > 1) return PagedKvStatus::InvalidArgument;

        auto hash_it = hash_to_block_.find(content_hash);
        if (hash_it != hash_to_block_.end()) {
            const uint32_t canonical_bid = hash_it->second;
            if (canonical_bid == cur_bid) return PagedKvStatus::Ok;
            BlockSlot& canon_slot = blocks_[canonical_bid];
            if (canon_slot.meta.ref_count == std::numeric_limits<uint32_t>::max()) return PagedKvStatus::Overflow;
            if (canon_slot.meta.ref_count == 0) {
                resurrect_evictable_block(canonical_bid);
            } else {
                ++canon_slot.meta.ref_count;
            }
            seq.block_table[logical_block_idx] = canonical_bid;
            release_block_ref(cur_bid);
            ++prefix_cache_hits_;
            return PagedKvStatus::Ok;
        }

        hash_to_block_.emplace(content_hash, cur_bid); // commit after the only fallible allocation
        invalidate_block_hash(cur_bid);
        cur_slot.meta.content_hash = content_hash;
        cur_slot.meta.has_content_hash = true;
        ++put_fence_.generation;
        cur_slot.meta.put_fence = put_fence_;
        return PagedKvStatus::Ok;
    }

    std::optional<uint32_t> lookup_cached_block(uint64_t content_hash) const noexcept {
        if (!valid_ || !config_.enable_prefix_caching) return std::nullopt;
        auto it = hash_to_block_.find(content_hash);
        return (it != hash_to_block_.end()) ? std::optional<uint32_t>(it->second) : std::nullopt;
    }

    PagedKvStatus attach_cached_block(uint64_t seq_id, uint64_t content_hash) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (!config_.enable_prefix_caching) return PagedKvStatus::CacheMiss;
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto seq_it = sequences_.find(seq_id);
        if (seq_it == sequences_.end()) return PagedKvStatus::SequenceNotFound;

        SequenceState& seq = seq_it->second;
        if (seq.num_tokens % config_.block_tokens != 0) return PagedKvStatus::InvalidArgument;
        uint64_t next_tokens = 0;
        if (!sota_common::checked_add_u64(seq.num_tokens, config_.block_tokens, next_tokens)) {
            return PagedKvStatus::Overflow;
        }

        auto hash_it = hash_to_block_.find(content_hash);
        if (hash_it == hash_to_block_.end()) return PagedKvStatus::CacheMiss;
        const uint32_t bid = hash_it->second;
        BlockSlot& slot = blocks_[bid];
        if (slot.meta.ref_count == std::numeric_limits<uint32_t>::max()) return PagedKvStatus::Overflow;
        reserve_table(seq.block_table,seq.block_table.size() + 1u);
        if (slot.meta.ref_count == 0) {
            resurrect_evictable_block(bid);
        } else {
            ++slot.meta.ref_count;
        }
        seq.block_table.push_back(bid);
        seq.num_tokens = next_tokens;
        ++prefix_cache_hits_;
        return PagedKvStatus::Ok;
    }

    std::optional<std::vector<uint32_t>> get_block_table(uint64_t seq_id) const {
        auto it = sequences_.find(seq_id);
        return (it != sequences_.end()) ? std::optional<std::vector<uint32_t>>(it->second.block_table) : std::nullopt;
    }

    std::optional<uint64_t> get_sequence_tokens(uint64_t seq_id) const noexcept {
        auto it = sequences_.find(seq_id);
        return (it != sequences_.end()) ? std::optional<uint64_t>(it->second.num_tokens) : std::nullopt;
    }

    std::optional<PagedKvBlockMeta> get_block_meta(uint32_t block_id) const noexcept {
        if (!valid_ || block_id >= blocks_.size()) return std::nullopt;
        return blocks_[block_id].meta;
    }

    bool has_sequence(uint64_t seq_id) const noexcept {
        return sequences_.find(seq_id) != sequences_.end();
    }

    PagedKvStatus set_block_pinned_hot(uint32_t block_id, bool pinned) noexcept {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (block_id >= blocks_.size()) return PagedKvStatus::InvalidBlockIndex;
        blocks_[block_id].meta.pinned_hot = pinned;
        return PagedKvStatus::Ok;
    }

    PagedKvStatus update_block_attention_score(uint32_t block_id,
                                               float score,
                                               uint64_t step,
                                               float ema_alpha = 0.25f) noexcept {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (block_id >= blocks_.size()) return PagedKvStatus::InvalidBlockIndex;
        const float safe_score = sota_common::sanitize_finite_f32(score, 0.0f);
        const float alpha = sota_common::clamp_finite_f32(ema_alpha, 0.01f, 1.0f, 0.25f);
        auto& m = blocks_[block_id].meta;
        const float updated = (m.last_access_step == 0 || alpha >= 1.0f)
                                  ? safe_score
                                  : (alpha * safe_score + (1.0f - alpha) * m.attention_score_ema);
        m.attention_score_ema = sota_common::sanitize_finite_f32(updated, 0.0f);
        m.last_access_step = step;
        return PagedKvStatus::Ok;
    }

    /// Atomically demotes a single-ref, unpinned GPU block to PinnedRam (0-SSD) with zero-leak accounting.
    PagedKvStatus demote_block_to_ram(uint64_t seq_id,
                                      size_t logical_block_idx,
                                      uint32_t* out_new_block_id = nullptr) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (!config_.allow_ram_spillover) return PagedKvStatus::OutOfMemory;
        return migrate_block_to_tier(seq_id, logical_block_idx, PagedKvTier::PinnedRam,
                                     /*forbid_pinned=*/true, out_new_block_id);
    }

    /// Atomically promotes a single-ref PinnedRam block back to PrimaryGpu/SecondaryGpu with zero-leak accounting.
    PagedKvStatus promote_block_to_gpu(uint64_t seq_id,
                                       size_t logical_block_idx,
                                       PagedKvTier target_tier = PagedKvTier::PrimaryGpu,
                                       uint32_t* out_new_block_id = nullptr) {
        if (!valid_) return PagedKvStatus::InvalidConfig;
        if (target_tier == PagedKvTier::PinnedRam || paged_kv_tier_index(target_tier) >= kPagedKvTierCount) {
            return PagedKvStatus::InvalidArgument;
        }
        return migrate_block_to_tier(seq_id, logical_block_idx, target_tier,
                                     /*forbid_pinned=*/false, out_new_block_id);
    }

    /// Attention-score-driven dynamic hot/cold promotion & demotion for a sequence:
    /// pins sink, local-window, and high-score needle blocks in PrimaryGpu and demotes
    /// lowest-EMA unpinned blocks to PinnedRam to stay within `max_gpu_blocks`.
    PagedKvStatus rebalance_hot_cold_for_sequence(uint64_t seq_id,
                                                  uint32_t max_gpu_blocks,
                                                  uint32_t sink_blocks,
                                                  uint32_t local_window_blocks,
                                                  float needle_score_threshold,
                                                  uint32_t& out_promoted,
                                                  uint32_t& out_demoted) {
        out_promoted = 0;
        out_demoted = 0;
        if (!valid_) return PagedKvStatus::InvalidConfig;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;
        SequenceState& seq = it->second;
        const size_t n = seq.block_table.size();
        if (n == 0) return PagedKvStatus::Ok;

        const size_t sink_end = std::min<size_t>(sink_blocks, n);
        const size_t local_start = (n > local_window_blocks) ? (n - local_window_blocks) : 0;

        // Publish hot/cold policy and count moves before constructing any
        // ranking directory. Most decode steps already meet their budget.
        const bool finite_needle=std::isfinite(needle_score_threshold);
        size_t cur_gpu=0, cold=0, hot=0;
        for (size_t i=0;i<n;++i) {
            auto& m=blocks_[seq.block_table[i]].meta;
            const bool pin=i<sink_end || i>=local_start ||
                (finite_needle && m.attention_score_ema>=needle_score_threshold);
            m.pinned_hot=pin || (m.ref_count>1u && m.pinned_hot);
            if (m.tier==PagedKvTier::PrimaryGpu) {
                ++cur_gpu;
                cold+=m.ref_count==1u && !m.pinned_hot;
            } else if (m.tier==PagedKvTier::PinnedRam && m.ref_count==1u && m.pinned_hot) ++hot;
        }
        const auto& gpu=tiers_[paged_kv_tier_index(PagedKvTier::PrimaryGpu)];
        const auto& ram=tiers_[paged_kv_tier_index(PagedKvTier::PinnedRam)];
        // cur_gpu + hot <= n: they count disjoint logical slots.
        size_t demote=(cur_gpu+hot)>max_gpu_blocks ? cur_gpu+hot-max_gpu_blocks : 0;
        demote=std::min({demote,cold,size_t(config_.allow_ram_spillover ? ram.capacity-ram.used : 0)});
        const size_t after=cur_gpu-demote;
        const size_t promote=after>=max_gpu_blocks ? 0 :
            std::min({hot,size_t(max_gpu_blocks)-after,size_t(gpu.capacity-gpu.used)+demote});
        if (!demote && !promote) return PagedKvStatus::Ok;

        // Rank only the needed prefixes; ordinal is the deterministic tie
        // break when several pages last saw identical attention.
        std::vector<size_t> demotable,promotable;
        if (demote) demotable.reserve(cold);
        if (promote) promotable.reserve(hot);
        for (size_t i=0;i<n;++i) {
            const auto& m=blocks_[seq.block_table[i]].meta;
            if (m.ref_count!=1u) continue;
            if (demote && m.tier==PagedKvTier::PrimaryGpu && !m.pinned_hot) demotable.push_back(i);
            if (promote && m.tier==PagedKvTier::PinnedRam && m.pinned_hot) promotable.push_back(i);
        }
        auto cold_first=[&](size_t a,size_t b) {
            const auto& x=blocks_[seq.block_table[a]].meta;
            const auto& y=blocks_[seq.block_table[b]].meta;
            if (x.attention_score_ema!=y.attention_score_ema) return x.attention_score_ema<y.attention_score_ema;
            if (x.last_access_step!=y.last_access_step) return x.last_access_step<y.last_access_step;
            return a<b;
        };
        auto hot_first=[&](size_t a,size_t b) {
            const float x=blocks_[seq.block_table[a]].meta.attention_score_ema;
            const float y=blocks_[seq.block_table[b]].meta.attention_score_ema;
            return x==y ? a<b : x>y;
        };
        std::partial_sort(demotable.begin(),demotable.begin()+demote,demotable.end(),cold_first);
        std::partial_sort(promotable.begin(),promotable.begin()+promote,promotable.end(),hot_first);
        for (size_t i=0;i<demote;++i) {
            if (demote_block_to_ram(seq_id,demotable[i])!=PagedKvStatus::Ok) break;
            ++out_demoted; --cur_gpu;
        }
        for (size_t i=0;i<promote && cur_gpu<max_gpu_blocks;++i) {
            if (promote_block_to_gpu(seq_id,promotable[i])!=PagedKvStatus::Ok) break;
            ++out_promoted; ++cur_gpu;
        }
        return PagedKvStatus::Ok;
    }

    /// Verifies exact zero-leak slot accounting across all physical tiers.
    bool verify_zero_leak_accounting() const noexcept {
        if (!valid_) return false;
        uint32_t sum_used = 0;
        uint32_t sum_cap = 0;
        for (size_t t = 0; t < kPagedKvTierCount; ++t) {
            const auto& pool = tiers_[t];
            const uint64_t accounted = static_cast<uint64_t>(pool.used) +
                                       static_cast<uint64_t>(pool.free_count) +
                                       static_cast<uint64_t>(pool.cached_count);
            if (accounted != static_cast<uint64_t>(pool.capacity)) return false;
            sum_used += pool.used;
            sum_cap += pool.capacity;
        }
        return (sum_used == total_used_blocks_) && (sum_cap == total_blocks_) &&
               (total_used_blocks_ <= total_blocks_);
    }

private:
    struct BlockSlot {
        PagedKvBlockMeta meta{};
        // Disjoint lifetimes: uncached LIFO uses next, evictable FIFO uses both.
        uint32_t next=kPagedKvInvalidBlockId, prev=kPagedKvInvalidBlockId;
    };

    struct TierPool {
        uint32_t capacity = 0;
        uint32_t used = 0;
        uint32_t free_head=kPagedKvInvalidBlockId, free_count=0;
        uint32_t cached_head=kPagedKvInvalidBlockId, cached_tail=kPagedKvInvalidBlockId, cached_count=0;
    };

    struct SequenceState {
        uint64_t num_tokens = 0;
        std::vector<uint32_t> block_table;
    };

    static void reserve_table(std::vector<uint32_t>& table,size_t required) {
        if (required<=table.capacity()) return;
        const size_t cap=table.capacity();
        const size_t extra=std::min(cap/2,table.max_size()-cap);
        table.reserve(std::max(required,cap+extra));
    }

    // Indices, unlike list iterators, remain valid in independently copied
    // managers. Release/resurrection never allocate, even under host OOM.
    void unlink_cached(TierPool& pool,uint32_t id) noexcept {
        auto& slot=blocks_[id];
        if (slot.prev==kPagedKvInvalidBlockId) pool.cached_head=slot.next;
        else blocks_[slot.prev].next=slot.next;
        if (slot.next==kPagedKvInvalidBlockId) pool.cached_tail=slot.prev;
        else blocks_[slot.next].prev=slot.prev;
        slot.next=slot.prev=kPagedKvInvalidBlockId;
        --pool.cached_count;
    }
    PagedKvStatus migrate_block_to_tier(uint64_t seq_id,
                                        size_t logical_block_idx,
                                        PagedKvTier target_tier,
                                        bool forbid_pinned,
                                        uint32_t* out_new_block_id) {
        if (seq_id == kPagedKvInvalidSeqId) return PagedKvStatus::InvalidSequenceId;
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return PagedKvStatus::SequenceNotFound;
        SequenceState& seq = it->second;
        if (logical_block_idx >= seq.block_table.size()) return PagedKvStatus::InvalidBlockIndex;

        const uint32_t old_bid = seq.block_table[logical_block_idx];
        BlockSlot& old_slot = blocks_[old_bid];
        if (old_slot.meta.tier == target_tier) {
            if (out_new_block_id) *out_new_block_id = old_bid;
            return PagedKvStatus::Ok;
        }
        if ((forbid_pinned && old_slot.meta.pinned_hot) || old_slot.meta.ref_count > 1u) {
            return PagedKvStatus::InvalidArgument;
        }

        const uint32_t new_bid = acquire_block_from_tier(paged_kv_tier_index(target_tier));
        if (new_bid == kPagedKvInvalidBlockId) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        BlockSlot& new_slot = blocks_[new_bid];
        new_slot.meta.num_filled_tokens = old_slot.meta.num_filled_tokens;
        new_slot.meta.attention_score_ema = old_slot.meta.attention_score_ema;
        new_slot.meta.last_access_step = old_slot.meta.last_access_step;
        new_slot.meta.pinned_hot = forbid_pinned ? false : old_slot.meta.pinned_hot;

        const bool had_hash = old_slot.meta.has_content_hash;
        const uint64_t saved_hash = old_slot.meta.content_hash;
        if (had_hash && config_.enable_prefix_caching) {
            auto hash_it = hash_to_block_.find(saved_hash);
            if (hash_it != hash_to_block_.end()) {
                hash_it->second = new_bid;
            } else {
                try {
                    hash_to_block_.emplace(saved_hash, new_bid);
                } catch (...) {
                    release_block_ref(new_bid);
                    throw;
                }
            }
            // Moving committed content keeps its publication generation.
            new_slot.meta.put_fence = old_slot.meta.put_fence;
            old_slot.meta.put_fence = {};
            old_slot.meta.has_content_hash = false;
            old_slot.meta.content_hash = 0;
            new_slot.meta.content_hash = saved_hash;
            new_slot.meta.has_content_hash = true;
        } else {
            invalidate_block_hash(old_bid);
        }
        release_block_ref(old_bid);
        seq.block_table[logical_block_idx] = new_bid;
        if (out_new_block_id) *out_new_block_id = new_bid;
        return PagedKvStatus::Ok;
    }

    void init_pools() {
        valid_ = false;
        if (config_.block_tokens == 0 || !std::isfinite(config_.watermark_ratio) ||
            config_.watermark_ratio < 0.0 || config_.watermark_ratio >= 1.0) {
            return;
        }

        const uint64_t total_u64 = static_cast<uint64_t>(config_.primary_gpu_blocks) +
                                   static_cast<uint64_t>(config_.secondary_gpu_blocks) +
                                   static_cast<uint64_t>(config_.pinned_ram_blocks);
        if (total_u64 == 0 || total_u64 >= static_cast<uint64_t>(kPagedKvInvalidBlockId)) return;

        const uint32_t allocatable = config_.primary_gpu_blocks + config_.secondary_gpu_blocks +
                                     (config_.allow_ram_spillover ? config_.pinned_ram_blocks : 0U);
        if (allocatable == 0) return;

        total_blocks_ = static_cast<uint32_t>(total_u64);
        watermark_blocks_ = std::min<uint32_t>(
            allocatable,
            static_cast<uint32_t>(std::ceil(static_cast<double>(allocatable) * config_.watermark_ratio)));

        blocks_.resize(total_blocks_);
        const std::array<uint32_t, kPagedKvTierCount> caps = {
            config_.primary_gpu_blocks, config_.secondary_gpu_blocks, config_.pinned_ram_blocks,
        };

        uint32_t next_global_id = 0;
        for (size_t t = 0; t < kPagedKvTierCount; ++t) {
            TierPool& pool = tiers_[t];
            pool.capacity = caps[t];
            pool.used = 0;
            const auto tier = static_cast<PagedKvTier>(t);
            for (uint32_t local = caps[t]; local > 0; --local) {
                const uint32_t local_idx = local - 1;
                const uint32_t gid = next_global_id + local_idx;
                BlockSlot& slot = blocks_[gid];
                slot.meta = PagedKvBlockMeta{gid, local_idx, tier, 0, 0, 0, false};
                slot.next = pool.free_head;
                pool.free_head = gid;
                ++pool.free_count;
            }
            next_global_id += caps[t];
        }
        valid_ = true;
    }

    bool tokens_to_blocks_checked(uint64_t num_tokens, uint32_t& out_blocks) const noexcept {
        if (num_tokens == 0) {
            out_blocks = 0;
            return true;
        }
        const uint64_t b = (num_tokens - 1ULL) / static_cast<uint64_t>(config_.block_tokens) + 1ULL;
        if (b > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
        out_blocks = static_cast<uint32_t>(b);
        return true;
    }

    uint32_t available_blocks_for_allocation() const noexcept {
        uint32_t avail = (tiers_[0].capacity - tiers_[0].used) + (tiers_[1].capacity - tiers_[1].used);
        if (config_.allow_ram_spillover) avail += (tiers_[2].capacity - tiers_[2].used);
        return avail;
    }

    uint32_t acquire_block_any_tier() noexcept {
        const size_t max_tier = config_.allow_ram_spillover ? kPagedKvTierCount : 2;
        for (size_t t = 0; t < max_tier; ++t) {
            const uint32_t bid = acquire_block_from_tier(t);
            if (bid != kPagedKvInvalidBlockId) return bid;
        }
        return kPagedKvInvalidBlockId;
    }

    uint32_t acquire_block_from_tier(size_t tier_idx) noexcept {
        TierPool& pool = tiers_[tier_idx];
        uint32_t bid = kPagedKvInvalidBlockId;
        if (pool.free_head != kPagedKvInvalidBlockId) {
            bid = pool.free_head;
            pool.free_head = blocks_[bid].next;
            blocks_[bid].next = kPagedKvInvalidBlockId;
            --pool.free_count;
        } else if (pool.cached_head != kPagedKvInvalidBlockId) {
            bid = pool.cached_head;
            unlink_cached(pool,bid);
            invalidate_block_hash(bid);
            ++prefix_cache_evictions_;
        } else {
            return kPagedKvInvalidBlockId;
        }
        BlockSlot& slot = blocks_[bid];
        slot.meta.ref_count = 1;
        slot.meta.num_filled_tokens = 0;
        slot.meta.attention_score_ema = 0.0f;
        slot.meta.last_access_step = 0;
        slot.meta.pinned_hot = false;
        ++pool.used;
        ++total_used_blocks_;
        ++total_allocations_;
        return bid;
    }

    void resurrect_evictable_block(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        TierPool& pool = tiers_[paged_kv_tier_index(slot.meta.tier)];
        unlink_cached(pool,bid);
        slot.meta.ref_count = 1;
        ++pool.used;
        ++total_used_blocks_;
        ++total_allocations_;
    }

    void release_block_ref(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        if (slot.meta.ref_count == 0) return;
        if (--slot.meta.ref_count > 0) return;

        TierPool& pool = tiers_[paged_kv_tier_index(slot.meta.tier)];
        --pool.used;
        --total_used_blocks_;
        ++total_frees_;

        if (config_.enable_prefix_caching && slot.meta.has_content_hash) {
            slot.prev=pool.cached_tail;
            slot.next=kPagedKvInvalidBlockId;
            if (pool.cached_tail==kPagedKvInvalidBlockId) pool.cached_head=bid;
            else blocks_[pool.cached_tail].next=bid;
            pool.cached_tail=bid;
            ++pool.cached_count;
            return;
        }
        slot.meta.num_filled_tokens = 0;
        slot.next=pool.free_head;
        pool.free_head=bid;
        ++pool.free_count;
    }

    void rollback_acquired_blocks(const std::vector<uint32_t>& acquired) noexcept {
        for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
            invalidate_block_hash(*it);
            release_block_ref(*it);
        }
    }

    void invalidate_block_hash(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        if (!slot.meta.has_content_hash) return;
        auto it = hash_to_block_.find(slot.meta.content_hash);
        if (it != hash_to_block_.end() && it->second == bid) hash_to_block_.erase(it);
        slot.meta.content_hash = 0;
        slot.meta.has_content_hash = false;
        ++put_fence_.epoch;
        slot.meta.put_fence = gfx1101::ext_wave4::PutFenceToken{};
    }

    PagedKvBlockConfig config_{};
    bool valid_ = false;
    uint32_t total_blocks_ = 0;
    uint32_t total_used_blocks_ = 0;
    uint32_t watermark_blocks_ = 0;

    std::vector<BlockSlot> blocks_;
    std::array<TierPool, kPagedKvTierCount> tiers_{};
    std::unordered_map<uint64_t, SequenceState> sequences_;
    std::unordered_map<uint64_t, uint32_t> hash_to_block_;

    uint64_t total_allocations_ = 0;
    uint64_t total_frees_ = 0;
    uint64_t total_forks_ = 0;
    uint64_t total_cow_copies_ = 0;
    uint64_t prefix_cache_hits_ = 0;
    uint64_t prefix_cache_evictions_ = 0;
    uint64_t oom_rollbacks_ = 0;
    gfx1101::ext_wave4::PutFenceToken put_fence_{1u, 0u};
};

}  // namespace strata::core
