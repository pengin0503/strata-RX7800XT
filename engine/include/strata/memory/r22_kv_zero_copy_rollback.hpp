#pragma once

#include "strata/common/rx7800xt_os_mem_guard.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::memory::r22 {

// Track A Exact (Delta-KLD = 0.0) — R22 Lane 06:
// Paged KV-Cache Zero-Copy Block-Table Rollback & GDN State Snapshot Ring
// for speculative decoding (T = 1..6) on AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM).
//
// Hard Invariants:
//   - Default-OFF opt-in: STRATA_R22_ZERO_COPY_ROLLBACK=0 (ZeroCopyRollbackConfig::enabled == false).
//   - Dynamic env reads only (no static caching, no raw atoi parsing).
//   - Strict VRAM safe-cap accounting: 15872 MiB headless / 15360 MiB display, 0-SSD spill.
//   - alignas(16) on all public structs.
//   - Zero block leaks, zero double-frees, bit-exact KV/GDN state restoration (Delta-KLD = 0.0).

using strata::common::kMiB;
inline constexpr uint64_t kHeadlessSafeCapMiB = 15872ULL;
inline constexpr uint64_t kDisplaySafeCapMiB = 15360ULL;
inline constexpr uint64_t kDefaultGdnStateBytes = 60ULL * kMiB;  // 60 MiB GDN recurrent state
inline constexpr uint64_t kDefaultKvBytesPerToken = 16384ULL;    // 16 KiB/token across QSA KV layers
inline constexpr uint32_t kMinSpecTokens = 1U;
inline constexpr uint32_t kMaxSpecTokens = 6U;
inline constexpr uint32_t kDefaultBlockTokens = 16U;
inline constexpr uint32_t kInvalidBlockId = (std::numeric_limits<uint32_t>::max)();

enum class InitStatus : uint8_t {
    Ok = 0,
    InvalidConfig,
    VramSafeCapExceeded,
};

enum class BlockState : uint8_t {
    Free = 0,
    Active = 1,
    PrefixPinned = 2,
};

// Safe dynamic env parser: never caches in static const, never calls atoi.
inline bool read_env_zero_copy_rollback_opt_in() noexcept {
    const char* raw = std::getenv("STRATA_R22_ZERO_COPY_ROLLBACK");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string_view val(raw);
    return val == "1" || val == "true" || val == "TRUE" || val == "on" || val == "ON";
}

// Safe dynamic VRAM safe-cap parser: clamps to hardware ceiling (15872 headless / 15360 display).
inline uint64_t read_env_vram_safe_cap_mib(bool display_attached) noexcept {
    const uint64_t hard_ceiling = display_attached ? kDisplaySafeCapMiB : kHeadlessSafeCapMiB;
    const char* raw = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
    if (raw == nullptr || raw[0] == '\0') {
        return hard_ceiling;
    }
    char* endptr = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(raw, &endptr, 10);
    if (errno != 0 || endptr == raw || *endptr != '\0' || parsed == 0ULL) {
        return hard_ceiling;
    }
    return (std::min)(static_cast<uint64_t>(parsed), hard_ceiling);
}

// Deterministic SplitMix64 step used for exact recurrent GDN state fingerprinting & verification.
inline uint64_t mix_gdn_state_digest(uint64_t prev_digest, uint64_t token_id, uint64_t pos) noexcept {
    uint64_t x = prev_digest ^ (token_id * 0x9e3779b97f4a7c15ULL) ^ (pos * 0xbf58476d1ce4e5b9ULL);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct alignas(16) ZeroCopyRollbackConfig {
    bool enabled = false;           // Default-OFF opt-in (STRATA_R22_ZERO_COPY_ROLLBACK=0)
    bool display_attached = false;  // false => 15872 MiB cap, true => 15360 MiB cap
    uint16_t pad0 = 0;
    uint32_t max_spec_tokens = kMaxSpecTokens;  // T_max in [1..6]
    uint32_t gdn_ring_depth = kMaxSpecTokens + 1U;
    uint32_t block_tokens = kDefaultBlockTokens;
    uint32_t num_physical_blocks = 2048U;
    uint32_t max_prefix_entries = 512U;
    uint64_t kv_bytes_per_token = kDefaultKvBytesPerToken;
    uint64_t gdn_state_bytes = kDefaultGdnStateBytes;
    uint64_t base_vram_reserved_bytes = 12288ULL * kMiB;  // 12 GiB resident weights/activations
    uint64_t safe_cap_mib = kHeadlessSafeCapMiB;

    static ZeroCopyRollbackConfig from_env(bool display_mode = false) noexcept {
        ZeroCopyRollbackConfig cfg;
        cfg.enabled = read_env_zero_copy_rollback_opt_in();
        cfg.display_attached = display_mode;
        cfg.safe_cap_mib = read_env_vram_safe_cap_mib(display_mode);
        return cfg;
    }
};

struct alignas(16) VramBudgetReport {
    uint64_t safe_cap_bytes = 0;
    uint64_t base_reserved_bytes = 0;
    uint64_t kv_pool_bytes = 0;
    uint64_t gdn_ring_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t total_allocated_bytes = 0;
    uint64_t headroom_bytes = 0;
    bool within_safe_cap = false;
    uint8_t pad[7] = {};
};

struct alignas(16) PhysicalBlockMeta {
    uint64_t content_hash = 0;
    uint64_t last_touch_tick = 0;
    uint32_t refcount = 0;
    uint32_t generation = 0;
    uint32_t token_count = 0;
    uint8_t state = static_cast<uint8_t>(BlockState::Free);
    uint8_t in_prefix_cache = 0;
    uint8_t pad[2] = {};
};

struct alignas(16) GdnStateSlot {
    uint64_t state_digest = 0;
    uint64_t step_token_pos = 0;
    uint64_t generation = 0;
    uint32_t slot_index = 0;
    uint32_t valid = 0;
};

struct alignas(16) SpeculativeCheckpoint {
    uint64_t committed_gdn_digest = 0;
    uint32_t committed_seq_len = 0;
    uint32_t committed_num_blocks = 0;
    uint32_t committed_gdn_ring_idx = 0;
    uint32_t draft_tokens_t = 0;
    uint32_t allocated_tail_blocks = 0;
    bool active = false;
    uint8_t pad[3] = {};
};

struct alignas(16) RollbackOutcome {
    uint64_t bytes_memcpy_eliminated_now = 0;
    uint64_t restored_gdn_digest = 0;
    uint32_t accepted_tokens = 0;
    uint32_t rejected_tokens = 0;
    uint32_t blocks_reclaimed_now = 0;
    uint32_t new_seq_len = 0;
    uint32_t new_block_table_len = 0;
    uint32_t active_gdn_ring_idx = 0;
    bool zero_copy_path_used = false;
    bool ok = false;
    uint8_t pad[6] = {};
};

struct alignas(16) RollbackMetrics {
    uint64_t total_spec_steps = 0;
    uint64_t total_rejections = 0;
    uint64_t total_full_accepts = 0;
    uint64_t total_tokens_proposed = 0;
    uint64_t total_tokens_accepted = 0;
    uint64_t total_tokens_rejected = 0;
    uint64_t blocks_allocated = 0;
    uint64_t blocks_reclaimed = 0;
    uint64_t prefix_pins = 0;
    uint64_t prefix_evictions = 0;
    uint64_t gdn_ring_swaps = 0;
    uint64_t gdn_memcpy_bytes_eliminated = 0;
    uint64_t kv_zero_copy_bytes_eliminated = 0;
    uint64_t total_bytes_memcpy_eliminated = 0;
    uint64_t double_free_attempts_blocked = 0;
    uint64_t oom_rejections = 0;
};

struct alignas(16) InvariantReport {
    uint64_t total_pool_blocks = 0;
    uint64_t free_blocks = 0;
    uint64_t active_unique_blocks = 0;
    uint64_t prefix_cached_blocks = 0;
    uint64_t expected_total_refs = 0;
    uint64_t actual_total_refs = 0;
    uint64_t leaked_blocks = 0;
    uint64_t double_free_violations = 0;
    bool ok = false;
    uint8_t pad[7] = {};
};

struct alignas(16) PrefixCacheEntry {
    uint64_t content_hash = 0;
    uint32_t block_id = kInvalidBlockId;
    uint32_t pad = 0;
};

class PagedKvZeroCopyRollbackManager {
public:
    PagedKvZeroCopyRollbackManager() = default;

    static VramBudgetReport evaluate_vram_budget(const ZeroCopyRollbackConfig& cfg) noexcept {
        VramBudgetReport r{};
        const uint64_t hard_ceiling_mib =
            cfg.display_attached ? kDisplaySafeCapMiB : kHeadlessSafeCapMiB;
        const uint64_t effective_cap_mib = (std::min)(cfg.safe_cap_mib, hard_ceiling_mib);
        r.safe_cap_bytes = effective_cap_mib * kMiB;
        r.base_reserved_bytes = cfg.base_vram_reserved_bytes;

        const uint64_t block_bytes =
            saturating_mul(static_cast<uint64_t>(cfg.block_tokens), cfg.kv_bytes_per_token);
        r.kv_pool_bytes = saturating_mul(static_cast<uint64_t>(cfg.num_physical_blocks), block_bytes);
        r.gdn_ring_bytes = saturating_mul(static_cast<uint64_t>(cfg.gdn_ring_depth), cfg.gdn_state_bytes);
        r.metadata_bytes = saturating_add(
            saturating_mul(static_cast<uint64_t>(cfg.num_physical_blocks), sizeof(PhysicalBlockMeta)),
            saturating_mul(static_cast<uint64_t>(cfg.gdn_ring_depth), sizeof(GdnStateSlot)));

        // Overflow-safe summation.
        const uint64_t sum1 = saturating_add(r.base_reserved_bytes, r.kv_pool_bytes);
        const uint64_t sum2 = saturating_add(sum1, r.gdn_ring_bytes);
        r.total_allocated_bytes = saturating_add(sum2, r.metadata_bytes);
        r.within_safe_cap = (r.total_allocated_bytes <= r.safe_cap_bytes);
        r.headroom_bytes = r.within_safe_cap ? (r.safe_cap_bytes - r.total_allocated_bytes) : 0ULL;
        return r;
    }

    InitStatus init(const ZeroCopyRollbackConfig& cfg) {
        initialized_ = false;
        if (cfg.max_spec_tokens < kMinSpecTokens || cfg.max_spec_tokens > kMaxSpecTokens ||
            cfg.gdn_ring_depth < cfg.max_spec_tokens + 1U || cfg.block_tokens == 0U ||
            cfg.num_physical_blocks == 0U || cfg.kv_bytes_per_token == 0U ||
            cfg.gdn_state_bytes == 0U ||
            static_cast<size_t>(cfg.num_physical_blocks) >
                (std::numeric_limits<size_t>::max)() / static_cast<size_t>(cfg.block_tokens)) {
            return InitStatus::InvalidConfig;
        }

        const VramBudgetReport budget = evaluate_vram_budget(cfg);
        if (!budget.within_safe_cap) {
            return InitStatus::VramSafeCapExceeded;
        }

        config_ = cfg;
        budget_ = budget;
        metrics_ = RollbackMetrics{};
        checkpoint_ = SpeculativeCheckpoint{};

        block_meta_.assign(cfg.num_physical_blocks, PhysicalBlockMeta{});
        in_free_list_.assign(cfg.num_physical_blocks, 1U);
        free_list_.clear();
        free_list_.reserve(cfg.num_physical_blocks);
        // Push in reverse so block 0 is allocated first.
        for (uint32_t i = cfg.num_physical_blocks; i > 0U; --i) {
            free_list_.push_back(i - 1U);
        }

        block_table_.clear();
        block_tokens_storage_.assign(
            static_cast<size_t>(cfg.num_physical_blocks) * cfg.block_tokens, 0ULL);
        prefix_lru_.clear();
        prefix_index_.clear();

        gdn_ring_.assign(cfg.gdn_ring_depth, GdnStateSlot{});
        for (uint32_t i = 0; i < cfg.gdn_ring_depth; ++i) {
            gdn_ring_[i].slot_index = i;
            gdn_ring_[i].valid = 0U;
        }

        active_gdn_ring_idx_ = 0U;
        gdn_ring_[0].state_digest = kInitialGdnDigest;
        gdn_ring_[0].step_token_pos = 0ULL;
        gdn_ring_[0].generation = 1ULL;
        gdn_ring_[0].valid = 1U;

        seq_len_ = 0U;
        logical_tokens_.clear();
        tick_ = 1ULL;
        gdn_generation_ = 1ULL;
        initialized_ = true;
        return InitStatus::Ok;
    }

    bool is_initialized() const noexcept { return initialized_; }
    bool is_zero_copy_enabled() const noexcept { return config_.enabled; }
    const ZeroCopyRollbackConfig& config() const noexcept { return config_; }
    const VramBudgetReport& vram_budget() const noexcept { return budget_; }
    const RollbackMetrics& metrics() const noexcept { return metrics_; }

    uint32_t seq_len() const noexcept { return seq_len_; }
    uint32_t block_table_size() const noexcept { return static_cast<uint32_t>(block_table_.size()); }
    uint32_t free_block_count() const noexcept { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t prefix_cache_size() const noexcept { return static_cast<uint32_t>(prefix_lru_.size()); }
    uint32_t active_gdn_ring_idx() const noexcept { return active_gdn_ring_idx_; }
    uint64_t active_gdn_digest() const noexcept {
        return initialized_ ? gdn_ring_[active_gdn_ring_idx_].state_digest : 0ULL;
    }
    bool has_active_checkpoint() const noexcept { return checkpoint_.active; }

    // Read a token stored in the paged KV cache at logical position `pos` (for exactness tests).
    bool read_kv_token(uint32_t logical_pos, uint64_t& out_token) const noexcept {
        if (!initialized_ || logical_pos >= seq_len_) {
            return false;
        }
        const uint32_t bidx = logical_pos / config_.block_tokens;
        const uint32_t offset = logical_pos % config_.block_tokens;
        if (bidx >= block_table_.size()) {
            return false;
        }
        const uint32_t phys = block_table_[bidx];
        out_token = block_tokens_storage_[static_cast<size_t>(phys) * config_.block_tokens + offset];
        return true;
    }

    // Append committed prompt / prefill tokens (outside speculative verification).
    bool append_committed_tokens(const std::vector<uint64_t>& tokens) {
        if (!initialized_ || checkpoint_.active) {
            return false;
        }
        for (uint64_t tok : tokens) {
            if (!append_single_token_internal(tok)) {
                return false;
            }
            const uint64_t next_digest =
                mix_gdn_state_digest(gdn_ring_[active_gdn_ring_idx_].state_digest, tok, seq_len_);
            gdn_ring_[active_gdn_ring_idx_].state_digest = next_digest;
            gdn_ring_[active_gdn_ring_idx_].step_token_pos = seq_len_;
            gdn_ring_[active_gdn_ring_idx_].generation = ++gdn_generation_;
            gdn_ring_[active_gdn_ring_idx_].valid = 1U;
        }
        return true;
    }

    // Pin all complete (full) blocks in the current sequence into the shared prefix cache.
    // Shared prefix blocks hold an extra refcount (+1) and are never overwritten in place.
    uint32_t pin_completed_prefix_blocks() {
        if (!initialized_ || checkpoint_.active) {
            return 0U;
        }
        uint32_t pinned_now = 0U;
        const uint32_t full_blocks = seq_len_ / config_.block_tokens;
        for (uint32_t bidx = 0; bidx < full_blocks; ++bidx) {
            const uint32_t phys = block_table_[bidx];
            auto& meta = block_meta_[phys];
            if (meta.in_prefix_cache != 0U) {
                meta.last_touch_tick = ++tick_;
                continue;
            }
            if (config_.max_prefix_entries == 0U) {
                break;
            }
            if (prefix_lru_.size() >= config_.max_prefix_entries) {
                evict_prefix_lru(1U);
            }
            const uint64_t hash = compute_block_content_hash(phys);
            if (prefix_index_.find(hash) != prefix_index_.end()) {
                continue;
            }
            prefix_lru_.push_front(PrefixCacheEntry{hash, phys, 0U});
            try {
                prefix_index_.emplace(hash, prefix_lru_.begin());
            } catch (...) {
                prefix_lru_.pop_front();
                throw;
            }
            meta.content_hash = hash;
            meta.last_touch_tick = ++tick_;
            meta.refcount += 1U;
            meta.in_prefix_cache = 1U;
            meta.state = static_cast<uint8_t>(BlockState::PrefixPinned);
            ++metrics_.prefix_pins;
            ++pinned_now;
        }
        return pinned_now;
    }

    // Evict up to `count` least-recently-used prefix cache entries, decrementing refcounts
    // and reclaiming any physical block whose refcount drops to 0.
    uint32_t evict_prefix_lru(uint32_t count) {
        if (!initialized_) {
            return 0U;
        }
        uint32_t evicted = 0U;
        while (evicted < count && !prefix_lru_.empty()) {
            const PrefixCacheEntry back = prefix_lru_.back();
            prefix_index_.erase(back.content_hash);
            prefix_lru_.pop_back();

            auto& meta = block_meta_[back.block_id];
            meta.in_prefix_cache = 0U;
            release_block_internal(back.block_id);
            ++metrics_.prefix_evictions;
            ++evicted;
        }
        return evicted;
    }

    // Begin speculative decoding verification step for T draft tokens (1 <= T <= max_spec_tokens).
    bool begin_speculative_step(const std::vector<uint64_t>& draft_tokens) {
        if (!initialized_ || checkpoint_.active) {
            return false;
        }
        if (draft_tokens.size() < kMinSpecTokens || draft_tokens.size() > config_.max_spec_tokens) {
            return false;
        }
        const uint32_t t = static_cast<uint32_t>(draft_tokens.size());
        if (seq_len_ > (std::numeric_limits<uint32_t>::max)() - t) {
            return false;
        }

        const uint32_t target_len = seq_len_ + t;
        const uint32_t target_blocks = blocks_for_tokens(target_len);
        const uint32_t current_blocks = static_cast<uint32_t>(block_table_.size());
        const uint32_t needed_blocks =
            (target_blocks > current_blocks) ? (target_blocks - current_blocks) : 0U;

        // Reclaim LRU prefix entries if needed so we stay strictly within VRAM safe cap (0-SSD spill).
        while (free_list_.size() < needed_blocks && !prefix_lru_.empty()) {
            evict_prefix_lru(1U);
        }
        if (free_list_.size() < needed_blocks) {
            ++metrics_.oom_rejections;
            return false;
        }

        // Save O(1) rollback checkpoint before mutating block table or GDN ring.
        checkpoint_.committed_seq_len = seq_len_;
        checkpoint_.committed_num_blocks = current_blocks;
        checkpoint_.committed_gdn_ring_idx = active_gdn_ring_idx_;
        checkpoint_.committed_gdn_digest = gdn_ring_[active_gdn_ring_idx_].state_digest;
        checkpoint_.draft_tokens_t = t;
        checkpoint_.allocated_tail_blocks = needed_blocks;
        checkpoint_.active = true;

        // Populate speculative KV slots and GDN ring slots 1..T.
        uint64_t running_digest = checkpoint_.committed_gdn_digest;
        for (uint32_t k = 0; k < t; ++k) {
            if (!append_single_token_internal(draft_tokens[k])) {
                // Roll back cleanly on unexpected failure.
                rollback_to_checkpoint_blocks_internal(checkpoint_.committed_num_blocks);
                seq_len_ = checkpoint_.committed_seq_len;
                if (!block_table_.empty()) {
                    const uint32_t tail_rem = seq_len_ % config_.block_tokens;
                    block_meta_[block_table_.back()].token_count =
                        (tail_rem == 0U) ? config_.block_tokens : tail_rem;
                }
                logical_tokens_.resize(seq_len_);
                checkpoint_.active = false;
                return false;
            }
            const uint32_t slot_idx =
                (checkpoint_.committed_gdn_ring_idx + k + 1U) % config_.gdn_ring_depth;
            running_digest = mix_gdn_state_digest(running_digest, draft_tokens[k], seq_len_);
            gdn_ring_[slot_idx].state_digest = running_digest;
            gdn_ring_[slot_idx].step_token_pos = seq_len_;
            gdn_ring_[slot_idx].generation = ++gdn_generation_;
            gdn_ring_[slot_idx].valid = 1U;
        }

        ++metrics_.total_spec_steps;
        metrics_.total_tokens_proposed += t;
        return true;
    }

    // Resolve speculative step with `accepted` tokens in [0..T].
    // On rejection (accepted < T):
    //   - O(1) block-table length rollback + refcount reclamation of unneeded speculative tail blocks.
    //   - O(1) GDN ring-index swap to (committed_gdn_ring_idx + accepted) % gdn_ring_depth.
    //   - Zero KV slot copy/zeroing and zero 60 MiB GDN state memcpy when config_.enabled == true.
    RollbackOutcome resolve_speculative_step(uint32_t accepted) {
        RollbackOutcome out{};
        if (!initialized_ || !checkpoint_.active || accepted > checkpoint_.draft_tokens_t) {
            out.ok = false;
            return out;
        }

        const uint32_t t = checkpoint_.draft_tokens_t;
        const uint32_t rejected = t - accepted;
        const uint32_t final_seq_len = checkpoint_.committed_seq_len + accepted;
        const uint32_t final_num_blocks = blocks_for_tokens(final_seq_len);

        // O(1) logical-to-physical block-table rollback + tail block refcount reclamation.
        const uint32_t reclaimed = rollback_to_checkpoint_blocks_internal(final_num_blocks);
        seq_len_ = final_seq_len;
        if (!block_table_.empty()) {
            const uint32_t tail_rem = final_seq_len % config_.block_tokens;
            block_meta_[block_table_.back()].token_count =
                (tail_rem == 0U) ? config_.block_tokens : tail_rem;
        }
        logical_tokens_.resize(final_seq_len);

        // O(1) GDN ring-index swap to the exact post-accepted state (Delta-KLD = 0.0).
        const uint32_t target_ring_idx =
            (checkpoint_.committed_gdn_ring_idx + accepted) % config_.gdn_ring_depth;
        active_gdn_ring_idx_ = target_ring_idx;

        uint64_t bytes_eliminated_now = 0ULL;
        if (rejected > 0U) {
            ++metrics_.total_rejections;
            if (config_.enabled) {
                const uint64_t gdn_saved = config_.gdn_state_bytes;
                const uint64_t kv_saved =
                    static_cast<uint64_t>(rejected) * config_.kv_bytes_per_token;
                bytes_eliminated_now = gdn_saved + kv_saved;

                metrics_.gdn_memcpy_bytes_eliminated += gdn_saved;
                metrics_.kv_zero_copy_bytes_eliminated += kv_saved;
                metrics_.total_bytes_memcpy_eliminated += bytes_eliminated_now;
                ++metrics_.gdn_ring_swaps;
            }
        } else {
            ++metrics_.total_full_accepts;
            if (config_.enabled) {
                ++metrics_.gdn_ring_swaps;
            }
        }

        metrics_.total_tokens_accepted += accepted;
        metrics_.total_tokens_rejected += rejected;

        checkpoint_.active = false;

        out.accepted_tokens = accepted;
        out.rejected_tokens = rejected;
        out.blocks_reclaimed_now = reclaimed;
        out.new_seq_len = seq_len_;
        out.new_block_table_len = static_cast<uint32_t>(block_table_.size());
        out.active_gdn_ring_idx = active_gdn_ring_idx_;
        out.restored_gdn_digest = gdn_ring_[active_gdn_ring_idx_].state_digest;
        out.bytes_memcpy_eliminated_now = bytes_eliminated_now;
        out.zero_copy_path_used = config_.enabled;
        out.ok = true;
        return out;
    }

    // Release all blocks held by the active sequence (prefix-pinned blocks remain in prefix cache
    // until evicted).
    void reset_sequence() {
        if (!initialized_) {
            return;
        }
        checkpoint_.active = false;
        for (uint32_t phys : block_table_) {
            release_block_internal(phys);
        }
        block_table_.clear();
        logical_tokens_.clear();
        seq_len_ = 0U;

        active_gdn_ring_idx_ = 0U;
        gdn_ring_[0].state_digest = kInitialGdnDigest;
        gdn_ring_[0].step_token_pos = 0ULL;
        gdn_ring_[0].generation = ++gdn_generation_;
        gdn_ring_[0].valid = 1U;
    }

    // Explicit safe release helper (also used by unit tests to prove double-free guard).
    bool try_release_block_checked(uint32_t block_id) noexcept {
        if (!initialized_ || block_id >= config_.num_physical_blocks) {
            return false;
        }
        if (block_meta_[block_id].refcount == 0U || in_free_list_[block_id] != 0U) {
            ++metrics_.double_free_attempts_blocked;
            return false;
        }
        release_block_internal(block_id);
        return true;
    }

    // Full structural & accounting invariant audit.
    InvariantReport verify_invariants() const noexcept {
        InvariantReport rep{};
        if (!initialized_) {
            rep.ok = false;
            return rep;
        }

        rep.total_pool_blocks = config_.num_physical_blocks;
        rep.free_blocks = free_list_.size();
        rep.prefix_cached_blocks = prefix_lru_.size();

        std::vector<uint32_t> expected_refs;
        std::vector<uint32_t> free_seen;
        try {
            expected_refs.assign(config_.num_physical_blocks, 0U);
            free_seen.assign(config_.num_physical_blocks, 0U);
        } catch (const std::bad_alloc&) {
            rep.ok = false;
            return rep;
        }
        for (uint32_t phys : block_table_) {
            if (phys < config_.num_physical_blocks) {
                expected_refs[phys] += 1U;
                rep.expected_total_refs += 1U;
            }
        }
        for (const auto& entry : prefix_lru_) {
            if (entry.block_id < config_.num_physical_blocks) {
                expected_refs[entry.block_id] += 1U;
                rep.expected_total_refs += 1U;
            }
        }

        uint64_t active_unique = 0ULL;
        uint64_t leaks = 0ULL;
        uint64_t double_frees = 0ULL;
        for (uint32_t phys : free_list_) {
            if (phys >= config_.num_physical_blocks || free_seen[phys] != 0U) {
                ++double_frees;
            } else {
                free_seen[phys] = 1U;
            }
        }

        for (uint32_t b = 0; b < config_.num_physical_blocks; ++b) {
            const auto& meta = block_meta_[b];
            rep.actual_total_refs += meta.refcount;
            if (meta.refcount > 0U) {
                ++active_unique;
                if (in_free_list_[b] != 0U || free_seen[b] != 0U) {
                    ++double_frees;
                }
            } else {
                if (in_free_list_[b] == 0U || free_seen[b] == 0U) {
                    ++leaks;
                }
            }
            if (meta.refcount != expected_refs[b]) {
                ++leaks;
            }
        }

        rep.active_unique_blocks = active_unique;
        rep.leaked_blocks = leaks;
        rep.double_free_violations = double_frees;
        rep.ok = (rep.free_blocks + rep.active_unique_blocks == rep.total_pool_blocks) &&
                 (rep.expected_total_refs == rep.actual_total_refs) &&
                 (rep.leaked_blocks == 0ULL) &&
                 (rep.double_free_violations == 0ULL) &&
                 budget_.within_safe_cap;
        return rep;
    }

private:
    static constexpr uint64_t kInitialGdnDigest = 0x517cc1b727220a95ULL;

    static uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
        if ((std::numeric_limits<uint64_t>::max)() - a < b) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        return a + b;
    }

    static uint64_t saturating_mul(uint64_t a, uint64_t b) noexcept {
        if (a == 0ULL || b == 0ULL) {
            return 0ULL;
        }
        if (a > (std::numeric_limits<uint64_t>::max)() / b) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        return a * b;
    }

    uint32_t blocks_for_tokens(uint32_t n_tokens) const noexcept {
        if (n_tokens == 0U) {
            return 0U;
        }
        return 1U + (n_tokens - 1U) / config_.block_tokens;
    }

    uint32_t allocate_block_internal() {
        while (free_list_.empty() && !prefix_lru_.empty()) {
            evict_prefix_lru(1U);
        }
        if (free_list_.empty()) {
            ++metrics_.oom_rejections;
            return kInvalidBlockId;
        }
        const uint32_t phys = free_list_.back();
        free_list_.pop_back();
        in_free_list_[phys] = 0U;

        auto& meta = block_meta_[phys];
        meta.refcount = 1U;
        meta.generation += 1U;
        meta.content_hash = 0ULL;
        meta.token_count = 0U;
        meta.last_touch_tick = ++tick_;
        meta.in_prefix_cache = 0U;
        meta.state = static_cast<uint8_t>(BlockState::Active);

        ++metrics_.blocks_allocated;
        return phys;
    }

    void release_block_internal(uint32_t phys) noexcept {
        auto& meta = block_meta_[phys];
        if (meta.refcount == 0U || in_free_list_[phys] != 0U) {
            ++metrics_.double_free_attempts_blocked;
            return;
        }
        meta.refcount -= 1U;
        if (meta.refcount == 0U) {
            meta.generation += 1U;
            meta.content_hash = 0ULL;
            meta.token_count = 0U;
            meta.in_prefix_cache = 0U;
            meta.state = static_cast<uint8_t>(BlockState::Free);
            in_free_list_[phys] = 1U;
            free_list_.push_back(phys);
            ++metrics_.blocks_reclaimed;
        } else if (meta.in_prefix_cache == 0U) {
            meta.state = static_cast<uint8_t>(BlockState::Active);
        }
    }

    uint32_t rollback_to_checkpoint_blocks_internal(uint32_t target_num_blocks) noexcept {
        uint32_t reclaimed = 0U;
        while (block_table_.size() > target_num_blocks) {
            const uint32_t phys = block_table_.back();
            block_table_.pop_back();
            const uint32_t before_free = static_cast<uint32_t>(free_list_.size());
            release_block_internal(phys);
            if (free_list_.size() > before_free) {
                ++reclaimed;
            }
        }
        return reclaimed;
    }

    bool append_single_token_internal(uint64_t tok) {
        if (seq_len_ == (std::numeric_limits<uint32_t>::max)()) {
            return false;
        }
        const uint32_t offset = seq_len_ % config_.block_tokens;
        if (offset == 0U) {
            block_table_.reserve(block_table_.size() + 1U);
        }
        logical_tokens_.reserve(logical_tokens_.size() + 1U);
        if (offset == 0U) {
            const uint32_t phys = allocate_block_internal();
            if (phys == kInvalidBlockId) {
                return false;
            }
            block_table_.push_back(phys);
        }
        const uint32_t phys = block_table_.back();
        block_tokens_storage_[static_cast<size_t>(phys) * config_.block_tokens + offset] = tok;
        block_meta_[phys].token_count = offset + 1U;
        block_meta_[phys].last_touch_tick = ++tick_;
        logical_tokens_.push_back(tok);
        seq_len_ += 1U;
        return true;
    }

    uint64_t compute_block_content_hash(uint32_t phys) const noexcept {
        uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<uint64_t>(phys) * 0x100000001b3ULL);
        const size_t base = static_cast<size_t>(phys) * config_.block_tokens;
        for (uint32_t i = 0; i < config_.block_tokens; ++i) {
            h ^= block_tokens_storage_[base + i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }

    ZeroCopyRollbackConfig config_{};
    VramBudgetReport budget_{};
    RollbackMetrics metrics_{};
    SpeculativeCheckpoint checkpoint_{};

    std::vector<PhysicalBlockMeta> block_meta_;
    std::vector<uint8_t> in_free_list_;
    std::vector<uint32_t> free_list_;
    std::vector<uint32_t> block_table_;
    std::vector<uint64_t> block_tokens_storage_;
    std::vector<uint64_t> logical_tokens_;

    std::list<PrefixCacheEntry> prefix_lru_;
    std::unordered_map<uint64_t, std::list<PrefixCacheEntry>::iterator> prefix_index_;

    std::vector<GdnStateSlot> gdn_ring_;
    uint32_t active_gdn_ring_idx_ = 0U;
    uint32_t seq_len_ = 0U;
    uint64_t tick_ = 0ULL;
    uint64_t gdn_generation_ = 0ULL;
    bool initialized_ = false;
};

}  // namespace strata::memory::r22
