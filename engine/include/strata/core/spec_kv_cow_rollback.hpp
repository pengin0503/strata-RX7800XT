// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Spec-KV-Rollback-ZeroCopy: Copy-on-Write Speculative KV Tree Rollback & Paged Slot Reclaimer.
// Hard invariants: 0-SSD PASS, dynamic default-OFF STRATA_SPEC_KV_COW_ROLLBACK, 0 KV bytes copied.
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr bool kSpecKvCowRollbackZeroSsdPass = true;
inline constexpr uint32_t kSpecKvRootNodeId = 0;
inline constexpr uint32_t kSpecKvInvalidNodeId = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kSpecKvInvalidSlot = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kSpecKvMaxPoolSlots = 1u << 24;

inline bool spec_kv_cow_rollback_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_SPEC_KV_COW_ROLLBACK");
}

enum class SpecKvStatus : uint8_t {
    Ok                  = 0,
    InvalidConfig       = 1,
    TreeAlreadyActive   = 2,
    NoActiveTree        = 3,
    InvalidNodeId       = 4,
    InvalidParentNode   = 5,
    DuplicateNodeId     = 6,
    InvalidAcceptedPath = 7,
    OutOfMemory         = 8,
    TreeLimitExceeded   = 9,
    Overflow            = 10,
    InvalidArgument     = 11,
};

inline constexpr const char* spec_kv_status_name(SpecKvStatus status) noexcept {
    switch (status) {
        case SpecKvStatus::Ok:                  return "Ok";
        case SpecKvStatus::InvalidConfig:       return "InvalidConfig";
        case SpecKvStatus::TreeAlreadyActive:   return "TreeAlreadyActive";
        case SpecKvStatus::NoActiveTree:        return "NoActiveTree";
        case SpecKvStatus::InvalidNodeId:       return "InvalidNodeId";
        case SpecKvStatus::InvalidParentNode:   return "InvalidParentNode";
        case SpecKvStatus::DuplicateNodeId:     return "DuplicateNodeId";
        case SpecKvStatus::InvalidAcceptedPath: return "InvalidAcceptedPath";
        case SpecKvStatus::OutOfMemory:         return "OutOfMemory";
        case SpecKvStatus::TreeLimitExceeded:   return "TreeLimitExceeded";
        case SpecKvStatus::Overflow:            return "Overflow";
        case SpecKvStatus::InvalidArgument:     return "InvalidArgument";
    }
    return "Unknown";
}

enum class SpecKvSlotState : uint8_t {
    Free        = 0,
    Committed   = 1,
    Speculative = 2,
};

struct SpecKvCowConfig {
    uint32_t total_slots          = 1024;
    uint32_t slot_bytes           = 4096;
    uint32_t max_draft_nodes      = 64;
    uint32_t max_sequence_slots   = 1024;
    bool     auto_rollback_on_oom = true;

    // Dynamically caps max_draft_nodes when STRATA_SWIFT_TREE_SPEC=1 using
    // STRATA_SWIFT_TREE_MAX_NODES (never cached, clamped to [1, 64]).
    void apply_swift_tree_budget() noexcept {
        if (!sota_common::env_flag_enabled("STRATA_SWIFT_TREE_SPEC")) return;
        const char* v = std::getenv("STRATA_SWIFT_TREE_MAX_NODES");
        if (v == nullptr || v[0] == '\0') return;
        char* end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return;
        const uint32_t cap = static_cast<uint32_t>(std::clamp<long long>(parsed, 1LL, 64LL));
        if (max_draft_nodes == 0 || max_draft_nodes > cap) {
            max_draft_nodes = cap;
        }
    }
};

struct SpecKvSlotMeta {
    uint32_t        slot_id    = kSpecKvInvalidSlot;
    uint32_t        ref_count  = 0;
    uint32_t        generation = 0;
    uint32_t        owner_node = kSpecKvInvalidNodeId;
    SpecKvSlotState state      = SpecKvSlotState::Free;
};

struct SpecKvDraftNode {
    uint32_t node_id        = kSpecKvInvalidNodeId;
    uint32_t parent_node_id = kSpecKvRootNodeId;
    uint32_t physical_slot  = kSpecKvInvalidSlot;
    uint32_t depth          = 0;
    uint32_t logical_pos    = 0;
};

struct SpecKvCommitSummary {
    SpecKvStatus status                 = SpecKvStatus::Ok;
    uint32_t     accepted_slots         = 0;
    uint32_t     rejected_recycled      = 0;
    uint32_t     new_committed_len      = 0;
    uint64_t     kv_bytes_copied        = 0;
    uint64_t     kv_bytes_copy_avoided  = 0;
};

struct SpecKvCowStats {
    uint64_t trees_started          = 0;
    uint64_t commits                = 0;
    uint64_t aborts                 = 0;
    uint64_t noop_aborts            = 0;
    uint64_t oom_rollbacks          = 0;
    uint64_t total_draft_attached   = 0;
    uint64_t total_accepted_slots   = 0;
    uint64_t total_rejected_slots   = 0;
    uint64_t kv_bytes_copied        = 0;
    uint64_t kv_bytes_copy_avoided  = 0;
    uint64_t pointer_promotions     = 0;
};

namespace detail {
using sota_common::saturating_add_u64;
using sota_common::saturating_mul_u64;
}  // namespace detail

class SpecKvCowRollbackManager {
public:
    SpecKvCowRollbackManager() = default;
    explicit SpecKvCowRollbackManager(const SpecKvCowConfig& cfg) { init(cfg); }

    SpecKvStatus init(const SpecKvCowConfig& cfg) {
        valid_ = false;
        tree_active_ = false;
        tree_epoch_ = 0;
        base_committed_len_ = 0;
        committed_slots_.clear();
        draft_nodes_.clear();
        node_index_.clear();
        free_slots_.clear();
        slot_meta_.clear();
        cfg_ = SpecKvCowConfig{};
        stats_ = SpecKvCowStats{};

        if (cfg.total_slots == 0 || cfg.total_slots > kSpecKvMaxPoolSlots ||
            cfg.slot_bytes == 0 || cfg.max_draft_nodes == 0 || cfg.max_sequence_slots == 0 ||
            cfg.max_sequence_slots > cfg.total_slots) {
            return SpecKvStatus::InvalidConfig;
        }

        cfg_ = cfg;
        slot_meta_.resize(cfg_.total_slots);
        free_slots_.reserve(cfg_.total_slots);
        committed_slots_.reserve(std::min<uint32_t>(cfg_.max_sequence_slots, 4096u));
        draft_nodes_.reserve(std::min<uint32_t>(cfg_.max_draft_nodes, 256u));

        for (uint32_t i = 0; i < cfg_.total_slots; ++i) {
            slot_meta_[i] = SpecKvSlotMeta{i, 0, 0, kSpecKvInvalidNodeId, SpecKvSlotState::Free};
            free_slots_.push_back(cfg_.total_slots - 1u - i);
        }

        valid_ = true;
        return SpecKvStatus::Ok;
    }

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] bool tree_active() const noexcept { return tree_active_; }
    [[nodiscard]] uint64_t tree_epoch() const noexcept { return tree_epoch_; }
    [[nodiscard]] const SpecKvCowConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const SpecKvCowStats& stats() const noexcept { return stats_; }
    [[nodiscard]] uint32_t total_slots() const noexcept { return valid_ ? cfg_.total_slots : 0u; }
    [[nodiscard]] uint32_t free_slot_count() const noexcept { return static_cast<uint32_t>(free_slots_.size()); }
    [[nodiscard]] uint32_t committed_slot_count() const noexcept { return static_cast<uint32_t>(committed_slots_.size()); }
    [[nodiscard]] uint32_t active_draft_slot_count() const noexcept { return static_cast<uint32_t>(draft_nodes_.size()); }
    [[nodiscard]] uint32_t used_slot_count() const noexcept { return committed_slot_count() + active_draft_slot_count(); }
    [[nodiscard]] uint64_t committed_kv_bytes() const noexcept {
        return valid_ ? sota_common::saturating_mul_u64(committed_slots_.size(), cfg_.slot_bytes) : 0ull;
    }
    [[nodiscard]] uint64_t speculative_kv_bytes() const noexcept {
        return valid_ ? sota_common::saturating_mul_u64(draft_nodes_.size(), cfg_.slot_bytes) : 0ull;
    }
    [[nodiscard]] uint64_t active_kv_bytes() const noexcept {
        return sota_common::saturating_add_u64(committed_kv_bytes(), speculative_kv_bytes());
    }
    [[nodiscard]] bool fits_vram_budget(uint64_t vram_cap_bytes, uint32_t additional_nodes = 0u) const noexcept {
        if (!valid_) return false;
        const uint64_t extra = sota_common::saturating_mul_u64(additional_nodes, cfg_.slot_bytes);
        return sota_common::saturating_add_u64(active_kv_bytes(), extra) <= vram_cap_bytes;
    }
    [[nodiscard]] const std::vector<uint32_t>& committed_slots() const noexcept { return committed_slots_; }
    [[nodiscard]] const std::vector<SpecKvDraftNode>& draft_nodes() const noexcept { return draft_nodes_; }

    [[nodiscard]] const SpecKvSlotMeta* slot_meta(uint32_t slot_id) const noexcept {
        return (valid_ && slot_id < slot_meta_.size()) ? &slot_meta_[slot_id] : nullptr;
    }

    SpecKvStatus allocate_committed_slots(uint32_t count) {
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (tree_active_) return SpecKvStatus::TreeAlreadyActive;
        if (count == 0) return SpecKvStatus::Ok;

        const uint64_t target_len = sota_common::saturating_add_u64(committed_slots_.size(), count);
        if (target_len > cfg_.max_sequence_slots) return SpecKvStatus::Overflow;
        if (count > free_slots_.size()) return SpecKvStatus::OutOfMemory;

        committed_slots_.reserve(static_cast<size_t>(target_len));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = pop_free_slot_unchecked();
            SpecKvSlotMeta& meta = slot_meta_[slot];
            meta.state = SpecKvSlotState::Committed;
            meta.ref_count = 1;
            meta.owner_node = kSpecKvRootNodeId;
            committed_slots_.push_back(slot);
        }
        return SpecKvStatus::Ok;
    }

    SpecKvStatus truncate_committed(uint32_t new_len) {
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (tree_active_) return SpecKvStatus::TreeAlreadyActive;
        if (new_len > committed_slots_.size()) return SpecKvStatus::InvalidArgument;
        while (committed_slots_.size() > new_len) {
            const uint32_t slot = committed_slots_.back();
            committed_slots_.pop_back();
            recycle_slot_unchecked(slot);
        }
        return SpecKvStatus::Ok;
    }

    SpecKvStatus reset_sequence() {
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (tree_active_) abort_speculative_tree();
        return truncate_committed(0);
    }

    SpecKvStatus begin_speculative_tree() {
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (tree_active_) return SpecKvStatus::TreeAlreadyActive;
        if (tree_epoch_ == std::numeric_limits<uint64_t>::max()) return SpecKvStatus::Overflow;

        base_committed_len_ = static_cast<uint32_t>(committed_slots_.size());
        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = true;
        ++tree_epoch_;
        stats_.trees_started = sota_common::saturating_add_u64(stats_.trees_started, 1);
        return SpecKvStatus::Ok;
    }

    SpecKvStatus attach_draft_node(uint32_t parent_node,
                                   uint32_t node_id,
                                   uint32_t* out_physical_slot = nullptr) {
        if (out_physical_slot != nullptr) *out_physical_slot = kSpecKvInvalidSlot;
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (!tree_active_) return SpecKvStatus::NoActiveTree;
        if (node_id == kSpecKvRootNodeId || node_id == kSpecKvInvalidNodeId) return SpecKvStatus::InvalidNodeId;
        if (parent_node == kSpecKvInvalidNodeId) return SpecKvStatus::InvalidParentNode;
        if (node_index_.find(node_id) != node_index_.end()) return SpecKvStatus::DuplicateNodeId;

        uint32_t parent_depth = 0;
        if (parent_node != kSpecKvRootNodeId) {
            const auto it = node_index_.find(parent_node);
            if (it == node_index_.end()) return SpecKvStatus::InvalidParentNode;
            parent_depth = draft_nodes_[it->second].depth;
        }
        if (draft_nodes_.size() >= cfg_.max_draft_nodes) return SpecKvStatus::TreeLimitExceeded;

        const uint64_t next_depth_u64 = static_cast<uint64_t>(parent_depth) + 1ull;
        const uint64_t logical_pos_u64 = static_cast<uint64_t>(base_committed_len_) + next_depth_u64 - 1ull;
        if (next_depth_u64 > std::numeric_limits<uint32_t>::max() ||
            logical_pos_u64 >= cfg_.max_sequence_slots) {
            return SpecKvStatus::Overflow;
        }
        if (free_slots_.empty()) {
            if (cfg_.auto_rollback_on_oom) rollback_active_tree_internal(/*is_oom=*/true);
            return SpecKvStatus::OutOfMemory;
        }

        const size_t idx = draft_nodes_.size();
        draft_nodes_.reserve(idx + 1);
        node_index_.reserve(node_index_.size() + 1);

        const uint32_t slot = pop_free_slot_unchecked();
        SpecKvSlotMeta& meta = slot_meta_[slot];
        meta.state = SpecKvSlotState::Speculative;
        meta.ref_count = 1;
        meta.owner_node = node_id;

        SpecKvDraftNode entry{node_id, parent_node, slot,
                              static_cast<uint32_t>(next_depth_u64),
                              static_cast<uint32_t>(logical_pos_u64)};
        try {
            draft_nodes_.push_back(entry);
            node_index_.emplace(node_id, idx);
        } catch (...) {
            if (draft_nodes_.size() > idx) draft_nodes_.pop_back();
            recycle_slot_unchecked(slot);
            throw;
        }
        stats_.total_draft_attached = sota_common::saturating_add_u64(stats_.total_draft_attached, 1);
        if (out_physical_slot != nullptr) *out_physical_slot = slot;
        return SpecKvStatus::Ok;
    }

    [[nodiscard]] uint32_t draft_node_slot(uint32_t node_id) const noexcept {
        if (!tree_active_) return kSpecKvInvalidSlot;
        const auto it = node_index_.find(node_id);
        return (it != node_index_.end()) ? draft_nodes_[it->second].physical_slot : kSpecKvInvalidSlot;
    }

    SpecKvStatus resolve_branch_slots(uint32_t leaf_node_id,
                                      std::vector<uint32_t>& out_slots) const {
        out_slots.clear();
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (!tree_active_) return SpecKvStatus::NoActiveTree;
        if (leaf_node_id == kSpecKvRootNodeId) {
            out_slots = committed_slots_;
            return SpecKvStatus::Ok;
        }
        if (leaf_node_id == kSpecKvInvalidNodeId) return SpecKvStatus::InvalidNodeId;

        std::vector<uint32_t> suffix_slots;
        uint32_t cur = leaf_node_id;
        size_t steps = 0;
        while (cur != kSpecKvRootNodeId) {
            if (++steps > draft_nodes_.size()) return SpecKvStatus::InvalidNodeId;
            const auto it = node_index_.find(cur);
            if (it == node_index_.end()) return SpecKvStatus::InvalidNodeId;
            const SpecKvDraftNode& node = draft_nodes_[it->second];
            suffix_slots.push_back(node.physical_slot);
            cur = node.parent_node_id;
        }

        out_slots.reserve(committed_slots_.size() + suffix_slots.size());
        out_slots.insert(out_slots.end(), committed_slots_.begin(), committed_slots_.end());
        out_slots.insert(out_slots.end(), suffix_slots.rbegin(), suffix_slots.rend());
        return SpecKvStatus::Ok;
    }

    SpecKvCommitSummary commit_accepted_path_detailed(
        const std::vector<uint32_t>& accepted_node_ids) {
        SpecKvCommitSummary summary{};
        summary.new_committed_len = committed_slot_count();
        if (!valid_) { summary.status = SpecKvStatus::InvalidConfig; return summary; }
        if (!tree_active_) { summary.status = SpecKvStatus::NoActiveTree; return summary; }

        const size_t accepted_len = accepted_node_ids.size();
        const uint64_t final_committed_u64 =
            sota_common::saturating_add_u64(committed_slots_.size(), accepted_len);
        if (final_committed_u64 > cfg_.max_sequence_slots) {
            summary.status = SpecKvStatus::Overflow;
            return summary;
        }

        const size_t num_drafts = draft_nodes_.size();
        const bool use_u64_fast = (num_drafts <= 64u);
        uint64_t accepted_bits = 0ULL;
        size_t fast_indices[64];
        std::vector<uint8_t> accepted_mask;
        std::vector<size_t> accepted_indices;
        if (!use_u64_fast) {
            accepted_mask.assign(num_drafts, 0);
            accepted_indices.reserve(accepted_len);
        }

        uint32_t expected_parent = kSpecKvRootNodeId;
        for (size_t i = 0; i < accepted_len; ++i) {
            const uint32_t nid = accepted_node_ids[i];
            if (nid == kSpecKvRootNodeId || nid == kSpecKvInvalidNodeId) {
                summary.status = SpecKvStatus::InvalidNodeId;
                return summary;
            }
            const auto it = node_index_.find(nid);
            if (it == node_index_.end()) {
                summary.status = SpecKvStatus::InvalidNodeId;
                return summary;
            }
            const size_t idx = it->second;
            if (use_u64_fast) {
                const uint64_t bit = 1ULL << idx;
                if ((accepted_bits & bit) != 0ULL) {
                    summary.status = SpecKvStatus::DuplicateNodeId;
                    return summary;
                }
                if (draft_nodes_[idx].parent_node_id != expected_parent) {
                    summary.status = SpecKvStatus::InvalidAcceptedPath;
                    return summary;
                }
                accepted_bits |= bit;
                fast_indices[i] = idx;
            } else {
                if (accepted_mask[idx] != 0) {
                    summary.status = SpecKvStatus::DuplicateNodeId;
                    return summary;
                }
                if (draft_nodes_[idx].parent_node_id != expected_parent) {
                    summary.status = SpecKvStatus::InvalidAcceptedPath;
                    return summary;
                }
                accepted_mask[idx] = 1;
                accepted_indices.push_back(idx);
            }
            expected_parent = nid;
        }

        committed_slots_.reserve(static_cast<size_t>(final_committed_u64));
        if (use_u64_fast) {
            for (size_t i = 0; i < accepted_len; ++i) {
                const uint32_t slot = draft_nodes_[fast_indices[i]].physical_slot;
                SpecKvSlotMeta& meta = slot_meta_[slot];
                meta.state = SpecKvSlotState::Committed;
                meta.ref_count = 1;
                meta.owner_node = kSpecKvRootNodeId;
                committed_slots_.push_back(slot);
            }
        } else {
            for (const size_t idx : accepted_indices) {
                const uint32_t slot = draft_nodes_[idx].physical_slot;
                SpecKvSlotMeta& meta = slot_meta_[slot];
                meta.state = SpecKvSlotState::Committed;
                meta.ref_count = 1;
                meta.owner_node = kSpecKvRootNodeId;
                committed_slots_.push_back(slot);
            }
        }

        uint32_t rejected_count = 0;
        if (use_u64_fast) {
            const uint64_t valid_bits = (num_drafts == 64u) ? ~0ULL : ((1ULL << num_drafts) - 1ULL);
            uint64_t rej = valid_bits & ~accepted_bits;
            while (rej != 0ULL) {
                const unsigned idx = static_cast<unsigned>(std::countr_zero(rej));
                recycle_slot_unchecked(draft_nodes_[idx].physical_slot);
                ++rejected_count;
                rej &= (rej - 1ULL);
            }
        } else {
            for (size_t idx = 0; idx < num_drafts; ++idx) {
                if (accepted_mask[idx] == 0) {
                    recycle_slot_unchecked(draft_nodes_[idx].physical_slot);
                    ++rejected_count;
                }
            }
        }

        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = false;
        base_committed_len_ = static_cast<uint32_t>(committed_slots_.size());

        const uint64_t bytes_avoided =
            sota_common::saturating_mul_u64(static_cast<uint64_t>(accepted_len), cfg_.slot_bytes);
        stats_.commits = sota_common::saturating_add_u64(stats_.commits, 1);
        stats_.total_accepted_slots = sota_common::saturating_add_u64(stats_.total_accepted_slots, accepted_len);
        stats_.total_rejected_slots = sota_common::saturating_add_u64(stats_.total_rejected_slots, rejected_count);
        stats_.pointer_promotions = sota_common::saturating_add_u64(stats_.pointer_promotions, accepted_len);
        stats_.kv_bytes_copy_avoided = sota_common::saturating_add_u64(stats_.kv_bytes_copy_avoided, bytes_avoided);

        summary.status = SpecKvStatus::Ok;
        summary.accepted_slots = static_cast<uint32_t>(accepted_len);
        summary.rejected_recycled = rejected_count;
        summary.new_committed_len = base_committed_len_;
        summary.kv_bytes_copied = 0;
        summary.kv_bytes_copy_avoided = bytes_avoided;
        return summary;
    }

    SpecKvStatus commit_accepted_path(const std::vector<uint32_t>& accepted_node_ids) {
        return commit_accepted_path_detailed(accepted_node_ids).status;
    }

    // Zero-copy CoW commit directly from a 64-bit bitmask over draft_nodes_[0..N-1] (N <= 64).
    // Validates that the selected bits form a single contiguous root-anchored parent chain,
    // promotes accepted slots in ascending depth order (0 KV bytes copied), and recycles
    // all rejected slots in O(popcount).
    SpecKvCommitSummary commit_accepted_bitmask_detailed(uint64_t accepted_draft_bitmask) {
        SpecKvCommitSummary summary{};
        summary.new_committed_len = committed_slot_count();
        if (!valid_) { summary.status = SpecKvStatus::InvalidConfig; return summary; }
        if (!tree_active_) { summary.status = SpecKvStatus::NoActiveTree; return summary; }
        const size_t num_drafts = draft_nodes_.size();
        if (num_drafts > 64u) { summary.status = SpecKvStatus::TreeLimitExceeded; return summary; }

        const uint64_t valid_bits = (num_drafts == 64u) ? ~0ULL : ((1ULL << num_drafts) - 1ULL);
        if ((accepted_draft_bitmask & ~valid_bits) != 0ULL) {
            summary.status = SpecKvStatus::InvalidNodeId;
            return summary;
        }

        const size_t accepted_len = static_cast<size_t>(std::popcount(accepted_draft_bitmask));
        const uint64_t final_committed_u64 =
            sota_common::saturating_add_u64(committed_slots_.size(), accepted_len);
        if (final_committed_u64 > cfg_.max_sequence_slots) {
            summary.status = SpecKvStatus::Overflow;
            return summary;
        }

        // Order selected indices by depth (1..accepted_len) and validate contiguous parent chain.
        size_t ordered[64];
        for (size_t i = 0; i < accepted_len; ++i) ordered[i] = num_drafts;
        uint64_t bits = accepted_draft_bitmask;
        while (bits != 0ULL) {
            const unsigned idx = static_cast<unsigned>(std::countr_zero(bits));
            const uint32_t d = draft_nodes_[idx].depth;
            if (d == 0u || d > accepted_len || ordered[d - 1u] != num_drafts) {
                summary.status = SpecKvStatus::InvalidAcceptedPath;
                return summary;
            }
            ordered[d - 1u] = idx;
            bits &= (bits - 1ULL);
        }

        uint32_t expected_parent = kSpecKvRootNodeId;
        for (size_t i = 0; i < accepted_len; ++i) {
            const SpecKvDraftNode& node = draft_nodes_[ordered[i]];
            if (node.parent_node_id != expected_parent) {
                summary.status = SpecKvStatus::InvalidAcceptedPath;
                return summary;
            }
            expected_parent = node.node_id;
        }

        committed_slots_.reserve(static_cast<size_t>(final_committed_u64));
        for (size_t i = 0; i < accepted_len; ++i) {
            const uint32_t slot = draft_nodes_[ordered[i]].physical_slot;
            SpecKvSlotMeta& meta = slot_meta_[slot];
            meta.state = SpecKvSlotState::Committed;
            meta.ref_count = 1;
            meta.owner_node = kSpecKvRootNodeId;
            committed_slots_.push_back(slot);
        }

        uint32_t rejected_count = 0;
        uint64_t rej = valid_bits & ~accepted_draft_bitmask;
        while (rej != 0ULL) {
            const unsigned idx = static_cast<unsigned>(std::countr_zero(rej));
            recycle_slot_unchecked(draft_nodes_[idx].physical_slot);
            ++rejected_count;
            rej &= (rej - 1ULL);
        }

        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = false;
        base_committed_len_ = static_cast<uint32_t>(committed_slots_.size());

        const uint64_t bytes_avoided =
            sota_common::saturating_mul_u64(static_cast<uint64_t>(accepted_len), cfg_.slot_bytes);
        stats_.commits = sota_common::saturating_add_u64(stats_.commits, 1);
        stats_.total_accepted_slots = sota_common::saturating_add_u64(stats_.total_accepted_slots, accepted_len);
        stats_.total_rejected_slots = sota_common::saturating_add_u64(stats_.total_rejected_slots, rejected_count);
        stats_.pointer_promotions = sota_common::saturating_add_u64(stats_.pointer_promotions, accepted_len);
        stats_.kv_bytes_copy_avoided = sota_common::saturating_add_u64(stats_.kv_bytes_copy_avoided, bytes_avoided);

        summary.status = SpecKvStatus::Ok;
        summary.accepted_slots = static_cast<uint32_t>(accepted_len);
        summary.rejected_recycled = rejected_count;
        summary.new_committed_len = base_committed_len_;
        summary.kv_bytes_copied = 0;
        summary.kv_bytes_copy_avoided = bytes_avoided;
        return summary;
    }

    SpecKvStatus abort_speculative_tree() {
        if (!valid_) return SpecKvStatus::InvalidConfig;
        if (!tree_active_) {
            stats_.noop_aborts = sota_common::saturating_add_u64(stats_.noop_aborts, 1);
            return SpecKvStatus::Ok;
        }
        rollback_active_tree_internal(/*is_oom=*/false);
        return SpecKvStatus::Ok;
    }

    [[nodiscard]] bool verify_invariants() const noexcept {
        if (!valid_ || !kSpecKvCowRollbackZeroSsdPass || stats_.kv_bytes_copied != 0) return false;
        const uint64_t accounted =
            static_cast<uint64_t>(committed_slots_.size()) +
            static_cast<uint64_t>(draft_nodes_.size()) +
            static_cast<uint64_t>(free_slots_.size());
        if (accounted != cfg_.total_slots) return false;
        if (!tree_active_ && (!draft_nodes_.empty() || !node_index_.empty())) return false;
        if (tree_active_ && base_committed_len_ != committed_slots_.size()) return false;
        if (draft_nodes_.size() != node_index_.size()) return false;

        try {
            std::vector<uint8_t> seen(cfg_.total_slots, 0);
            for (const uint32_t slot : committed_slots_) {
                if (slot >= cfg_.total_slots || seen[slot] != 0) return false;
                const SpecKvSlotMeta& m = slot_meta_[slot];
                if (m.slot_id != slot || m.state != SpecKvSlotState::Committed || m.ref_count != 1) return false;
                seen[slot] = 1;
            }
            for (size_t i = 0; i < draft_nodes_.size(); ++i) {
                const SpecKvDraftNode& node = draft_nodes_[i];
                if (node.physical_slot >= cfg_.total_slots || seen[node.physical_slot] != 0) return false;
                const auto it = node_index_.find(node.node_id);
                if (it == node_index_.end() || it->second != i) return false;
                const SpecKvSlotMeta& m = slot_meta_[node.physical_slot];
                if (m.slot_id != node.physical_slot || m.state != SpecKvSlotState::Speculative ||
                    m.ref_count != 1 || m.owner_node != node.node_id) {
                    return false;
                }
                seen[node.physical_slot] = 1;
            }
            for (const uint32_t slot : free_slots_) {
                if (slot >= cfg_.total_slots || seen[slot] != 0) return false;
                const SpecKvSlotMeta& m = slot_meta_[slot];
                if (m.slot_id != slot || m.state != SpecKvSlotState::Free || m.ref_count != 0) return false;
                seen[slot] = 1;
            }
        } catch (...) {
            return false;
        }
        return true;
    }

private:
    uint32_t pop_free_slot_unchecked() noexcept {
        const uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }

    void recycle_slot_unchecked(uint32_t slot) noexcept {
        if (slot >= slot_meta_.size()) return;
        SpecKvSlotMeta& meta = slot_meta_[slot];
        if (meta.state == SpecKvSlotState::Free) return;
        meta.state = SpecKvSlotState::Free;
        meta.ref_count = 0;
        meta.owner_node = kSpecKvInvalidNodeId;
        ++meta.generation;
        free_slots_.push_back(slot);
    }

    void rollback_active_tree_internal(bool is_oom) noexcept {
        const uint64_t recycled = draft_nodes_.size();
        for (const SpecKvDraftNode& node : draft_nodes_) recycle_slot_unchecked(node.physical_slot);
        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = false;
        stats_.aborts = sota_common::saturating_add_u64(stats_.aborts, 1);
        stats_.total_rejected_slots = sota_common::saturating_add_u64(stats_.total_rejected_slots, recycled);
        if (is_oom) stats_.oom_rollbacks = sota_common::saturating_add_u64(stats_.oom_rollbacks, 1);
    }

    bool                                 valid_ = false;
    bool                                 tree_active_ = false;
    uint64_t                             tree_epoch_ = 0;
    uint32_t                             base_committed_len_ = 0;
    SpecKvCowConfig                      cfg_{};
    SpecKvCowStats                       stats_{};
    std::vector<uint32_t>                committed_slots_;
    std::vector<SpecKvDraftNode>         draft_nodes_;
    std::unordered_map<uint32_t, size_t> node_index_;
    std::vector<uint32_t>                free_slots_;
    std::vector<SpecKvSlotMeta>          slot_meta_;
};

}  // namespace strata::core
