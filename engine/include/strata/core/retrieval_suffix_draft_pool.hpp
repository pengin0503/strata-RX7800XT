#pragma once
// engine/include/strata/core/retrieval_suffix_draft_pool.hpp
//
// Pack 25 Lane 3 — SOTA Inference Import (Wave 7-1):
// Retrieval Suffix Draft Pool (REST / SuffixDecoding-style zero-GPU-overhead
// suffix-match & rolling-hash retrieval drafter for coding & agentic loops
// on AMD Ryzen 7 9700X Zen 5 L2 (1 MiB/core) / L3 (32 MiB)).
//
// Architecture & Safety Invariants:
//   1. Dynamic runtime env toggle `retrieval_suffix_draft_enabled()` reading
//      `STRATA_RETRIEVAL_SUFFIX_DRAFT` on EVERY call (default OFF, NEVER
//      `static const`-cached).
//   2. Bounded-memory rolling-hash suffix index sized for Zen 5 1 MiB L2 or
//      32 MiB L3 cache budgets:
//        - Fixed-capacity token ring buffer with automatic FIFO eviction and
//          sequence-boundary isolation (prevents cross-session draft bleed).
//        - Cacheline-aligned 128B fixed-bucket 2-choice rolling-hash table
//          with deterministic 64-bit mixing and exact ring-buffer verification
//          (zero false hits).
//        - Automatic stale-posting reclamation on ring wraparound.
//   3. Longest-suffix match + frequency/recency-ranked candidate extraction:
//        - `propose_draft_chain(...)` for single-path speculative drafting.
//        - `propose_draft_tree(...)` for multi-branch prefix-closed draft trees.
//   4. Strict hardware & policy invariants:
//        - 0-SSD PASS: strictly RAM/cache resident; zero disk I/O; any disk
//          spill request is rejected.
//        - Zero GPU overhead: pure CPU/L2/L3 execution; touches no GPU memory.
//        - STRATA_HC_Q8=0: compile-time & runtime guard.
//        - STRATA_KV_FP8=0: compile-time & runtime guard.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace strata::core {

// Environment variable names.
inline constexpr const char* kRetrievalSuffixEnvToggle = "STRATA_RETRIEVAL_SUFFIX_DRAFT";
inline constexpr const char* kRetrievalSuffixEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kRetrievalSuffixEnvKvFp8 = "STRATA_KV_FP8";

// Zen 5 (Ryzen 7 9700X) cache hierarchy & invariant constants.
inline constexpr std::uint64_t kRetrievalSuffixZen5L2PerCoreBytes = 1ULL << 20;   // 1 MiB L2/core
inline constexpr std::uint64_t kRetrievalSuffixZen5L2TotalBytes = 8ULL << 20;     // 8 MiB L2 (8C)
inline constexpr std::uint64_t kRetrievalSuffixZen5L3Bytes = 32ULL << 20;         // 32 MiB L3
inline constexpr std::uint64_t kRetrievalSuffixCacheLineBytes = 64ULL;            // 64B cacheline
inline constexpr bool kRetrievalSuffixZeroSsdPass = true;
inline constexpr bool kRetrievalSuffixZeroGpuOverhead = true;

// Index and drafting defaults.
inline constexpr std::size_t kRetrievalSuffixBucketSlots = 8;
inline constexpr std::size_t kRetrievalSuffixDefaultMinMatchLen = 2;
inline constexpr std::size_t kRetrievalSuffixDefaultMaxMatchLen = 16;
inline constexpr std::size_t kRetrievalSuffixDefaultMaxDraftTokens = 16;
inline constexpr std::size_t kRetrievalSuffixDefaultMaxTreeNodes = 32;
inline constexpr std::size_t kRetrievalSuffixDefaultMaxBranching = 4;
inline constexpr std::int32_t kRetrievalSuffixNoParent = -1;
inline constexpr std::uint64_t kRetrievalSuffixHashBase = 0x9E3779B97F4A7C15ULL;
inline constexpr std::uint64_t kRetrievalSuffixHashMul = 0xD1B54A32D192ED03ULL;

namespace retrieval_suffix_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline constexpr bool is_power_of_two(std::size_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

inline constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr std::uint64_t mix_token(std::int32_t token_id) noexcept {
    const std::uint64_t raw = static_cast<std::uint64_t>(static_cast<std::uint32_t>(token_id));
    return splitmix64(raw ^ 0xA0761D6478BD642FULL);
}

inline constexpr std::uint64_t combine_suffix_hash(std::uint64_t rolling_hash,
                                                   std::size_t suffix_len) noexcept {
    return splitmix64(rolling_hash ^ (static_cast<std::uint64_t>(suffix_len) * kRetrievalSuffixHashBase));
}

inline double compute_recency_decay(std::uint64_t current_pos,
                                    std::uint64_t match_end_pos,
                                    double half_life_tokens) noexcept {
    if (current_pos <= match_end_pos) {
        return 1.0;
    }
    const double age = static_cast<double>(current_pos - match_end_pos);
    const double hl = (std::isfinite(half_life_tokens) && half_life_tokens > 1.0)
                          ? half_life_tokens
                          : 1024.0;
    return 1.0 / (1.0 + (age / hl));
}

}  // namespace retrieval_suffix_detail

// Dynamic runtime env toggle: reads STRATA_RETRIEVAL_SUFFIX_DRAFT on EVERY call.
// Default OFF; ONLY exact "1" enables. NEVER static const-cached.
inline bool retrieval_suffix_draft_enabled() noexcept {
    return env_flag_enabled(kRetrievalSuffixEnvToggle);
}

// Dynamic runtime policy guards: STRATA_HC_Q8=0 and STRATA_KV_FP8=0.
inline bool retrieval_suffix_hc_q8_policy_ok() noexcept {
    return retrieval_suffix_detail::env_zero_or_unset(kRetrievalSuffixEnvHcQ8);
}

inline bool retrieval_suffix_kv_fp8_policy_ok() noexcept {
    return retrieval_suffix_detail::env_zero_or_unset(kRetrievalSuffixEnvKvFp8);
}

inline bool retrieval_suffix_runtime_invariants_ok() noexcept {
    return retrieval_suffix_hc_q8_policy_ok() && retrieval_suffix_kv_fp8_policy_ok();
}

enum class RetrievalSuffixStatus : std::uint8_t {
    Ok = 0,
    NoMatch = 1,
    FeatureDisabled = 2,
    PolicyViolation = 3,
    DiskSpillForbidden = 4,
    BudgetExceeded = 5,
    InvalidConfig = 6,
    InvalidInput = 7,
};

inline constexpr const char* retrieval_suffix_status_name(RetrievalSuffixStatus status) noexcept {
    switch (status) {
        case RetrievalSuffixStatus::Ok:
            return "Ok";
        case RetrievalSuffixStatus::NoMatch:
            return "NoMatch";
        case RetrievalSuffixStatus::FeatureDisabled:
            return "FeatureDisabled";
        case RetrievalSuffixStatus::PolicyViolation:
            return "PolicyViolation";
        case RetrievalSuffixStatus::DiskSpillForbidden:
            return "DiskSpillForbidden";
        case RetrievalSuffixStatus::BudgetExceeded:
            return "BudgetExceeded";
        case RetrievalSuffixStatus::InvalidConfig:
            return "InvalidConfig";
        case RetrievalSuffixStatus::InvalidInput:
            return "InvalidInput";
    }
    return "InvalidConfig";
}

enum class RetrievalSuffixCacheBudgetTier : std::uint8_t {
    Zen5L2Hot = 0,       // <= 1 MiB (fits in a single Zen 5 core L2)
    Zen5L3Shared = 1,    // <= 32 MiB (fits in Zen 5 shared L3)
    CustomRamOnly = 2,   // Bounded RAM only, strictly 0-SSD PASS
    DiskSpillForbidden = 3,
};

inline constexpr const char* retrieval_suffix_budget_tier_name(
    RetrievalSuffixCacheBudgetTier tier) noexcept {
    switch (tier) {
        case RetrievalSuffixCacheBudgetTier::Zen5L2Hot:
            return "Zen5_L2_1MiB_Hot";
        case RetrievalSuffixCacheBudgetTier::Zen5L3Shared:
            return "Zen5_L3_32MiB_Shared";
        case RetrievalSuffixCacheBudgetTier::CustomRamOnly:
            return "Custom_RAM_Bounded";
        case RetrievalSuffixCacheBudgetTier::DiskSpillForbidden:
            return "FORBIDDEN_Disk_Spill";
    }
    return "FORBIDDEN_Disk_Spill";
}

struct RetrievalSuffixRingSlot {
    std::int32_t token_id = 0;
    std::uint32_t sequence_id = 0;
};
static_assert(sizeof(RetrievalSuffixRingSlot) == 8,
              "RetrievalSuffixRingSlot must remain 8 bytes for tight cache packing.");

struct RetrievalSuffixBucketSlot {
    std::uint64_t end_pos = 0;      // Global 1-based position (0 means empty)
    std::uint32_t hash_tag = 0;     // Upper 32 bits of mixed suffix hash
    std::uint16_t suffix_len = 0;   // Exact length of indexed suffix
    std::uint16_t occupied = 0;     // 0 = empty, 1 = occupied
};
static_assert(sizeof(RetrievalSuffixBucketSlot) == 16,
              "RetrievalSuffixBucketSlot must remain 16 bytes.");

struct alignas(64) RetrievalSuffixBucket {
    std::array<RetrievalSuffixBucketSlot, kRetrievalSuffixBucketSlots> slots{};
};
static_assert(sizeof(RetrievalSuffixBucket) == 128,
              "RetrievalSuffixBucket must be exactly 2 Zen 5 cache lines (128 bytes).");

struct RetrievalSuffixConfig {
    std::size_t token_ring_capacity = 16384;          // 16K tokens (128 KiB)
    std::size_t hash_bucket_count = 4096;             // 4096 buckets (512 KiB)
    std::size_t min_match_len = kRetrievalSuffixDefaultMinMatchLen;
    std::size_t max_match_len = kRetrievalSuffixDefaultMaxMatchLen;
    std::size_t max_draft_tokens = kRetrievalSuffixDefaultMaxDraftTokens;
    std::size_t max_tree_nodes = kRetrievalSuffixDefaultMaxTreeNodes;
    std::size_t max_branching_factor = kRetrievalSuffixDefaultMaxBranching;
    std::uint64_t memory_budget_bytes = kRetrievalSuffixZen5L2PerCoreBytes;
    RetrievalSuffixCacheBudgetTier budget_tier = RetrievalSuffixCacheBudgetTier::Zen5L2Hot;
    double frequency_weight = 1.0;
    double recency_weight = 1.5;
    double recency_half_life_tokens = 1024.0;
    bool tree_allow_shorter_suffix_fallback = true;
    bool allow_disk_spill = false;  // MUST remain false (0-SSD PASS)

    static constexpr RetrievalSuffixConfig zen5_l2_hot_preset() noexcept {
        RetrievalSuffixConfig cfg{};
        cfg.token_ring_capacity = 16384;    // 128 KiB
        cfg.hash_bucket_count = 4096;       // 512 KiB -> 640 KiB total <= 1 MiB L2
        cfg.min_match_len = 2;
        cfg.max_match_len = 16;
        cfg.max_draft_tokens = 16;
        cfg.max_tree_nodes = 32;
        cfg.max_branching_factor = 4;
        cfg.memory_budget_bytes = kRetrievalSuffixZen5L2PerCoreBytes;  // 1 MiB
        cfg.budget_tier = RetrievalSuffixCacheBudgetTier::Zen5L2Hot;
        cfg.allow_disk_spill = false;
        return cfg;
    }

    static constexpr RetrievalSuffixConfig zen5_l3_coding_preset() noexcept {
        RetrievalSuffixConfig cfg{};
        cfg.token_ring_capacity = 262144;   // 256K tokens = 2 MiB
        cfg.hash_bucket_count = 65536;      // 65536 * 128B = 8 MiB -> 10 MiB total <= 32 MiB L3
        cfg.min_match_len = 2;
        cfg.max_match_len = 24;
        cfg.max_draft_tokens = 24;
        cfg.max_tree_nodes = 64;
        cfg.max_branching_factor = 4;
        cfg.memory_budget_bytes = kRetrievalSuffixZen5L3Bytes;  // 32 MiB
        cfg.budget_tier = RetrievalSuffixCacheBudgetTier::Zen5L3Shared;
        cfg.allow_disk_spill = false;
        return cfg;
    }

    constexpr bool estimated_memory_bytes_checked(std::uint64_t& out_bytes) const noexcept {
        constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t ring_cap = static_cast<std::uint64_t>(token_ring_capacity);
        const std::uint64_t bucket_cap = static_cast<std::uint64_t>(hash_bucket_count);
        if (ring_cap > kMaxU64 / sizeof(RetrievalSuffixRingSlot) ||
            bucket_cap > kMaxU64 / sizeof(RetrievalSuffixBucket)) {
            out_bytes = kMaxU64;
            return false;
        }
        const std::uint64_t ring_bytes = ring_cap * sizeof(RetrievalSuffixRingSlot);
        const std::uint64_t table_bytes = bucket_cap * sizeof(RetrievalSuffixBucket);
        if (ring_bytes > kMaxU64 - table_bytes) {
            out_bytes = kMaxU64;
            return false;
        }
        out_bytes = ring_bytes + table_bytes;
        return true;
    }

    constexpr std::uint64_t estimated_memory_bytes() const noexcept {
        std::uint64_t out = 0;
        (void)estimated_memory_bytes_checked(out);
        return out;
    }
};

inline RetrievalSuffixStatus retrieval_suffix_validate_config(
    const RetrievalSuffixConfig& cfg) noexcept {
    if (cfg.allow_disk_spill ||
        cfg.budget_tier == RetrievalSuffixCacheBudgetTier::DiskSpillForbidden) {
        return RetrievalSuffixStatus::DiskSpillForbidden;
    }
    if (cfg.budget_tier != RetrievalSuffixCacheBudgetTier::Zen5L2Hot &&
        cfg.budget_tier != RetrievalSuffixCacheBudgetTier::Zen5L3Shared &&
        cfg.budget_tier != RetrievalSuffixCacheBudgetTier::CustomRamOnly) {
        return RetrievalSuffixStatus::InvalidConfig;
    }
    constexpr std::size_t kMaxDraftParamCap = 1ULL << 20;
    if (cfg.token_ring_capacity < 8 ||
        cfg.hash_bucket_count < 2 ||
        !retrieval_suffix_detail::is_power_of_two(cfg.hash_bucket_count) ||
        cfg.min_match_len == 0 ||
        cfg.max_match_len < cfg.min_match_len ||
        cfg.max_match_len > 64 ||
        cfg.max_draft_tokens == 0 ||
        cfg.max_draft_tokens > kMaxDraftParamCap ||
        cfg.max_tree_nodes == 0 ||
        cfg.max_tree_nodes > kMaxDraftParamCap ||
        cfg.max_branching_factor == 0 ||
        cfg.max_branching_factor > kMaxDraftParamCap ||
        !std::isfinite(cfg.frequency_weight) || cfg.frequency_weight < 0.0 ||
        !std::isfinite(cfg.recency_weight) || cfg.recency_weight < 0.0 ||
        !std::isfinite(cfg.recency_half_life_tokens) || cfg.recency_half_life_tokens <= 0.0) {
        return RetrievalSuffixStatus::InvalidConfig;
    }
    std::uint64_t est = 0;
    if (!cfg.estimated_memory_bytes_checked(est) ||
        cfg.memory_budget_bytes == 0 ||
        est > cfg.memory_budget_bytes) {
        return RetrievalSuffixStatus::BudgetExceeded;
    }
    if (cfg.budget_tier == RetrievalSuffixCacheBudgetTier::Zen5L2Hot &&
        est > kRetrievalSuffixZen5L2PerCoreBytes) {
        return RetrievalSuffixStatus::BudgetExceeded;
    }
    if (cfg.budget_tier == RetrievalSuffixCacheBudgetTier::Zen5L3Shared &&
        est > kRetrievalSuffixZen5L3Bytes) {
        return RetrievalSuffixStatus::BudgetExceeded;
    }
    return RetrievalSuffixStatus::Ok;
}

struct RetrievalSuffixDraftChain {
    RetrievalSuffixStatus status = RetrievalSuffixStatus::NoMatch;
    std::vector<std::int32_t> tokens{};
    std::size_t matched_suffix_len = 0;
    std::uint32_t support_frequency = 0;
    std::uint64_t most_recent_pos = 0;
    double confidence_score = 0.0;
    std::size_t candidate_count = 0;
    bool zero_ssd_pass = kRetrievalSuffixZeroSsdPass;
    bool zero_gpu_overhead = kRetrievalSuffixZeroGpuOverhead;
};

struct RetrievalSuffixTreeNode {
    std::uint32_t node_id = 0;
    std::int32_t parent_index = kRetrievalSuffixNoParent;  // -1 for depth-1 root children
    std::int32_t token_id = 0;
    std::uint32_t depth = 1;  // 1-based depth from current context
    std::uint32_t frequency = 0;
    std::uint64_t most_recent_pos = 0;
    std::size_t matched_suffix_len = 0;
    double score = 0.0;
};

struct RetrievalSuffixDraftTree {
    RetrievalSuffixStatus status = RetrievalSuffixStatus::NoMatch;
    std::vector<RetrievalSuffixTreeNode> nodes{};
    std::size_t longest_matched_suffix_len = 0;
    std::uint32_t max_depth_reached = 0;
    std::size_t unique_continuation_paths = 0;
    bool zero_ssd_pass = kRetrievalSuffixZeroSsdPass;
    bool zero_gpu_overhead = kRetrievalSuffixZeroGpuOverhead;

    std::vector<std::int32_t> extract_path_to_node(std::size_t node_index) const {
        std::vector<std::int32_t> path;
        if (node_index >= nodes.size()) {
            return path;
        }
        std::int32_t cur = static_cast<std::int32_t>(node_index);
        std::size_t guard = 0;
        while (cur >= 0 && static_cast<std::size_t>(cur) < nodes.size() && guard < nodes.size()) {
            path.push_back(nodes[static_cast<std::size_t>(cur)].token_id);
            cur = nodes[static_cast<std::size_t>(cur)].parent_index;
            ++guard;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    std::vector<std::int32_t> extract_best_chain() const {
        if (nodes.empty()) {
            return {};
        }
        std::vector<double> cum_score(nodes.size(), 0.0);
        std::size_t best_idx = 0;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const std::int32_t p = nodes[i].parent_index;
            const double parent_score =
                (p >= 0 && static_cast<std::size_t>(p) < i)
                    ? cum_score[static_cast<std::size_t>(p)]
                    : 0.0;
            const double node_score = std::isfinite(nodes[i].score) ? nodes[i].score : 0.0;
            const double sum = parent_score + node_score;
            cum_score[i] = std::isfinite(sum) ? sum : std::numeric_limits<double>::max();
            if (cum_score[i] > cum_score[best_idx] ||
                (cum_score[i] == cum_score[best_idx] &&
                 nodes[i].depth > nodes[best_idx].depth)) {
                best_idx = i;
            }
        }
        return extract_path_to_node(best_idx);
    }
};

struct RetrievalSuffixPoolStats {
    std::uint64_t total_tokens_ingested = 0;
    std::uint64_t live_tokens_in_ring = 0;
    std::uint64_t ring_evictions = 0;
    std::uint64_t bucket_evictions = 0;
    std::uint64_t stale_postings_reclaimed = 0;
    std::uint64_t sequence_boundaries = 0;
    std::uint64_t total_proposals = 0;
    std::uint64_t total_hits = 0;
    std::uint64_t total_drafted_tokens = 0;
    std::uint64_t total_accepted_tokens = 0;
    std::uint64_t memory_bytes = 0;
    bool within_l2_budget = false;
    bool within_l3_budget = false;
    bool zero_ssd_pass = kRetrievalSuffixZeroSsdPass;
    bool zero_gpu_overhead = kRetrievalSuffixZeroGpuOverhead;

    double hit_rate() const noexcept {
        if (total_proposals == 0) {
            return 0.0;
        }
        return static_cast<double>(total_hits) / static_cast<double>(total_proposals);
    }

    double acceptance_rate() const noexcept {
        if (total_drafted_tokens == 0) {
            return 0.0;
        }
        return static_cast<double>(total_accepted_tokens) /
               static_cast<double>(total_drafted_tokens);
    }
};

class RetrievalSuffixDraftPool {
public:
    explicit RetrievalSuffixDraftPool(
        const RetrievalSuffixConfig& cfg = RetrievalSuffixConfig::zen5_l2_hot_preset())
        : config_(cfg), config_status_(retrieval_suffix_validate_config(cfg)) {
        if (config_status_ == RetrievalSuffixStatus::Ok) {
            allocate_storage();
        }
    }

    RetrievalSuffixStatus config_status() const noexcept { return config_status_; }
    const RetrievalSuffixConfig& config() const noexcept { return config_; }

    std::uint64_t estimated_memory_bytes() const noexcept {
        return config_.estimated_memory_bytes();
    }

    bool within_l2_budget() const noexcept {
        return estimated_memory_bytes() <= kRetrievalSuffixZen5L2PerCoreBytes;
    }

    bool within_l3_budget() const noexcept {
        return estimated_memory_bytes() <= kRetrievalSuffixZen5L3Bytes;
    }

    // Oldest 1-based global position currently still resident in the token ring.
    std::uint64_t oldest_valid_pos() const noexcept {
        if (total_tokens_ingested_ == 0) {
            return 1;
        }
        if (total_tokens_ingested_ <= config_.token_ring_capacity) {
            return 1;
        }
        return (total_tokens_ingested_ - config_.token_ring_capacity) + 1ULL;
    }

    void reset() {
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            return;
        }
        std::fill(ring_.begin(), ring_.end(), RetrievalSuffixRingSlot{});
        for (auto& bucket : buckets_) {
            bucket.slots.fill(RetrievalSuffixBucketSlot{});
        }
        total_tokens_ingested_ = 0;
        ring_evictions_ = 0;
        bucket_evictions_ = 0;
        stale_postings_reclaimed_ = 0;
        current_sequence_id_ = 1;
        sequence_boundaries_ = 0;
        total_proposals_ = 0;
        total_hits_ = 0;
        total_drafted_tokens_ = 0;
        total_accepted_tokens_ = 0;
    }

    // Marks a boundary between unrelated prompts/tool outputs so suffix matches
    // and continuations never bleed across distinct sequences.
    void mark_sequence_boundary() noexcept {
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            return;
        }
        ++current_sequence_id_;
        if (current_sequence_id_ == 0) {
            current_sequence_id_ = 1;
        }
        ++sequence_boundaries_;
    }

    RetrievalSuffixStatus ingest_token(std::int32_t token_id) {
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            return config_status_;
        }
        if (total_tokens_ingested_ == std::numeric_limits<std::uint64_t>::max()) {
            return RetrievalSuffixStatus::BudgetExceeded;
        }
        const std::uint64_t next_pos = total_tokens_ingested_ + 1ULL;
        const std::size_t ring_idx =
            static_cast<std::size_t>((next_pos - 1ULL) % config_.token_ring_capacity);
        if (total_tokens_ingested_ >= config_.token_ring_capacity) {
            ++ring_evictions_;
        }
        ring_[ring_idx] = RetrievalSuffixRingSlot{token_id, current_sequence_id_};
        total_tokens_ingested_ = next_pos;

        // Index all suffixes ending at next_pos with lengths in [min_match_len, max_match_len]
        // that lie strictly inside the current sequence and ring.
        const std::uint64_t oldest = oldest_valid_pos();
        const std::size_t available_in_ring =
            static_cast<std::size_t>((next_pos - oldest) + 1ULL);
        const std::size_t max_len = std::min(config_.max_match_len, available_in_ring);

        std::uint64_t rolling = 0;
        std::uint64_t power = 1;
        for (std::size_t len = 1; len <= max_len; ++len) {
            const std::uint64_t pos = next_pos - (len - 1ULL);
            const RetrievalSuffixRingSlot slot = ring_at_pos(pos);
            if (slot.sequence_id != current_sequence_id_) {
                break;
            }
            const std::uint64_t mixed = retrieval_suffix_detail::mix_token(slot.token_id);
            rolling += mixed * power;
            power *= kRetrievalSuffixHashMul;

            if (len >= config_.min_match_len) {
                insert_suffix_posting(rolling, len, next_pos, oldest);
            }
        }
        return RetrievalSuffixStatus::Ok;
    }

    RetrievalSuffixStatus ingest_tokens(std::span<const std::int32_t> tokens) {
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            return config_status_;
        }
        for (const std::int32_t tok : tokens) {
            const RetrievalSuffixStatus st = ingest_token(tok);
            if (st != RetrievalSuffixStatus::Ok) {
                return st;
            }
        }
        return RetrievalSuffixStatus::Ok;
    }

    RetrievalSuffixStatus ingest_tokens_if_enabled(std::span<const std::int32_t> tokens) {
        if (!retrieval_suffix_runtime_invariants_ok()) {
            return RetrievalSuffixStatus::PolicyViolation;
        }
        if (!retrieval_suffix_draft_enabled()) {
            return RetrievalSuffixStatus::FeatureDisabled;
        }
        return ingest_tokens(tokens);
    }

    // Proactively sweep and clear postings whose suffixes were evicted from the ring.
    std::size_t prune_evicted_postings() noexcept {
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            return 0;
        }
        const std::uint64_t oldest = oldest_valid_pos();
        std::size_t pruned = 0;
        for (auto& bucket : buckets_) {
            for (auto& slot : bucket.slots) {
                if (slot.occupied != 0 && is_posting_stale(slot, oldest)) {
                    slot = RetrievalSuffixBucketSlot{};
                    ++pruned;
                    ++stale_postings_reclaimed_;
                }
            }
        }
        return pruned;
    }

    // Single-chain longest-suffix match + frequency/recency-ranked draft extraction.
    RetrievalSuffixDraftChain propose_draft_chain(
        std::span<const std::int32_t> context_tokens,
        std::size_t max_draft_tokens = 0) {
        RetrievalSuffixDraftChain result{};
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            result.status = config_status_;
            return result;
        }
        ++total_proposals_;
        if (context_tokens.size() < config_.min_match_len) {
            result.status = RetrievalSuffixStatus::NoMatch;
            return result;
        }
        const std::size_t draft_limit =
            (max_draft_tokens == 0)
                ? config_.max_draft_tokens
                : std::min(max_draft_tokens, config_.max_draft_tokens);
        if (draft_limit == 0) {
            result.status = RetrievalSuffixStatus::InvalidInput;
            return result;
        }

        const std::uint64_t oldest = oldest_valid_pos();
        const std::size_t max_len = std::min(config_.max_match_len, context_tokens.size());

        // Precompute backward rolling hashes for suffix lengths 1..max_len of context_tokens.
        std::array<std::uint64_t, 65> suffix_hashes{};
        std::uint64_t rolling = 0;
        std::uint64_t power = 1;
        for (std::size_t len = 1; len <= max_len; ++len) {
            const std::int32_t tok = context_tokens[context_tokens.size() - len];
            rolling += retrieval_suffix_detail::mix_token(tok) * power;
            power *= kRetrievalSuffixHashMul;
            suffix_hashes[len] = rolling;
        }

        // Longest-suffix-first search.
        struct CandidateChain {
            std::vector<std::int32_t> tokens;
            std::uint32_t frequency = 0;
            std::uint64_t most_recent_pos = 0;
            double recency_sum = 0.0;
            double score = 0.0;
        };

        for (std::size_t len = max_len; len >= config_.min_match_len; --len) {
            const std::vector<std::uint64_t> matches =
                find_verified_matches(context_tokens, len, suffix_hashes[len], oldest);
            if (matches.empty()) {
                continue;
            }

            std::vector<CandidateChain> candidates;
            for (const std::uint64_t end_pos : matches) {
                std::vector<std::int32_t> cont = extract_continuation(end_pos, draft_limit);
                if (cont.empty()) {
                    continue;
                }
                const double recency = retrieval_suffix_detail::compute_recency_decay(
                    total_tokens_ingested_, end_pos, config_.recency_half_life_tokens);

                bool merged = false;
                for (auto& cand : candidates) {
                    if (cand.tokens == cont) {
                        cand.frequency += 1U;
                        cand.most_recent_pos = std::max(cand.most_recent_pos, end_pos);
                        cand.recency_sum += recency;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    CandidateChain c{};
                    c.tokens = std::move(cont);
                    c.frequency = 1U;
                    c.most_recent_pos = end_pos;
                    c.recency_sum = recency;
                    candidates.push_back(std::move(c));
                }
            }

            if (candidates.empty()) {
                continue;
            }

            for (auto& cand : candidates) {
                const double most_recent_decay = retrieval_suffix_detail::compute_recency_decay(
                    total_tokens_ingested_, cand.most_recent_pos, config_.recency_half_life_tokens);
                const double freq_term =
                    config_.frequency_weight * std::log1p(static_cast<double>(cand.frequency));
                const double recency_term =
                    config_.recency_weight * (most_recent_decay + 0.25 * cand.recency_sum);
                const double raw_score = static_cast<double>(len) + freq_term + recency_term;
                cand.score = std::isfinite(raw_score)
                                 ? raw_score
                                 : (std::isnan(raw_score) ? 0.0
                                                          : std::numeric_limits<double>::max());
            }

            std::sort(candidates.begin(), candidates.end(),
                      [](const CandidateChain& a, const CandidateChain& b) {
                          if (a.score != b.score) {
                              return a.score > b.score;
                          }
                          if (a.frequency != b.frequency) {
                              return a.frequency > b.frequency;
                          }
                          if (a.most_recent_pos != b.most_recent_pos) {
                              return a.most_recent_pos > b.most_recent_pos;
                          }
                          return a.tokens < b.tokens;
                      });

            const CandidateChain& best = candidates.front();
            result.status = RetrievalSuffixStatus::Ok;
            result.tokens = best.tokens;
            result.matched_suffix_len = len;
            result.support_frequency = best.frequency;
            result.most_recent_pos = best.most_recent_pos;
            result.confidence_score = best.score;
            result.candidate_count = candidates.size();
            ++total_hits_;
            return result;
        }

        result.status = RetrievalSuffixStatus::NoMatch;
        return result;
    }

    RetrievalSuffixDraftChain propose_draft_chain_if_enabled(
        std::span<const std::int32_t> context_tokens,
        std::size_t max_draft_tokens = 0) {
        RetrievalSuffixDraftChain result{};
        if (!retrieval_suffix_runtime_invariants_ok()) {
            result.status = RetrievalSuffixStatus::PolicyViolation;
            return result;
        }
        if (!retrieval_suffix_draft_enabled()) {
            result.status = RetrievalSuffixStatus::FeatureDisabled;
            return result;
        }
        return propose_draft_chain(context_tokens, max_draft_tokens);
    }

    // Multi-branch prefix-closed speculative draft tree extraction.
    RetrievalSuffixDraftTree propose_draft_tree(
        std::span<const std::int32_t> context_tokens,
        std::size_t max_draft_depth = 0,
        std::size_t max_tree_nodes = 0,
        std::size_t max_branching_factor = 0) {
        RetrievalSuffixDraftTree tree{};
        if (config_status_ != RetrievalSuffixStatus::Ok) {
            tree.status = config_status_;
            return tree;
        }
        ++total_proposals_;
        if (context_tokens.size() < config_.min_match_len) {
            tree.status = RetrievalSuffixStatus::NoMatch;
            return tree;
        }

        const std::size_t depth_limit =
            (max_draft_depth == 0)
                ? config_.max_draft_tokens
                : std::min(max_draft_depth, config_.max_draft_tokens);
        const std::size_t node_limit =
            (max_tree_nodes == 0)
                ? config_.max_tree_nodes
                : std::min(max_tree_nodes, config_.max_tree_nodes);
        const std::size_t branch_limit =
            (max_branching_factor == 0)
                ? config_.max_branching_factor
                : std::min(max_branching_factor, config_.max_branching_factor);

        if (depth_limit == 0 || node_limit == 0 || branch_limit == 0) {
            tree.status = RetrievalSuffixStatus::InvalidInput;
            return tree;
        }

        const std::uint64_t oldest = oldest_valid_pos();
        const std::size_t max_len = std::min(config_.max_match_len, context_tokens.size());

        std::array<std::uint64_t, 65> suffix_hashes{};
        std::uint64_t rolling = 0;
        std::uint64_t power = 1;
        for (std::size_t len = 1; len <= max_len; ++len) {
            const std::int32_t tok = context_tokens[context_tokens.size() - len];
            rolling += retrieval_suffix_detail::mix_token(tok) * power;
            power *= kRetrievalSuffixHashMul;
            suffix_hashes[len] = rolling;
        }

        struct TrieNode {
            std::int32_t token_id = 0;
            std::uint32_t depth = 0;
            std::uint32_t frequency = 0;
            std::uint64_t most_recent_pos = 0;
            std::size_t best_suffix_len = 0;
            double recency_sum = 0.0;
            double score = 0.0;
            std::vector<std::size_t> children{};
        };

        std::vector<TrieNode> trie;
        trie.push_back(TrieNode{});  // index 0 = virtual root

        std::size_t longest_matched = 0;
        std::vector<std::uint64_t> seen_end_positions;
        std::size_t unique_paths = 0;

        for (std::size_t len = max_len; len >= config_.min_match_len; --len) {
            const std::vector<std::uint64_t> matches =
                find_verified_matches(context_tokens, len, suffix_hashes[len], oldest);
            if (matches.empty()) {
                continue;
            }

            for (const std::uint64_t end_pos : matches) {
                if (std::find(seen_end_positions.begin(), seen_end_positions.end(), end_pos) !=
                    seen_end_positions.end()) {
                    continue;
                }
                const std::vector<std::int32_t> cont = extract_continuation(end_pos, depth_limit);
                if (cont.empty()) {
                    continue;
                }
                seen_end_positions.push_back(end_pos);
                if (len > longest_matched) {
                    longest_matched = len;
                }

                const double recency = retrieval_suffix_detail::compute_recency_decay(
                    total_tokens_ingested_, end_pos, config_.recency_half_life_tokens);

                std::size_t cur = 0;
                bool created_new_branch = false;
                for (std::size_t d = 0; d < cont.size(); ++d) {
                    const std::int32_t tok = cont[d];
                    std::size_t child_idx = 0;
                    bool found = false;
                    for (const std::size_t c : trie[cur].children) {
                        if (trie[c].token_id == tok) {
                            child_idx = c;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        child_idx = trie.size();
                        TrieNode next{};
                        next.token_id = tok;
                        next.depth = static_cast<std::uint32_t>(d + 1);
                        trie.push_back(std::move(next));
                        trie[cur].children.push_back(child_idx);
                        created_new_branch = true;
                    }
                    TrieNode& node = trie[child_idx];
                    node.frequency += 1U;
                    node.most_recent_pos = std::max(node.most_recent_pos, end_pos);
                    node.best_suffix_len = std::max(node.best_suffix_len, len);
                    node.recency_sum += recency;
                    cur = child_idx;
                }
                if (created_new_branch) {
                    ++unique_paths;
                }
            }

            if (longest_matched > 0) {
                if (!config_.tree_allow_shorter_suffix_fallback ||
                    trie[0].children.size() >= branch_limit) {
                    break;
                }
            }
        }

        if (trie[0].children.empty()) {
            tree.status = RetrievalSuffixStatus::NoMatch;
            return tree;
        }

        // Compute scores for all trie nodes (excluding virtual root 0).
        for (std::size_t i = 1; i < trie.size(); ++i) {
            TrieNode& n = trie[i];
            const double most_recent_decay = retrieval_suffix_detail::compute_recency_decay(
                total_tokens_ingested_, n.most_recent_pos, config_.recency_half_life_tokens);
            const double freq_term =
                config_.frequency_weight * std::log1p(static_cast<double>(n.frequency));
            const double recency_term =
                config_.recency_weight * (most_recent_decay + 0.25 * n.recency_sum);
            const double raw_score = static_cast<double>(n.best_suffix_len) + freq_term +
                                     recency_term - (0.05 * static_cast<double>(n.depth - 1U));
            n.score = std::isfinite(raw_score)
                          ? raw_score
                          : (std::isnan(raw_score) ? 0.0
                                                   : std::numeric_limits<double>::max());
        }

        auto child_cmp = [&trie](std::size_t a, std::size_t b) {
            if (trie[a].score != trie[b].score) {
                return trie[a].score > trie[b].score;
            }
            if (trie[a].frequency != trie[b].frequency) {
                return trie[a].frequency > trie[b].frequency;
            }
            if (trie[a].most_recent_pos != trie[b].most_recent_pos) {
                return trie[a].most_recent_pos > trie[b].most_recent_pos;
            }
            return trie[a].token_id < trie[b].token_id;
        };

        for (auto& n : trie) {
            if (n.children.size() > 1) {
                std::sort(n.children.begin(), n.children.end(), child_cmp);
            }
            if (n.children.size() > branch_limit) {
                n.children.resize(branch_limit);
            }
        }

        // Best-first prefix-closed expansion up to node_limit.
        struct FrontierEntry {
            std::size_t trie_idx = 0;
            std::int32_t out_parent_idx = kRetrievalSuffixNoParent;
        };
        std::vector<FrontierEntry> frontier;
        for (const std::size_t c : trie[0].children) {
            frontier.push_back(FrontierEntry{c, kRetrievalSuffixNoParent});
        }

        while (!frontier.empty() && tree.nodes.size() < node_limit) {
            auto best_it = std::max_element(
                frontier.begin(), frontier.end(),
                [&trie](const FrontierEntry& a, const FrontierEntry& b) {
                    const TrieNode& na = trie[a.trie_idx];
                    const TrieNode& nb = trie[b.trie_idx];
                    if (na.score != nb.score) {
                        return na.score < nb.score;
                    }
                    if (na.frequency != nb.frequency) {
                        return na.frequency < nb.frequency;
                    }
                    if (na.most_recent_pos != nb.most_recent_pos) {
                        return na.most_recent_pos < nb.most_recent_pos;
                    }
                    return na.token_id > nb.token_id;
                });

            const FrontierEntry picked = *best_it;
            frontier.erase(best_it);

            const TrieNode& src = trie[picked.trie_idx];
            const std::uint32_t out_id = static_cast<std::uint32_t>(tree.nodes.size());

            RetrievalSuffixTreeNode out_node{};
            out_node.node_id = out_id;
            out_node.parent_index = picked.out_parent_idx;
            out_node.token_id = src.token_id;
            out_node.depth = src.depth;
            out_node.frequency = src.frequency;
            out_node.most_recent_pos = src.most_recent_pos;
            out_node.matched_suffix_len = src.best_suffix_len;
            out_node.score = src.score;
            tree.nodes.push_back(out_node);

            if (src.depth > tree.max_depth_reached) {
                tree.max_depth_reached = src.depth;
            }
            for (const std::size_t child : src.children) {
                frontier.push_back(FrontierEntry{child, static_cast<std::int32_t>(out_id)});
            }
        }

        tree.status = RetrievalSuffixStatus::Ok;
        tree.longest_matched_suffix_len = longest_matched;
        tree.unique_continuation_paths = unique_paths;
        ++total_hits_;
        return tree;
    }

    RetrievalSuffixDraftTree propose_draft_tree_if_enabled(
        std::span<const std::int32_t> context_tokens,
        std::size_t max_draft_depth = 0,
        std::size_t max_tree_nodes = 0,
        std::size_t max_branching_factor = 0) {
        RetrievalSuffixDraftTree tree{};
        if (!retrieval_suffix_runtime_invariants_ok()) {
            tree.status = RetrievalSuffixStatus::PolicyViolation;
            return tree;
        }
        if (!retrieval_suffix_draft_enabled()) {
            tree.status = RetrievalSuffixStatus::FeatureDisabled;
            return tree;
        }
        return propose_draft_tree(
            context_tokens, max_draft_depth, max_tree_nodes, max_branching_factor);
    }

    void record_verification_outcome(std::size_t drafted_tokens,
                                     std::size_t accepted_tokens) noexcept {
        constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t d = static_cast<std::uint64_t>(drafted_tokens);
        const std::uint64_t a = static_cast<std::uint64_t>(std::min(accepted_tokens, drafted_tokens));
        total_drafted_tokens_ = (d > kMaxU64 - total_drafted_tokens_) ? kMaxU64 : (total_drafted_tokens_ + d);
        total_accepted_tokens_ = (a > kMaxU64 - total_accepted_tokens_) ? kMaxU64 : (total_accepted_tokens_ + a);
    }

    RetrievalSuffixPoolStats stats() const noexcept {
        RetrievalSuffixPoolStats s{};
        s.total_tokens_ingested = total_tokens_ingested_;
        s.live_tokens_in_ring =
            std::min<std::uint64_t>(total_tokens_ingested_, config_.token_ring_capacity);
        s.ring_evictions = ring_evictions_;
        s.bucket_evictions = bucket_evictions_;
        s.stale_postings_reclaimed = stale_postings_reclaimed_;
        s.sequence_boundaries = sequence_boundaries_;
        s.total_proposals = total_proposals_;
        s.total_hits = total_hits_;
        s.total_drafted_tokens = total_drafted_tokens_;
        s.total_accepted_tokens = total_accepted_tokens_;
        s.memory_bytes = estimated_memory_bytes();
        s.within_l2_budget = within_l2_budget();
        s.within_l3_budget = within_l3_budget();
        s.zero_ssd_pass = kRetrievalSuffixZeroSsdPass;
        s.zero_gpu_overhead = kRetrievalSuffixZeroGpuOverhead;
        return s;
    }

private:
    void allocate_storage() {
        ring_.assign(config_.token_ring_capacity, RetrievalSuffixRingSlot{});
        buckets_.assign(config_.hash_bucket_count, RetrievalSuffixBucket{});
        bucket_mask_ = config_.hash_bucket_count - 1;
    }

    RetrievalSuffixRingSlot ring_at_pos(std::uint64_t pos_1based) const noexcept {
        const std::size_t idx =
            static_cast<std::size_t>((pos_1based - 1ULL) % config_.token_ring_capacity);
        return ring_[idx];
    }

    static constexpr bool is_posting_stale(const RetrievalSuffixBucketSlot& slot,
                                           std::uint64_t oldest_valid) noexcept {
        if (slot.occupied == 0 || slot.suffix_len == 0) {
            return true;
        }
        if (slot.end_pos < oldest_valid) {
            return true;
        }
        return (slot.end_pos - oldest_valid) < static_cast<std::uint64_t>(slot.suffix_len - 1U);
    }

    std::pair<std::size_t, std::size_t> bucket_pair_for(std::uint64_t mixed) const noexcept {
        const std::size_t b0 = static_cast<std::size_t>(mixed) & bucket_mask_;
        std::size_t b1 = static_cast<std::size_t>(mixed >> 16) & bucket_mask_;
        if (b1 == b0) {
            b1 = (b0 + 1U) & bucket_mask_;
        }
        return {b0, b1};
    }

    void insert_suffix_posting(std::uint64_t rolling_hash,
                               std::size_t suffix_len,
                               std::uint64_t end_pos,
                               std::uint64_t oldest_valid) noexcept {
        const std::uint64_t mixed =
            retrieval_suffix_detail::combine_suffix_hash(rolling_hash, suffix_len);
        const auto [b0, b1] = bucket_pair_for(mixed);
        const std::uint32_t tag = static_cast<std::uint32_t>(mixed >> 32);
        const std::array<std::size_t, 2> candidates = {b0, b1};

        // 1. Prefer an empty slot or a stale (ring-evicted) slot across either choice bucket.
        for (const std::size_t bidx : candidates) {
            RetrievalSuffixBucket& bucket = buckets_[bidx];
            for (std::size_t i = 0; i < kRetrievalSuffixBucketSlots; ++i) {
                auto& slot = bucket.slots[i];
                if (slot.occupied == 0) {
                    slot = RetrievalSuffixBucketSlot{
                        end_pos, tag, static_cast<std::uint16_t>(suffix_len), 1U};
                    return;
                }
                if (is_posting_stale(slot, oldest_valid)) {
                    slot = RetrievalSuffixBucketSlot{
                        end_pos, tag, static_cast<std::uint16_t>(suffix_len), 1U};
                    ++stale_postings_reclaimed_;
                    return;
                }
            }
        }

        // 2. Otherwise evict the oldest posting across both choice buckets (recency-preserving).
        std::size_t oldest_bucket = b0;
        std::size_t oldest_slot = 0;
        std::uint64_t oldest_pos = buckets_[b0].slots[0].end_pos;
        for (const std::size_t bidx : candidates) {
            const RetrievalSuffixBucket& bucket = buckets_[bidx];
            for (std::size_t i = 0; i < kRetrievalSuffixBucketSlots; ++i) {
                if (bucket.slots[i].end_pos < oldest_pos) {
                    oldest_pos = bucket.slots[i].end_pos;
                    oldest_bucket = bidx;
                    oldest_slot = i;
                }
            }
        }
        buckets_[oldest_bucket].slots[oldest_slot] = RetrievalSuffixBucketSlot{
            end_pos, tag, static_cast<std::uint16_t>(suffix_len), 1U};
        ++bucket_evictions_;
    }

    std::vector<std::uint64_t> find_verified_matches(
        std::span<const std::int32_t> context_tokens,
        std::size_t suffix_len,
        std::uint64_t rolling_hash,
        std::uint64_t oldest_valid) const {
        std::vector<std::uint64_t> verified;
        const std::uint64_t mixed =
            retrieval_suffix_detail::combine_suffix_hash(rolling_hash, suffix_len);
        const auto [b0, b1] = bucket_pair_for(mixed);
        const std::uint32_t tag = static_cast<std::uint32_t>(mixed >> 32);
        const std::array<std::size_t, 2> candidates = {b0, b1};

        for (const std::size_t bidx : candidates) {
            const RetrievalSuffixBucket& bucket = buckets_[bidx];
            for (std::size_t i = 0; i < kRetrievalSuffixBucketSlots; ++i) {
                const auto& slot = bucket.slots[i];
                if (slot.occupied == 0 || slot.suffix_len != suffix_len || slot.hash_tag != tag) {
                    continue;
                }
                if (is_posting_stale(slot, oldest_valid)) {
                    continue;
                }
                // Must have at least 1 continuation token after end_pos.
                if (slot.end_pos >= total_tokens_ingested_) {
                    continue;
                }
                if (verify_exact_suffix(context_tokens, suffix_len, slot.end_pos)) {
                    verified.push_back(slot.end_pos);
                }
            }
        }
        return verified;
    }

    bool verify_exact_suffix(std::span<const std::int32_t> context_tokens,
                             std::size_t suffix_len,
                             std::uint64_t end_pos) const noexcept {
        if (suffix_len > context_tokens.size() || end_pos < suffix_len) {
            return false;
        }
        const std::uint32_t expected_seq = ring_at_pos(end_pos).sequence_id;
        for (std::size_t offset = 0; offset < suffix_len; ++offset) {
            const std::uint64_t ring_pos = end_pos - offset;
            const RetrievalSuffixRingSlot ring_slot = ring_at_pos(ring_pos);
            const std::int32_t ctx_tok = context_tokens[context_tokens.size() - 1U - offset];
            if (ring_slot.token_id != ctx_tok || ring_slot.sequence_id != expected_seq) {
                return false;
            }
        }
        return true;
    }

    std::vector<std::int32_t> extract_continuation(std::uint64_t end_pos,
                                                   std::size_t max_tokens) const {
        std::vector<std::int32_t> out;
        if (end_pos < oldest_valid_pos() || end_pos >= total_tokens_ingested_ || max_tokens == 0) {
            return out;
        }
        const std::uint64_t remaining = total_tokens_ingested_ - end_pos;
        const std::uint64_t max_ring_cont =
            std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(config_.token_ring_capacity));
        const std::size_t capped_max =
            static_cast<std::size_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(max_tokens), max_ring_cont));
        const std::uint32_t seq_id = ring_at_pos(end_pos).sequence_id;
        out.reserve(capped_max);
        for (std::size_t step = 1; step <= capped_max; ++step) {
            const std::uint64_t pos = end_pos + static_cast<std::uint64_t>(step);
            const RetrievalSuffixRingSlot slot = ring_at_pos(pos);
            if (slot.sequence_id != seq_id) {
                break;
            }
            out.push_back(slot.token_id);
        }
        return out;
    }

    RetrievalSuffixConfig config_{};
    RetrievalSuffixStatus config_status_ = RetrievalSuffixStatus::Ok;
    std::vector<RetrievalSuffixRingSlot> ring_{};
    std::vector<RetrievalSuffixBucket> buckets_{};
    std::size_t bucket_mask_ = 0;

    std::uint64_t total_tokens_ingested_ = 0;
    std::uint64_t ring_evictions_ = 0;
    std::uint64_t bucket_evictions_ = 0;
    std::uint64_t stale_postings_reclaimed_ = 0;
    std::uint32_t current_sequence_id_ = 1;
    std::uint64_t sequence_boundaries_ = 0;
    std::uint64_t total_proposals_ = 0;
    std::uint64_t total_hits_ = 0;
    std::uint64_t total_drafted_tokens_ = 0;
    std::uint64_t total_accepted_tokens_ = 0;
};

}  // namespace strata::core
