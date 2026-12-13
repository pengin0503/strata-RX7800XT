// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/draftless_universal_spec_engine.hpp
//
// Pack 26 Lane 7 — 100% Model-Agnostic Original Novel Hybrid #18:
// Draftless-Universal-SpecEngine
// (Zero-Draft-Model Self-Speculative Coordinator combining:
//    1. Deterministic Grammar/JSON Forced-Token Fast-Forward [confidence = 1.0],
//    2. Longest-Match Suffix / Prompt Retrieval Chain,
//    3. Online N-gram Lookahead Candidates)
//
// Design Goals:
//   - 100% model-agnostic: accelerates ANY autoregressive model including future
//     architectures that have NO MTP head, NO EAGLE head, and NO companion draft model.
//   - Deduplicates candidates from all 3 sources into a compact trie-structured
//     verification tree with <= 32 nodes, aligned to Wave32 (RX 7800 XT gfx1101)
//     and Warp32 (RTX 3060 sm_86), with packed uint32_t causal ancestor/children masks.
//   - Adaptive draft-length controller driven by EMA acceptance rate:
//       * Scales draft length up on repetitive code, JSON, and structured output.
//       * Scales down to 0-overhead bypass on high-entropy prose.
//       * Issues periodic recovery probes during bypass to resume speculation
//         immediately when output becomes structured/repetitive again.
//       * Optionally allows 1.0-confidence deterministic grammar forced tokens to
//         fast-forward even during speculative bypass.
//
// Hard Safety Invariants:
//   - Header-only C++20 in namespace strata::core.
//   - Dynamic runtime env toggle `STRATA_DRAFTLESS_UNIVERSAL_SPEC` via
//     `draftless_universal_spec_enabled()` (default OFF, NEVER static-const cached).
//   - Strictly enforces 0-SSD PASS (`kDraftlessSpecZeroSsdPass == true`, zero SSD I/O).
//   - Strictly enforces `STRATA_KV_FP8 == 0` and `STRATA_HC_Q8 == 0` at both compile
//     time and runtime.
//   - All public symbols, enums, and constants use unique `DraftlessSpec*` /
//     `kDraftlessSpec*` names (zero ODR collisions in `strata::core`).
#pragma once

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "DraftlessSpec invariant violated: STRATA_KV_FP8 must be 0.");

#ifndef STRATA_HC_Q8
#define STRATA_HC_Q8 0
#endif
static_assert(STRATA_HC_Q8 == 0,
              "DraftlessSpec invariant violated: STRATA_HC_Q8 must be 0.");

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// Environment variable names.
inline constexpr const char* kDraftlessSpecEnvVar = "STRATA_DRAFTLESS_UNIVERSAL_SPEC";
inline constexpr const char* kDraftlessSpecKvFp8EnvVar = "STRATA_KV_FP8";
inline constexpr const char* kDraftlessSpecHcQ8EnvVar = "STRATA_HC_Q8";
inline constexpr const char* kDraftlessSpecAllowSsdSpillEnvVar = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kDraftlessSpecZeroSsdPassEnvVar = "STRATA_ZERO_SSD_PASS";

// Architectural & safety constants.
inline constexpr bool kDraftlessSpecZeroSsdPass = true;
inline constexpr std::uint32_t kDraftlessSpecWaveWidth = 32u;  // RDNA 3 Wave32 / CUDA Warp32
inline constexpr std::size_t kDraftlessSpecMaxTreeNodes = 32u;
inline constexpr std::size_t kDraftlessSpecMinNgramOrder = 2u;
inline constexpr std::size_t kDraftlessSpecMaxNgramOrder = 8u;
inline constexpr std::size_t kDraftlessSpecDefaultNgramOrder = 4u;
inline constexpr std::size_t kDraftlessSpecDefaultMaxDraftLen = 12u;
inline constexpr std::size_t kDraftlessSpecDefaultMinDraftLen = 0u;
inline constexpr std::int32_t kDraftlessSpecInvalidParent = -1;
inline constexpr std::int32_t kDraftlessSpecInvalidToken = -1;

// Source bitmask flags for deduplicated tree nodes.
inline constexpr std::uint8_t kDraftlessSpecSourceBitGrammar = 1u << 0;
inline constexpr std::uint8_t kDraftlessSpecSourceBitSuffix = 1u << 1;
inline constexpr std::uint8_t kDraftlessSpecSourceBitNgram = 1u << 2;

namespace draftless_spec_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline bool env_one_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '1' && v[1] == '\0';
}

inline double clamp_unit(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

inline std::uint64_t mix_u64(std::uint64_t h) noexcept {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

inline std::uint64_t hash_token_span(const std::int32_t* data, std::size_t len) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<std::uint64_t>(len);
    for (std::size_t i = 0; i < len; ++i) {
        const auto u = static_cast<std::uint64_t>(static_cast<std::uint32_t>(data[i]));
        h ^= u + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h = mix_u64(h);
    }
    return h;
}

inline std::uint64_t hash_pair_tokens(std::int32_t a, std::int32_t b) noexcept {
    const std::uint64_t ua = static_cast<std::uint64_t>(static_cast<std::uint32_t>(a));
    const std::uint64_t ub = static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
    return mix_u64((ua << 32) | ub);
}

inline constexpr std::uint8_t source_to_bit(std::uint8_t src_val) noexcept {
    switch (src_val) {
        case 0u:
            return kDraftlessSpecSourceBitGrammar;
        case 1u:
            return kDraftlessSpecSourceBitSuffix;
        case 2u:
            return kDraftlessSpecSourceBitNgram;
        default:
            return 0u;
    }
}

}  // namespace draftless_spec_detail

// Dynamic runtime environment toggle: reads STRATA_DRAFTLESS_UNIVERSAL_SPEC on every
// call (NEVER static-const cached). Defaults to OFF; only exact "1" enables.
inline bool draftless_universal_spec_enabled() noexcept {
    return env_flag_enabled(kDraftlessSpecEnvVar);
}

// Runtime policy guards: STRATA_KV_FP8 and STRATA_HC_Q8 must be unset, empty, or "0".
inline bool draftless_spec_kv_fp8_forbidden_ok() noexcept {
    return draftless_spec_detail::env_zero_or_unset(kDraftlessSpecKvFp8EnvVar);
}

inline bool draftless_spec_hc_q8_forbidden_ok() noexcept {
    return draftless_spec_detail::env_zero_or_unset(kDraftlessSpecHcQ8EnvVar);
}

inline bool draftless_spec_zero_ssd_policy_ok() noexcept {
    return draftless_spec_detail::env_zero_or_unset(kDraftlessSpecAllowSsdSpillEnvVar) &&
           draftless_spec_detail::env_one_or_unset(kDraftlessSpecZeroSsdPassEnvVar);
}

inline bool draftless_spec_policy_guards_ok() noexcept {
    return draftless_spec_kv_fp8_forbidden_ok() &&
           draftless_spec_hc_q8_forbidden_ok() &&
           draftless_spec_zero_ssd_policy_ok();
}

enum class DraftlessSpecStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    ForbiddenKvFp8 = 2,
    ForbiddenHcQ8 = 3,
    ForbiddenSsdSpill = 4,
    InvalidConfig = 5,
    BypassedZeroOverhead = 6,
    NoCandidates = 7,
};

inline constexpr const char* draftless_spec_status_name(DraftlessSpecStatus status) noexcept {
    switch (status) {
        case DraftlessSpecStatus::Ok:
            return "Ok";
        case DraftlessSpecStatus::FeatureDisabled:
            return "FeatureDisabled";
        case DraftlessSpecStatus::ForbiddenKvFp8:
            return "ForbiddenKvFp8";
        case DraftlessSpecStatus::ForbiddenHcQ8:
            return "ForbiddenHcQ8";
        case DraftlessSpecStatus::ForbiddenSsdSpill:
            return "ForbiddenSsdSpill";
        case DraftlessSpecStatus::InvalidConfig:
            return "InvalidConfig";
        case DraftlessSpecStatus::BypassedZeroOverhead:
            return "BypassedZeroOverhead";
        case DraftlessSpecStatus::NoCandidates:
            return "NoCandidates";
    }
    return "Unknown";
}

enum class DraftlessSpecSource : std::uint8_t {
    GrammarForced = 0,    // Deterministic grammar/JSON forced-token fast-forward (confidence 1.0)
    RetrievalSuffix = 1,  // Longest-match suffix/prompt retrieval chain
    NgramLookahead = 2,   // Online N-gram lookahead candidates
};

inline constexpr const char* draftless_spec_source_name(DraftlessSpecSource src) noexcept {
    switch (src) {
        case DraftlessSpecSource::GrammarForced:
            return "GrammarForced";
        case DraftlessSpecSource::RetrievalSuffix:
            return "RetrievalSuffix";
        case DraftlessSpecSource::NgramLookahead:
            return "NgramLookahead";
    }
    return "Unknown";
}

enum class DraftlessSpecBackend : std::uint8_t {
    Rx7800XtGfx1101Wave32 = 0,  // AMD RX 7800 XT (RDNA 3 Wave32)
    Rtx3060Sm86Warp32 = 1,      // NVIDIA RTX 3060 (Ampere Warp32)
    GenericWave32 = 2,          // Model/vendor-agnostic 32-lane verifier
};

inline constexpr const char* draftless_spec_backend_name(DraftlessSpecBackend backend) noexcept {
    switch (backend) {
        case DraftlessSpecBackend::Rx7800XtGfx1101Wave32:
            return "RX7800XT_gfx1101_Wave32";
        case DraftlessSpecBackend::Rtx3060Sm86Warp32:
            return "RTX3060_sm86_Warp32";
        case DraftlessSpecBackend::GenericWave32:
            return "Generic_Wave32";
    }
    return "Unknown";
}

enum class DraftlessSpecControllerMode : std::uint8_t {
    Active = 0,
    BypassZeroOverhead = 1,
    RecoveryProbe = 2,
};

inline constexpr const char* draftless_spec_controller_mode_name(
    DraftlessSpecControllerMode mode) noexcept {
    switch (mode) {
        case DraftlessSpecControllerMode::Active:
            return "Active";
        case DraftlessSpecControllerMode::BypassZeroOverhead:
            return "BypassZeroOverhead";
        case DraftlessSpecControllerMode::RecoveryProbe:
            return "RecoveryProbe";
    }
    return "Unknown";
}

struct DraftlessSpecConfig {
    DraftlessSpecBackend backend = DraftlessSpecBackend::Rx7800XtGfx1101Wave32;

    // Compact verification tree budget (strictly <= 32, Wave32/Warp32 aligned).
    std::size_t max_tree_nodes = kDraftlessSpecMaxTreeNodes;

    // Adaptive draft-length controller bounds and EMA hyperparameters.
    std::size_t initial_draft_len = 6u;
    std::size_t min_draft_len = kDraftlessSpecDefaultMinDraftLen;
    std::size_t max_draft_len = kDraftlessSpecDefaultMaxDraftLen;
    double ema_alpha = 0.25;
    double scale_up_threshold = 0.65;
    double scale_down_threshold = 0.25;
    std::size_t scale_up_step = 2u;
    std::size_t scale_down_step = 2u;
    std::size_t bypass_low_streak = 3u;
    std::size_t probe_interval = 8u;
    std::size_t probe_draft_len = 3u;
    double probe_recover_threshold = 0.35;
    bool allow_forced_tokens_during_bypass = true;

    // Source 2: Suffix/prompt retrieval settings.
    std::size_t suffix_history_cap = 16384u;
    std::size_t suffix_min_match_len = 2u;
    std::size_t suffix_max_chains = 4u;
    std::size_t suffix_max_positions_per_seed = 32u;

    // Source 3: Online N-gram lookahead settings.
    std::size_t ngram_order = kDraftlessSpecDefaultNgramOrder;
    std::size_t ngram_max_contexts = 8192u;
    std::size_t ngram_max_branches = 4u;
    std::size_t ngram_max_chains = 4u;

    // Safety invariant: SSD spill is strictly forbidden (0-SSD PASS).
    bool allow_ssd_spill = false;

    bool is_valid() const noexcept {
        if (backend != DraftlessSpecBackend::Rx7800XtGfx1101Wave32 &&
            backend != DraftlessSpecBackend::Rtx3060Sm86Warp32 &&
            backend != DraftlessSpecBackend::GenericWave32) {
            return false;
        }
        if (max_tree_nodes == 0u || max_tree_nodes > kDraftlessSpecMaxTreeNodes) {
            return false;
        }
        if (max_draft_len == 0u || max_draft_len > kDraftlessSpecMaxTreeNodes) {
            return false;
        }
        if (min_draft_len > max_draft_len || initial_draft_len > max_draft_len ||
            initial_draft_len < min_draft_len) {
            return false;
        }
        if (!std::isfinite(ema_alpha) || ema_alpha <= 0.0 || ema_alpha > 1.0) {
            return false;
        }
        if (!std::isfinite(scale_up_threshold) || !std::isfinite(scale_down_threshold) ||
            scale_down_threshold < 0.0 || scale_up_threshold > 1.0 ||
            scale_down_threshold >= scale_up_threshold) {
            return false;
        }
        if (!std::isfinite(probe_recover_threshold) || probe_recover_threshold < 0.0 ||
            probe_recover_threshold > 1.0) {
            return false;
        }
        if (scale_up_step == 0u || scale_down_step == 0u || bypass_low_streak == 0u ||
            probe_interval == 0u || probe_draft_len == 0u ||
            probe_draft_len > kDraftlessSpecMaxTreeNodes) {
            return false;
        }
        if (suffix_history_cap < 4u || suffix_min_match_len < 2u ||
            suffix_max_chains == 0u || suffix_max_positions_per_seed == 0u) {
            return false;
        }
        if (ngram_order < kDraftlessSpecMinNgramOrder ||
            ngram_order > kDraftlessSpecMaxNgramOrder || ngram_max_contexts == 0u ||
            ngram_max_branches == 0u || ngram_max_chains == 0u) {
            return false;
        }
        return true;
    }
};

// Source 1 input: deterministic grammar/JSON forced-token chain.
// Represents tokens whose grammar/JSON FSM bitmask has cardinality == 1 at each step
// (e.g. JSON structural literals `": "`, `{"id":`, closing brackets, schema keys).
struct DraftlessSpecGrammarForcedChain {
    std::vector<std::int32_t> tokens;
    bool deterministic = true;  // Only deterministic forced chains get confidence 1.0.
};

struct DraftlessSpecCandidateChain {
    DraftlessSpecSource source = DraftlessSpecSource::NgramLookahead;
    std::vector<std::int32_t> tokens;
    std::vector<double> confidences;  // Parallel to tokens; values in [0, 1].
    std::size_t match_length = 0u;    // For suffix/ngram provenance.
    double priority_score = 0.0;      // Used for deterministic budget ordering.
};

struct DraftlessSpecTreeNode {
    std::uint32_t node_id = 0u;
    std::int32_t parent_id = kDraftlessSpecInvalidParent;
    std::int32_t token_id = kDraftlessSpecInvalidToken;
    std::uint32_t depth = 0u;       // 0 for root children, increases by 1 per level
    std::uint32_t rope_offset = 0u;  // Relative position offset from current decode position
    DraftlessSpecSource primary_source = DraftlessSpecSource::NgramLookahead;
    std::uint8_t source_mask = 0u;  // Bitmask of DraftlessSpecSource contributors
    double confidence = 0.0;
    std::uint32_t ancestor_mask = 0u;  // Packed uint32_t bitmask (ancestors + self)
    std::uint32_t children_mask = 0u;  // Packed uint32_t bitmask of direct children
};

struct DraftlessSpecVerificationTree {
    DraftlessSpecStatus status = DraftlessSpecStatus::Ok;
    DraftlessSpecBackend backend = DraftlessSpecBackend::Rx7800XtGfx1101Wave32;
    DraftlessSpecControllerMode controller_mode = DraftlessSpecControllerMode::Active;
    std::vector<DraftlessSpecTreeNode> nodes;  // Always <= kDraftlessSpecMaxTreeNodes (32)
    std::uint32_t root_mask = 0u;              // Bitmask of depth-0 root nodes
    std::uint32_t max_depth = 0u;
    std::uint32_t wave32_padded_lanes = 0u;    // 0 if empty, else 32 (Wave32/Warp32 aligned)
    double lane_utilization = 0.0;             // nodes.size() / 32.0
    std::size_t deduplicated_merges = 0u;
    std::size_t grammar_node_count = 0u;
    std::size_t suffix_node_count = 0u;
    std::size_t ngram_node_count = 0u;
    std::size_t target_draft_len = 0u;
    bool is_probe_step = false;
    bool zero_ssd_pass_verified = kDraftlessSpecZeroSsdPass;

    std::size_t node_count() const noexcept { return nodes.size(); }
    bool empty() const noexcept { return nodes.empty(); }
};

struct DraftlessSpecVerifyFeedback {
    std::size_t drafted_tokens = 0u;
    std::size_t accepted_tokens = 0u;
    std::size_t grammar_accepted = 0u;
    std::size_t suffix_accepted = 0u;
    std::size_t ngram_accepted = 0u;
    bool was_probe = false;
    bool was_grammar_only_bypass = false;
    std::vector<std::int32_t> accepted_token_ids;
    std::int32_t bonus_token_id = kDraftlessSpecInvalidToken;
};

struct DraftlessSpecAdaptiveState {
    DraftlessSpecControllerMode mode = DraftlessSpecControllerMode::Active;
    double ema_acceptance_rate = 0.5;
    std::size_t current_draft_len = 6u;
    std::size_t consecutive_low_steps = 0u;
    std::size_t steps_since_last_probe = 0u;
    std::uint64_t total_updates = 0u;
    std::uint64_t total_bypasses = 0u;
    std::uint64_t total_probes = 0u;
    std::uint64_t total_probe_recoveries = 0u;
};

struct DraftlessSpecStats {
    std::uint64_t total_propose_calls = 0u;
    std::uint64_t active_proposals = 0u;
    std::uint64_t bypassed_proposals = 0u;
    std::uint64_t probe_proposals = 0u;
    std::uint64_t total_nodes_proposed = 0u;
    std::uint64_t total_deduplicated_merges = 0u;
    std::uint64_t total_grammar_nodes = 0u;
    std::uint64_t total_suffix_nodes = 0u;
    std::uint64_t total_ngram_nodes = 0u;
    std::uint64_t total_drafted_tokens = 0u;
    std::uint64_t total_accepted_tokens = 0u;
    std::uint64_t zero_ssd_bytes_read = 0u;
    std::uint64_t zero_ssd_bytes_written = 0u;
};

// ============================================================================
// Source 2: Longest-Match Suffix / Prompt Retrieval Index (100% Model-Agnostic)
// ============================================================================
class DraftlessSpecSuffixIndex {
public:
    explicit DraftlessSpecSuffixIndex(std::size_t history_cap = 16384u,
                                      std::size_t min_match_len = 2u,
                                      std::size_t max_positions_per_seed = 32u)
        : history_cap_(std::max<std::size_t>(history_cap, 4u)),
          min_match_len_(std::max<std::size_t>(min_match_len, 2u)),
          max_positions_per_seed_(std::max<std::size_t>(max_positions_per_seed, 1u)) {}

    void reset() {
        history_.clear();
        seed_positions_.clear();
        base_offset_ = 0u;
    }

    void append_token(std::int32_t token_id) {
        if (token_id < 0) {
            return;
        }
        const std::size_t global_idx = base_offset_ + history_.size();
        history_.push_back(token_id);

        if (history_.size() >= 2u) {
            const std::int32_t prev = history_[history_.size() - 2u];
            const std::uint64_t key = draftless_spec_detail::hash_pair_tokens(prev, token_id);
            auto& positions = seed_positions_[key];
            positions.push_back(global_idx);
            if (positions.size() > max_positions_per_seed_) {
                positions.pop_front();
            }
        }

        if (history_.size() > history_cap_) {
            const std::size_t trim = history_.size() - history_cap_;
            history_.erase(history_.begin(),
                           history_.begin() + static_cast<std::ptrdiff_t>(trim));
            base_offset_ += trim;
            prune_stale_positions();
        }
    }

    void append_tokens(const std::vector<std::int32_t>& tokens) {
        for (const std::int32_t tok : tokens) {
            append_token(tok);
        }
    }

    std::size_t history_size() const noexcept { return history_.size(); }

    // Retrieves up to `max_chains` longest-matching suffix continuation chains
    // for the virtual context `history_ + extra_suffix`.
    std::vector<DraftlessSpecCandidateChain> retrieve(
        const std::vector<std::int32_t>& extra_suffix,
        std::size_t max_continuation_len,
        std::size_t max_chains) const {
        std::vector<DraftlessSpecCandidateChain> results;
        if (max_continuation_len == 0u || max_chains == 0u) {
            return results;
        }

        const std::size_t total_ctx_len = history_.size() + extra_suffix.size();
        if (total_ctx_len < min_match_len_ || history_.size() < 2u) {
            return results;
        }

        auto ctx_at = [&](std::size_t idx) noexcept -> std::int32_t {
            if (idx < history_.size()) {
                return history_[idx];
            }
            return extra_suffix[idx - history_.size()];
        };

        const std::int32_t last_tok = ctx_at(total_ctx_len - 1u);
        const std::int32_t prev_tok = ctx_at(total_ctx_len - 2u);
        const std::uint64_t seed_key = draftless_spec_detail::hash_pair_tokens(prev_tok, last_tok);

        const auto it = seed_positions_.find(seed_key);
        if (it == seed_positions_.end() || it->second.empty()) {
            return results;
        }

        struct RawMatch {
            std::size_t local_end_idx = 0u;
            std::size_t match_len = 0u;
            std::vector<std::int32_t> continuation;
        };
        std::vector<RawMatch> matches;
        matches.reserve(it->second.size());

        // Scan most recent occurrences first.
        for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit) {
            const std::size_t global_end = *rit;
            if (global_end < base_offset_) {
                continue;
            }
            const std::size_t local_end = global_end - base_offset_;
            if (local_end >= history_.size()) {
                continue;
            }
            // Must have at least 1 token after `local_end` in history to form a continuation.
            if (local_end + 1u >= history_.size()) {
                continue;
            }

            // Verify seed pair and extend backwards to compute longest suffix match length.
            std::size_t match_len = 0u;
            const std::size_t max_back =
                std::min<std::size_t>(local_end + 1u, total_ctx_len);
            while (match_len < max_back) {
                const std::int32_t hist_tok = history_[local_end - match_len];
                const std::int32_t ctx_tok = ctx_at(total_ctx_len - 1u - match_len);
                if (hist_tok != ctx_tok) {
                    break;
                }
                ++match_len;
            }

            if (match_len < min_match_len_) {
                continue;
            }

            const std::size_t avail = history_.size() - (local_end + 1u);
            const std::size_t take = std::min<std::size_t>(avail, max_continuation_len);

            RawMatch m;
            m.local_end_idx = local_end;
            m.match_len = match_len;
            m.continuation.reserve(take);
            for (std::size_t k = 0; k < take; ++k) {
                m.continuation.push_back(history_[local_end + 1u + k]);
            }
            matches.push_back(std::move(m));
        }

        // Deterministic sort: longest match first, then most recent occurrence first.
        std::sort(matches.begin(), matches.end(), [](const RawMatch& a, const RawMatch& b) {
            if (a.match_len != b.match_len) {
                return a.match_len > b.match_len;
            }
            return a.local_end_idx > b.local_end_idx;
        });

        for (const auto& m : matches) {
            if (results.size() >= max_chains) {
                break;
            }
            // Skip exact duplicate continuation chains.
            bool dup = false;
            for (const auto& existing : results) {
                if (existing.tokens == m.continuation) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }

            DraftlessSpecCandidateChain chain;
            chain.source = DraftlessSpecSource::RetrievalSuffix;
            chain.tokens = m.continuation;
            chain.match_length = m.match_len;

            // Longer suffix matches earn higher confidence (bounded in [0.50, 0.96],
            // strictly below 1.0 deterministic grammar forced tokens).
            const double base_conf =
                std::min(0.96, 0.50 + 0.08 * static_cast<double>(m.match_len - 1u));
            chain.confidences.reserve(chain.tokens.size());
            for (std::size_t d = 0; d < chain.tokens.size(); ++d) {
                const double decay = std::pow(0.96, static_cast<double>(d));
                chain.confidences.push_back(
                    draftless_spec_detail::clamp_unit(base_conf * decay));
            }
            chain.priority_score =
                base_conf + 0.02 * static_cast<double>(std::min<std::size_t>(m.match_len, 16u));
            results.push_back(std::move(chain));
        }

        return results;
    }

private:
    void prune_stale_positions() {
        for (auto it = seed_positions_.begin(); it != seed_positions_.end();) {
            auto& dq = it->second;
            while (!dq.empty() && dq.front() < base_offset_) {
                dq.pop_front();
            }
            if (dq.empty()) {
                it = seed_positions_.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::size_t history_cap_ = 16384u;
    std::size_t min_match_len_ = 2u;
    std::size_t max_positions_per_seed_ = 32u;
    std::size_t base_offset_ = 0u;
    std::vector<std::int32_t> history_;
    std::unordered_map<std::uint64_t, std::deque<std::size_t>> seed_positions_;
};

// ============================================================================
// Source 3: Online N-gram Lookahead Pool (100% Model-Agnostic)
// ============================================================================
class DraftlessSpecNgramPool {
public:
    struct NextEntry {
        std::int32_t token_id = kDraftlessSpecInvalidToken;
        std::uint32_t count = 0u;
        std::uint64_t last_seen_tick = 0u;
    };

    explicit DraftlessSpecNgramPool(std::size_t max_order = kDraftlessSpecDefaultNgramOrder,
                                    std::size_t max_contexts = 8192u,
                                    std::size_t max_branches = 4u)
        : max_order_(std::clamp(max_order, kDraftlessSpecMinNgramOrder, kDraftlessSpecMaxNgramOrder)),
          max_contexts_(std::max<std::size_t>(max_contexts, 16u)),
          max_branches_(std::max<std::size_t>(max_branches, 1u)) {}

    void reset() {
        table_.clear();
        insertion_order_.clear();
        recent_context_.clear();
        tick_ = 0u;
    }

    void observe_token(std::int32_t token_id) {
        if (token_id < 0) {
            return;
        }
        ++tick_;
        const std::size_t avail = recent_context_.size();
        const std::size_t max_ctx = std::min<std::size_t>(avail, max_order_ - 1u);

        for (std::size_t ctx_len = 1u; ctx_len <= max_ctx; ++ctx_len) {
            const std::int32_t* ptr = recent_context_.data() + (avail - ctx_len);
            const std::uint64_t key = make_context_key(ptr, ctx_len);
            record_transition(key, token_id);
        }

        recent_context_.push_back(token_id);
        if (recent_context_.size() > max_order_) {
            recent_context_.erase(recent_context_.begin());
        }
    }

    void observe_tokens(const std::vector<std::int32_t>& tokens) {
        for (const std::int32_t tok : tokens) {
            observe_token(tok);
        }
    }

    std::size_t context_count() const noexcept { return table_.size(); }

    // Proposes up to `max_chains` lookahead chains of length <= `max_len` starting from
    // `recent_context_ + extra_suffix`, backing off from (max_order_ - 1) down to 1-gram.
    std::vector<DraftlessSpecCandidateChain> propose(
        const std::vector<std::int32_t>& extra_suffix,
        std::size_t max_len,
        std::size_t max_chains) const {
        std::vector<DraftlessSpecCandidateChain> results;
        if (max_len == 0u || max_chains == 0u || table_.empty()) {
            return results;
        }

        std::vector<std::int32_t> ctx;
        ctx.reserve(recent_context_.size() + extra_suffix.size());
        ctx.insert(ctx.end(), recent_context_.begin(), recent_context_.end());
        ctx.insert(ctx.end(), extra_suffix.begin(), extra_suffix.end());
        if (ctx.empty()) {
            return results;
        }

        std::size_t matched_ctx_len = 0u;
        const auto first_step = lookup_top_next(ctx, matched_ctx_len);
        if (first_step.empty()) {
            return results;
        }

        const std::size_t branch_limit = std::min<std::size_t>(first_step.size(), max_chains);
        for (std::size_t b = 0; b < branch_limit; ++b) {
            DraftlessSpecCandidateChain chain;
            chain.source = DraftlessSpecSource::NgramLookahead;
            chain.match_length = matched_ctx_len;

            std::vector<std::int32_t> rollout_ctx = ctx;
            const NextEntry& root_entry = first_step[b];
            const double root_prob = compute_entry_confidence(first_step, b, matched_ctx_len);
            chain.tokens.push_back(root_entry.token_id);
            chain.confidences.push_back(root_prob);
            rollout_ctx.push_back(root_entry.token_id);

            // Greedy autoregressive n-gram rollout for remaining steps.
            for (std::size_t step = 1u; step < max_len; ++step) {
                std::size_t step_ctx_len = 0u;
                const auto next_entries = lookup_top_next(rollout_ctx, step_ctx_len);
                if (next_entries.empty()) {
                    break;
                }
                const double step_conf =
                    compute_entry_confidence(next_entries, 0u, step_ctx_len) *
                    std::pow(0.92, static_cast<double>(step));
                if (step_conf < 0.10) {
                    break;
                }
                chain.tokens.push_back(next_entries[0].token_id);
                chain.confidences.push_back(draftless_spec_detail::clamp_unit(step_conf));
                rollout_ctx.push_back(next_entries[0].token_id);
            }

            chain.priority_score =
                root_prob + 0.015 * static_cast<double>(matched_ctx_len);
            results.push_back(std::move(chain));
        }

        return results;
    }

private:
    static std::uint64_t make_context_key(const std::int32_t* data, std::size_t len) noexcept {
        return draftless_spec_detail::hash_token_span(data, len) ^
               (static_cast<std::uint64_t>(len) << 56);
    }

    void record_transition(std::uint64_t key, std::int32_t next_tok) {
        auto it = table_.find(key);
        if (it == table_.end()) {
            if (table_.size() >= max_contexts_ && !insertion_order_.empty()) {
                const std::uint64_t oldest = insertion_order_.front();
                insertion_order_.pop_front();
                table_.erase(oldest);
            }
            insertion_order_.push_back(key);
            auto [inserted_it, _] = table_.emplace(key, std::vector<NextEntry>{});
            it = inserted_it;
        }

        auto& entries = it->second;
        for (auto& e : entries) {
            if (e.token_id == next_tok) {
                if (e.count < std::numeric_limits<std::uint32_t>::max()) {
                    ++e.count;
                }
                e.last_seen_tick = tick_;
                sort_entries(entries);
                return;
            }
        }

        entries.push_back(NextEntry{next_tok, 1u, tick_});
        sort_entries(entries);
        if (entries.size() > max_branches_) {
            entries.resize(max_branches_);
        }
    }

    static void sort_entries(std::vector<NextEntry>& entries) {
        std::sort(entries.begin(), entries.end(), [](const NextEntry& a, const NextEntry& b) {
            if (a.count != b.count) {
                return a.count > b.count;
            }
            if (a.last_seen_tick != b.last_seen_tick) {
                return a.last_seen_tick > b.last_seen_tick;
            }
            return a.token_id < b.token_id;
        });
    }

    std::vector<NextEntry> lookup_top_next(const std::vector<std::int32_t>& ctx,
                                           std::size_t& out_ctx_len) const {
        const std::size_t max_ctx = std::min<std::size_t>(ctx.size(), max_order_ - 1u);
        for (std::size_t ctx_len = max_ctx; ctx_len >= 1u; --ctx_len) {
            const std::int32_t* ptr = ctx.data() + (ctx.size() - ctx_len);
            const std::uint64_t key = make_context_key(ptr, ctx_len);
            const auto it = table_.find(key);
            if (it != table_.end() && !it->second.empty()) {
                out_ctx_len = ctx_len;
                return it->second;
            }
        }
        out_ctx_len = 0u;
        return {};
    }

    static double compute_entry_confidence(const std::vector<NextEntry>& entries,
                                           std::size_t idx,
                                           std::size_t ctx_len) noexcept {
        std::uint64_t total = 0u;
        for (const auto& e : entries) {
            total += e.count;
        }
        if (total == 0u || idx >= entries.size()) {
            return 0.0;
        }
        const double empirical =
            static_cast<double>(entries[idx].count) / static_cast<double>(total);
        // Scale by context order; cap strictly below 0.90 so suffix retrieval & grammar win ties.
        const double order_weight =
            std::min(0.88, 0.45 + 0.14 * static_cast<double>(ctx_len));
        return draftless_spec_detail::clamp_unit(empirical * order_weight);
    }

    std::size_t max_order_ = kDraftlessSpecDefaultNgramOrder;
    std::size_t max_contexts_ = 8192u;
    std::size_t max_branches_ = 4u;
    std::uint64_t tick_ = 0u;
    std::vector<std::int32_t> recent_context_;
    std::deque<std::uint64_t> insertion_order_;
    std::unordered_map<std::uint64_t, std::vector<NextEntry>> table_;
};

// ============================================================================
// Adaptive Draft-Length Controller (EMA Acceptance + 0-Overhead Bypass + Probes)
// ============================================================================
class DraftlessSpecAdaptiveController {
public:
    explicit DraftlessSpecAdaptiveController(const DraftlessSpecConfig& cfg = DraftlessSpecConfig{})
        : cfg_(cfg) {
        reset();
    }

    void reset() {
        state_ = DraftlessSpecAdaptiveState{};
        state_.mode = DraftlessSpecControllerMode::Active;
        state_.ema_acceptance_rate = 0.5;
        const std::size_t hi = cfg_.max_draft_len;
        const std::size_t lo = std::min<std::size_t>(cfg_.min_draft_len, hi);
        state_.current_draft_len = std::clamp(cfg_.initial_draft_len, lo, hi);
        state_.consecutive_low_steps = 0u;
        state_.steps_since_last_probe = 0u;
    }

    // Decides the target draft length and mode for the next decode step.
    struct StepDecision {
        DraftlessSpecControllerMode mode = DraftlessSpecControllerMode::Active;
        std::size_t draft_len = 0u;
        bool is_probe = false;
    };

    StepDecision next_step_decision() {
        if (state_.mode == DraftlessSpecControllerMode::BypassZeroOverhead) {
            ++state_.steps_since_last_probe;
            if (state_.steps_since_last_probe >= cfg_.probe_interval) {
                state_.steps_since_last_probe = 0u;
                state_.mode = DraftlessSpecControllerMode::RecoveryProbe;
                ++state_.total_probes;
                const std::size_t plen =
                    std::min<std::size_t>(cfg_.probe_draft_len, cfg_.max_draft_len);
                return StepDecision{DraftlessSpecControllerMode::RecoveryProbe, plen, true};
            }
            ++state_.total_bypasses;
            return StepDecision{DraftlessSpecControllerMode::BypassZeroOverhead, 0u, false};
        }

        if (state_.mode == DraftlessSpecControllerMode::RecoveryProbe) {
            const std::size_t plen =
                std::min<std::size_t>(cfg_.probe_draft_len, cfg_.max_draft_len);
            return StepDecision{DraftlessSpecControllerMode::RecoveryProbe, plen, true};
        }

        return StepDecision{DraftlessSpecControllerMode::Active, state_.current_draft_len, false};
    }

    void update(const DraftlessSpecVerifyFeedback& fb) {
        if (!cfg_.is_valid()) {
            return;
        }
        ++state_.total_updates;

        // If this step was a grammar-only fast-forward during bypass, do not perturb
        // the speculative EMA or exit bypass prematurely.
        if (fb.was_grammar_only_bypass && !fb.was_probe) {
            return;
        }

        if (fb.drafted_tokens == 0u) {
            return;
        }

        const double step_rate = draftless_spec_detail::clamp_unit(
            static_cast<double>(std::min(fb.accepted_tokens, fb.drafted_tokens)) /
            static_cast<double>(fb.drafted_tokens));

        state_.ema_acceptance_rate =
            cfg_.ema_alpha * step_rate + (1.0 - cfg_.ema_alpha) * state_.ema_acceptance_rate;

        if (fb.was_probe || state_.mode == DraftlessSpecControllerMode::RecoveryProbe) {
            if (step_rate >= cfg_.probe_recover_threshold) {
                // Recovery probe succeeded: resume Active mode!
                state_.mode = DraftlessSpecControllerMode::Active;
                state_.consecutive_low_steps = 0u;
                state_.steps_since_last_probe = 0u;
                const std::size_t lo = std::min<std::size_t>(
                    std::max<std::size_t>(cfg_.min_draft_len, 1u), cfg_.max_draft_len);
                state_.current_draft_len = std::clamp<std::size_t>(
                    std::max<std::size_t>(cfg_.probe_draft_len, 2u), lo, cfg_.max_draft_len);
                ++state_.total_probe_recoveries;
            } else {
                // Probe failed: return immediately to 0-overhead bypass.
                state_.mode = DraftlessSpecControllerMode::BypassZeroOverhead;
                state_.current_draft_len = 0u;
                state_.steps_since_last_probe = 0u;
            }
            return;
        }

        // Active mode adaptation.
        if (state_.ema_acceptance_rate >= cfg_.scale_up_threshold) {
            state_.consecutive_low_steps = 0u;
            const std::size_t headroom = (cfg_.max_draft_len > state_.current_draft_len)
                                             ? (cfg_.max_draft_len - state_.current_draft_len)
                                             : 0u;
            state_.current_draft_len += std::min<std::size_t>(cfg_.scale_up_step, headroom);
        } else if (state_.ema_acceptance_rate < cfg_.scale_down_threshold) {
            ++state_.consecutive_low_steps;
            if (state_.current_draft_len > cfg_.scale_down_step) {
                state_.current_draft_len = std::max<std::size_t>(
                    cfg_.min_draft_len, state_.current_draft_len - cfg_.scale_down_step);
            } else {
                state_.current_draft_len = cfg_.min_draft_len;
            }

            if (state_.current_draft_len == 0u ||
                state_.consecutive_low_steps >= cfg_.bypass_low_streak) {
                state_.mode = DraftlessSpecControllerMode::BypassZeroOverhead;
                state_.current_draft_len = 0u;
                state_.steps_since_last_probe = 0u;
            }
        } else {
            // Healthy middle band: reset low streak and hold current draft length.
            state_.consecutive_low_steps = 0u;
        }
    }

    const DraftlessSpecAdaptiveState& state() const noexcept { return state_; }

private:
    DraftlessSpecConfig cfg_;
    DraftlessSpecAdaptiveState state_;
};

// ============================================================================
// Top-Level Coordinator: Draftless-Universal-SpecEngine
// ============================================================================
class DraftlessSpecEngine {
public:
    explicit DraftlessSpecEngine(const DraftlessSpecConfig& cfg = DraftlessSpecConfig{})
        : cfg_(cfg),
          suffix_index_(cfg.suffix_history_cap,
                        cfg.suffix_min_match_len,
                        cfg.suffix_max_positions_per_seed),
          ngram_pool_(cfg.ngram_order, cfg.ngram_max_contexts, cfg.ngram_max_branches),
          controller_(cfg) {}

    void reset() {
        suffix_index_.reset();
        ngram_pool_.reset();
        controller_.reset();
        stats_ = DraftlessSpecStats{};
    }

    void ingest_prompt(const std::vector<std::int32_t>& prompt_tokens) {
        suffix_index_.append_tokens(prompt_tokens);
        ngram_pool_.observe_tokens(prompt_tokens);
    }

    void ingest_tokens(const std::vector<std::int32_t>& tokens) {
        suffix_index_.append_tokens(tokens);
        ngram_pool_.observe_tokens(tokens);
    }

    void ingest_token(std::int32_t token_id) {
        suffix_index_.append_token(token_id);
        ngram_pool_.observe_token(token_id);
    }

    // Proposes a deduplicated, Wave32/Warp32-aligned verification tree (<= 32 nodes)
    // fusing:
    //   1. Deterministic Grammar/JSON Forced-Token Fast-Forward (confidence 1.0),
    //   2. Longest-Match Suffix / Prompt Retrieval Chains,
    //   3. Online N-gram Lookahead Candidates.
    DraftlessSpecVerificationTree propose_tree(
        const DraftlessSpecGrammarForcedChain& grammar_forced = {}) {
        DraftlessSpecVerificationTree tree;
        tree.backend = cfg_.backend;
        tree.zero_ssd_pass_verified = kDraftlessSpecZeroSsdPass;

        ++stats_.total_propose_calls;

        // Hard safety invariant checks (compile-time + runtime).
        if (cfg_.allow_ssd_spill || !draftless_spec_zero_ssd_policy_ok()) {
            tree.zero_ssd_pass_verified = false;
            tree.status = DraftlessSpecStatus::ForbiddenSsdSpill;
            return tree;
        }
        if (!cfg_.is_valid()) {
            tree.status = DraftlessSpecStatus::InvalidConfig;
            return tree;
        }
        if (!draftless_spec_kv_fp8_forbidden_ok()) {
            tree.status = DraftlessSpecStatus::ForbiddenKvFp8;
            return tree;
        }
        if (!draftless_spec_hc_q8_forbidden_ok()) {
            tree.status = DraftlessSpecStatus::ForbiddenHcQ8;
            return tree;
        }
        if (!draftless_universal_spec_enabled()) {
            tree.status = DraftlessSpecStatus::FeatureDisabled;
            return tree;
        }

        const auto decision = controller_.next_step_decision();
        tree.controller_mode = decision.mode;
        tree.target_draft_len = decision.draft_len;
        tree.is_probe_step = decision.is_probe;

        // Collect sanitized deterministic forced tokens (Source 1).
        std::vector<std::int32_t> forced_tokens;
        if (grammar_forced.deterministic && !grammar_forced.tokens.empty()) {
            forced_tokens.reserve(
                std::min<std::size_t>(grammar_forced.tokens.size(), cfg_.max_tree_nodes));
            for (const std::int32_t tok : grammar_forced.tokens) {
                if (tok >= 0 && forced_tokens.size() < cfg_.max_tree_nodes) {
                    forced_tokens.push_back(tok);
                }
            }
        }

        // Zero-overhead bypass path on high-entropy prose.
        if (decision.mode == DraftlessSpecControllerMode::BypassZeroOverhead) {
            if (!cfg_.allow_forced_tokens_during_bypass || forced_tokens.empty()) {
                ++stats_.bypassed_proposals;
                tree.status = DraftlessSpecStatus::BypassedZeroOverhead;
                tree.wave32_padded_lanes = 0u;
                tree.lane_utilization = 0.0;
                return tree;
            }
            // Fast-forward ONLY deterministic 1.0-confidence grammar forced tokens.
            insert_chain_into_tree(tree,
                                   kDraftlessSpecInvalidParent,
                                   forced_tokens,
                                   std::vector<double>(forced_tokens.size(), 1.0),
                                   DraftlessSpecSource::GrammarForced,
                                   cfg_.max_tree_nodes);
            finalize_tree_metrics(tree);
            ++stats_.bypassed_proposals;
            accumulate_tree_stats(tree);
            tree.status = DraftlessSpecStatus::Ok;
            return tree;
        }

        if (decision.is_probe) {
            ++stats_.probe_proposals;
        } else {
            ++stats_.active_proposals;
        }

        const std::size_t budget =
            std::min<std::size_t>(cfg_.max_tree_nodes, kDraftlessSpecMaxTreeNodes);

        // Source 1: Insert deterministic grammar/JSON forced-token trunk first (confidence 1.0).
        std::int32_t attachment_parent = kDraftlessSpecInvalidParent;
        if (!forced_tokens.empty()) {
            attachment_parent = insert_chain_into_tree(
                tree,
                kDraftlessSpecInvalidParent,
                forced_tokens,
                std::vector<double>(forced_tokens.size(), 1.0),
                DraftlessSpecSource::GrammarForced,
                budget);
        }

        // Remaining speculative depth budget after the forced trunk.
        const std::size_t spec_chain_len = decision.draft_len;
        if (spec_chain_len > 0u && tree.nodes.size() < budget) {
            // Source 2: Longest-match suffix/prompt retrieval evaluated on `history + forced_tokens`.
            const auto suffix_chains = suffix_index_.retrieve(
                forced_tokens, spec_chain_len, cfg_.suffix_max_chains);

            // Source 3: Online N-gram lookahead evaluated on `history + forced_tokens`.
            const auto ngram_chains = ngram_pool_.propose(
                forced_tokens, spec_chain_len, cfg_.ngram_max_chains);

            // Fuse Source 2 and Source 3 in deterministic priority order:
            // Suffix retrieval chains (longest-match) first, then N-gram lookahead chains,
            // with trie-level deduplication so shared prefixes merge into single tree nodes.
            std::vector<DraftlessSpecCandidateChain> fused;
            fused.reserve(suffix_chains.size() + ngram_chains.size());
            for (const auto& c : suffix_chains) {
                fused.push_back(c);
            }
            for (const auto& c : ngram_chains) {
                fused.push_back(c);
            }

            std::stable_sort(fused.begin(),
                             fused.end(),
                             [](const DraftlessSpecCandidateChain& a,
                                const DraftlessSpecCandidateChain& b) noexcept {
                                 const double sa = std::isfinite(a.priority_score) ? a.priority_score : -1.0;
                                 const double sb = std::isfinite(b.priority_score) ? b.priority_score : -1.0;
                                 if (sa != sb) {
                                     return sa > sb;
                                 }
                                 return static_cast<std::uint8_t>(a.source) <
                                        static_cast<std::uint8_t>(b.source);
                             });

            for (const auto& chain : fused) {
                // Always walk existing nodes for multi-source deduplication/corroboration;
                // insert_chain_into_tree strictly enforces `tree.nodes.size() < budget`.
                insert_chain_into_tree(tree,
                                       attachment_parent,
                                       chain.tokens,
                                       chain.confidences,
                                       chain.source,
                                       budget);
            }
        }

        if (tree.nodes.empty()) {
            tree.status = DraftlessSpecStatus::NoCandidates;
            tree.wave32_padded_lanes = 0u;
            tree.lane_utilization = 0.0;
            return tree;
        }

        finalize_tree_metrics(tree);
        accumulate_tree_stats(tree);
        tree.status = DraftlessSpecStatus::Ok;
        return tree;
    }

    // Records target-model verification feedback: updates adaptive controller and feeds
    // accepted tokens (+ optional bonus token) into online suffix and n-gram indices.
    void record_verification(const DraftlessSpecVerifyFeedback& fb) {
        stats_.total_drafted_tokens += fb.drafted_tokens;
        stats_.total_accepted_tokens += fb.accepted_tokens;
        controller_.update(fb);

        if (!fb.accepted_token_ids.empty()) {
            ingest_tokens(fb.accepted_token_ids);
        }
        if (fb.bonus_token_id >= 0) {
            ingest_token(fb.bonus_token_id);
        }
    }

    // Helper: deterministic greedy tree verification against target-model argmax tokens
    // along the best matching path from root.
    // `target_tokens_by_depth[d]` is the target model's greedy next token given the
    // accepted prefix of length `d` (0-indexed).
    static DraftlessSpecVerifyFeedback verify_tree_greedy(
        const DraftlessSpecVerificationTree& tree,
        const std::vector<std::int32_t>& target_tokens_by_depth) {
        DraftlessSpecVerifyFeedback fb;
        fb.was_probe = tree.is_probe_step;
        fb.was_grammar_only_bypass =
            (tree.controller_mode == DraftlessSpecControllerMode::BypassZeroOverhead &&
             tree.grammar_node_count == tree.nodes.size());

        if (tree.empty()) {
            if (!target_tokens_by_depth.empty()) {
                fb.bonus_token_id = target_tokens_by_depth[0];
            }
            return fb;
        }

        fb.drafted_tokens = tree.max_depth + 1u;
        std::int32_t current_parent = kDraftlessSpecInvalidParent;

        for (std::size_t depth = 0u; depth < target_tokens_by_depth.size(); ++depth) {
            const std::int32_t expected_tok = target_tokens_by_depth[depth];
            const DraftlessSpecTreeNode* matched = nullptr;
            for (const auto& node : tree.nodes) {
                if (node.parent_id == current_parent && node.token_id == expected_tok) {
                    matched = &node;
                    break;
                }
            }
            if (matched == nullptr) {
                fb.bonus_token_id = expected_tok;
                break;
            }

            ++fb.accepted_tokens;
            fb.accepted_token_ids.push_back(matched->token_id);
            switch (matched->primary_source) {
                case DraftlessSpecSource::GrammarForced:
                    ++fb.grammar_accepted;
                    break;
                case DraftlessSpecSource::RetrievalSuffix:
                    ++fb.suffix_accepted;
                    break;
                case DraftlessSpecSource::NgramLookahead:
                    ++fb.ngram_accepted;
                    break;
            }
            current_parent = static_cast<std::int32_t>(matched->node_id);
        }

        // If all target tokens matched, no extra bonus token beyond the provided sequence.
        return fb;
    }

    const DraftlessSpecConfig& config() const noexcept { return cfg_; }
    const DraftlessSpecAdaptiveState& adaptive_state() const noexcept {
        return controller_.state();
    }
    const DraftlessSpecStats& stats() const noexcept { return stats_; }
    std::size_t suffix_history_size() const noexcept { return suffix_index_.history_size(); }
    std::size_t ngram_context_count() const noexcept { return ngram_pool_.context_count(); }

private:
    static std::int32_t insert_chain_into_tree(DraftlessSpecVerificationTree& tree,
                                               std::int32_t start_parent,
                                               const std::vector<std::int32_t>& tokens,
                                               const std::vector<double>& confidences,
                                               DraftlessSpecSource source,
                                               std::size_t node_budget) {
        std::int32_t curr_parent = start_parent;
        const std::uint8_t src_bit =
            draftless_spec_detail::source_to_bit(static_cast<std::uint8_t>(source));

        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            const std::int32_t tok = tokens[i];
            if (tok < 0) {
                break;
            }
            const double conf =
                (i < confidences.size()) ? draftless_spec_detail::clamp_unit(confidences[i]) : 0.5;

            // Check if a child with `(curr_parent, tok)` already exists -> deduplicate!
            std::int32_t existing_id = kDraftlessSpecInvalidParent;
            for (auto& node : tree.nodes) {
                if (node.parent_id == curr_parent && node.token_id == tok) {
                    existing_id = static_cast<std::int32_t>(node.node_id);
                    if ((node.source_mask & src_bit) == 0u) {
                        node.source_mask = static_cast<std::uint8_t>(node.source_mask | src_bit);
                    }
                    ++tree.deduplicated_merges;
                    if (conf > node.confidence) {
                        node.confidence = conf;
                    }
                    // Higher-priority source (smaller enum value) becomes primary_source.
                    if (static_cast<std::uint8_t>(source) <
                        static_cast<std::uint8_t>(node.primary_source)) {
                        node.primary_source = source;
                    }
                    break;
                }
            }

            if (existing_id != kDraftlessSpecInvalidParent) {
                curr_parent = existing_id;
                continue;
            }

            // Need a new node; respect strict <= 32 Wave32/Warp32 node budget.
            if (tree.nodes.size() >= node_budget ||
                tree.nodes.size() >= kDraftlessSpecMaxTreeNodes) {
                break;
            }

            const auto new_id = static_cast<std::uint32_t>(tree.nodes.size());
            const std::uint32_t self_bit = (1u << new_id);

            DraftlessSpecTreeNode node;
            node.node_id = new_id;
            node.parent_id = curr_parent;
            node.token_id = tok;
            node.primary_source = source;
            node.source_mask = src_bit;
            node.confidence = conf;

            if (curr_parent == kDraftlessSpecInvalidParent) {
                node.depth = 0u;
                node.rope_offset = 0u;
                node.ancestor_mask = self_bit;
                tree.root_mask |= self_bit;
            } else {
                const auto p_idx = static_cast<std::size_t>(curr_parent);
                node.depth = tree.nodes[p_idx].depth + 1u;
                node.rope_offset = node.depth;
                node.ancestor_mask = tree.nodes[p_idx].ancestor_mask | self_bit;
                tree.nodes[p_idx].children_mask |= self_bit;
            }

            tree.nodes.push_back(node);
            curr_parent = static_cast<std::int32_t>(new_id);
        }

        return curr_parent;
    }

    static void finalize_tree_metrics(DraftlessSpecVerificationTree& tree) noexcept {
        tree.max_depth = 0u;
        tree.grammar_node_count = 0u;
        tree.suffix_node_count = 0u;
        tree.ngram_node_count = 0u;

        for (const auto& node : tree.nodes) {
            if (node.depth > tree.max_depth) {
                tree.max_depth = node.depth;
            }
            switch (node.primary_source) {
                case DraftlessSpecSource::GrammarForced:
                    ++tree.grammar_node_count;
                    break;
                case DraftlessSpecSource::RetrievalSuffix:
                    ++tree.suffix_node_count;
                    break;
                case DraftlessSpecSource::NgramLookahead:
                    ++tree.ngram_node_count;
                    break;
            }
        }

        if (tree.nodes.empty()) {
            tree.wave32_padded_lanes = 0u;
            tree.lane_utilization = 0.0;
        } else {
            tree.wave32_padded_lanes = kDraftlessSpecWaveWidth;
            tree.lane_utilization =
                static_cast<double>(tree.nodes.size()) / static_cast<double>(kDraftlessSpecWaveWidth);
        }
    }

    void accumulate_tree_stats(const DraftlessSpecVerificationTree& tree) noexcept {
        stats_.total_nodes_proposed += tree.nodes.size();
        stats_.total_deduplicated_merges += tree.deduplicated_merges;
        stats_.total_grammar_nodes += tree.grammar_node_count;
        stats_.total_suffix_nodes += tree.suffix_node_count;
        stats_.total_ngram_nodes += tree.ngram_node_count;
    }

    DraftlessSpecConfig cfg_;
    DraftlessSpecSuffixIndex suffix_index_;
    DraftlessSpecNgramPool ngram_pool_;
    DraftlessSpecAdaptiveController controller_;
    DraftlessSpecStats stats_;
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
