// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/causal_radix_cacheblend.hpp
// Causal-Radix-CacheBlend: Two-stage contiguous prefix tree + non-contiguous RAG KV index (0-SSD PASS).
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvCausalRadixCacheBlend = "STRATA_CAUSAL_RADIX_CACHEBLEND";
inline constexpr bool kCausalRadixCacheBlendZeroSsdPass = true;
inline constexpr double kCausalRadixCacheBlendDefaultHkvdRatio = 0.15;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultBoundaryTokens = 2U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultChunkSize = 512U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultMaxPrefixes = 256U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultMaxRagChunks = 4096U;

inline bool causal_radix_cacheblend_enabled() noexcept {
    return sota_common::env_flag_enabled(kEnvCausalRadixCacheBlend);
}

inline constexpr std::size_t causal_radix_cacheblend_sat_add(
    std::size_t a, std::size_t b) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline double causal_radix_cacheblend_sanitize_ratio(
    double ratio, double fallback = kCausalRadixCacheBlendDefaultHkvdRatio) noexcept {
    return std::clamp(sota_common::sanitize_finite_f64(ratio, fallback), 0.0, 1.0);
}

inline std::int64_t causal_radix_cacheblend_safe_pos_delta(
    std::size_t new_start, std::size_t cached_start) noexcept {
    constexpr std::uint64_t kMaxPos =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (new_start >= cached_start) {
        const std::uint64_t diff = static_cast<std::uint64_t>(new_start - cached_start);
        return (diff >= kMaxPos) ? std::numeric_limits<std::int64_t>::max()
                                 : static_cast<std::int64_t>(diff);
    }
    const std::uint64_t diff = static_cast<std::uint64_t>(cached_start - new_start);
    return (diff > kMaxPos) ? std::numeric_limits<std::int64_t>::min()
                            : -static_cast<std::int64_t>(diff);
}

inline constexpr std::uint64_t causal_radix_cacheblend_splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

namespace detail {

inline constexpr std::uint64_t kCacheBlendFnvOffsetBasis = 14695981039346656037ULL;
inline constexpr std::uint64_t kCacheBlendFnvPrime = 1099511628211ULL;

inline std::uint64_t cacheblend_fnv_init_len(std::uint64_t len) noexcept {
    std::uint64_t h = kCacheBlendFnvOffsetBasis;
    for (int shift = 0; shift < 64; shift += 8) {
        h ^= (len >> shift) & 0xffULL;
        h *= kCacheBlendFnvPrime;
    }
    return h;
}

inline std::uint64_t cacheblend_fnv_feed(std::uint64_t h,
                                         std::span<const std::int32_t> tokens) noexcept {
    for (const std::int32_t tok : tokens) {
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        h ^= (u & 0xffU);         h *= kCacheBlendFnvPrime;
        h ^= ((u >> 8) & 0xffU);  h *= kCacheBlendFnvPrime;
        h ^= ((u >> 16) & 0xffU); h *= kCacheBlendFnvPrime;
        h ^= ((u >> 24) & 0xffU); h *= kCacheBlendFnvPrime;
    }
    return h;
}

inline std::uint64_t cacheblend_fnv_finish(std::uint64_t h) noexcept {
    const std::uint64_t mixed = causal_radix_cacheblend_splitmix64(h);
    return (mixed == 0ULL) ? 1ULL : mixed;
}

}  // namespace detail

inline std::uint64_t causal_radix_cacheblend_hash_tokens(
    std::span<const std::int32_t> tokens) noexcept {
    if (tokens.empty()) return 0ULL;
    const std::uint64_t h = detail::cacheblend_fnv_init_len(static_cast<std::uint64_t>(tokens.size()));
    return detail::cacheblend_fnv_finish(detail::cacheblend_fnv_feed(h, tokens));
}

inline std::uint64_t causal_radix_cacheblend_hash_tokens_secondary(
    std::span<const std::int32_t> tokens) noexcept {
    if (tokens.empty()) return 0ULL;
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(tokens.size()) * 0xBF58476D1CE4E5B9ULL);
    for (std::int32_t tok : tokens) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
        h *= 0x94D049BB133111EBULL;
    }
    h ^= h >> 30U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27U;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31U);
}

struct CausalRadixCacheBlendConfig {
    double hkvd_recompute_ratio = kCausalRadixCacheBlendDefaultHkvdRatio;
    std::size_t boundary_tokens_per_chunk = kCausalRadixCacheBlendDefaultBoundaryTokens;
    std::size_t default_chunk_size = kCausalRadixCacheBlendDefaultChunkSize;
    std::size_t max_prefix_entries = kCausalRadixCacheBlendDefaultMaxPrefixes;
    std::size_t max_rag_chunk_entries = kCausalRadixCacheBlendDefaultMaxRagChunks;
    bool allow_stage2_without_prefix = true;

    [[nodiscard]] CausalRadixCacheBlendConfig sanitized() const noexcept {
        CausalRadixCacheBlendConfig out = *this;
        out.hkvd_recompute_ratio = causal_radix_cacheblend_sanitize_ratio(hkvd_recompute_ratio);
        if (out.default_chunk_size == 0U) out.default_chunk_size = 1U;
        return out;
    }
};

enum class CausalRadixCacheBlendSpanKind : std::uint8_t {
    Stage1RadixPrefix = 0,
    Stage2RagCached = 1,
    Stage2FullPrefill = 2,
};

struct CausalRadixCacheBlendSegmentInput {
    std::span<const std::int32_t> tokens;
    std::uint64_t user_tag = 0ULL;
};

struct CausalRadixCacheBlendSpan {
    CausalRadixCacheBlendSpanKind kind = CausalRadixCacheBlendSpanKind::Stage2FullPrefill;
    std::size_t prompt_start = 0U;
    std::size_t token_count = 0U;
    std::size_t cached_start = 0U;
    std::int64_t rope_pos_delta = 0;
    std::size_t hkvd_recompute_tokens = 0U;
    std::size_t boundary_recompute_tokens = 0U;
    std::size_t total_recompute_tokens = 0U;
    std::uint64_t content_hash = 0ULL;
    std::uint64_t kv_handle = 0ULL;
    std::uint64_t chunk_id = 0ULL;
    std::uint64_t user_tag = 0ULL;
};

struct CausalRadixCacheBlendPlan {
    std::vector<CausalRadixCacheBlendSpan> spans;
    std::size_t total_tokens = 0U;
    std::size_t stage1_prefix_tokens = 0U;
    std::size_t stage2_cached_rag_tokens = 0U;
    std::size_t stage2_rag_hkvd_tokens = 0U;
    std::size_t stage2_rag_boundary_tokens = 0U;
    std::size_t stage2_rag_recompute_tokens = 0U;
    std::size_t stage2_rag_reused_tokens = 0U;
    std::size_t stage2_full_prefill_tokens = 0U;
    std::size_t effective_compute_tokens = 0U;
    std::size_t radix_only_compute_tokens = 0U;
    std::size_t cacheblend_only_compute_tokens = 0U;
    std::size_t stage2_hit_chunks = 0U;
    std::size_t stage2_miss_chunks = 0U;
    double ttft_speedup_vs_full = 1.0;
    double radix_only_ttft_speedup = 1.0;
    double cacheblend_only_ttft_speedup = 1.0;
    double speedup_vs_radix_only = 1.0;
    double speedup_vs_cacheblend_only = 1.0;
    bool all_prefix_hit = false;
    bool all_miss = false;
};

struct CausalRadixCacheBlendStats {
    std::size_t plans_built = 0U;
    std::size_t stage1_prefix_hits = 0U;
    std::size_t stage2_chunk_hits = 0U;
    std::size_t stage2_chunk_misses = 0U;
    std::size_t active_prefix_nodes = 0U;
    std::size_t active_rag_chunks = 0U;
    std::uint64_t cumulative_tokens_saved = 0ULL;
};

inline std::vector<std::size_t> causal_radix_cacheblend_select_hkvd_indices(
    std::span<const float> kv_l2_deviations,
    double hkvd_recompute_ratio = kCausalRadixCacheBlendDefaultHkvdRatio,
    std::size_t boundary_tokens = kCausalRadixCacheBlendDefaultBoundaryTokens) {
    const std::size_t n = kv_l2_deviations.size();
    if (n == 0U) return {};

    const double ratio = causal_radix_cacheblend_sanitize_ratio(hkvd_recompute_ratio);
    const std::size_t clamped_boundary = std::min(n, boundary_tokens);
    std::size_t hkvd_budget = 0U;
    if (ratio >= 1.0) {
        hkvd_budget = n;
    } else if (ratio > 0.0) {
        const double scaled = std::ceil(static_cast<double>(n) * ratio);
        hkvd_budget = (scaled >= static_cast<double>(n)) ? n : static_cast<std::size_t>(scaled);
    }

    const std::size_t front = (clamped_boundary / 2U) + (clamped_boundary & 1U);
    const std::size_t back = clamped_boundary - front;
    const std::size_t interior_end = n - back;

    std::vector<std::size_t> out;
    out.reserve(std::min(n, causal_radix_cacheblend_sat_add(clamped_boundary, hkvd_budget)));

    for (std::size_t i = 0U; i < front; ++i) out.push_back(i);

    if (hkvd_budget > 0U && front < interior_end) {
        const std::size_t interior_len = interior_end - front;
        const std::size_t take = std::min(hkvd_budget, interior_len);
        if (take == interior_len) {
            for (std::size_t i = front; i < interior_end; ++i) out.push_back(i);
        } else {
            struct ScoredIdx { std::size_t idx; float score; };
            std::vector<ScoredIdx> candidates;
            candidates.reserve(interior_len);
            for (std::size_t i = front; i < interior_end; ++i) {
                const float clean = sota_common::sanitize_finite_f32(kv_l2_deviations[i], 0.0f);
                candidates.push_back(ScoredIdx{i, clean > 0.0f ? clean : 0.0f});
            }
            auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
            };
            std::nth_element(candidates.begin(),
                             candidates.begin() + static_cast<std::ptrdiff_t>(take),
                             candidates.end(), cmp);
            const std::size_t mid_start = out.size();
            for (std::size_t k = 0U; k < take; ++k) out.push_back(candidates[k].idx);
            std::sort(out.begin() + static_cast<std::ptrdiff_t>(mid_start), out.end());
        }
    }

    for (std::size_t i = interior_end; i < n; ++i) out.push_back(i);
    return out;
}

class CausalRadixCacheBlendPlanner {
public:
    explicit CausalRadixCacheBlendPlanner(CausalRadixCacheBlendConfig config = {})
        : config_(config.sanitized()), prefix_root_(std::make_unique<RadixNode>()) {}

    [[nodiscard]] const CausalRadixCacheBlendConfig& config() const noexcept { return config_; }

    void set_config(CausalRadixCacheBlendConfig config) {
        config_ = config.sanitized();
        enforce_prefix_entry_cap();
        enforce_rag_lru_cap();
    }

    bool register_prefix(std::span<const std::int32_t> tokens, std::uint64_t kv_handle = 0ULL) {
        if (tokens.empty() || config_.max_prefix_entries == 0U) return false;
        if (!has_registered_prefix_exact(tokens)) {
            while (prefix_entry_count_ >= config_.max_prefix_entries && prefix_node_count_ > 0U) {
                if (!evict_oldest_prefix_leaf()) break;
            }
        }

        const std::uint64_t tick = ++clock_;
        RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;

        while (pos < tokens.size()) {
            const std::int32_t first_tok = tokens[pos];
            auto it = curr->find_child(first_tok);
            if (it == curr->children.end() || it->first != first_tok) {
                auto leaf = std::make_unique<RadixNode>();
                leaf->edge_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos), tokens.end());
                leaf->kv_handle = kv_handle;
                leaf->last_access_tick = tick;
                leaf->is_registered_end = true;
                curr->children.emplace(it, first_tok, std::move(leaf));
                ++prefix_node_count_;
                ++prefix_entry_count_;
                return true;
            }

            RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            const std::size_t limit = std::min(edge_len, tokens.size() - pos);
            std::size_t common = 0U;
            while (common < limit && child->edge_tokens[common] == tokens[pos + common]) ++common;

            if (common < edge_len) {
                auto split_node = std::make_unique<RadixNode>();
                split_node->edge_tokens.assign(
                    child->edge_tokens.begin(),
                    child->edge_tokens.begin() + static_cast<std::ptrdiff_t>(common));
                split_node->kv_handle = 0ULL;
                split_node->last_access_tick = tick;

                std::unique_ptr<RadixNode> old_child = std::move(it->second);
                old_child->edge_tokens.erase(
                    old_child->edge_tokens.begin(),
                    old_child->edge_tokens.begin() + static_cast<std::ptrdiff_t>(common));
                const std::int32_t old_next_tok = old_child->edge_tokens[0];
                split_node->insert_child(old_next_tok, std::move(old_child));

                RadixNode* split_raw = split_node.get();
                it->second = std::move(split_node);
                ++prefix_node_count_;

                pos += common;
                if (pos == tokens.size()) {
                    if (!split_raw->is_registered_end) {
                        split_raw->is_registered_end = true;
                        ++prefix_entry_count_;
                    }
                    split_raw->kv_handle = kv_handle;
                    split_raw->last_access_tick = tick;
                    return true;
                }

                auto new_leaf = std::make_unique<RadixNode>();
                new_leaf->edge_tokens.assign(
                    tokens.begin() + static_cast<std::ptrdiff_t>(pos), tokens.end());
                new_leaf->kv_handle = kv_handle;
                new_leaf->last_access_tick = tick;
                new_leaf->is_registered_end = true;
                const std::int32_t new_next_tok = new_leaf->edge_tokens[0];
                split_raw->insert_child(new_next_tok, std::move(new_leaf));
                ++prefix_node_count_;
                ++prefix_entry_count_;
                return true;
            }

            child->last_access_tick = tick;
            pos += common;
            curr = child;
        }

        if (!curr->is_registered_end) {
            curr->is_registered_end = true;
            ++prefix_entry_count_;
        }
        curr->kv_handle = kv_handle;
        curr->last_access_tick = tick;
        return true;
    }

    std::uint64_t register_rag_chunk(std::span<const std::int32_t> tokens,
                                     std::size_t cached_start_pos,
                                     std::uint64_t kv_handle = 0ULL,
                                     std::uint64_t chunk_id = 0ULL) {
        if (tokens.empty() || config_.max_rag_chunk_entries == 0U) return 0ULL;
        const std::uint64_t hash = causal_radix_cacheblend_hash_tokens(tokens);
        const std::uint64_t hash2 = causal_radix_cacheblend_hash_tokens_secondary(tokens);
        auto it = rag_index_.find(hash);
        if (it != rag_index_.end()) {
            it->second->secondary_hash = hash2;
            it->second->token_count = tokens.size();
            it->second->cached_start_pos = cached_start_pos;
            it->second->kv_handle = kv_handle;
            it->second->chunk_id = chunk_id;
            rag_lru_.splice(rag_lru_.begin(), rag_lru_, it->second);
            return hash;
        }

        rag_lru_.push_front(RagChunkEntry{hash, hash2, tokens.size(), cached_start_pos, kv_handle, chunk_id});
        rag_index_.emplace(hash, rag_lru_.begin());
        enforce_rag_lru_cap();
        return hash;
    }

    struct PrefixMatchResult {
        std::size_t matched_tokens = 0U;
        std::uint64_t kv_handle = 0ULL;
    };

    [[nodiscard]] PrefixMatchResult match_stage1_prefix(
        std::span<const std::int32_t> prompt_tokens) {
        PrefixMatchResult result;
        if (prompt_tokens.empty() || prefix_root_ == nullptr) return result;

        const std::uint64_t tick = ++clock_;
        RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;

        while (pos < prompt_tokens.size()) {
            auto it = curr->find_child(prompt_tokens[pos]);
            if (it == curr->children.end() || it->first != prompt_tokens[pos]) break;
            RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            const std::size_t limit = std::min(edge_len, prompt_tokens.size() - pos);

            std::size_t common = 0U;
            while (common < limit && child->edge_tokens[common] == prompt_tokens[pos + common]) ++common;

            if (common > 0U) {
                child->last_access_tick = tick;
                if (common == edge_len && child->is_registered_end) {
                    result.kv_handle = child->kv_handle;
                }
                pos += common;
            }
            if (common < edge_len) break;
            curr = child;
        }

        result.matched_tokens = pos;
        return result;
    }

    [[nodiscard]] CausalRadixCacheBlendPlan plan_segments(
        std::span<const CausalRadixCacheBlendSegmentInput> segments) {
        std::size_t total_len = 0U;
        for (const auto& seg : segments) {
            total_len = causal_radix_cacheblend_sat_add(total_len, seg.tokens.size());
        }
        if (total_len == 0U) {
            ++stats_.plans_built;
            return {};
        }

        const PrefixMatchResult prefix = match_stage1_prefix_segments(segments);
        CausalRadixCacheBlendPlan plan;
        plan.total_tokens = total_len;
        plan.stage1_prefix_tokens = prefix.matched_tokens;
        if (prefix.matched_tokens > 0U) {
            append_stage1_prefix_span_hashed(
                plan, hash_segments_prefix(segments, prefix.matched_tokens), prefix);
        }

        const bool run_stage2 =
            (prefix.matched_tokens > 0U) || config_.allow_stage2_without_prefix;
        std::size_t cursor = 0U;
        for (const auto& seg : segments) {
            const std::size_t seg_len = seg.tokens.size();
            if (seg_len == 0U) continue;
            const std::size_t seg_end = causal_radix_cacheblend_sat_add(cursor, seg_len);
            if (seg_end <= prefix.matched_tokens) {
                cursor = seg_end;
                continue;
            }
            const std::size_t local_offset =
                (cursor < prefix.matched_tokens) ? (prefix.matched_tokens - cursor) : 0U;
            append_stage2_chunk(plan, seg.tokens.subspan(local_offset),
                                cursor + local_offset, seg.user_tag, run_stage2);
            cursor = seg_end;
        }

        finalize_plan_metrics(plan);
        return plan;
    }

    [[nodiscard]] CausalRadixCacheBlendPlan plan_flat(
        std::span<const std::int32_t> prompt_tokens,
        std::size_t chunk_size_override = 0U) {
        if (prompt_tokens.empty()) {
            ++stats_.plans_built;
            return {};
        }

        const std::size_t chunk_size =
            (chunk_size_override > 0U) ? chunk_size_override : config_.default_chunk_size;
        const PrefixMatchResult prefix = match_stage1_prefix(prompt_tokens);

        CausalRadixCacheBlendPlan plan;
        plan.total_tokens = prompt_tokens.size();
        plan.stage1_prefix_tokens = prefix.matched_tokens;
        if (prefix.matched_tokens > 0U) {
            append_stage1_prefix_span_hashed(
                plan,
                causal_radix_cacheblend_hash_tokens(prompt_tokens.subspan(0U, prefix.matched_tokens)),
                prefix);
        }

        const bool run_stage2 =
            (prefix.matched_tokens > 0U) || config_.allow_stage2_without_prefix;
        std::size_t pos = prefix.matched_tokens;
        while (pos < prompt_tokens.size()) {
            const std::size_t len = std::min(chunk_size, prompt_tokens.size() - pos);
            append_stage2_chunk(plan, prompt_tokens.subspan(pos, len), pos, 0ULL, run_stage2);
            pos += len;
        }

        finalize_plan_metrics(plan);
        return plan;
    }

    void clear() {
        prefix_root_ = std::make_unique<RadixNode>();
        prefix_node_count_ = 0U;
        prefix_entry_count_ = 0U;
        rag_index_.clear();
        rag_lru_.clear();
    }

    [[nodiscard]] std::size_t prefix_node_count() const noexcept { return prefix_node_count_; }
    [[nodiscard]] std::size_t prefix_entry_count() const noexcept { return prefix_entry_count_; }
    [[nodiscard]] std::size_t rag_chunk_count() const noexcept { return rag_index_.size(); }

    [[nodiscard]] CausalRadixCacheBlendStats stats() const noexcept {
        CausalRadixCacheBlendStats s = stats_;
        s.active_prefix_nodes = prefix_node_count_;
        s.active_rag_chunks = rag_index_.size();
        return s;
    }

private:
    struct RadixNode {
        using ChildEntry = std::pair<std::int32_t, std::unique_ptr<RadixNode>>;
        std::vector<std::int32_t> edge_tokens;
        std::vector<ChildEntry> children;  // Sorted by first token for cache locality & determinism
        std::uint64_t kv_handle = 0ULL;
        std::uint64_t last_access_tick = 0ULL;
        bool is_registered_end = false;

        std::vector<ChildEntry>::iterator find_child(std::int32_t key) noexcept {
            return std::lower_bound(children.begin(), children.end(), key,
                                    [](const ChildEntry& e, std::int32_t k) noexcept { return e.first < k; });
        }
        std::vector<ChildEntry>::const_iterator find_child(std::int32_t key) const noexcept {
            return std::lower_bound(children.begin(), children.end(), key,
                                    [](const ChildEntry& e, std::int32_t k) noexcept { return e.first < k; });
        }
        void insert_child(std::int32_t key, std::unique_ptr<RadixNode> node) {
            auto it = find_child(key);
            if (it != children.end() && it->first == key) it->second = std::move(node);
            else children.emplace(it, key, std::move(node));
        }
    };

    struct RagChunkEntry {
        std::uint64_t content_hash = 0ULL;
        std::uint64_t secondary_hash = 0ULL;
        std::size_t token_count = 0U;
        std::size_t cached_start_pos = 0U;
        std::uint64_t kv_handle = 0ULL;
        std::uint64_t chunk_id = 0ULL;
    };

    [[nodiscard]] PrefixMatchResult match_stage1_prefix_segments(
        std::span<const CausalRadixCacheBlendSegmentInput> segments) {
        PrefixMatchResult result;
        if (prefix_root_ == nullptr) return result;

        std::size_t seg_idx = 0U;
        std::size_t seg_pos = 0U;
        auto advance_nonempty = [&]() noexcept -> bool {
            while (seg_idx < segments.size() && seg_pos >= segments[seg_idx].tokens.size()) {
                ++seg_idx;
                seg_pos = 0U;
            }
            return seg_idx < segments.size();
        };
        if (!advance_nonempty()) return result;

        const std::uint64_t tick = ++clock_;
        RadixNode* curr = prefix_root_.get();
        std::size_t matched = 0U;

        while (advance_nonempty()) {
            const std::int32_t first_tok = segments[seg_idx].tokens[seg_pos];
            auto it = curr->find_child(first_tok);
            if (it == curr->children.end() || it->first != first_tok) break;

            RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            std::size_t common = 0U;

            while (common < edge_len && advance_nonempty()) {
                const auto cur_span = segments[seg_idx].tokens;
                const std::size_t step = std::min(edge_len - common, cur_span.size() - seg_pos);
                std::size_t k = 0U;
                while (k < step && child->edge_tokens[common + k] == cur_span[seg_pos + k]) ++k;
                common += k;
                seg_pos += k;
                if (k < step) break;
            }

            if (common > 0U) {
                child->last_access_tick = tick;
                if (common == edge_len && child->is_registered_end) {
                    result.kv_handle = child->kv_handle;
                }
                matched += common;
            }
            if (common < edge_len) break;
            curr = child;
        }

        result.matched_tokens = matched;
        return result;
    }

    [[nodiscard]] static std::uint64_t hash_segments_prefix(
        std::span<const CausalRadixCacheBlendSegmentInput> segments,
        std::size_t count) noexcept {
        if (count == 0U) return 0ULL;
        std::uint64_t h = detail::cacheblend_fnv_init_len(static_cast<std::uint64_t>(count));
        std::size_t rem = count;
        for (const auto& seg : segments) {
            if (rem == 0U) break;
            if (seg.tokens.empty()) continue;
            const std::size_t take = std::min(rem, seg.tokens.size());
            h = detail::cacheblend_fnv_feed(h, seg.tokens.subspan(0U, take));
            rem -= take;
        }
        return detail::cacheblend_fnv_finish(h);
    }

    void compute_recompute_budget(std::size_t len,
                                  std::size_t& boundary,
                                  std::size_t& effective_hkvd,
                                  std::size_t& total_recompute) const noexcept {
        boundary = std::min(len, config_.boundary_tokens_per_chunk);
        std::size_t raw_hkvd = 0U;
        if (config_.hkvd_recompute_ratio >= 1.0) {
            raw_hkvd = len;
        } else if (config_.hkvd_recompute_ratio > 0.0) {
            const double scaled = std::ceil(static_cast<double>(len) * config_.hkvd_recompute_ratio);
            raw_hkvd = (scaled >= static_cast<double>(len)) ? len : static_cast<std::size_t>(scaled);
        }
        total_recompute = std::min(len, causal_radix_cacheblend_sat_add(raw_hkvd, boundary));
        effective_hkvd = (total_recompute >= boundary) ? (total_recompute - boundary) : 0U;
    }

    void append_stage1_prefix_span_hashed(CausalRadixCacheBlendPlan& plan,
                                          std::uint64_t prefix_hash,
                                          const PrefixMatchResult& prefix) {
        ++stats_.stage1_prefix_hits;
        CausalRadixCacheBlendSpan pspan;
        pspan.kind = CausalRadixCacheBlendSpanKind::Stage1RadixPrefix;
        pspan.token_count = prefix.matched_tokens;
        pspan.content_hash = prefix_hash;
        pspan.kv_handle = prefix.kv_handle;
        plan.spans.push_back(pspan);
    }

    void append_stage2_chunk(CausalRadixCacheBlendPlan& plan,
                             std::span<const std::int32_t> chunk_tokens,
                             std::size_t new_start_pos,
                             std::uint64_t user_tag,
                             bool allow_rag_lookup) {
        if (chunk_tokens.empty()) return;
        const std::size_t len = chunk_tokens.size();
        const std::uint64_t hash = causal_radix_cacheblend_hash_tokens(chunk_tokens);
        const std::uint64_t hash2 = causal_radix_cacheblend_hash_tokens_secondary(chunk_tokens);

        if (allow_rag_lookup) {
            auto it = rag_index_.find(hash);
            if (it != rag_index_.end() && it->second->token_count == len &&
                it->second->secondary_hash == hash2) {
                rag_lru_.splice(rag_lru_.begin(), rag_lru_, it->second);
                const RagChunkEntry& entry = *(it->second);

                std::size_t boundary = 0U, effective_hkvd = 0U, total_recompute = 0U;
                compute_recompute_budget(len, boundary, effective_hkvd, total_recompute);

                CausalRadixCacheBlendSpan span;
                span.kind = CausalRadixCacheBlendSpanKind::Stage2RagCached;
                span.prompt_start = new_start_pos;
                span.token_count = len;
                span.cached_start = entry.cached_start_pos;
                span.rope_pos_delta =
                    causal_radix_cacheblend_safe_pos_delta(new_start_pos, entry.cached_start_pos);
                span.hkvd_recompute_tokens = effective_hkvd;
                span.boundary_recompute_tokens = boundary;
                span.total_recompute_tokens = total_recompute;
                span.content_hash = hash;
                span.kv_handle = entry.kv_handle;
                span.chunk_id = entry.chunk_id;
                span.user_tag = user_tag;

                plan.spans.push_back(span);
                plan.stage2_cached_rag_tokens =
                    causal_radix_cacheblend_sat_add(plan.stage2_cached_rag_tokens, len);
                plan.stage2_rag_hkvd_tokens =
                    causal_radix_cacheblend_sat_add(plan.stage2_rag_hkvd_tokens, effective_hkvd);
                plan.stage2_rag_boundary_tokens =
                    causal_radix_cacheblend_sat_add(plan.stage2_rag_boundary_tokens, boundary);
                plan.stage2_rag_recompute_tokens =
                    causal_radix_cacheblend_sat_add(plan.stage2_rag_recompute_tokens, total_recompute);
                plan.stage2_rag_reused_tokens =
                    causal_radix_cacheblend_sat_add(plan.stage2_rag_reused_tokens, len - total_recompute);
                ++plan.stage2_hit_chunks;
                ++stats_.stage2_chunk_hits;
                return;
            }
        }

        CausalRadixCacheBlendSpan miss_span;
        miss_span.kind = CausalRadixCacheBlendSpanKind::Stage2FullPrefill;
        miss_span.prompt_start = new_start_pos;
        miss_span.token_count = len;
        miss_span.total_recompute_tokens = len;
        miss_span.content_hash = hash;
        miss_span.user_tag = user_tag;

        plan.spans.push_back(miss_span);
        plan.stage2_full_prefill_tokens =
            causal_radix_cacheblend_sat_add(plan.stage2_full_prefill_tokens, len);
        ++plan.stage2_miss_chunks;
        ++stats_.stage2_chunk_misses;
    }

    void finalize_plan_metrics(CausalRadixCacheBlendPlan& plan) noexcept {
        ++stats_.plans_built;
        if (plan.total_tokens == 0U) return;

        plan.effective_compute_tokens = causal_radix_cacheblend_sat_add(
            plan.stage2_rag_recompute_tokens, plan.stage2_full_prefill_tokens);
        plan.radix_only_compute_tokens =
            (plan.total_tokens >= plan.stage1_prefix_tokens)
                ? (plan.total_tokens - plan.stage1_prefix_tokens)
                : 0U;

        std::size_t prefix_as_cb = 0U;
        if (plan.stage1_prefix_tokens > 0U) {
            std::size_t p_bound = 0U, p_hkvd = 0U;
            compute_recompute_budget(plan.stage1_prefix_tokens, p_bound, p_hkvd, prefix_as_cb);
        }
        plan.cacheblend_only_compute_tokens =
            causal_radix_cacheblend_sat_add(prefix_as_cb, plan.effective_compute_tokens);

        plan.all_prefix_hit = (plan.stage1_prefix_tokens == plan.total_tokens) &&
                              (plan.effective_compute_tokens == 0U);
        plan.all_miss =
            (plan.stage1_prefix_tokens == 0U) && (plan.stage2_cached_rag_tokens == 0U);

        const double total_d = static_cast<double>(plan.total_tokens);
        const double eff_d =
            static_cast<double>(std::max<std::size_t>(1U, plan.effective_compute_tokens));
        const double radix_d =
            static_cast<double>(std::max<std::size_t>(1U, plan.radix_only_compute_tokens));
        const double cb_d =
            static_cast<double>(std::max<std::size_t>(1U, plan.cacheblend_only_compute_tokens));

        plan.ttft_speedup_vs_full = total_d / eff_d;
        plan.radix_only_ttft_speedup = total_d / radix_d;
        plan.cacheblend_only_ttft_speedup = total_d / cb_d;
        plan.speedup_vs_radix_only = radix_d / eff_d;
        plan.speedup_vs_cacheblend_only = cb_d / eff_d;

        if (plan.total_tokens > plan.effective_compute_tokens) {
            stats_.cumulative_tokens_saved = causal_radix_cacheblend_sat_add(
                stats_.cumulative_tokens_saved,
                static_cast<std::uint64_t>(plan.total_tokens - plan.effective_compute_tokens));
        }
    }

    void enforce_rag_lru_cap() {
        while (rag_lru_.size() > config_.max_rag_chunk_entries) {
            rag_index_.erase(rag_lru_.back().content_hash);
            rag_lru_.pop_back();
        }
    }

    [[nodiscard]] bool has_registered_prefix_exact(
        std::span<const std::int32_t> tokens) const noexcept {
        if (tokens.empty() || prefix_root_ == nullptr) return false;
        const RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;
        while (pos < tokens.size()) {
            auto it = curr->find_child(tokens[pos]);
            if (it == curr->children.end() || it->first != tokens[pos]) return false;
            const RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            if (tokens.size() - pos < edge_len) return false;
            for (std::size_t i = 0U; i < edge_len; ++i) {
                if (child->edge_tokens[i] != tokens[pos + i]) return false;
            }
            pos += edge_len;
            curr = child;
        }
        return curr->is_registered_end;
    }

    void find_oldest_leaf_dfs(RadixNode* node, RadixNode*& best_parent,
                              std::size_t& best_idx, std::uint64_t& oldest_tick) noexcept {
        for (std::size_t i = 0U; i < node->children.size(); ++i) {
            RadixNode* child = node->children[i].second.get();
            if (child->children.empty()) {
                if (best_parent == nullptr || child->last_access_tick < oldest_tick) {
                    oldest_tick = child->last_access_tick;
                    best_parent = node;
                    best_idx = i;
                }
            } else {
                find_oldest_leaf_dfs(child, best_parent, best_idx, oldest_tick);
            }
        }
    }

    void prune_and_compress_node(RadixNode* node) {
        for (auto it = node->children.begin(); it != node->children.end();) {
            RadixNode* child = it->second.get();
            prune_and_compress_node(child);
            if (!child->is_registered_end && child->children.empty()) {
                it = node->children.erase(it);
                if (prefix_node_count_ > 0U) --prefix_node_count_;
                continue;
            }
            if (!child->is_registered_end && child->children.size() == 1U) {
                std::unique_ptr<RadixNode> grand = std::move(child->children.front().second);
                grand->edge_tokens.insert(grand->edge_tokens.begin(),
                                          child->edge_tokens.begin(), child->edge_tokens.end());
                it->second = std::move(grand);
                if (prefix_node_count_ > 0U) --prefix_node_count_;
            }
            ++it;
        }
    }

    bool evict_oldest_prefix_leaf() {
        if (prefix_root_ == nullptr || prefix_root_->children.empty()) return false;
        RadixNode* best_parent = nullptr;
        std::size_t best_idx = 0U;
        std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
        find_oldest_leaf_dfs(prefix_root_.get(), best_parent, best_idx, oldest_tick);
        if (best_parent == nullptr || best_idx >= best_parent->children.size()) return false;
        auto it = best_parent->children.begin() + static_cast<std::ptrdiff_t>(best_idx);
        if (it->second->is_registered_end && prefix_entry_count_ > 0U) --prefix_entry_count_;
        best_parent->children.erase(it);
        if (prefix_node_count_ > 0U) --prefix_node_count_;
        prune_and_compress_node(prefix_root_.get());
        return true;
    }

    void enforce_prefix_entry_cap() {
        if (config_.max_prefix_entries == 0U) {
            if (prefix_root_ != nullptr) prefix_root_->children.clear();
            prefix_node_count_ = 0U;
            prefix_entry_count_ = 0U;
            return;
        }
        while (prefix_entry_count_ > config_.max_prefix_entries && prefix_node_count_ > 0U) {
            if (!evict_oldest_prefix_leaf()) break;
        }
    }

    CausalRadixCacheBlendConfig config_;
    std::unique_ptr<RadixNode> prefix_root_;
    std::size_t prefix_node_count_ = 0U;
    std::size_t prefix_entry_count_ = 0U;
    std::uint64_t clock_ = 0ULL;
    std::list<RagChunkEntry> rag_lru_;
    std::unordered_map<std::uint64_t, std::list<RagChunkEntry>::iterator> rag_index_;
    CausalRadixCacheBlendStats stats_;
};

}  // namespace strata::core
