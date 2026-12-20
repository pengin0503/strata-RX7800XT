// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// CacheBlend (EuroSys 2025 / LMCache) Non-Contiguous RAG KV Reuse & Selective HKVD Recompute Fuser.
// Dynamic env toggle: STRATA_CACHEBLEND_RAG (default OFF, never cached); 0-SSD PASS.
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr double kCacheBlendDefaultRecomputeRatio = 0.15;
inline constexpr size_t kCacheBlendDefaultMaxEntries     = 1024U;

inline bool cacheblend_rag_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_CACHEBLEND_RAG");
}

inline constexpr uint64_t cacheblend_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_cacheblend_tokens(std::span<const int32_t> tokens) noexcept {
    if (tokens.empty()) return 0ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = 14695981039346656037ULL;
    const uint64_t len = static_cast<uint64_t>(tokens.size());
    for (int shift = 0; shift < 64; shift += 8) {
        h = (h ^ ((len >> shift) & 0xffULL)) * kFnvPrime;
    }
    for (const int32_t tok : tokens) {
        const uint32_t u = static_cast<uint32_t>(tok);
        for (int shift = 0; shift < 32; shift += 8) {
            h = (h ^ ((u >> shift) & 0xffU)) * kFnvPrime;
        }
    }
    const uint64_t mixed = cacheblend_splitmix64(h);
    return mixed == 0ULL ? 1ULL : mixed;
}

inline uint64_t hash_cacheblend_tokens(const int32_t* data, size_t count) noexcept {
    return (!data || count == 0U) ? 0ULL : hash_cacheblend_tokens(std::span<const int32_t>(data, count));
}

struct CacheBlendChunkMeta {
    uint64_t content_hash     = 0ULL;
    uint64_t kv_block_handle  = 0ULL;
    uint32_t token_count      = 0U;
    uint32_t cached_start_pos = 0U;
    uint32_t num_layers       = 0U;
    uint32_t num_kv_heads     = 0U;
    uint32_t head_dim         = 0U;
    uint64_t kv_bytes         = 0ULL;
    uint64_t last_access_tick = 0ULL;
    uint64_t hit_count        = 0ULL;
};

struct CacheBlendRagChunk {
    uint32_t chunk_id               = 0U;
    std::vector<int32_t> tokens     = {};
    bool allow_cache_reuse          = true;
    uint32_t boundary_prefix_tokens = 1U;
    uint32_t boundary_suffix_tokens = 1U;
};

struct CacheBlendPlannedChunk {
    uint32_t chunk_index      = 0U;
    uint32_t chunk_id         = 0U;
    uint64_t content_hash     = 0ULL;
    bool cached               = false;
    uint64_t kv_block_handle  = 0ULL;
    uint32_t token_count      = 0U;
    uint32_t cached_start_pos = 0U;
    uint32_t new_start_pos    = 0U;
    int64_t rope_pos_delta    = 0LL;
    bool needs_rope_shift     = false;
    uint32_t first_token_pos  = 0U;
    uint32_t last_token_pos   = 0U;
};

struct CacheBlendFusionPlan {
    bool valid                                   = true;
    uint32_t base_start_pos                      = 0U;
    uint32_t total_tokens                        = 0U;
    uint32_t cached_tokens                       = 0U;
    uint32_t uncached_tokens                     = 0U;
    uint32_t cached_chunk_count                  = 0U;
    uint32_t uncached_chunk_count                = 0U;
    double cache_hit_token_ratio                 = 0.0;
    std::vector<CacheBlendPlannedChunk> chunks   = {};
    std::vector<uint32_t> boundary_token_indices = {};
    std::vector<uint32_t> uncached_token_indices = {};
};

class CacheBlendChunkStore {
public:
    explicit CacheBlendChunkStore(size_t max_entries = kCacheBlendDefaultMaxEntries,
                                  uint64_t max_kv_bytes = 0ULL) noexcept
        : max_entries_(max_entries), max_kv_bytes_(max_kv_bytes) {}

    bool put(std::span<const int32_t> tokens, CacheBlendChunkMeta meta) {
        if (tokens.empty() || max_entries_ == 0U ||
            tokens.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        const uint32_t tok_count = static_cast<uint32_t>(tokens.size());
        if (meta.token_count != 0U && meta.token_count != tok_count) return false;
        const uint64_t h = hash_cacheblend_tokens(tokens);
        meta.content_hash = h;
        meta.token_count  = tok_count;
        return put_by_hash(h, meta);
    }

    bool put_by_hash(uint64_t content_hash, CacheBlendChunkMeta meta) {
        if (content_hash == 0ULL || meta.token_count == 0U || max_entries_ == 0U) return false;
        if (max_kv_bytes_ > 0ULL && meta.kv_bytes > max_kv_bytes_) return false;
        meta.content_hash = content_hash;

        auto it = entries_.find(content_hash);
        if (it != entries_.end()) {
            const uint64_t remaining_bytes = total_kv_bytes_ - it->second.meta.kv_bytes;
            uint64_t next_bytes = 0ULL;
            if (max_kv_bytes_ == 0ULL && !sota_common::checked_add_u64(remaining_bytes, meta.kv_bytes, next_bytes)) {
                return false;
            }
            meta.last_access_tick = ++tick_;
            total_kv_bytes_ = remaining_bytes;
            it->second.meta = meta;
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
            if (max_kv_bytes_ > 0ULL) {
                const uint64_t allowed_other = max_kv_bytes_ - meta.kv_bytes;
                while (lru_order_.size() > 1U && total_kv_bytes_ > allowed_other) evict_back_one();
            }
            total_kv_bytes_ += meta.kv_bytes;
            evict_if_needed();
            return true;
        }

        if (max_kv_bytes_ > 0ULL) {
            const uint64_t allowed_other = max_kv_bytes_ - meta.kv_bytes;
            while (!lru_order_.empty() && (entries_.size() >= max_entries_ || total_kv_bytes_ > allowed_other)) {
                evict_back_one();
            }
        } else {
            uint64_t projected = total_kv_bytes_;
            auto rev = lru_order_.rbegin();
            size_t count = entries_.size();
            while (count >= max_entries_ && rev != lru_order_.rend()) {
                auto it = entries_.find(*rev);
                if (it != entries_.end()) projected -= it->second.meta.kv_bytes;
                --count;
                ++rev;
            }
            uint64_t next_bytes = 0ULL;
            if (!sota_common::checked_add_u64(projected, meta.kv_bytes, next_bytes)) return false;
            while (!lru_order_.empty() && entries_.size() >= max_entries_) evict_back_one();
        }

        meta.last_access_tick = ++tick_;
        lru_order_.push_front(content_hash);
        entries_.emplace(content_hash, Entry{meta, lru_order_.begin()});
        total_kv_bytes_ += meta.kv_bytes;
        return true;
    }

    std::optional<CacheBlendChunkMeta> lookup(std::span<const int32_t> tokens) {
        if (tokens.empty()) { ++miss_count_; return std::nullopt; }
        auto it = entries_.find(hash_cacheblend_tokens(tokens));
        if (it == entries_.end() || static_cast<size_t>(it->second.meta.token_count) != tokens.size()) {
            ++miss_count_;
            return std::nullopt;
        }
        return touch_hit_(it);
    }

    std::optional<CacheBlendChunkMeta> lookup_by_hash(uint64_t content_hash) {
        if (content_hash == 0ULL) { ++miss_count_; return std::nullopt; }
        auto it = entries_.find(content_hash);
        if (it == entries_.end()) { ++miss_count_; return std::nullopt; }
        return touch_hit_(it);
    }

    bool contains(uint64_t content_hash) const noexcept {
        return content_hash != 0ULL && entries_.find(content_hash) != entries_.end();
    }

    bool erase(uint64_t content_hash) {
        auto it = entries_.find(content_hash);
        if (it == entries_.end()) return false;
        total_kv_bytes_ -= it->second.meta.kv_bytes;
        lru_order_.erase(it->second.lru_it);
        entries_.erase(it);
        return true;
    }

    void clear() noexcept {
        entries_.clear();
        lru_order_.clear();
        total_kv_bytes_ = 0ULL;
    }

    size_t size() const noexcept { return entries_.size(); }
    size_t capacity() const noexcept { return max_entries_; }
    uint64_t max_kv_bytes() const noexcept { return max_kv_bytes_; }
    uint64_t total_kv_bytes() const noexcept { return total_kv_bytes_; }
    uint64_t eviction_count() const noexcept { return eviction_count_; }
    uint64_t hit_count() const noexcept { return hit_count_; }
    uint64_t miss_count() const noexcept { return miss_count_; }

    CacheBlendFusionPlan plan_rag_fusion(std::span<const CacheBlendRagChunk> chunks,
                                         uint32_t base_start_pos = 0U) {
        CacheBlendFusionPlan plan{};
        plan.base_start_pos = base_start_pos;
        plan.chunks.reserve(chunks.size());

        uint64_t cursor_abs = static_cast<uint64_t>(base_start_pos);
        uint64_t cursor_rel = 0ULL;
        constexpr uint64_t kMaxU32 = static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)());

        for (size_t i = 0; i < chunks.size(); ++i) {
            const CacheBlendRagChunk& chunk = chunks[i];
            CacheBlendPlannedChunk planned{};
            planned.chunk_index = static_cast<uint32_t>(i);
            planned.chunk_id    = chunk.chunk_id;

            if (chunk.tokens.empty()) {
                planned.new_start_pos = planned.first_token_pos = planned.last_token_pos =
                    static_cast<uint32_t>(std::min<uint64_t>(cursor_abs, kMaxU32));
                plan.chunks.push_back(planned);
                continue;
            }

            if (chunk.tokens.size() > static_cast<size_t>(kMaxU32) ||
                cursor_abs + chunk.tokens.size() > kMaxU32 ||
                cursor_rel + chunk.tokens.size() > kMaxU32) {
                plan.valid = false;
                return plan;
            }

            const uint32_t tok_count = static_cast<uint32_t>(chunk.tokens.size());
            planned.content_hash     = hash_cacheblend_tokens(chunk.tokens);
            planned.token_count      = tok_count;
            planned.new_start_pos    = static_cast<uint32_t>(cursor_abs);
            planned.first_token_pos  = planned.new_start_pos;
            planned.last_token_pos   = planned.new_start_pos + tok_count - 1U;

            const auto hit = chunk.allow_cache_reuse ? lookup(chunk.tokens) : std::nullopt;
            if (hit.has_value()) {
                planned.cached           = true;
                planned.kv_block_handle  = hit->kv_block_handle;
                planned.cached_start_pos = hit->cached_start_pos;
                planned.rope_pos_delta   = static_cast<int64_t>(planned.new_start_pos) -
                                           static_cast<int64_t>(planned.cached_start_pos);
                planned.needs_rope_shift = (planned.rope_pos_delta != 0LL);
                plan.cached_tokens += tok_count;
                ++plan.cached_chunk_count;
            } else {
                plan.uncached_tokens += tok_count;
                ++plan.uncached_chunk_count;
                for (uint32_t k = 0; k < tok_count; ++k) {
                    plan.uncached_token_indices.push_back(static_cast<uint32_t>(cursor_rel) + k);
                }
            }

            const uint32_t prefix_n = std::min(chunk.boundary_prefix_tokens, tok_count);
            for (uint32_t k = 0; k < prefix_n; ++k) {
                plan.boundary_token_indices.push_back(static_cast<uint32_t>(cursor_rel) + k);
            }
            const uint32_t suffix_n = std::min(chunk.boundary_suffix_tokens, tok_count);
            for (uint32_t k = 0; k < suffix_n; ++k) {
                plan.boundary_token_indices.push_back(static_cast<uint32_t>(cursor_rel) + (tok_count - suffix_n) + k);
            }

            cursor_abs += tok_count;
            cursor_rel += tok_count;
            plan.chunks.push_back(planned);
        }

        plan.total_tokens = static_cast<uint32_t>(cursor_rel);
        if (plan.total_tokens > 0U) {
            plan.cache_hit_token_ratio = static_cast<double>(plan.cached_tokens) / static_cast<double>(plan.total_tokens);
        }

        std::sort(plan.boundary_token_indices.begin(), plan.boundary_token_indices.end());
        plan.boundary_token_indices.erase(
            std::unique(plan.boundary_token_indices.begin(), plan.boundary_token_indices.end()),
            plan.boundary_token_indices.end());
        return plan;
    }

private:
    struct Entry {
        CacheBlendChunkMeta meta;
        std::list<uint64_t>::iterator lru_it;
    };

    CacheBlendChunkMeta touch_hit_(std::unordered_map<uint64_t, Entry>::iterator it) {
        it->second.meta.last_access_tick = ++tick_;
        ++it->second.meta.hit_count;
        ++hit_count_;
        lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
        return it->second.meta;
    }

    void evict_back_one() {
        const uint64_t victim_hash = lru_order_.back();
        lru_order_.pop_back();
        auto it = entries_.find(victim_hash);
        if (it != entries_.end()) {
            total_kv_bytes_ -= it->second.meta.kv_bytes;
            entries_.erase(it);
            ++eviction_count_;
        }
    }

    void evict_if_needed() {
        while (!lru_order_.empty() &&
               (entries_.size() > max_entries_ ||
                (max_kv_bytes_ > 0ULL && total_kv_bytes_ > max_kv_bytes_))) {
            evict_back_one();
        }
    }

    size_t max_entries_      = kCacheBlendDefaultMaxEntries;
    uint64_t max_kv_bytes_   = 0ULL;
    uint64_t total_kv_bytes_ = 0ULL;
    uint64_t tick_           = 0ULL;
    uint64_t eviction_count_ = 0ULL;
    uint64_t hit_count_      = 0ULL;
    uint64_t miss_count_     = 0ULL;

    std::list<uint64_t> lru_order_;
    std::unordered_map<uint64_t, Entry> entries_;
};

inline CacheBlendFusionPlan plan_rag_fusion(
    CacheBlendChunkStore& store,
    std::span<const CacheBlendRagChunk> chunks,
    uint32_t base_start_pos = 0U) {
    return store.plan_rag_fusion(chunks, base_start_pos);
}

struct CacheBlendHkvdSelection {
    bool valid                                = false;
    uint32_t total_tokens                     = 0U;
    uint32_t topk_budget                      = 0U;
    uint32_t non_finite_count                 = 0U;
    double applied_recompute_ratio            = 0.0;
    double effective_recompute_ratio          = 0.0;
    double hkvd_threshold                     = 0.0;
    std::vector<uint32_t> selected_indices    = {};
    std::vector<uint32_t> reused_indices      = {};
    std::vector<uint8_t> is_selected          = {};
    std::vector<double> l2_deviations         = {};
    std::vector<uint32_t> non_finite_indices  = {};
};

namespace detail {

inline double sanitize_cacheblend_ratio(double recompute_ratio) noexcept {
    if (!std::isfinite(recompute_ratio)) return kCacheBlendDefaultRecomputeRatio;
    return std::clamp(recompute_ratio, 0.0, 1.0);
}

inline void compute_token_l2_dev(const float* c_ptr, const float* r_ptr, size_t dim,
                                 double& out_l2, uint8_t& out_nf) noexcept {
    double sq_sum = 0.0;
    bool has_nf = false;
    for (size_t d = 0; d < dim; ++d) {
        if (!std::isfinite(c_ptr[d]) || !std::isfinite(r_ptr[d])) {
            has_nf = true;
            continue;
        }
        const double diff = static_cast<double>(r_ptr[d]) - static_cast<double>(c_ptr[d]);
        sq_sum += diff * diff;
    }
    out_nf = has_nf ? 1U : 0U;
    const double l2 = std::sqrt(sq_sum);
    out_l2 = std::isfinite(l2) ? l2 : (std::numeric_limits<double>::max)();
}

inline CacheBlendHkvdSelection finalize_hkvd_selection(
    uint32_t num_tokens, std::vector<double> l2_deviations, std::vector<uint8_t> non_finite_flags,
    double recompute_ratio, bool always_include_chunk_boundaries,
    std::span<const uint32_t> chunk_boundary_indices,
    std::span<const uint32_t> uncached_token_indices) {
    CacheBlendHkvdSelection out{};
    out.valid                   = true;
    out.total_tokens            = num_tokens;
    out.applied_recompute_ratio = sanitize_cacheblend_ratio(recompute_ratio);
    out.l2_deviations           = std::move(l2_deviations);
    out.is_selected.assign(num_tokens, 0U);
    if (num_tokens == 0U) return out;

    struct ScoredToken { uint32_t idx; double dev; };
    std::vector<ScoredToken> scored;
    scored.reserve(num_tokens);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        if (non_finite_flags[t] != 0U) {
            ++out.non_finite_count;
            out.non_finite_indices.push_back(t);
        }
        scored.push_back(ScoredToken{t, out.l2_deviations[t]});
    }

    size_t top_k = 0U;
    if (out.applied_recompute_ratio > 0.0) {
        top_k = std::min<size_t>(
            num_tokens,
            std::max<size_t>(1U, static_cast<size_t>(std::ceil(out.applied_recompute_ratio * static_cast<double>(num_tokens)))));
    }
    out.topk_budget = static_cast<uint32_t>(top_k);

    auto cmp = [](const ScoredToken& a, const ScoredToken& b) noexcept {
        return (a.dev != b.dev) ? (a.dev > b.dev) : (a.idx < b.idx);
    };
    if (top_k > 0U) {
        if (top_k < scored.size()) {
            std::nth_element(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(top_k), scored.end(), cmp);
            std::sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(top_k), cmp);
        } else {
            std::sort(scored.begin(), scored.end(), cmp);
        }
        out.hkvd_threshold = scored[top_k - 1U].dev;
        for (size_t i = 0; i < top_k; ++i) out.is_selected[scored[i].idx] = 1U;
    }

    for (uint32_t idx : out.non_finite_indices) out.is_selected[idx] = 1U;
    if (always_include_chunk_boundaries) {
        for (uint32_t idx : chunk_boundary_indices) {
            if (idx < num_tokens) out.is_selected[idx] = 1U;
        }
    }
    for (uint32_t idx : uncached_token_indices) {
        if (idx < num_tokens) out.is_selected[idx] = 1U;
    }

    out.selected_indices.reserve(num_tokens);
    out.reused_indices.reserve(num_tokens);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        if (out.is_selected[t] != 0U) out.selected_indices.push_back(t);
        else out.reused_indices.push_back(t);
    }
    out.effective_recompute_ratio = static_cast<double>(out.selected_indices.size()) / static_cast<double>(num_tokens);
    return out;
}

}  // namespace detail

inline CacheBlendHkvdSelection select_hkvd_tokens(
    std::span<const float> cached_kv_l1, std::span<const float> recomputed_kv_l1,
    uint32_t kv_dim, double recompute_ratio = kCacheBlendDefaultRecomputeRatio,
    bool always_include_chunk_boundaries = true,
    std::span<const uint32_t> chunk_boundary_indices = {},
    std::span<const uint32_t> uncached_token_indices = {}) {
    CacheBlendHkvdSelection invalid{};
    if (kv_dim == 0U || cached_kv_l1.empty() || cached_kv_l1.size() != recomputed_kv_l1.size() ||
        (cached_kv_l1.size() % static_cast<size_t>(kv_dim)) != 0U) {
        return invalid;
    }
    const size_t num_tokens_sz = cached_kv_l1.size() / static_cast<size_t>(kv_dim);
    if (num_tokens_sz > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) return invalid;
    const uint32_t num_tokens = static_cast<uint32_t>(num_tokens_sz);

    std::vector<double> l2_devs(num_tokens, 0.0);
    std::vector<uint8_t> nf_flags(num_tokens, 0U);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
        detail::compute_token_l2_dev(&cached_kv_l1[base], &recomputed_kv_l1[base], kv_dim, l2_devs[t], nf_flags[t]);
    }
    return detail::finalize_hkvd_selection(
        num_tokens, std::move(l2_devs), std::move(nf_flags), recompute_ratio,
        always_include_chunk_boundaries, chunk_boundary_indices, uncached_token_indices);
}

inline CacheBlendHkvdSelection select_hkvd_tokens(
    const std::vector<std::vector<float>>& cached_kv_l1,
    const std::vector<std::vector<float>>& recomputed_kv_l1,
    double recompute_ratio = kCacheBlendDefaultRecomputeRatio,
    bool always_include_chunk_boundaries = true,
    std::span<const uint32_t> chunk_boundary_indices = {},
    std::span<const uint32_t> uncached_token_indices = {}) {
    CacheBlendHkvdSelection invalid{};
    if (cached_kv_l1.empty() || cached_kv_l1.size() != recomputed_kv_l1.size() ||
        cached_kv_l1.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
        return invalid;
    }
    const uint32_t num_tokens = static_cast<uint32_t>(cached_kv_l1.size());
    std::vector<double> l2_devs(num_tokens, 0.0);
    std::vector<uint8_t> nf_flags(num_tokens, 0U);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        if (cached_kv_l1[t].empty() || cached_kv_l1[t].size() != recomputed_kv_l1[t].size()) return invalid;
        detail::compute_token_l2_dev(cached_kv_l1[t].data(), recomputed_kv_l1[t].data(), cached_kv_l1[t].size(),
                                     l2_devs[t], nf_flags[t]);
    }
    return detail::finalize_hkvd_selection(
        num_tokens, std::move(l2_devs), std::move(nf_flags), recompute_ratio,
        always_include_chunk_boundaries, chunk_boundary_indices, uncached_token_indices);
}

inline bool apply_rope_pos_delta_inplace(std::span<float> key_head,
                                         int64_t rope_pos_delta,
                                         double rope_theta = 10000.0) noexcept {
    if (key_head.empty() || (key_head.size() % 2U) != 0U || !std::isfinite(rope_theta) || rope_theta <= 0.0) {
        return false;
    }
    for (float v : key_head) {
        if (!std::isfinite(v)) return false;
    }
    if (rope_pos_delta == 0LL) return true;

    const size_t half = key_head.size() / 2U;
    const double inv_dim = 2.0 / static_cast<double>(key_head.size());
    const double delta_d = static_cast<double>(rope_pos_delta);
    const double end_freq = std::pow(rope_theta, -static_cast<double>(half - 1U) * inv_dim);
    if (!std::isfinite(end_freq) || !std::isfinite(delta_d * end_freq)) return false;

    constexpr float kSafeRotateMag = (std::numeric_limits<float>::max)() * 0.707f;
    for (size_t i = 0; i < half; ++i) {
        const float x0 = key_head[i], x1 = key_head[i + half];
        if (std::fabs(x0) > kSafeRotateMag || std::fabs(x1) > kSafeRotateMag) {
            const double angle = delta_d * std::pow(rope_theta, -static_cast<double>(i) * inv_dim);
            const double c = std::cos(angle), s = std::sin(angle);
            const float y0 = static_cast<float>(static_cast<double>(x0) * c - static_cast<double>(x1) * s);
            const float y1 = static_cast<float>(static_cast<double>(x0) * s + static_cast<double>(x1) * c);
            if (!std::isfinite(y0) || !std::isfinite(y1)) return false;
        }
    }
    for (size_t i = 0; i < half; ++i) {
        const float x0 = key_head[i], x1 = key_head[i + half];
        const double angle = delta_d * std::pow(rope_theta, -static_cast<double>(i) * inv_dim);
        const double c = std::cos(angle), s = std::sin(angle);
        key_head[i]        = static_cast<float>(static_cast<double>(x0) * c - static_cast<double>(x1) * s);
        key_head[i + half] = static_cast<float>(static_cast<double>(x0) * s + static_cast<double>(x1) * c);
    }
    return true;
}

struct CacheBlendTtftEstimate {
    bool valid                    = false;
    uint64_t full_prefill_units   = 0ULL;
    uint64_t cacheblend_units     = 0ULL;
    double compute_savings_ratio  = 0.0;
    double prefill_speedup_factor = 1.0;
};

inline CacheBlendTtftEstimate estimate_cacheblend_ttft_savings(
    uint32_t num_layers, uint32_t total_tokens, uint32_t selected_recompute_tokens) noexcept {
    CacheBlendTtftEstimate est{};
    if (num_layers == 0U || total_tokens == 0U) return est;
    const uint64_t L = num_layers;
    const uint64_t N = total_tokens;
    const uint64_t M = std::min(selected_recompute_tokens, total_tokens);
    est.valid                  = true;
    est.full_prefill_units     = L * N;
    est.cacheblend_units       = N + (L - 1ULL) * M;
    const double full_d        = static_cast<double>(est.full_prefill_units);
    const double cb_d          = static_cast<double>(est.cacheblend_units);
    est.compute_savings_ratio  = 1.0 - (cb_d / full_d);
    est.prefill_speedup_factor = full_d / cb_d;
    return est;
}

}  // namespace strata::core
