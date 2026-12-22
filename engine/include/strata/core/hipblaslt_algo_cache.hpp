// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: MIT
//
// engine/include/strata/core/hipblaslt_algo_cache.hpp
// Quantization-agnostic & model-agnostic shape-keyed hipBLASLt heuristic algorithm
// and descriptor cache with bounded LRU eviction.
//
// Keyed by (M_bucket, N, K, dtype, transA, transB) so repeated prefill and batched
// GEMMs across any model architecture or weight quantization reuse cached hipBLASLt
// heuristic algorithms and descriptors without repeated hipblasLtMatmulAlgoGetHeuristic
// calls or unbounded descriptor growth.
//
// Guarded by dynamic std::getenv("STRATA_HIPBLASLT_ALGO_CACHE") (default OFF).
// Optional capacity override: STRATA_HIPBLASLT_ALGO_CACHE_CAP (default 256, [16, 4096]).
// Thread-safe (internal mutex) and stream-safe (eviction/erase/clear callbacks allow
// callers to synchronize active streams/events before destroying GPU descriptors).

#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr std::size_t kHipblasLtAlgoCacheDefaultCap = 256u;
inline constexpr std::size_t kHipblasLtAlgoCacheMinCap = 16u;
inline constexpr std::size_t kHipblasLtAlgoCacheMaxCap = 4096u;

enum class HipblasLtDtype : std::uint8_t {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

enum class HipblasLtTranspose : std::uint8_t {
    OpN = 0,
    OpT = 1,
};

struct HipblasLtShapeKey {
    std::int32_t m_bucket = 0;
    std::int32_t n = 0;
    std::int32_t k = 0;
    HipblasLtDtype dtype = HipblasLtDtype::FP16;
    HipblasLtTranspose trans_a = HipblasLtTranspose::OpT;
    HipblasLtTranspose trans_b = HipblasLtTranspose::OpN;

    constexpr bool operator==(const HipblasLtShapeKey& o) const noexcept {
        return m_bucket == o.m_bucket &&
               n == o.n &&
               k == o.k &&
               dtype == o.dtype &&
               trans_a == o.trans_a &&
               trans_b == o.trans_b;
    }
};

struct HipblasLtShapeKeyHash {
    std::size_t operator()(const HipblasLtShapeKey& k) const noexcept {
        auto mix = [](std::size_t h, std::size_t v) noexcept -> std::size_t {
            h ^= v + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) + (h << 6) + (h >> 2);
            return h;
        };
        std::size_t h = static_cast<std::size_t>(static_cast<std::uint32_t>(k.m_bucket));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.n)));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.k)));
        const std::size_t packed =
            (static_cast<std::size_t>(static_cast<std::uint8_t>(k.dtype)) << 4) |
            (static_cast<std::size_t>(static_cast<std::uint8_t>(k.trans_a)) << 2) |
            static_cast<std::size_t>(static_cast<std::uint8_t>(k.trans_b));
        return mix(h, packed);
    }
};

struct HipblasLtAlgoCacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::size_t entries = 0;
    std::size_t capacity = kHipblasLtAlgoCacheDefaultCap;
};

namespace detail_hipblaslt_algo_cache {

inline std::string_view trim_ascii(const char* raw) noexcept {
    if (raw == nullptr) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline bool eq_ascii_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

inline std::int32_t round_up_i32(std::int32_t v, std::int32_t step) noexcept {
    if (v <= 0 || step <= 1) return v;
    const std::int64_t rem = static_cast<std::int64_t>(v) % static_cast<std::int64_t>(step);
    if (rem == 0) return v;
    const std::int64_t rounded = static_cast<std::int64_t>(v) + (static_cast<std::int64_t>(step) - rem);
    if (rounded > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
        return std::numeric_limits<std::int32_t>::max();
    }
    return static_cast<std::int32_t>(rounded);
}

}  // namespace detail_hipblaslt_algo_cache

/// Dynamic runtime check for STRATA_HIPBLASLT_ALGO_CACHE (default OFF).
/// Never cached in a static bool so runtime env changes and tests take effect immediately.
inline bool hipblaslt_algo_cache_enabled() noexcept {
    const std::string_view sv =
        detail_hipblaslt_algo_cache::trim_ascii(std::getenv("STRATA_HIPBLASLT_ALGO_CACHE"));
    if (sv.empty()) return false;
    if (sv == "1" ||
        detail_hipblaslt_algo_cache::eq_ascii_ci(sv, "true") ||
        detail_hipblaslt_algo_cache::eq_ascii_ci(sv, "on") ||
        detail_hipblaslt_algo_cache::eq_ascii_ci(sv, "yes")) {
        return true;
    }
    return false;
}

/// Dynamic runtime capacity for the bounded LRU cache via STRATA_HIPBLASLT_ALGO_CACHE_CAP.
/// Clamped to [kHipblasLtAlgoCacheMinCap, kHipblasLtAlgoCacheMaxCap].
inline std::size_t hipblaslt_algo_cache_capacity() noexcept {
    const std::string_view sv =
        detail_hipblaslt_algo_cache::trim_ascii(std::getenv("STRATA_HIPBLASLT_ALGO_CACHE_CAP"));
    if (sv.empty() || sv.front() == '-') return kHipblasLtAlgoCacheDefaultCap;
    std::uint64_t parsed = 0;
    const char* const begin = sv.data();
    const char* const end = begin + sv.size();
    const auto res = std::from_chars(begin, end, parsed, 10);
    if (res.ec == std::errc::result_out_of_range) {
        if (res.ptr != end) return kHipblasLtAlgoCacheDefaultCap;
        return kHipblasLtAlgoCacheMaxCap;
    }
    if (res.ec != std::errc{} || res.ptr != end) return kHipblasLtAlgoCacheDefaultCap;
    if (parsed > static_cast<std::uint64_t>(kHipblasLtAlgoCacheMaxCap)) {
        return kHipblasLtAlgoCacheMaxCap;
    }
    return std::clamp<std::size_t>(
        static_cast<std::size_t>(parsed),
        kHipblasLtAlgoCacheMinCap,
        kHipblasLtAlgoCacheMaxCap);
}

/// Quantization-agnostic, model-agnostic M-dimension bucketing for GEMM prefill / batch shapes.
/// Exact powers of 2 >= 16 map to themselves; arbitrary prompt/batch lengths map to a small
/// bounded set of buckets to maximize heuristic algorithm & descriptor reuse.
inline std::int32_t hipblaslt_bucket_m(std::int32_t m) noexcept {
    if (m <= 0) return 0;
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    if (m <= 64) return 64;
    if (m <= 128) return 128;
    if (m <= 256) return detail_hipblaslt_algo_cache::round_up_i32(m, 32);
    if (m <= 1024) return detail_hipblaslt_algo_cache::round_up_i32(m, 64);
    if (m <= 4096) return detail_hipblaslt_algo_cache::round_up_i32(m, 128);
    return detail_hipblaslt_algo_cache::round_up_i32(m, 256);
}

inline HipblasLtShapeKey make_hipblaslt_shape_key(
    std::int32_t m,
    std::int32_t n,
    std::int32_t k,
    HipblasLtDtype dtype = HipblasLtDtype::FP16,
    HipblasLtTranspose trans_a = HipblasLtTranspose::OpT,
    HipblasLtTranspose trans_b = HipblasLtTranspose::OpN) noexcept {
    return HipblasLtShapeKey{hipblaslt_bucket_m(m), n, k, dtype, trans_a, trans_b};
}

/// One additional exact-M layout pair per bucket, owned by the enclosing LRU
/// plan. Never replace a live pair: it may still be in use by the stream.
/// Call clear() from the plan's synchronized eviction path.
template <class Layout>
class HipblasLtSecondaryLayouts {
public:
    template <class Create, class Launch, class Destroy>
    bool run(int m, bool capturing, Create create, Launch launch, Destroy destroy) {
        if (b_ && c_ && m == m_) return launch(b_, c_);

        Layout b = nullptr, c = nullptr;
        const bool created = create(b, c);
        const bool ok = created && b && c && launch(b, c);
        if (ok && !capturing && !b_ && !c_) {
            m_ = m;
            b_ = b;
            c_ = c;
        } else {
            // Keep the original transient path for capture and other M values.
            if (b) destroy(b);
            if (c) destroy(c);
        }
        return ok;
    }

    template <class Destroy>
    void clear(Destroy destroy) {
        if (b_) destroy(b_);
        if (c_) destroy(c_);
        b_ = c_ = nullptr;
    }

private:
    int m_ = 0;
    Layout b_ = nullptr;
    Layout c_ = nullptr;
};

/// Thread-safe, bounded LRU cache mapping HipblasLtShapeKey -> Payload.
/// Stream safety: callers supply an eviction callback (invoked after releasing or while
/// holding caller stream sync discipline) so GPU descriptors are never destroyed while
/// still referenced by an in-flight stream.
template <class Payload>
class HipblasLtAlgoCache {
public:
    explicit HipblasLtAlgoCache(std::size_t capacity = kHipblasLtAlgoCacheDefaultCap) noexcept
        : capacity_(std::clamp(capacity, kHipblasLtAlgoCacheMinCap, kHipblasLtAlgoCacheMaxCap)) {}

    HipblasLtAlgoCache(const HipblasLtAlgoCache&) = delete;
    HipblasLtAlgoCache& operator=(const HipblasLtAlgoCache&) = delete;

    /// Looks up `key`. On hit, promotes entry to MRU, invokes `fn(Payload&)` while holding
    /// the cache mutex (preventing concurrent eviction during descriptor use), and returns true.
    template <class Fn>
    bool with_hit(const HipblasLtShapeKey& key, Fn&& fn) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        fn(it->second->second);
        return true;
    }

    /// Convenience copy lookup for trivially/safely copyable payloads.
    std::optional<Payload> get_copy(const HipblasLtShapeKey& key) {
        std::optional<Payload> out;
        (void)with_hit(key, [&](const Payload& p) { out = p; });
        return out;
    }

    /// Inserts or replaces `key` as MRU. Any replaced payload or LRU-evicted payloads
    /// are passed to `on_evict(const HipblasLtShapeKey&, Payload&)` after removal.
    template <class EvictFn>
    void put(const HipblasLtShapeKey& key, Payload value, EvictFn&& on_evict) {
        std::list<Entry> evicted;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const auto it = index_.find(key);
            if (it != index_.end()) {
                evicted.emplace_back(it->second->first, std::move(it->second->second));
                it->second->second = std::move(value);
                lru_.splice(lru_.begin(), lru_, it->second);
            } else {
                lru_.emplace_front(key, std::move(value));
                try {
                    index_.emplace(key, lru_.begin());
                } catch (...) {
                    lru_.pop_front();
                    throw;
                }
            }
            evict_overflow_locked(evicted);
        }
        for (auto& e : evicted) {
            on_evict(e.first, e.second);
        }
    }

    /// Inserts or replaces `key` as MRU without an explicit eviction callback.
    void put(const HipblasLtShapeKey& key, Payload value) {
        put(key, std::move(value), [](const HipblasLtShapeKey&, Payload&) noexcept {});
    }

    /// Removes `key` if present and invokes `on_evict` on the removed payload.
    template <class EvictFn>
    bool erase(const HipblasLtShapeKey& key, EvictFn&& on_evict) {
        std::list<Entry> removed;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const auto it = index_.find(key);
            if (it == index_.end()) return false;
            removed.splice(removed.end(), lru_, it->second);
            index_.erase(it);
        }
        for (auto& e : removed) {
            on_evict(e.first, e.second);
        }
        return true;
    }

    /// Updates bounded capacity (clamped to [min, max]) and evicts excess LRU entries.
    template <class EvictFn>
    void set_capacity(std::size_t new_capacity, EvictFn&& on_evict) {
        std::list<Entry> evicted;
        {
            std::lock_guard<std::mutex> lock(mu_);
            capacity_ = std::clamp(new_capacity, kHipblasLtAlgoCacheMinCap, kHipblasLtAlgoCacheMaxCap);
            evict_overflow_locked(evicted);
        }
        for (auto& e : evicted) {
            on_evict(e.first, e.second);
        }
    }

    /// Clears all entries and invokes `on_evict` for each removed payload.
    template <class EvictFn>
    void clear(EvictFn&& on_evict) {
        std::list<Entry> removed;
        {
            std::lock_guard<std::mutex> lock(mu_);
            removed.splice(removed.end(), lru_);
            index_.clear();
        }
        for (auto& e : removed) {
            on_evict(e.first, e.second);
        }
    }

    HipblasLtAlgoCacheStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return HipblasLtAlgoCacheStats{hits_, misses_, evictions_, lru_.size(), capacity_};
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return lru_.size();
    }

    std::size_t capacity() const {
        std::lock_guard<std::mutex> lock(mu_);
        return capacity_;
    }

private:
    using Entry = std::pair<HipblasLtShapeKey, Payload>;
    using ListType = std::list<Entry>;
    using ListIt = typename ListType::iterator;

    void evict_overflow_locked(std::list<Entry>& out) {
        while (lru_.size() > capacity_) {
            auto last = std::prev(lru_.end());
            index_.erase(last->first);
            out.splice(out.end(), lru_, last);
            ++evictions_;
        }
    }

    mutable std::mutex mu_;
    std::size_t capacity_ = kHipblasLtAlgoCacheDefaultCap;
    ListType lru_;
    std::unordered_map<HipblasLtShapeKey, ListIt, HipblasLtShapeKeyHash> index_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t evictions_ = 0;
};


// Wave s11p76: gfx1101 Navi 32 WGM / Stream-K dispatch hint for HipblasLtShapeKey.
struct HipblasLtWave5Hint {
    uint32_t wgm = ::strata::gfx1101::ext_wave5::kDefaultWGMNavi32;
    ::strata::gfx1101::ext_wave5::ReductionMode reduction_mode =
        ::strata::gfx1101::ext_wave5::ReductionMode::Tree;
    size_t streamk_grid = 0u;
    size_t streamk_workspace_bytes = 0u;
};

[[nodiscard]] inline HipblasLtWave5Hint compute_hipblaslt_wave5_hint(
    const HipblasLtShapeKey& key,
    uint32_t mt0 = 128u,
    uint32_t mt1 = 128u,
    uint32_t depth_u = 32u,
    size_t workspace_cap_bytes = ::strata::gfx1101::ext_wave5::kStreamKMaxWsBytes) noexcept {
    namespace w5 = ::strata::gfx1101::ext_wave5;
    HipblasLtWave5Hint hint{};
    const uint32_t m = (key.m_bucket > 0) ? static_cast<uint32_t>(key.m_bucket) : 1u;
    const uint32_t n = (key.n > 0) ? static_cast<uint32_t>(key.n) : 1u;
    const uint32_t k = (key.k > 0) ? static_cast<uint32_t>(key.k) : 1u;
    const uint32_t safe_mt0 = (mt0 > 0u) ? mt0 : 128u;
    const uint32_t safe_mt1 = (mt1 > 0u) ? mt1 : 128u;
    const uint32_t safe_du = (depth_u > 0u) ? depth_u : 32u;
    const size_t tiles_m = w5::ceil_div_sz(m, safe_mt0);
    const size_t tiles_n = w5::ceil_div_sz(n, safe_mt1);
    const size_t num_tiles = tiles_m * tiles_n;
    const size_t iters_per_tile = w5::ceil_div_sz(k, safe_du);
    const uint32_t out_elem_bytes = (key.dtype == HipblasLtDtype::FP32) ? 4u : 2u;

    hint.wgm = w5::select_wgm_navi32(tiles_m, tiles_n);
    hint.reduction_mode = w5::select_streamk_reduction_60cu(num_tiles, iters_per_tile);
    hint.streamk_grid = w5::select_streamk_grid_60cu(
        m, n, k, 1u, safe_mt0, safe_mt1, safe_du, 2u, workspace_cap_bytes);
    hint.streamk_workspace_bytes = w5::streamk_workspace_bytes(
        safe_mt0, safe_mt1, hint.streamk_grid, hint.reduction_mode, out_elem_bytes);
    return hint;
}

}  // namespace strata::core
