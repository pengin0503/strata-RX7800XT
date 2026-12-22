#pragma once

#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <string_view>
#include <unordered_map>
#include <utility>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

// Exact legacy lexicographic order, including the final doorbell bit before
// the length tie-break. A graph captures the slot identities, not just S.
// Stage checks the window before capture; an invalid deferred lookup must
// only miss, never truncate to an existing key. {} is the "keep none"
// sentinel used by single-window eviction and is never captured.
class BatchGraphKey {
public:
    BatchGraphKey() = default;
    BatchGraphKey(const int* rows, int n, int hbase, bool ar_off) {
        if (!rows || n <= 0 || n > strata::kernels::kWindowMaxT) return;
        values_[0] = hbase;
        std::copy_n(rows, n, values_ + 1);
        values_[n + 1] = ar_off ? 1 : 0;
        size_ = n + 2;
    }

    bool operator==(const BatchGraphKey& rhs) const {
        return size_ == rhs.size_ && std::equal(values_, values_ + size_, rhs.values_);
    }
    bool operator<(const BatchGraphKey& rhs) const {
        return std::lexicographical_compare(values_, values_ + size_, rhs.values_, rhs.values_ + rhs.size_);
    }

private:
    int size_ = 0;
    int values_[strata::kernels::kWindowMaxT + 2] = {};
};

// ---------------------------------------------------------------------------
// Roadmap #18: Shape-Specific Multi-Shape HIP/CUDA Graph Key & Bounded LRU
//
// Keyed by (n_tok, kv_bucket, residency_gen, spec_mode, active_lora_hash)
// plus optional layer_family / flags / ptr_signature so transitions between
// n_tok=1 decode and n_tok=2..4 MTP spec verify do not thrash or recapture
// graphs on gfx1101 (RX 7800 XT, 15360 MiB display-active cap) or sm_86.
// ---------------------------------------------------------------------------

inline constexpr const char* kShapeGraphCacheEnvVar = "STRATA_HIP_GRAPH_SHAPE_CACHE";
inline constexpr const char* kShapeGraphMaxShapesEnvVar = "STRATA_HIP_GRAPH_MAX_SHAPES";
inline constexpr std::size_t kShapeGraphDefaultMaxShapes = 16u;
inline constexpr std::size_t kShapeGraphHardMaxShapes = 64u;
// RX 7800 XT dGPU display-active VRAM cap (15360 MiB) and safe graph-exec metadata cap (64 MiB).
inline constexpr std::uint64_t kShapeGraphDisplayVramCapBytes = 15360ULL << 20;
inline constexpr std::uint64_t kShapeGraphDefaultMetaBudgetBytes = 64ULL << 20;

enum class GraphSpecMode : std::uint8_t {
    Decode       = 0u,  // n_tok == 1 autoregressive decode
    MtpVerify    = 1u,  // n_tok in 2..4 MTP speculative verification
    SpecVerify   = 2u,  // general speculative verification
    PrefillChunk = 3u   // chunked prefill
};

namespace shape_graph_detail {

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return true;
}

inline std::string_view trim_env(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return {};
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline bool is_false_token(std::string_view sv) noexcept {
    return sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off") || ascii_iequals(sv, "no");
}

inline bool is_true_token(std::string_view sv) noexcept {
    return sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on") || ascii_iequals(sv, "yes");
}

inline const char* read_env(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return nullptr;
#else
    if (name == nullptr || name[0] == '\0') return nullptr;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v;
#endif
}

inline std::uint64_t hash_mix64(std::uint64_t h, std::uint64_t v) noexcept {
    v += 0x9e3779b97f4a7c15ULL;
    v = (v ^ (v >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27u)) * 0x94d049bb133111ebULL;
    v ^= (v >> 31u);
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
    return h;
}

}  // namespace shape_graph_detail

// Dynamic std::getenv toggle for shape-specific HIP graph caching.
// Never static-const cached, never presence-only: 0/false/off/no disables cleanly.
// Default: enabled=false unless explicitly set to 1/true/on/yes (or default_on=true when caller opts in).
inline bool shape_graph_cache_enabled(bool default_on = false) noexcept {
    const std::string_view sv = shape_graph_detail::trim_env(
        shape_graph_detail::read_env(kShapeGraphCacheEnvVar));
    if (sv.empty()) return default_on;
    if (shape_graph_detail::is_false_token(sv)) return false;
    if (shape_graph_detail::is_true_token(sv)) return true;
    return default_on;
}

// Dynamic std::getenv check for explicit disable on STRATA_HIP_GRAPH.
inline bool hip_graph_explicitly_disabled() noexcept {
    const std::string_view sv = shape_graph_detail::trim_env(
        shape_graph_detail::read_env("STRATA_HIP_GRAPH"));
    return !sv.empty() && shape_graph_detail::is_false_token(sv);
}

// Dynamic std::getenv cap for maximum cached shape-specific graphs.
// Returns 0 when explicitly disabled via 0/false/off/no; otherwise clamps to [1, kShapeGraphHardMaxShapes].
inline std::size_t shape_graph_max_shapes(std::size_t default_max = kShapeGraphDefaultMaxShapes) noexcept {
    const std::size_t clamped_default =
        std::min<std::size_t>(std::max<std::size_t>(default_max, 1u), kShapeGraphHardMaxShapes);
    const std::string_view sv = shape_graph_detail::trim_env(
        shape_graph_detail::read_env(kShapeGraphMaxShapesEnvVar));
    if (sv.empty()) return clamped_default;
    if (shape_graph_detail::is_false_token(sv)) return 0u;

    std::uint64_t parsed = 0u;
    for (char c : sv) {
        if (c < '0' || c > '9') return clamped_default;
        const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
        if (parsed > (std::numeric_limits<std::uint64_t>::max() - digit) / 10u) {
            return kShapeGraphHardMaxShapes;
        }
        parsed = parsed * 10u + digit;
    }
    if (parsed == 0u) return 0u;
    if (parsed > kShapeGraphHardMaxShapes) return kShapeGraphHardMaxShapes;
    return static_cast<std::size_t>(parsed);
}

// Quantize KV sequence length into power-of-2 buckets (minimum 64, 0 stays 0).
inline std::uint32_t shape_graph_kv_bucket(std::uint32_t kv_len) noexcept {
    if (kv_len == 0u) return 0u;
    if (kv_len <= 64u) return 64u;
    if (kv_len >= (1u << 30u)) return 1u << 30u;
    std::uint32_t b = 64u;
    while (b < kv_len && b < (1u << 30u)) {
        b <<= 1u;
    }
    return b;
}

// Compute a 64-bit pointer fingerprint for KV/residency/staging device buffers
// so any KV-grow reallocation or buffer move triggers safe graph invalidation.
inline std::uint64_t shape_graph_ptr_signature(
    const void* p0,
    const void* p1 = nullptr,
    const void* p2 = nullptr,
    const void* p3 = nullptr,
    const void* p4 = nullptr) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    h = shape_graph_detail::hash_mix64(h, reinterpret_cast<std::uintptr_t>(p0));
    h = shape_graph_detail::hash_mix64(h, reinterpret_cast<std::uintptr_t>(p1));
    h = shape_graph_detail::hash_mix64(h, reinterpret_cast<std::uintptr_t>(p2));
    h = shape_graph_detail::hash_mix64(h, reinterpret_cast<std::uintptr_t>(p3));
    h = shape_graph_detail::hash_mix64(h, reinterpret_cast<std::uintptr_t>(p4));
    return h;
}

struct ShapeGraphKey {
    std::int32_t n_tok = 0;
    std::uint32_t kv_bucket = 0u;
    std::uint64_t residency_gen = 0u;
    std::uint8_t spec_mode = 0u;
    std::uint8_t layer_family = 0u;
    std::uint16_t flags = 0u;
    std::uint32_t reserved_pad = 0u;
    std::uint64_t active_lora_hash = 0u;
    std::uint64_t ptr_signature = 0u;

    bool operator==(const ShapeGraphKey& rhs) const noexcept {
        return n_tok == rhs.n_tok &&
               kv_bucket == rhs.kv_bucket &&
               residency_gen == rhs.residency_gen &&
               spec_mode == rhs.spec_mode &&
               layer_family == rhs.layer_family &&
               flags == rhs.flags &&
               active_lora_hash == rhs.active_lora_hash &&
               ptr_signature == rhs.ptr_signature;
    }

    bool operator!=(const ShapeGraphKey& rhs) const noexcept {
        return !(*this == rhs);
    }

    bool operator<(const ShapeGraphKey& rhs) const noexcept {
        if (n_tok != rhs.n_tok) return n_tok < rhs.n_tok;
        if (kv_bucket != rhs.kv_bucket) return kv_bucket < rhs.kv_bucket;
        if (residency_gen != rhs.residency_gen) return residency_gen < rhs.residency_gen;
        if (spec_mode != rhs.spec_mode) return spec_mode < rhs.spec_mode;
        if (layer_family != rhs.layer_family) return layer_family < rhs.layer_family;
        if (flags != rhs.flags) return flags < rhs.flags;
        if (active_lora_hash != rhs.active_lora_hash) return active_lora_hash < rhs.active_lora_hash;
        return ptr_signature < rhs.ptr_signature;
    }
};

struct ShapeGraphKeyHash {
    std::size_t operator()(const ShapeGraphKey& k) const noexcept {
        std::uint64_t h = 0x517cc1b727220a95ULL;
        h = shape_graph_detail::hash_mix64(
            h, (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.n_tok)) << 32u) | k.kv_bucket);
        h = shape_graph_detail::hash_mix64(h, k.residency_gen);
        const std::uint64_t packed =
            (static_cast<std::uint64_t>(k.spec_mode) << 24u) |
            (static_cast<std::uint64_t>(k.layer_family) << 16u) |
            static_cast<std::uint64_t>(k.flags);
        h = shape_graph_detail::hash_mix64(h, packed);
        h = shape_graph_detail::hash_mix64(h, k.active_lora_hash);
        h = shape_graph_detail::hash_mix64(h, k.ptr_signature);
        return static_cast<std::size_t>(h);
    }
};

struct ShapeGraphCacheStats {
    std::size_t size = 0u;
    std::size_t max_shapes = 0u;
    std::uint64_t hits = 0u;
    std::uint64_t misses = 0u;
    std::uint64_t inserts = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t invalidations = 0u;
    std::uint64_t fallbacks = 0u;
    std::uint64_t current_vram_bytes = 0u;
    std::uint64_t peak_vram_bytes = 0u;
    std::uint64_t vram_budget_bytes = 0u;
    std::uint64_t vram_cap_bytes = 0u;
};

// Bounded multi-shape LRU cache with safe invalidation (residency_gen,
// kv_grow, pointer changes, LoRA changes) and 15360 MiB VRAM-cap safety.
template <typename Handle, typename DestroyFn>
class ShapeGraphLruCache {
public:
    explicit ShapeGraphLruCache(
        DestroyFn destroy_fn,
        std::size_t default_max_shapes = kShapeGraphDefaultMaxShapes,
        std::uint64_t vram_budget_bytes = kShapeGraphDefaultMetaBudgetBytes,
        std::uint64_t vram_cap_bytes = kShapeGraphDisplayVramCapBytes)
        : destroy_(std::move(destroy_fn)),
          default_max_shapes_(default_max_shapes),
          vram_budget_bytes_(vram_budget_bytes),
          vram_cap_bytes_(vram_cap_bytes) {}

    ~ShapeGraphLruCache() { invalidate_all(); }

    ShapeGraphLruCache(const ShapeGraphLruCache&) = delete;
    ShapeGraphLruCache& operator=(const ShapeGraphLruCache&) = delete;

    std::size_t effective_max_shapes() const noexcept {
        return shape_graph_max_shapes(default_max_shapes_);
    }

    std::size_t trim_to_limits() noexcept {
        return trim_to_count(hip_graph_explicitly_disabled() ? 0u : effective_max_shapes());
    }

private:
    std::size_t trim_to_count(std::size_t max_shapes) noexcept {
        std::size_t evicted = 0u;
        while (!lru_.empty() &&
               (lru_.size() > max_shapes || current_vram_bytes_ > vram_budget_bytes_)) {
            auto victim = std::prev(lru_.end());
            erase_iter(victim, true);
            ++evicted;
        }
        return evicted;
    }

public:
    Handle* find(const ShapeGraphKey& key) {
        const std::size_t max_shapes = hip_graph_explicitly_disabled() ? 0u : effective_max_shapes();
        if (max_shapes == 0u) {
            trim_to_count(0u);
            ++stats_.misses;
            return nullptr;
        }
        trim_to_count(max_shapes);
        const auto it = index_.find(key);
        if (it == index_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.hits;
        return &it->second->handle;
    }

    bool contains(const ShapeGraphKey& key) const noexcept {
        return index_.find(key) != index_.end();
    }

    // Insert or replace a captured graph handle. Returns false when caching is
    // disabled (max_shapes == 0) or the entry violates the graph metadata budget
    // or the 15360 MiB live VRAM cap, destroying `handle` cleanly so the caller
    // can fall back to eager execution without leaking.
    bool insert(
        const ShapeGraphKey& key,
        Handle handle,
        std::uint64_t est_vram_bytes = 256ULL * 1024ULL,
        std::uint64_t live_vram_used_bytes = 0u) {
        const std::size_t max_shapes = hip_graph_explicitly_disabled() ? 0u : effective_max_shapes();
        if (max_shapes == 0u || est_vram_bytes > vram_budget_bytes_ || est_vram_bytes > vram_cap_bytes_) {
            destroy_(handle);
            ++stats_.fallbacks;
            return false;
        }
        // Live usage includes evictable graphs, but may be unavailable (0)
        // or stale. Always count at least the bytes we know we hold. Separate
        // out the non-evictable part once, before replacing any existing entry.
        const std::uint64_t non_graph_vram = live_vram_used_bytes > current_vram_bytes_
            ? live_vram_used_bytes - current_vram_bytes_ : 0u;
        if (non_graph_vram > vram_cap_bytes_ - est_vram_bytes) {
            destroy_(handle);
            ++stats_.fallbacks;
            return false;
        }

        const std::uint64_t keep_bytes =
            std::min(vram_budget_bytes_, vram_cap_bytes_ - non_graph_vram) - est_vram_bytes;
        const auto existing = index_.find(key);
        if (existing != index_.end()) erase_iter(existing->second, false);
        while (!lru_.empty() && (lru_.size() >= max_shapes || current_vram_bytes_ > keep_bytes))
            erase_iter(std::prev(lru_.end()), true);

        Entry entry{key, std::move(handle), est_vram_bytes};
        try {
            lru_.push_front(std::move(entry));
        } catch (...) {
            destroy_(entry.handle);
            throw;
        }
        try {
            index_.emplace(key, lru_.begin());
        } catch (...) {
            destroy_(lru_.front().handle);
            lru_.pop_front();
            throw;
        }
        current_vram_bytes_ += est_vram_bytes;
        if (current_vram_bytes_ > peak_vram_bytes_) {
            peak_vram_bytes_ = current_vram_bytes_;
        }
        ++stats_.inserts;
        return true;
    }

    void invalidate_all() noexcept {
        const std::size_t count = lru_.size();
        for (auto& e : lru_) {
            destroy_(e.handle);
        }
        lru_.clear();
        index_.clear();
        current_vram_bytes_ = 0u;
        stats_.invalidations += count;
    }

    std::size_t invalidate_residency_gen(std::uint64_t current_residency_gen) noexcept {
        return invalidate_if([current_residency_gen](const ShapeGraphKey& k) noexcept {
            return k.residency_gen != current_residency_gen;
        });
    }

    std::size_t invalidate_kv_grow(std::uint32_t min_valid_kv_bucket) noexcept {
        return invalidate_if([min_valid_kv_bucket](const ShapeGraphKey& k) noexcept {
            return k.kv_bucket < min_valid_kv_bucket;
        });
    }

    std::size_t invalidate_kv_grow_or_ptr(std::uint32_t min_valid_kv_bucket,
                                          std::uint64_t current_ptr_signature) noexcept {
        return invalidate_if([min_valid_kv_bucket, current_ptr_signature](const ShapeGraphKey& k) noexcept {
            return k.kv_bucket < min_valid_kv_bucket || k.ptr_signature != current_ptr_signature;
        });
    }

    std::size_t invalidate_ptr_signature(std::uint64_t current_ptr_signature) noexcept {
        return invalidate_if([current_ptr_signature](const ShapeGraphKey& k) noexcept {
            return k.ptr_signature != current_ptr_signature;
        });
    }

    std::size_t invalidate_lora(std::uint64_t current_lora_hash) noexcept {
        return invalidate_if([current_lora_hash](const ShapeGraphKey& k) noexcept {
            return k.active_lora_hash != current_lora_hash;
        });
    }

    std::size_t size() const noexcept { return lru_.size(); }

    ShapeGraphCacheStats stats() const noexcept {
        ShapeGraphCacheStats s = stats_;
        s.size = lru_.size();
        s.max_shapes = effective_max_shapes();
        s.current_vram_bytes = current_vram_bytes_;
        s.peak_vram_bytes = peak_vram_bytes_;
        s.vram_budget_bytes = vram_budget_bytes_;
        s.vram_cap_bytes = vram_cap_bytes_;
        return s;
    }

private:
    struct Entry {
        ShapeGraphKey key;
        Handle handle;
        std::uint64_t vram_bytes = 0u;
    };

    void erase_iter(typename std::list<Entry>::iterator it, bool is_eviction) noexcept {
        if (current_vram_bytes_ >= it->vram_bytes) {
            current_vram_bytes_ -= it->vram_bytes;
        } else {
            current_vram_bytes_ = 0u;
        }
        destroy_(it->handle);
        index_.erase(it->key);
        lru_.erase(it);
        if (is_eviction) {
            ++stats_.evictions;
        } else {
            ++stats_.invalidations;
        }
    }

    template <typename Pred>
    std::size_t invalidate_if(Pred&& pred) noexcept {
        std::size_t removed = 0u;
        for (auto it = lru_.begin(); it != lru_.end();) {
            if (pred(it->key)) {
                auto next = std::next(it);
                erase_iter(it, false);
                it = next;
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    DestroyFn destroy_;
    std::size_t default_max_shapes_ = kShapeGraphDefaultMaxShapes;
    std::uint64_t vram_budget_bytes_ = kShapeGraphDefaultMetaBudgetBytes;
    std::uint64_t vram_cap_bytes_ = kShapeGraphDisplayVramCapBytes;
    std::list<Entry> lru_{};
    std::unordered_map<ShapeGraphKey, typename std::list<Entry>::iterator, ShapeGraphKeyHash> index_{};
    std::uint64_t current_vram_bytes_ = 0u;
    std::uint64_t peak_vram_bytes_ = 0u;
    ShapeGraphCacheStats stats_{};
};


// Wave s11p76: 16 GiB capture bucket generator & graph-node cache key helpers.
[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::CaptureBucketList
shape_graph_wave5_capture_buckets(
    std::uint32_t max_num_seqs,
    bool tight_16gb_vram = true,
    std::uint32_t spec_align = 1u) noexcept {
    return ::strata::gfx1101::ext_wave5::compute_capture_buckets(
        max_num_seqs, tight_16gb_vram, spec_align);
}

[[nodiscard]] constexpr std::uint32_t shape_graph_wave5_batch_bucket(
    std::uint32_t actual_batch,
    std::uint32_t max_num_seqs = 16u,
    bool tight_16gb_vram = true,
    std::uint32_t spec_align = 1u) noexcept {
    const auto list = ::strata::gfx1101::ext_wave5::compute_capture_buckets(
        max_num_seqs, tight_16gb_vram, spec_align);
    const std::uint32_t want = (actual_batch == 0u) ? 1u : actual_batch;
    for (std::size_t i = 0u; i < list.count; ++i) {
        if (list.values[i] >= want) {
            return list.values[i];
        }
    }
    return (list.count > 0u) ? list.values[list.count - 1u] : want;
}

[[nodiscard]] constexpr bool shape_graph_is_skippable_node_kind(
    ::strata::gfx1101::ext_wave5::GraphNodeKind kind) noexcept {
    return ::strata::gfx1101::ext_wave5::is_skippable_graph_node_kind(kind);
}

[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::GraphNodeCacheKey
make_shape_graph_node_cache_key(uintptr_t raw_handle, std::uint64_t capture_id) noexcept {
    return ::strata::gfx1101::ext_wave5::GraphNodeCacheKey{raw_handle, capture_id};
}

struct ShapeGraphNodeCacheKeyHash {
    std::size_t operator()(
        const ::strata::gfx1101::ext_wave5::GraphNodeCacheKey& k) const noexcept {
        std::uint64_t h = shape_graph_detail::hash_mix64(
            0xcbf29ce484222325ULL, static_cast<std::uint64_t>(k.raw_handle));
        return static_cast<std::size_t>(
            shape_graph_detail::hash_mix64(h, k.capture_id));
    }
};

}  // namespace strata::core
