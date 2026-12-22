// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include "strata/platform/host_helpers.hpp"
#include <cstdlib>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace strata::mix {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Wave s11p68: reuse canonical FNV-1a constants from strata/platform/host_helpers.hpp.
inline constexpr uint64_t kFnv1aOffsetBasis64 = ::strata::platform::kFnv1a64OffsetBasis;
inline constexpr uint64_t kFnv1aPrime64 = ::strata::platform::kFnv1a64Prime;
inline constexpr size_t kDefaultImagePrefixCacheEntries = 64;
inline constexpr uint64_t kDefaultCpuVisionMaxWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB host RAM

// ---------------------------------------------------------------------------
// FNV-1a 64-bit content hashing (header-only, constexpr)
// ---------------------------------------------------------------------------

constexpr uint64_t fnv1a_64_update(uint64_t hash, std::span<const uint8_t> data) noexcept {
    for (uint8_t byte : data) {
        hash ^= static_cast<uint64_t>(byte);
        hash *= kFnv1aPrime64;
    }
    return hash;
}

constexpr uint64_t fnv1a_64(std::span<const uint8_t> data) noexcept {
    return fnv1a_64_update(kFnv1aOffsetBasis64, data);
}

constexpr uint64_t fnv1a_64(std::string_view text) noexcept {
    uint64_t hash = kFnv1aOffsetBasis64;
    for (unsigned char ch : text) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= kFnv1aPrime64;
    }
    return hash;
}

// ---------------------------------------------------------------------------
// Strata 0.2.36 #10386: Image Prefix Reuse Cache (0 B VRAM)
//
// Maps FNV-1a 64-bit content hashes of encoded image prefixes (e.g. repeated
// agent screenshots) to cached KV token-span offsets so follow-up turns reuse
// cached image prefixes instead of re-encoding from position 0.
// Bounded by LRU entry capacity; strictly 0 B VRAM overhead.
// ---------------------------------------------------------------------------

enum class ImagePrefixInsertStatus : uint8_t {
    Inserted = 0,
    Replaced = 1,
    RejectedDisabled = 2,
    RejectedEmpty = 3,
};

struct ImagePrefixSpan {
    uint64_t kv_start_pos = 0;
    uint64_t token_count = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    constexpr uint64_t kv_end_pos() const noexcept {
        return kv_start_pos <= (std::numeric_limits<uint64_t>::max() - token_count)
                   ? kv_start_pos + token_count
                   : std::numeric_limits<uint64_t>::max();
    }
};

struct ImagePrefixCacheStats {
    size_t max_entries = 0;
    size_t entry_count = 0;
    uint64_t vram_bytes = 0;  // Always 0 B: host metadata only.
    uint64_t inserts = 0;
    uint64_t replacements = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t rejected_disabled = 0;
    uint64_t rejected_empty = 0;
};

class ImagePrefixReuseCache {
public:
    explicit ImagePrefixReuseCache(size_t max_entries = kDefaultImagePrefixCacheEntries) noexcept
        : max_entries_(max_entries) {}

    static constexpr uint64_t vram_bytes() noexcept { return 0ULL; }

    static constexpr uint64_t hash_prefix(std::span<const uint8_t> encoded_prefix) noexcept {
        return fnv1a_64(encoded_prefix);
    }

    static constexpr uint64_t hash_prefix(std::string_view encoded_prefix) noexcept {
        return fnv1a_64(encoded_prefix);
    }

    bool enabled() const noexcept { return max_entries_ > 0; }
    size_t max_entries() const noexcept { return max_entries_; }
    size_t entry_count() const noexcept { return index_.size(); }

    ImagePrefixInsertStatus put(uint64_t content_hash,
                                uint64_t kv_start_pos,
                                uint64_t token_count,
                                uint32_t width = 0,
                                uint32_t height = 0) {
        if (!enabled()) {
            ++stats_.rejected_disabled;
            return ImagePrefixInsertStatus::RejectedDisabled;
        }
        if (token_count == 0ULL) {
            ++stats_.rejected_empty;
            return ImagePrefixInsertStatus::RejectedEmpty;
        }

        const auto existing_it = index_.find(content_hash);
        if (existing_it != index_.end()) {
            existing_it->second->span = ImagePrefixSpan{kv_start_pos, token_count, width, height};
            lru_.splice(lru_.begin(), lru_, existing_it->second);
            ++stats_.replacements;
            return ImagePrefixInsertStatus::Replaced;
        }

        while (index_.size() >= max_entries_ && !lru_.empty()) {
            evict_oldest();
        }

        Entry entry;
        entry.content_hash = content_hash;
        entry.span = ImagePrefixSpan{kv_start_pos, token_count, width, height};
        lru_.push_front(entry);
        index_[content_hash] = lru_.begin();
        ++stats_.inserts;
        return ImagePrefixInsertStatus::Inserted;
    }

    ImagePrefixInsertStatus put_bytes(std::span<const uint8_t> encoded_prefix,
                                      uint64_t kv_start_pos,
                                      uint64_t token_count,
                                      uint32_t width = 0,
                                      uint32_t height = 0) {
        if (!enabled()) {
            ++stats_.rejected_disabled;
            return ImagePrefixInsertStatus::RejectedDisabled;
        }
        if (encoded_prefix.empty() || token_count == 0ULL) {
            ++stats_.rejected_empty;
            return ImagePrefixInsertStatus::RejectedEmpty;
        }
        return put(hash_prefix(encoded_prefix), kv_start_pos, token_count, width, height);
    }

    std::optional<ImagePrefixSpan> lookup(uint64_t content_hash) noexcept {
        if (!enabled()) {
            ++stats_.misses;
            return std::nullopt;
        }
        const auto it = index_.find(content_hash);
        if (it == index_.end()) {
            ++stats_.misses;
            return std::nullopt;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.hits;
        return it->second->span;
    }

    std::optional<ImagePrefixSpan> lookup_bytes(std::span<const uint8_t> encoded_prefix) noexcept {
        if (!enabled() || encoded_prefix.empty()) {
            ++stats_.misses;
            return std::nullopt;
        }
        return lookup(hash_prefix(encoded_prefix));
    }

    std::optional<ImagePrefixSpan> peek(uint64_t content_hash) const noexcept {
        if (!enabled()) return std::nullopt;
        const auto it = index_.find(content_hash);
        if (it == index_.end()) return std::nullopt;
        return it->second->span;
    }

    bool erase(uint64_t content_hash) noexcept {
        const auto it = index_.find(content_hash);
        if (it == index_.end()) return false;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

    void clear() noexcept {
        lru_.clear();
        index_.clear();
    }

    ImagePrefixCacheStats stats() const noexcept {
        ImagePrefixCacheStats s = stats_;
        s.max_entries = max_entries_;
        s.entry_count = index_.size();
        s.vram_bytes = 0ULL;
        return s;
    }

private:
    struct Entry {
        uint64_t content_hash = 0;
        ImagePrefixSpan span{};
    };

    void evict_oldest() noexcept {
        const uint64_t victim_hash = lru_.back().content_hash;
        index_.erase(victim_hash);
        lru_.pop_back();
        ++stats_.evictions;
    }

    size_t max_entries_ = kDefaultImagePrefixCacheEntries;
    std::list<Entry> lru_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> index_;
    ImagePrefixCacheStats stats_{};
};

// ---------------------------------------------------------------------------
// Strata 0.2.36 #10351 / #10352: Bounded CPU Vision Helpers
//
// Safe thread-count resolution (honoring NCXV_THREADS / STRATA_VISION_THREADS)
// and overflow-safe attention workspace capping for CPU vision execution
// alongside a 16 GiB RX 7800 XT (gfx1101) LLM runtime.
// ---------------------------------------------------------------------------

// Resolve CPU vision thread count:
//   - Always returns at least 1 and at most max(1, hw_cores).
//   - When env_ncxv_threads > 0, honors it clamped to [1, max(1, hw_cores)].
//   - When env_ncxv_threads <= 0 (unset/auto), leaves headroom by choosing
//     max(1, hw_cores / 2).
constexpr uint32_t resolve_cpu_vision_threads(uint32_t hw_cores, int env_ncxv_threads) noexcept {
    const uint32_t max_cores = hw_cores == 0U ? 1U : hw_cores;
    if (env_ncxv_threads > 0) {
        const uint32_t requested = static_cast<uint32_t>(env_ncxv_threads);
        return requested < max_cores ? requested : max_cores;
    }
    const uint32_t default_threads = max_cores / 2U;
    return default_threads == 0U ? 1U : default_threads;
}

inline int parse_positive_env_int(const char* name) noexcept {
    if (!name) return 0;
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw || parsed <= 0L) return 0;
    if (parsed > static_cast<long>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return static_cast<int>(parsed);
}

// Convenience wrapper that reads NCXV_THREADS first, falling back to
// STRATA_VISION_THREADS, then passes the result to resolve_cpu_vision_threads.
inline uint32_t resolve_cpu_vision_threads_from_env(uint32_t hw_cores) noexcept {
    int env_threads = parse_positive_env_int("NCXV_THREADS");
    if (env_threads <= 0) {
        env_threads = parse_positive_env_int("STRATA_VISION_THREADS");
    }
    return resolve_cpu_vision_threads(hw_cores, env_threads);
}

// Compute bounded FP32 CPU vision attention score workspace in bytes:
//   min(heads * patches * patches * sizeof(float), max_workspace_bytes)
// Uses 128-bit arithmetic to avoid unsigned overflow on large patch counts.
constexpr uint64_t bounded_cpu_vision_attn_bytes(uint32_t patches,
                                                 uint32_t heads,
                                                 uint64_t max_workspace_bytes) noexcept {
    if (patches == 0U || heads == 0U || max_workspace_bytes == 0ULL) {
        return 0ULL;
    }
    constexpr uint64_t kFp32Bytes = 4ULL;
    const unsigned __int128 raw =
        static_cast<unsigned __int128>(heads) *
        static_cast<unsigned __int128>(patches) *
        static_cast<unsigned __int128>(patches) *
        static_cast<unsigned __int128>(kFp32Bytes);
    const unsigned __int128 cap = static_cast<unsigned __int128>(max_workspace_bytes);
    return raw < cap ? static_cast<uint64_t>(raw) : max_workspace_bytes;
}

// ---------------------------------------------------------------------------
// Strata 0.2.36 #10394: Literal Closing Tool-Tag Guard
//
// Prevents premature truncation when literal closing tool tags (such as
// </tool_call>, </parameter>, </function>, </invoke>, </arg_value>) appear
// inside quoted JSON/string parameter values rather than at the outer
// structural closing boundary.
// ---------------------------------------------------------------------------

inline constexpr std::array<std::string_view, 5> kKnownClosingToolTags = {
    "</tool_call>",
    "</parameter>",
    "</function>",
    "</invoke>",
    "</arg_value>",
};

// Locate the first structural (non-quoted) occurrence of close_tag starting at
// start_pos. Tracks double-quoted string literal state including backslash
// escapes (\" and \\) so literal tags inside parameter values are skipped.
constexpr std::optional<size_t> find_structural_closing_tag(std::string_view text,
                                                          std::string_view close_tag,
                                                          size_t start_pos = 0) noexcept {
    if (close_tag.empty() || start_pos >= text.size() || close_tag.size() > text.size() - start_pos) {
        return std::nullopt;
    }

    bool in_double_quote = false;
    bool escaped = false;

    for (size_t i = start_pos; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_double_quote) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_double_quote = false;
            }
            continue;
        }

        if (ch == '"') {
            in_double_quote = true;
            escaped = false;
            continue;
        }

        if (ch == close_tag[0] && i + close_tag.size() <= text.size() &&
            text.substr(i, close_tag.size()) == close_tag) {
            return i;
        }
    }
    return std::nullopt;
}

// Verify and preserve literal closing tool tags inside parameter values without
// premature truncation. Returns the complete text with all literal closing tags
// inside quoted strings preserved verbatim.
inline std::string preserve_literal_closing_tool_tags(std::string_view text) {
    if (text.empty()) {
        return {};
    }

    std::string out;
    out.reserve(text.size());

    bool in_double_quote = false;
    bool escaped = false;

    for (size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_double_quote) {
            out.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_double_quote = false;
            }
            continue;
        }

        if (ch == '"') {
            in_double_quote = true;
            escaped = false;
            out.push_back(ch);
            continue;
        }

        // Outside quotes: keep structural tags and content intact without truncating.
        out.push_back(ch);
    }

    return out;
}

}  // namespace strata::mix
