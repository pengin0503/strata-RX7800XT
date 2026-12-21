// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::mix {

inline constexpr uint64_t kConvCacheMiB = 1024ULL * 1024ULL;

// Outcome of attempting to park a serialized conversation KV/state checkpoint
// in pageable host RAM (0 B VRAM).
enum class ParkStatus : uint8_t {
    Parked = 0,
    Replaced = 1,
    RejectedDisabled = 2,
    RejectedOversized = 3,
    RejectedEmpty = 4,
};

struct HostConvCacheStats {
    uint64_t max_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t vram_bytes = 0;  // Always 0 B: strictly pageable host RAM.
    size_t entry_count = 0;
    uint64_t park_count = 0;
    uint64_t restore_hits = 0;
    uint64_t restore_misses = 0;
    uint64_t eviction_count = 0;
    uint64_t rejected_oversized = 0;
    uint64_t rejected_disabled = 0;
};

// Opt-in bounded host-RAM conversation checkpoint cache (--conversation-cache-mib,
// ported from Strata 0.2.36 #10417). Parks serialized KV/state checkpoints strictly
// in pageable host RAM (0 B VRAM) with prefix-hash lookup, LRU eviction, and exact
// byte budget accounting guaranteeing: used_bytes <= max_bytes.
class HostConvCache {
public:
    explicit HostConvCache(uint64_t max_bytes = 0) noexcept : max_bytes_(max_bytes) {}

    // Construct from a MiB budget (--conversation-cache-mib), saturating on overflow.
    static HostConvCache from_mib(uint64_t cache_mib) noexcept {
        constexpr uint64_t kMaxMib = std::numeric_limits<uint64_t>::max() / kConvCacheMiB;
        const uint64_t bytes = cache_mib > kMaxMib ? std::numeric_limits<uint64_t>::max() : cache_mib * kConvCacheMiB;
        return HostConvCache(bytes);
    }

    static constexpr uint64_t vram_bytes() noexcept { return 0ULL; }

    bool enabled() const noexcept { return max_bytes_ > 0ULL; }
    uint64_t max_bytes() const noexcept { return max_bytes_; }
    uint64_t used_bytes() const noexcept { return used_bytes_; }
    size_t entry_count() const noexcept { return index_.size(); }

    // Park a serialized checkpoint under prefix_hash.
    // Guarantees used_bytes() <= max_bytes() at all times.
    // Oversized payloads (> max_bytes) are rejected without evicting existing entries.
    ParkStatus park(uint64_t prefix_hash, std::span<const uint8_t> payload, uint64_t token_count = 0) {
        if (!enabled()) {
            ++stats_.rejected_disabled;
            return ParkStatus::RejectedDisabled;
        }
        if (payload.empty()) {
            return ParkStatus::RejectedEmpty;
        }
        const uint64_t incoming_bytes = static_cast<uint64_t>(payload.size());
        if (incoming_bytes > max_bytes_) {
            ++stats_.rejected_oversized;
            return ParkStatus::RejectedOversized;
        }

        const auto existing_it = index_.find(prefix_hash);
        const bool replacing = existing_it != index_.end();
        if (replacing) {
            used_bytes_ -= existing_it->second->bytes;
            lru_.erase(existing_it->second);
            index_.erase(existing_it);
        }

        // Evict least-recently-used entries until the new entry fits within max_bytes_.
        while (!lru_.empty() && used_bytes_ > max_bytes_ - incoming_bytes) {
            evict_oldest();
        }

        Entry entry;
        entry.prefix_hash = prefix_hash;
        entry.token_count = token_count;
        entry.bytes = incoming_bytes;
        entry.payload.assign(payload.begin(), payload.end());

        lru_.push_front(std::move(entry));
        index_[prefix_hash] = lru_.begin();
        used_bytes_ += incoming_bytes;
        ++stats_.park_count;
        return replacing ? ParkStatus::Replaced : ParkStatus::Parked;
    }

    ParkStatus park(uint64_t prefix_hash, const std::vector<uint8_t>& payload, uint64_t token_count = 0) {
        return park(prefix_hash, std::span<const uint8_t>(payload.data(), payload.size()), token_count);
    }

    bool contains(uint64_t prefix_hash) const noexcept {
        return enabled() && index_.find(prefix_hash) != index_.end();
    }

    // Restore a parked checkpoint by prefix_hash, promoting it to MRU on hit.
    std::optional<std::vector<uint8_t>> restore(uint64_t prefix_hash) {
        if (!enabled()) {
            ++stats_.restore_misses;
            return std::nullopt;
        }
        const auto it = index_.find(prefix_hash);
        if (it == index_.end()) {
            ++stats_.restore_misses;
            return std::nullopt;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.restore_hits;
        return it->second->payload;
    }

    // Return token count for a parked checkpoint without copying its payload.
    std::optional<uint64_t> peek_token_count(uint64_t prefix_hash) const noexcept {
        if (!enabled()) return std::nullopt;
        const auto it = index_.find(prefix_hash);
        if (it == index_.end()) return std::nullopt;
        return it->second->token_count;
    }

    bool erase(uint64_t prefix_hash) noexcept {
        const auto it = index_.find(prefix_hash);
        if (it == index_.end()) return false;
        used_bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

    void clear() noexcept {
        lru_.clear();
        index_.clear();
        used_bytes_ = 0ULL;
    }

    HostConvCacheStats stats() const noexcept {
        HostConvCacheStats s = stats_;
        s.max_bytes = max_bytes_;
        s.used_bytes = used_bytes_;
        s.vram_bytes = 0ULL;
        s.entry_count = index_.size();
        return s;
    }

private:
    struct Entry {
        uint64_t prefix_hash = 0;
        uint64_t token_count = 0;
        uint64_t bytes = 0;
        std::vector<uint8_t> payload;
    };

    void evict_oldest() noexcept {
        Entry& victim = lru_.back();
        used_bytes_ -= victim.bytes;
        index_.erase(victim.prefix_hash);
        lru_.pop_back();
        ++stats_.eviction_count;
    }

    uint64_t max_bytes_ = 0ULL;
    uint64_t used_bytes_ = 0ULL;
    std::list<Entry> lru_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> index_;
    HostConvCacheStats stats_;
};

}  // namespace strata::mix
