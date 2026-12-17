#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace strata::ngram::r21 {

inline constexpr std::uint32_t kDefaultHeadsPerToken = 16U;
inline constexpr std::uint32_t kMaxProbes = 8U;

// Exact composite key identifying a single PLE (Per-Layer Embedding) row.
// Deduplication ALWAYS compares both table_id and row_key (never hash-only).
struct PleRowKey {
    std::uint32_t table_id = 0U;
    std::uint64_t row_key = 0U;

    constexpr bool operator==(const PleRowKey& other) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<PleRowKey>,
              "PleRowKey must be trivially copyable for zero-overhead hot-path use");

// Fast deterministic SplitMix64 mixer for (table_id, row_key).
struct PleRowKeyHash {
    constexpr std::uint64_t operator()(const PleRowKey& k) const noexcept {
        std::uint64_t x = k.row_key ^ (static_cast<std::uint64_t>(k.table_id) * 0x9E3779B97F4A7C15ULL);
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31U);
    }
};

// The live Swift route has one table and already owns immutable global
// row IDs. Index their first logical owners, without copying the IDs or
// rehashing the prefix at each speculative append. With the same hash and
// probe limit, even collision fallbacks select the same owner as a rebuild.
template <std::size_t MaxRows, typename HashFn = PleRowKeyHash>
class PleWindowRowOwners {
    static_assert(MaxRows > 0 && MaxRows <= 65536 && (MaxRows & (MaxRows - 1)) == 0);
    static constexpr std::uint32_t kEpoch = 1u << 16;
    static constexpr std::size_t kMask = 2 * MaxRows - 1;

public:
    explicit PleWindowRowOwners(HashFn hasher = {}) noexcept : hasher_(hasher) {}
    void reset() noexcept {
        size_ = 0;
        epoch_ += kEpoch;
        if (!epoch_) {
            slots_.fill(0);
            epoch_ = kEpoch;
        }
    }
    std::size_t size() const noexcept { return size_; }

    // Caller visits immutable rows [0, MaxRows) in order. Returning i
    // means a new owner (including an unindexed collision fallback).
    std::size_t insert(const std::uint32_t* rows, std::size_t i) noexcept {
        ++size_;
        const auto b = static_cast<std::size_t>(hasher_({0, rows[i]}));
        for (std::size_t p = 0; p < kMaxProbes; ++p) {
            auto& slot = slots_[(b + p) & kMask];
            if ((slot & ~(kEpoch - 1)) != epoch_) {
                slot = epoch_ | static_cast<std::uint32_t>(i);
                break;
            }
            const auto owner = slot & (kEpoch - 1);
            if (rows[owner] == rows[i]) return owner;
        }
        return i;
    }

private:
    std::array<std::uint32_t, 2 * MaxRows> slots_{};
    std::uint32_t epoch_ = kEpoch;
    std::size_t size_ = 0;
    [[no_unique_address]] HashFn hasher_;
};

// Explicit runtime configuration struct.
// Strict invariant: default-OFF until physical RX 7800 XT A/B gate passes.
// Contains ZERO environment variable reads and ZERO unchecked DPP flags.
struct PleWindowDedupConfig {
    bool enabled = false;
    std::uint32_t min_window_tokens = 2U;
    std::uint32_t max_probes = kMaxProbes;
    std::uint32_t row_bytes = 0U;
};

static_assert(!PleWindowDedupConfig{}.enabled,
              "PleWindowDedupConfig must be default-OFF");

// Exact read-count and byte accounting comparing deduplicated gathers against
// naive (HeadsPerToken * T) gathers.
struct PleWindowDedupStats {
    std::uint32_t window_tokens = 0U;
    std::uint32_t heads_per_token = kDefaultHeadsPerToken;
    std::uint32_t naive_reads = 0U;
    std::uint32_t unique_reads = 0U;
    std::uint32_t dedup_hits = 0U;
    std::uint32_t probe_limit_fallbacks = 0U;
    std::uint32_t max_probes_observed = 0U;
    std::uint64_t total_probes = 0U;
    std::uint32_t row_bytes = 0U;
    std::uint64_t naive_bytes = 0U;
    std::uint64_t unique_bytes = 0U;
    std::uint64_t saved_bytes = 0U;
    bool dedup_active = false;

    constexpr double read_reduction_ratio() const noexcept {
        if (naive_reads == 0U) {
            return 0.0;
        }
        return static_cast<double>(dedup_hits) / static_cast<double>(naive_reads);
    }

    constexpr double read_reduction_pct() const noexcept {
        return read_reduction_ratio() * 100.0;
    }

    constexpr double gather_ratio() const noexcept {
        if (naive_reads == 0U) {
            return 1.0;
        }
        return static_cast<double>(unique_reads) / static_cast<double>(naive_reads);
    }

    constexpr double avg_probes_per_lookup() const noexcept {
        if (naive_reads == 0U) {
            return 0.0;
        }
        return static_cast<double>(total_probes) / static_cast<double>(naive_reads);
    }
};

// Fixed-capacity, zero-heap-allocation exact open-addressing deduplication table
// for speculative decode windows (T >= 2) and prompt tails across 16 n-gram heads.
//
// Guarantees:
// - Bit-exact reconstruction (Delta-KLD = 0.0):
//     unique_reads()[inverse_map()[i]] == window_keys[i] for all i < HeadsPerToken * T.
// - Bounded linear probing: at most clamp(cfg.max_probes, 1, 8) probes per lookup.
// - Safe fallback: if all probed slots hold distinct keys, the key is appended directly
//   to unique_reads_ without evicting or aliasing any slot.
// - O(1) per-window reset via generation stamps (no full-table memset on hot decode path).
template <std::size_t MaxTokens = 64U,
          std::size_t HeadsPerToken = kDefaultHeadsPerToken,
          std::size_t TableCapacity = 2048U,
          typename HashFn = PleRowKeyHash>
class PleWindowDedupTable {
public:
    static constexpr std::size_t kMaxTokens = MaxTokens;
    static constexpr std::size_t kHeadsPerToken = HeadsPerToken;
    static constexpr std::size_t kMaxEntries = MaxTokens * HeadsPerToken;
    static constexpr std::size_t kTableCapacity = TableCapacity;
    static constexpr std::size_t kTableMask = TableCapacity - 1U;

    static_assert(MaxTokens >= 2U, "MaxTokens must support speculative windows (T >= 2)");
    static_assert(HeadsPerToken >= 1U, "HeadsPerToken must be positive");
    static_assert((TableCapacity & (TableCapacity - 1U)) == 0U && TableCapacity > 0U,
                  "TableCapacity must be a power of two");
    static_assert(TableCapacity >= 2U * kMaxEntries,
                  "TableCapacity must be at least 2x MaxEntries for <= 0.5 load factor");

    constexpr PleWindowDedupTable() noexcept = default;
    explicit constexpr PleWindowDedupTable(HashFn hasher) noexcept : hasher_(hasher) {}

    // Clears all slot stamps explicitly (only needed on generation wrap-around or explicit hard reset).
    void hard_reset() noexcept {
        for (Slot& s : slots_) {
            s.stamp = 0U;
        }
        generation_ = 0U;
        unique_count_ = 0U;
        entry_count_ = 0U;
        stats_ = PleWindowDedupStats{};
        stats_.heads_per_token = static_cast<std::uint32_t>(HeadsPerToken);
    }

    // Deduplicates window_keys of length (num_tokens * HeadsPerToken) into a compact
    // unique read list and an inverse gather map.
    // Returns false only on invalid dimensions (num_tokens > MaxTokens or size mismatch).
    bool build(std::span<const PleRowKey> window_keys,
               std::uint32_t num_tokens,
               const PleWindowDedupConfig& cfg) noexcept {
        if (num_tokens > MaxTokens) {
            return false;
        }
        const std::size_t expected_entries =
            static_cast<std::size_t>(num_tokens) * HeadsPerToken;
        if (window_keys.size() != expected_entries) {
            return false;
        }

        stats_ = PleWindowDedupStats{};
        stats_.window_tokens = num_tokens;
        stats_.heads_per_token = static_cast<std::uint32_t>(HeadsPerToken);
        stats_.naive_reads = static_cast<std::uint32_t>(expected_entries);
        stats_.row_bytes = cfg.row_bytes;
        stats_.naive_bytes = static_cast<std::uint64_t>(expected_entries) *
                             static_cast<std::uint64_t>(cfg.row_bytes);

        unique_count_ = 0U;
        entry_count_ = expected_entries;

        if (expected_entries == 0U) {
            return true;
        }

        // Default-OFF or below minimum window threshold: exact 1:1 identity passthrough.
        const std::uint32_t min_tokens = std::max<std::uint32_t>(cfg.min_window_tokens, 2U);
        if (!cfg.enabled || num_tokens < min_tokens) {
            stats_.dedup_active = false;
            for (std::size_t i = 0U; i < expected_entries; ++i) {
                unique_reads_[i] = window_keys[i];
                inverse_map_[i] = static_cast<std::uint32_t>(i);
            }
            unique_count_ = expected_entries;
            stats_.unique_reads = static_cast<std::uint32_t>(unique_count_);
            stats_.unique_bytes = stats_.naive_bytes;
            stats_.saved_bytes = 0U;
            return true;
        }

        // O(1) logical clear via generation bump.
        advance_generation();

        const std::uint32_t probe_limit = std::clamp(cfg.max_probes, 1U, kMaxProbes);
        stats_.dedup_active = true;

        for (std::size_t i = 0U; i < expected_entries; ++i) {
            const PleRowKey key = window_keys[i];
            const std::size_t start_bucket =
                static_cast<std::size_t>(hasher_(key)) & kTableMask;

            bool resolved = false;
            for (std::uint32_t probe = 0U; probe < probe_limit; ++probe) {
                Slot& slot = slots_[(start_bucket + probe) & kTableMask];
                const std::uint32_t probes_used = probe + 1U;

                if (slot.stamp != generation_) {
                    // Empty slot: insert new unique row key.
                    const std::uint32_t u_idx = static_cast<std::uint32_t>(unique_count_);
                    slot.stamp = generation_;
                    slot.key = key;
                    slot.unique_idx = u_idx;
                    unique_reads_[unique_count_] = key;
                    inverse_map_[i] = u_idx;
                    ++unique_count_;

                    stats_.total_probes += probes_used;
                    if (probes_used > stats_.max_probes_observed) {
                        stats_.max_probes_observed = probes_used;
                    }
                    resolved = true;
                    break;
                }

                if (slot.key == key) {
                    // Exact composite key match: eliminate duplicate gather.
                    inverse_map_[i] = slot.unique_idx;
                    ++stats_.dedup_hits;

                    stats_.total_probes += probes_used;
                    if (probes_used > stats_.max_probes_observed) {
                        stats_.max_probes_observed = probes_used;
                    }
                    resolved = true;
                    break;
                }
            }

            if (!resolved) {
                // Bounded probe limit reached: safe unindexed append preserves 100% bit-exactness
                // without evicting existing entries or exceeding probe_limit.
                const std::uint32_t u_idx = static_cast<std::uint32_t>(unique_count_);
                unique_reads_[unique_count_] = key;
                inverse_map_[i] = u_idx;
                ++unique_count_;
                ++stats_.probe_limit_fallbacks;

                stats_.total_probes += probe_limit;
                if (probe_limit > stats_.max_probes_observed) {
                    stats_.max_probes_observed = probe_limit;
                }
            }
        }

        stats_.unique_reads = static_cast<std::uint32_t>(unique_count_);
        stats_.unique_bytes = static_cast<std::uint64_t>(unique_count_) *
                              static_cast<std::uint64_t>(cfg.row_bytes);
        stats_.saved_bytes = stats_.naive_bytes - stats_.unique_bytes;
        return true;
    }

    // Reconstructs the full (HeadsPerToken * T) row buffer from the compact gathered
    // unique row buffer using inverse_map_. Zero heap allocation.
    bool reconstruct_rows(std::span<const std::byte> unique_row_bytes,
                          std::span<std::byte> out_window_bytes,
                          std::size_t row_bytes) const noexcept {
        if (row_bytes == 0U) {
            return true;
        }
        const std::size_t required_in = unique_count_ * row_bytes;
        const std::size_t required_out = entry_count_ * row_bytes;
        if (unique_row_bytes.size() < required_in || out_window_bytes.size() < required_out) {
            return false;
        }

        for (std::size_t i = 0U; i < entry_count_; ++i) {
            const std::size_t src_offset = static_cast<std::size_t>(inverse_map_[i]) * row_bytes;
            const std::size_t dst_offset = i * row_bytes;
            std::memcpy(out_window_bytes.data() + dst_offset,
                        unique_row_bytes.data() + src_offset,
                        row_bytes);
        }
        return true;
    }

    std::span<const PleRowKey> unique_reads() const noexcept {
        return std::span<const PleRowKey>(unique_reads_.data(), unique_count_);
    }

    std::span<const std::uint32_t> inverse_map() const noexcept {
        return std::span<const std::uint32_t>(inverse_map_.data(), entry_count_);
    }

    const PleWindowDedupStats& stats() const noexcept {
        return stats_;
    }

private:
    struct Slot {
        std::uint32_t stamp = 0U;
        std::uint32_t unique_idx = 0U;
        PleRowKey key{};
    };

    void advance_generation() noexcept {
        ++generation_;
        if (generation_ == 0U) {
            for (Slot& s : slots_) {
                s.stamp = 0U;
            }
            generation_ = 1U;
        }
    }

    HashFn hasher_{};
    std::uint32_t generation_ = 0U;
    std::size_t unique_count_ = 0U;
    std::size_t entry_count_ = 0U;
    PleWindowDedupStats stats_{};

    std::array<Slot, TableCapacity> slots_{};
    std::array<PleRowKey, kMaxEntries> unique_reads_{};
    std::array<std::uint32_t, kMaxEntries> inverse_map_{};
};

} // namespace strata::ngram::r21
