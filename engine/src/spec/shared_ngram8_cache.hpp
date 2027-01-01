// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Cross-request 8-gram shared suffix cache adapted from MistVVK/XeStrata
// (commit c0be40e7935b87077a2c4b077fa91486e5dd1669, include/strata/spec/ngram_chain.hpp)
// and kusuriya-labs/shelf (commit 0a70273cc1c2a86bfe54079f9fde51d755da6916,
// docs/developer/online_ngram.md, MIT).
//
// Destination: engine/src/spec/shared_ngram8_cache.hpp
// Locked constraints: zero edits to engine/include/strata/; zero CUDA edits;
// opt-in via STRATA_NGRAM_SHARED_CACHE=1 (default OFF for delta-KLD = 0.0 parity).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace strata::spec {

/// Process-wide cross-request 8-gram -> up to 15-token continuation cache.
/// Uses std::shared_mutex so concurrent --serve readers do not serialize each other,
/// and tracks epoch_ so LoRA/adapter switches atomically invalidate stale entries.
class SharedNgram8Cache {
public:
    static constexpr int kOrder = 8;
    static constexpr int kMaxCont = 15;
    static constexpr size_t kTableSize = 1u << 14;  // 16,384 slots (~1.75 MiB)
    static constexpr size_t kTableMask = kTableSize - 1u;
    static constexpr size_t kMaxProbes = 4;

    struct alignas(64) Slot {
        uint64_t hash = 0;
        uint64_t seq = 0;
        std::array<int32_t, kOrder> key{};
        std::array<int32_t, kMaxCont> cont{};
        uint8_t cont_len = 0;
        uint64_t generation = 0;
    };

    static_assert(sizeof(Slot) <= 128, "SharedNgram8Cache::Slot should stay compact (~112 B)");

    SharedNgram8Cache() = default;

    /// Global singleton for --serve cross-request reuse.
    static SharedNgram8Cache& global() {
        static SharedNgram8Cache cache;
        return cache;
    }

    /// Opt-in runtime guard: STRATA_NGRAM_SHARED_CACHE=1 enables cache (default: OFF).
    static bool enabled() noexcept {
        const bool on = [] {
            const char* v = std::getenv("STRATA_NGRAM_SHARED_CACHE");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        return on;
    }

    /// FNV-1a 64-bit mix finalized with splitmix64 avalanche for 8-gram token keys.
    static uint64_t hash_ngram(const int32_t* p, int n = kOrder) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i]));
            h *= 1099511628211ULL;
        }
        // splitmix64 finalizer
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        h *= 0x94d049bb133111ebULL;
        h ^= (h >> 31);
        return h ? h : 1ULL;
    }

    /// Approximate table memory footprint in bytes.
    static constexpr size_t table_bytes() noexcept {
        return kTableSize * sizeof(Slot);
    }

    /// Current epoch identifier.
    uint64_t epoch() const noexcept {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return epoch_;
    }

    /// Update epoch; clears all cached continuations if epoch changed (e.g. LoRA/adapter switch).
    void set_epoch(uint64_t new_epoch) {
        std::unique_lock<std::shared_mutex> lock(mu_);
        if (new_epoch != epoch_) {
            clear_locked();
            epoch_ = new_epoch;
        }
    }

    /// Explicitly clear all entries while preserving the current epoch.
    void clear() {
        std::unique_lock<std::shared_mutex> lock(mu_);
        clear_locked();
    }

    /// Insert all 8-gram -> continuation pairs from [tokens, tokens + n).
    /// Safe for concurrent --serve calls (takes exclusive lock).
    void insert(const int32_t* tokens, size_t n) {
        if (tokens == nullptr || n <= static_cast<size_t>(kOrder)) return;
        std::unique_lock<std::shared_mutex> lock(mu_);
        if (table_.empty()) table_.resize(kTableSize);
        for (size_t pos = static_cast<size_t>(kOrder); pos < n; ++pos) {
            const int32_t* key = tokens + (pos - static_cast<size_t>(kOrder));
            const uint64_t h = hash_ngram(key, kOrder);
            const size_t base = static_cast<size_t>(h) & kTableMask;
            size_t target = base;
            bool same_key = false;
            uint64_t min_seq = table_[base].seq;
            for (size_t p = 0; p < kMaxProbes; ++p) {
                const size_t idx = (base + p) & kTableMask;
                const Slot& s = table_[idx];
                if (s.generation != generation_) { target = idx; break; }
                if (s.hash == h && std::memcmp(s.key.data(), key, sizeof(int32_t) * kOrder) == 0) {
                    same_key = true;
                    target = idx;
                    break;
                }
                if (s.seq < min_seq) {
                    min_seq = s.seq;
                    target = idx;
                }
            }
            Slot& dst = table_[target];
            const size_t rem = n - pos;
            const uint8_t len = static_cast<uint8_t>(std::min<size_t>(static_cast<size_t>(kMaxCont), rem));
            if (!same_key) {
                dst.hash = h;
                std::memcpy(dst.key.data(), key, sizeof(int32_t) * kOrder);
                dst.generation = generation_;
            }
            dst.seq = ++seq_;
            std::memcpy(dst.cont.data(), tokens + pos, static_cast<size_t>(len) * sizeof(int32_t));
            dst.cont_len = len;
        }
    }

    void insert(const std::vector<int32_t>& tokens) {
        insert(tokens.data(), tokens.size());
    }

    /// Lookup continuation for the trailing kOrder tokens of [prefix, prefix + prefix_len).
    /// Returns the number of continuation tokens written to out_cont (0 on miss).
    /// Safe for concurrent --serve reads (takes shared lock).
    int lookup(const int32_t* prefix, size_t prefix_len, int32_t* out_cont, int max_len) const {
        if (prefix == nullptr || out_cont == nullptr || max_len <= 0 ||
            prefix_len < static_cast<size_t>(kOrder)) {
            return 0;
        }
        const int32_t* key = prefix + (prefix_len - static_cast<size_t>(kOrder));
        const uint64_t h = hash_ngram(key, kOrder);
        const size_t base = static_cast<size_t>(h) & kTableMask;
        std::shared_lock<std::shared_mutex> lock(mu_);
        if (table_.empty()) return 0;
        for (size_t p = 0; p < kMaxProbes; ++p) {
            const Slot& s = table_[(base + p) & kTableMask];
            if (s.generation != generation_) break;
            if (s.hash == h && std::memcmp(s.key.data(), key, sizeof(int32_t) * kOrder) == 0) {
                const int k = std::min<int>(max_len, static_cast<int>(s.cont_len));
                if (k <= 0) return 0;
                std::memcpy(out_cont, s.cont.data(), static_cast<size_t>(k) * sizeof(int32_t));
                return k;
            }
        }
        return 0;
    }

    /// Env-gated fallback matching XeStrata's fallback_propose() semantics:
    /// Only triggers when enabled(), local match_len < kOrder (8), and history.size() >= 8.
    /// Marks contiguous = false on hit so callers preserve non-contiguous strong-match rules.
    bool fallback_propose(const std::vector<int32_t>& history, int max_k, int32_t* copy_buf,
                          int& copy_k, int& match_len, bool& contiguous) const {
        if (copy_buf == nullptr || max_k <= 0 || match_len >= kOrder ||
            history.size() < static_cast<size_t>(kOrder) || !enabled()) {
            return false;
        }
        const int n = lookup(history.data(), history.size(), copy_buf, max_k);
        if (n <= 0) return false;
        copy_k = n;
        match_len = kOrder;
        contiguous = false;
        return true;
    }

private:
    void clear_locked() noexcept {
        // Logical invalidation: epoch labels may be reused, internal
        // generations may not. Pay for a full wipe only on counter wrap.
        if (++generation_ == 0) {
            std::fill(table_.begin(), table_.end(), Slot{});
            generation_ = 1;
        }
        seq_ = 0;
    }

    alignas(64) mutable std::shared_mutex mu_;
    alignas(64) std::vector<Slot> table_;
    uint64_t generation_ = 1;
    uint64_t seq_ = 0;
    uint64_t epoch_ = 0;
};

}  // namespace strata::spec
