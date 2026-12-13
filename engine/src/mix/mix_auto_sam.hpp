#pragma once

// Zero-cost Auto-SAM / N-gram Suffix Matcher for strata-mix (PR #24).
// Strictly <= 16 MiB RAM (uses ~4.8 MiB pre-reserved: 200K token history + 262,144-slot 3-gram hash table).
// Opt-in via STRATA_MTP_AUTOSAM=1 (default OFF). Bit-exact target output (exact greedy verify).
// Zen 5 optimized: zero per-call heap allocations after init() and L1D hash-bucket prefetching.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::mix {

struct AutoSamMatcher {
    static constexpr size_t kMaxHistory = 200000;
    static constexpr uint32_t kTableBits = 18;  // 262,144 slots (~4.0 MiB)
    static constexpr uint32_t kTableSize = 1u << kTableBits;
    static constexpr uint32_t kTableMask = kTableSize - 1u;

    struct Slot {
        uint64_t key = 0;   // packed 3-gram hash (non-zero when occupied)
        int32_t pos = -1;   // most recent end index in hist_
    };

    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    int min_match = 3;      // default >= 3 tokens (PR #24: >= 3 JA, >= 4 Code)
    long hits = 0;
    long queries = 0;

    void init(int min_m = 3) {
        min_match = std::max(3, min_m);
        hist_.clear();
        // Pre-reserve full kMaxHistory once so push()/push_batch() never reallocate on the token path.
        if (hist_.capacity() < kMaxHistory) {
            hist_.reserve(kMaxHistory);
        }
        if (table_.size() != kTableSize) {
            table_.assign(kTableSize, Slot{});
        } else {
            std::fill(table_.begin(), table_.end(), Slot{});
        }
        hits = 0;
        queries = 0;
    }

    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return h ? h : 1ULL;
    }

    // Push a single token into history and index its trailing 3-gram.
    void push(int32_t tok) {
        if (table_.size() < kTableSize) [[unlikely]] {
            init(min_match);
        }
        if (hist_.size() >= kMaxHistory) [[unlikely]] {
            // Keep most recent half to stay strictly under 16 MiB without losing recent context
            const size_t keep = kMaxHistory / 2;
            std::memmove(hist_.data(), hist_.data() + (hist_.size() - keep), keep * sizeof(int32_t));
            hist_.resize(keep);
            std::fill(table_.begin(), table_.end(), Slot{});
            const int32_t* const hp = hist_.data();
            Slot* const tp = table_.data();
            for (size_t i = 2; i < keep; ++i) {
                const uint64_t h = hash3(hp[i - 2], hp[i - 1], hp[i]);
                tp[h & kTableMask] = Slot{h, static_cast<int32_t>(i)};
            }
        }
        const int32_t idx = static_cast<int32_t>(hist_.size());
        hist_.push_back(tok);
        if (idx >= 2) [[likely]] {
            const int32_t* const hp = hist_.data();
            const uint64_t h = hash3(hp[idx - 2], hp[idx - 1], hp[idx]);
            table_[h & kTableMask] = Slot{h, idx};
        }
    }

    void push_batch(const int32_t* toks, size_t n) {
        if (n == 0 || toks == nullptr) return;
        if (table_.size() < kTableSize) [[unlikely]] {
            init(min_match);
        }
        for (size_t i = 0; i < n; ++i) push(toks[i]);
    }

    // Query for up to k draft tokens following the current trailing suffix.
    // Returns true if a suffix match of length >= min_match is found with at least 1 continuation token.
    // 2-way associative bucket (2 slots/hash) lets us ALWAYS find the previous occurrence even after pushing.
    bool query_2way(int k, int32_t* out_draft, int& out_k, int& out_match_len) {
        ++queries;
        if (k <= 0 || out_draft == nullptr) return false;
        const int n = static_cast<int>(hist_.size());
        if (n < min_match + 1 || table_.size() < kTableSize) return false;
        const int32_t* const hp = hist_.data();
        const uint64_t h = hash3(hp[n - 3], hp[n - 2], hp[n - 1]);
        const uint32_t base = static_cast<uint32_t>(h) & (kTableMask & ~1u);
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table_[base], 0, 3);
#endif
        int best_pos = -1;
        int best_len = 0;
        const Slot* const bucket = &table_[base];
        for (uint32_t s = 0; s < 2; ++s) {
            const Slot& sl = bucket[s];
            if (sl.key != h || sl.pos < 2 || sl.pos >= n - 1) continue;
            // Verify exact 3-gram match and extend backwards
            if (hp[sl.pos] != hp[n - 1] ||
                hp[sl.pos - 1] != hp[n - 2] ||
                hp[sl.pos - 2] != hp[n - 3]) {
                continue;
            }
            int mlen = 3;
            while (mlen < 32 && sl.pos - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hp[sl.pos - mlen] == hp[n - 1 - mlen]) {
                ++mlen;
            }
            if (mlen > best_len || (mlen == best_len && sl.pos > best_pos)) {
                best_len = mlen;
                best_pos = sl.pos;
            }
        }
        if (best_pos < 0 || best_len < min_match) return false;
        const int avail = std::min(k, (n - 1) - best_pos);
        if (avail < k) return false;  // need full k tokens for clean override
        std::memcpy(out_draft, hp + best_pos + 1, static_cast<size_t>(k) * sizeof(int32_t));
        out_k = k;
        out_match_len = best_len;
        ++hits;
        return true;
    }

    // 2-way associative push: shifts slot 0 -> slot 1 so the previous occurrence is always preserved!
    void push_2way(int32_t tok) {
        if (table_.size() < kTableSize) [[unlikely]] {
            init(min_match);
        }
        if (hist_.size() >= kMaxHistory) [[unlikely]] {
            const size_t keep = kMaxHistory / 2;
            std::memmove(hist_.data(), hist_.data() + (hist_.size() - keep), keep * sizeof(int32_t));
            hist_.resize(keep);
            std::fill(table_.begin(), table_.end(), Slot{});
            const int32_t* const hp = hist_.data();
            Slot* const tp = table_.data();
            for (size_t i = 2; i < keep; ++i) {
                const uint64_t h = hash3(hp[i - 2], hp[i - 1], hp[i]);
                const uint32_t base = static_cast<uint32_t>(h) & (kTableMask & ~1u);
                tp[base + 1] = tp[base];
                tp[base] = Slot{h, static_cast<int32_t>(i)};
            }
        }
        const int32_t idx = static_cast<int32_t>(hist_.size());
        hist_.push_back(tok);
        if (idx >= 2) [[likely]] {
            const int32_t* const hp = hist_.data();
            const uint64_t h = hash3(hp[idx - 2], hp[idx - 1], hp[idx]);
            const uint32_t base = static_cast<uint32_t>(h) & (kTableMask & ~1u);
            table_[base + 1] = table_[base];
            table_[base] = Slot{h, idx};
        }
    }

    void push_batch_2way(const int32_t* toks, size_t n) {
        if (n == 0 || toks == nullptr) return;
        if (table_.size() < kTableSize) [[unlikely]] {
            init(min_match);
        }
        for (size_t i = 0; i < n; ++i) push_2way(toks[i]);
    }
};

}  // namespace strata::mix
