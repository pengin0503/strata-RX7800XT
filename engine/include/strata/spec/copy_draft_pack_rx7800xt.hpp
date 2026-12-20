// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata / Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
//
// engine/include/strata/spec/copy_draft_pack_rx7800xt.hpp
//
// Self-contained C++17 header-only Zero-GPU Copy/Edit, Wide-Copy, N-gram Chain,
// Window-Hash, and Guess-Gate Drafter Pack for AMD Radeon RX 7800 XT (gfx1101).
//
// Ported from XeStrata (tag xe0.2.23-3, HEAD 4fab388):
//   - include/strata/spec/window_hash.hpp
//   - include/strata/spec/ngram_chain.hpp & src/spec/ngram_chain.cpp
//   - include/strata/spec/copy_edit.hpp   & src/spec/copy_edit.cpp
//   - include/strata/spec/wide_copy.hpp   & src/spec/wide_copy.cpp
//   - include/strata/spec/guess_gate.hpp  & src/spec/guess_gate.cpp
//
// Key RX 7800 XT invariants enforced by this pack:
//   1. Strictly opt-in (default OFF): all drafters and admission gates are
//      disabled unless explicitly enabled via config or exact "1" env opt-in.
//   2. Linear-Only proposal output: every proposal is a single flat 1D token
//      sequence (branch_factor == 1, allow_tree_verify == false). Tree-Verify
//      branching is forbidden for 30-layer GDN (61.4 MiB recurrent state).
//   3. Zero GPU / SYCL / ROCm dependency: pure host-side C++17 standard library.

#ifndef STRATA_SPEC_COPY_DRAFT_PACK_RX7800XT_HPP
#define STRATA_SPEC_COPY_DRAFT_PACK_RX7800XT_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace strata::spec {

// ============================================================================
// 0. RX 7800 XT Pack Invariants & Opt-In Helpers
// ============================================================================

inline constexpr bool kCopyDraftPackDefaultEnabled = false;
inline constexpr bool kCopyDraftPackLinearOnly = true;
inline constexpr bool kCopyDraftPackAllowTreeVerify = false;
inline constexpr bool kCopyDraftPackZeroGpuDep = true;
inline constexpr int kCopyDraftPackGdnLayers = 30;
inline constexpr const char* kCopyDraftPackEnvVar = "STRATA_COPY_DRAFT_PACK";

using strata::common::EnvLookupFn;
using strata::common::default_env_lookup;

/// Strict opt-in parser: returns true ONLY when the environment variable is
/// explicitly set to exact "1". Unset, empty, "0", "auto", or any other value
/// keeps the feature OFF by default.
inline bool parse_strict_optin_env(
    const char* env_name, EnvLookupFn lookup = &default_env_lookup) noexcept {
    if (env_name == nullptr || lookup == nullptr) return false;
    return strata::common::is_exact_one(lookup(env_name));
}

/// Strict opt-in check for the Copy Draft Pack (`STRATA_COPY_DRAFT_PACK=1`).
inline bool copy_draft_pack_env_enabled(
    EnvLookupFn lookup = &default_env_lookup) noexcept {
    return parse_strict_optin_env(kCopyDraftPackEnvVar, lookup);
}

// ============================================================================
// 1. Window Hash (FNV-1a Verify-Window Fingerprint)
// ============================================================================

/// 64-bit FNV-1a offset basis and prime matching XeStrata `--window-hashes`.
inline constexpr uint64_t kWindowHashFnvOffsetBasis = 14695981039346656037ull;
inline constexpr uint64_t kWindowHashFnvPrime = 1099511628211ull;

/// FNV-1a over `n` bytes, the fingerprint `--window-hashes` writes.
inline uint64_t window_hash_fnv1a(const void* data, size_t n) noexcept {
    uint64_t h = kWindowHashFnvOffsetBasis;
    if (data == nullptr || n == 0) return h;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ static_cast<uint64_t>(p[i])) * kWindowHashFnvPrime;
    }
    return h;
}

/// Convenience FNV-1a over a contiguous array of `int32_t` token IDs
/// serialized in canonical little-endian byte order for host-endian safety.
inline uint64_t window_hash_tokens(const int32_t* tokens, size_t n) noexcept {
    uint64_t h = kWindowHashFnvOffsetBasis;
    if (tokens == nullptr || n == 0) return h;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(tokens[i]);
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
            h = (h ^ static_cast<uint64_t>(byte)) * kWindowHashFnvPrime;
        }
    }
    return h;
}

/// One window's line: `index pos T hash argmax...` written to `FILE*`.
inline void window_hash_line(std::FILE* f, int64_t index, int64_t pos, int T,
                             uint64_t hash, const int32_t* argmax, int n) {
    if (f == nullptr) return;
    std::fprintf(f, "%lld %lld %d %016llx", static_cast<long long>(index),
                 static_cast<long long>(pos), T,
                 static_cast<unsigned long long>(hash));
    if (argmax != nullptr && n > 0) {
        for (int i = 0; i < n; ++i) {
            std::fprintf(f, " %d", static_cast<int>(argmax[i]));
        }
    }
    std::fprintf(f, "\n");
}

/// String-formatted variant of `window_hash_line` for diagnostics & testing.
inline std::string format_window_hash_line(int64_t index, int64_t pos, int T,
                                           uint64_t hash, const int32_t* argmax,
                                           int n) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%lld %lld %d %016llx",
                  static_cast<long long>(index), static_cast<long long>(pos), T,
                  static_cast<unsigned long long>(hash));
    std::string out(buf);
    if (argmax != nullptr && n > 0) {
        for (int i = 0; i < n; ++i) {
            std::snprintf(buf, sizeof(buf), " %d", static_cast<int>(argmax[i]));
            out += buf;
        }
    }
    return out;
}

// ============================================================================
// 2. NgramChain (Multi-Order Prompt/Output N-gram Chain with Ring Eviction)
// ============================================================================

/// Multi-order prompt/output n-gram chain drafter (`--ngram-chain N`).
/// Indexes tokens seen in the prompt and emitted output into a fixed-size
/// open-addressed hash table for orders `min_order .. kMaxOrder` and proposes
/// linear continuation tokens.
/// - 2-gram matches require at least two agreeing observations (`hits >= 2`).
/// - >=3-gram matches activate immediately from the most recent exact match.
/// - Exact token verification guards against hash collisions.
/// - Bounded ring buffer (`ring_capacity > 0`) evicts stale tokens in O(1)
///   memory without ever reading overwritten history.
class NgramChain {
public:
    static constexpr int kMaxOrder = 6;
    static constexpr int kDefaultMinOrder = 2;
    static constexpr size_t kDefaultTableSize = 1u << 18;  // 262,144 slots
    static constexpr size_t kDefaultRingCapacity = 1u << 16;  // 65,536 tokens
    static constexpr size_t kMaxProbes = 4;

    explicit NgramChain(int min_order = kDefaultMinOrder,
                        size_t table_size = kDefaultTableSize,
                        size_t ring_capacity = kDefaultRingCapacity)
        : min_order_(std::clamp(min_order, 2, kMaxOrder)),
          table_size_(normalize_pow2(table_size)),
          table_mask_(table_size_ - 1),
          ring_capacity_(ring_capacity),
          table_(table_size_) {
        if (ring_capacity_ > 0) {
            ring_.assign(ring_capacity_, 0);
        }
    }

    void reset() {
        total_tokens_ = 0;
        evicted_slots_ = 0;
        if (ring_capacity_ > 0) {
            std::fill(ring_.begin(), ring_.end(), 0);
        } else {
            unbounded_.clear();
        }
        std::fill(table_.begin(), table_.end(), Slot{});
    }

    void ingest(const int32_t* tokens, int64_t n) {
        if (tokens == nullptr || n <= 0) return;
        const int64_t start = total_tokens_;
        for (int64_t i = 0; i < n; ++i) {
            push_token(tokens[i]);
        }
        const int64_t end = total_tokens_;
        const int64_t first = (std::max<int64_t>)(
            (std::max<int64_t>)(min_order_, start),
            oldest_valid_pos() + min_order_);
        for (int64_t p = first; p < end; ++p) {
            index_at(p);
        }
    }

    void append(int32_t tok) {
        const int64_t pos = total_tokens_;
        push_token(tok);
        if (pos >= min_order_ && pos >= oldest_valid_pos() + min_order_) {
            index_at(pos);
        }
    }

    /// Proposes up to `max_ext` linear continuation tokens after
    /// `[history..., base[0..n_base-1]]`.
    /// Writes continuation tokens into `out[0..k)` and returns `k`;
    /// `*match_len` (when non-null) gets the matched n-gram order (0 if none).
    int propose_after(const int32_t* base, int n_base, int max_ext,
                      int32_t* out, int* match_len = nullptr) const {
        if (match_len != nullptr) *match_len = 0;
        const int64_t avail_hist = live_size();
        if (out == nullptr || max_ext <= 0 || avail_hist < min_order_) {
            return 0;
        }
        if (n_base > 0 && base == nullptr) return 0;

        constexpr int kCtxCap = kMaxOrder + 32;
        int32_t ctx[kCtxCap];
        int ctx_len = 0;
        const int keep_base = (std::min)((std::max)(0, n_base), kCtxCap);
        const int need_hist =
            static_cast<int>((std::min<int64_t>)(avail_hist, kMaxOrder));
        const int take_hist = (std::min)(need_hist, kCtxCap - keep_base);
        const int64_t h_off = total_tokens_ - static_cast<int64_t>(take_hist);
        for (int i = 0; i < take_hist; ++i) {
            ctx[ctx_len++] = token_at(h_off + i);
        }
        const int base_off = (std::max)(0, n_base - kCtxCap);
        for (int i = 0; i < keep_base; ++i) {
            ctx[ctx_len++] = base[base_off + i];
        }
        if (ctx_len < min_order_) return 0;

        const int max_ord = (std::min)(kMaxOrder, ctx_len);
        for (int ord = max_ord; ord >= min_order_; --ord) {
            const uint64_t key = hash_ngram(ctx + (ctx_len - ord), ord);
            const size_t start = static_cast<size_t>(key) & table_mask_;
            int64_t best_pos = -1;
            for (size_t p = 0; p < kMaxProbes; ++p) {
                const Slot& s = table_[(start + p) & table_mask_];
                if (s.used == 0) break;
                if (s.key != key || s.order != static_cast<uint8_t>(ord)) {
                    continue;
                }
                if (ord == 2 && s.hits < 2) continue;
                if (!match_at(s.pos, ctx, ctx_len, ord)) continue;
                if (s.pos > best_pos) best_pos = s.pos;
            }
            if (best_pos >= 0) {
                const int avail = static_cast<int>(
                    (std::min<int64_t>)(static_cast<int64_t>(max_ext),
                                      total_tokens_ - best_pos));
                if (avail <= 0) continue;
                for (int i = 0; i < avail; ++i) {
                    out[i] = token_at(best_pos + i);
                }
                if (match_len != nullptr) *match_len = ord;
                return avail;
            }
        }
        return 0;
    }

    int64_t size() const noexcept { return total_tokens_; }
    int64_t live_size() const noexcept {
        return total_tokens_ - oldest_valid_pos();
    }
    int64_t oldest_valid_pos() const noexcept {
        if (ring_capacity_ == 0 ||
            total_tokens_ <= static_cast<int64_t>(ring_capacity_)) {
            return 0;
        }
        return total_tokens_ - static_cast<int64_t>(ring_capacity_);
    }
    size_t table_size() const noexcept { return table_size_; }
    size_t ring_capacity() const noexcept { return ring_capacity_; }
    int64_t evicted_slots() const noexcept { return evicted_slots_; }

    static uint64_t hash_ngram(const int32_t* p, int n) noexcept {
        uint64_t h =
            0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(static_cast<uint32_t>(n));
        for (int i = 0; i < n; ++i) {
            uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(p[i])) +
                         0x9e3779b97f4a7c15ULL;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
            v ^= v >> 31;
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h == 0 ? 1ULL : h;
    }

private:
    struct Slot {
        uint64_t key = 0;
        int64_t pos = -1;     ///< logical position of token following matched n-gram
        uint16_t hits = 0;    ///< agreeing observations for same continuation token
        uint8_t order = 0;    ///< n-gram length (2..kMaxOrder)
        uint8_t used = 0;
    };

    static size_t normalize_pow2(size_t n) noexcept {
        if (n < 16) n = 16;
        size_t p = 16;
        while (p < n && p < (size_t{1} << 24)) p <<= 1;
        return p;
    }

    void push_token(int32_t tok) {
        if (ring_capacity_ > 0) {
            ring_[static_cast<size_t>(total_tokens_) % ring_capacity_] = tok;
        } else {
            unbounded_.push_back(tok);
        }
        ++total_tokens_;
    }

    int32_t token_at(int64_t logical_pos) const noexcept {
        if (ring_capacity_ > 0) {
            return ring_[static_cast<size_t>(logical_pos) % ring_capacity_];
        }
        return unbounded_[static_cast<size_t>(logical_pos)];
    }

    bool slot_stale(const Slot& s) const noexcept {
        if (s.used == 0) return true;
        return s.pos < oldest_valid_pos() + static_cast<int64_t>(s.order) ||
               s.pos >= total_tokens_;
    }

    void index_at(int64_t next_pos) {
        const int64_t min_valid = oldest_valid_pos();
        if (next_pos <= min_valid || next_pos >= total_tokens_) return;
        const int32_t next_tok = token_at(next_pos);
        const int max_ord = static_cast<int>(
            (std::min<int64_t>)(kMaxOrder, next_pos - min_valid));
        int32_t ctx_buf[kMaxOrder];
        for (int ord = min_order_; ord <= max_ord; ++ord) {
            for (int i = 0; i < ord; ++i) {
                ctx_buf[i] = token_at(next_pos - ord + i);
            }
            const uint64_t key = hash_ngram(ctx_buf, ord);
            const size_t base = static_cast<size_t>(key) & table_mask_;
            size_t victim = base;
            bool found = false;
            for (size_t p = 0; p < kMaxProbes; ++p) {
                const size_t idx = (base + p) & table_mask_;
                Slot& s = table_[idx];
                if (s.used == 0 || slot_stale(s)) {
                    if (s.used != 0) ++evicted_slots_;
                    s.key = key;
                    s.pos = next_pos;
                    s.hits = 1;
                    s.order = static_cast<uint8_t>(ord);
                    s.used = 1;
                    found = true;
                    break;
                }
                if (s.key == key && s.order == static_cast<uint8_t>(ord)) {
                    const bool same_next =
                        s.pos >= min_valid && s.pos < total_tokens_ &&
                        token_at(s.pos) == next_tok;
                    s.hits = same_next
                                 ? static_cast<uint16_t>((std::min<uint32_t>)(
                                       65535u, static_cast<uint32_t>(s.hits) + 1u))
                                 : uint16_t{1};
                    s.pos = next_pos;
                    found = true;
                    break;
                }
                if (s.pos < table_[victim].pos) victim = idx;
            }
            if (!found) {
                Slot& s = table_[victim];
                if (s.used != 0) ++evicted_slots_;
                s.key = key;
                s.pos = next_pos;
                s.hits = 1;
                s.order = static_cast<uint8_t>(ord);
                s.used = 1;
            }
        }
    }

    bool match_at(int64_t pos, const int32_t* ctx, int ctx_len,
                  int ord) const noexcept {
        if (ord <= 0 || ctx_len < ord) return false;
        if (pos < oldest_valid_pos() + ord || pos >= total_tokens_) {
            return false;
        }
        const int32_t* tail = ctx + (ctx_len - ord);
        for (int i = 0; i < ord; ++i) {
            if (token_at(pos - ord + i) != tail[i]) return false;
        }
        return true;
    }

    int min_order_ = kDefaultMinOrder;
    size_t table_size_ = kDefaultTableSize;
    size_t table_mask_ = kDefaultTableSize - 1;
    size_t ring_capacity_ = kDefaultRingCapacity;
    int64_t total_tokens_ = 0;
    int64_t evicted_slots_ = 0;
    std::vector<int32_t> ring_;
    std::vector<int32_t> unbounded_;
    std::vector<Slot> table_;
};

// ============================================================================
// 3. CopyIndex, EditCopy, and CopyEditDrafter
// ============================================================================

/// 4-token hash-chain index over the token history (prompt + committed output).
class CopyIndex {
public:
    static constexpr int kGram = 4;

    void reset(int capacity_tokens) {
        const size_t cap = static_cast<size_t>((std::max)(capacity_tokens, 64));
        constexpr size_t kMaxBuckets = size_t{1} << 26;
        size_t want = 1024;
        while (want < kMaxBuckets && want < cap * 2) want <<= 1;
        if (head_.size() != want) {
            head_.assign(want, -1);
            mask_ = static_cast<uint32_t>(want - 1);
        } else {
            std::fill(head_.begin(), head_.end(), -1);
        }
        if (prev_.size() < cap) prev_.resize(cap);
        upto_ = 0;
    }

    void index_upto(const int32_t* tokens, int end) {
        if (tokens == nullptr || end <= upto_) return;
        if (static_cast<size_t>(end) > prev_.size()) {
            const size_t doubled = (prev_.size() <= static_cast<size_t>((std::numeric_limits<int>::max)() / 2))
                                       ? (prev_.size() * 2)
                                       : static_cast<size_t>((std::numeric_limits<int>::max)());
            reset((std::max)(end, static_cast<int>(doubled)));
        }
        for (; upto_ < end; ++upto_) {
            if (upto_ < kGram - 1) {
                prev_[static_cast<size_t>(upto_)] = -1;
                continue;
            }
            const uint32_t h = hash4(tokens + upto_ - kGram + 1) & mask_;
            prev_[static_cast<size_t>(upto_)] = head_[h];
            head_[h] = upto_;
        }
    }

    /// Earlier position `p < frontier` whose trailing 4 tokens match
    /// `tokens[frontier-3..frontier]`. Prefers the nearest place >= `after`
    /// unless its backward match is shorter than `min(best_len, 8)`.
    int find(const int32_t* tokens, int frontier, int after, int max_cand,
             int max_back, int* out_len) const noexcept {
        if (out_len != nullptr) *out_len = 0;
        if (tokens == nullptr || frontier < kGram - 1 || max_cand <= 0 ||
            max_back < kGram || head_.empty()) {
            return -1;
        }
        const uint32_t h = hash4(tokens + frontier - kGram + 1) & mask_;
        int best = -1;
        int best_len = 0;
        int cand = -1;
        int cand_len = 0;
        int c = 0;
        int64_t steps = 0;
        const int64_t max_steps = static_cast<int64_t>(max_cand) * 4;
        for (int p = head_[h]; p >= 0 && c < max_cand && steps < max_steps;
             p = prev_[static_cast<size_t>(p)], ++steps) {
            if (p >= frontier) continue;
            int l = 0;
            while (l < max_back && p - l >= 0 &&
                   tokens[p - l] == tokens[frontier - l]) {
                ++l;
            }
            if (l < kGram) continue;
            ++c;
            if (l > best_len) {
                best_len = l;
                best = p;
            }
            if (after >= 0 && p >= after) {
                cand = p;
                cand_len = l;
            }
        }
        if (cand >= 0 && cand_len >= (std::min)(best_len, 8)) {
            if (out_len != nullptr) *out_len = cand_len;
            return cand;
        }
        if (out_len != nullptr) *out_len = best_len;
        return best;
    }

private:
    static uint32_t hash4(const int32_t* s) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int k = 0; k < kGram; ++k) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(s[k]));
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= h >> 29;
        }
        return static_cast<uint32_t>(h >> 32);
    }

    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    uint32_t mask_ = 0;
    int upto_ = 0;
};

/// Online pattern edit learner & predictor (literal replacements, insertions /
/// deletions, 1/2-slot variable capture & swap, affine +-4 progressions).
class EditCopy {
public:
    static constexpr int kGap = 8;
    static constexpr int kAnchor = 4;
    static constexpr int kRuleLimit = 16;
    static constexpr int kKeptRatio = 4;
    static constexpr int kMissLimit = 2;
    static constexpr int kMaxSlots = 2;
    static constexpr int kMaxDelta = 4;

    explicit EditCopy(int input_end = 0) : input_end_(input_end) {}

    void reset(int input_end) {
        rules_.fill(Rule{});
        used_ = 0;
        input_end_ = input_end;
        source_ = -1;
        output_ = -1;
        literal_ = 0;
        run_ = 0;
        prop_rule_ = -1;
        prop_src_ = -1;
    }

    void advance(const std::vector<int32_t>& ids, int end, int raw_next) {
        const int n_ids = static_cast<int>(ids.size());
        if (end < 0) return;
        if (end > n_ids) end = n_ids;
        if (input_end_ > n_ids) input_end_ = n_ids;
        if (input_end_ < 0) input_end_ = 0;
        if (source_ >= 0) {
            while (source_ < input_end_ && output_ < end) {
                if (ids[static_cast<size_t>(source_)] ==
                    ids[static_cast<size_t>(output_)]) {
                    ++source_;
                    ++output_;
                    literal_ = (std::min)(kAnchor, literal_ + 1);
                    ++run_;
                    if (used_ > 0) observe_kept(ids);
                    continue;
                }
                int ds = -1;
                int dout = -1;
                for (int cost = 1; cost <= kGap * 2 && ds < 0; ++cost) {
                    for (int s = (std::max)(0, cost - kGap);
                         s <= (std::min)(kGap, cost); ++s) {
                        const int o = cost - s;
                        if (source_ + s + kAnchor > input_end_ ||
                            output_ + o + kAnchor > end) {
                            continue;
                        }
                        if (std::equal(ids.begin() + source_ + s,
                                       ids.begin() + source_ + s + kAnchor,
                                       ids.begin() + output_ + o)) {
                            ds = s;
                            dout = o;
                            break;
                        }
                    }
                }
                if (ds >= 0) {
                    if (literal_ >= kAnchor) observe_edit(ids, ds, dout);
                    source_ += ds;
                    output_ += dout;
                    literal_ = 0;
                    run_ = 0;
                    continue;
                }
                if (end - output_ < kGap + kAnchor) return;
                source_ = -1;
                break;
            }
            if (source_ >= 0 && source_ < input_end_) return;
        }
        source_ = -1;
        if (end - input_end_ >= kAnchor && raw_next >= kAnchor &&
            raw_next < input_end_) {
            source_ = raw_next;
            output_ = end;
            literal_ = kAnchor;
            run_ = kAnchor;
        }
    }

    void missed() {
        if (prop_rule_ < 0 || prop_rule_ >= used_) return;
        Rule& r = rules_[static_cast<size_t>(prop_rule_)];
        if (r.miss_src != prop_src_) {
            ++r.miss_run;
            r.miss_src = prop_src_;
            r.last = prop_src_;
        }
        prop_rule_ = -1;
    }

    void hit() {
        if (prop_rule_ >= 0 && prop_rule_ < used_) {
            rules_[static_cast<size_t>(prop_rule_)].miss_run = 0;
        }
        prop_rule_ = -1;
    }

    /// Replay from the current alignment cursor, verifying uncommitted tokens
    /// up to `end` and emitting up to `limit` predicted continuation tokens
    /// into `out`. Returns index of the first rule-predicted edit, or -1.
    int propose(const std::vector<int32_t>& ids, int end, int limit,
                std::vector<int32_t>& out) const {
        out.clear();
        prop_rule_ = -1;
        const int n_ids = static_cast<int>(ids.size());
        if (end < 0) return -1;
        if (end > n_ids) end = n_ids;
        const int eff_in = (std::min)(input_end_, n_ids);
        if (source_ < 0 || limit <= 0 ||
            std::none_of(rules_.begin(), rules_.begin() + used_,
                         [](const Rule& r) { return r.usable(); })) {
            return -1;
        }
        int s = source_;
        int o = output_;
        int first_edit = -1;
        std::array<int32_t, kGap + 1> rendered{};
        while (s < eff_in && static_cast<int>(out.size()) < limit) {
            int32_t caps[kMaxSlots]{};
            const int ri = match(ids, s, caps);
            const Rule* rule =
                ri >= 0 ? &rules_[static_cast<size_t>(ri)] : nullptr;
            const int32_t* data = nullptr;
            int count = 1;
            if (rule != nullptr) {
                eval_rule_to(*rule, caps, rendered);
                data = rendered.data();
                count = rule->nt;
            } else {
                data = &ids[static_cast<size_t>(s)];
                count = 1;
            }
            for (int j = 0; j < count && static_cast<int>(out.size()) < limit;
                 ++j) {
                if (o < end) {
                    if (ids[static_cast<size_t>(o++)] != data[j]) {
                        out.clear();
                        return -1;
                    }
                } else {
                    if (rule != nullptr && first_edit < 0) {
                        first_edit = static_cast<int>(out.size());
                        prop_rule_ = ri;
                        prop_src_ = s;
                    }
                    out.push_back(data[j]);
                }
            }
            s += rule != nullptr ? rule->nf : 1;
        }
        return (o == end) ? first_edit : -1;
    }

    int usable_rule_count() const {
        return static_cast<int>(
            std::count_if(rules_.begin(), rules_.begin() + used_,
                          [](const Rule& r) { return r.usable(); }));
    }

private:
    struct OutElem {
        int32_t lit = 0;
        int16_t slot_idx = -1;  // -1: literal; 0: $1; 1: $2
        int16_t delta = 0;      // emitted token = captured[slot_idx] + delta
    };

    struct Rule {
        std::array<int32_t, kGap + 1> from{};
        std::array<int16_t, kGap + 1> from_slot_id{};
        int nf = 0;
        int n_slots = 0;
        std::array<OutElem, kGap + 1> to{};
        int nt = 0;
        int score = 0;
        int last = -1;
        int n_edit = 0;
        int n_kept = 0;
        int miss_run = 0;
        int miss_src = -1;

        bool usable() const noexcept {
            return score >= 2 && n_kept * kKeptRatio <= n_edit &&
                   miss_run < kMissLimit;
        }
    };

    bool match_rule(const Rule& r, const std::vector<int32_t>& ids, int at,
                    int32_t (&caps)[kMaxSlots]) const noexcept {
        const int lim = (std::min)(input_end_, static_cast<int>(ids.size()));
        if (r.nf <= 0 || at < 0 || at > lim || r.nf > lim - at) return false;
        for (int k = 0; k < r.nf; ++k) {
            const int sid = static_cast<int>(r.from_slot_id[static_cast<size_t>(k)]);
            const size_t pos = static_cast<size_t>(at) + static_cast<size_t>(k);
            if (sid >= 0) {
                caps[static_cast<unsigned>(sid)] = ids[pos];
            } else if (ids[pos] != r.from[static_cast<size_t>(k)]) {
                return false;
            }
        }
        return true;
    }

    static void eval_rule_to(const Rule& r, const int32_t (&caps)[kMaxSlots],
                             std::array<int32_t, kGap + 1>& rendered) noexcept {
        for (int k = 0; k < r.nt; ++k) {
            const OutElem& e = r.to[static_cast<size_t>(k)];
            const int slot = static_cast<int>(e.slot_idx);
            rendered[static_cast<size_t>(k)] =
                (slot >= 0)
                    ? static_cast<int32_t>(
                          static_cast<int64_t>(caps[static_cast<unsigned>(slot)]) +
                          static_cast<int64_t>(e.delta))
                    : e.lit;
        }
    }

    int match(const std::vector<int32_t>& ids, int at,
              int32_t (&best_caps)[kMaxSlots]) const noexcept {
        int best = -1;
        int best_lit_count = -1;
        for (int i = 0; i < used_; ++i) {
            const Rule& r = rules_[static_cast<size_t>(i)];
            if (!r.usable()) continue;
            int32_t caps[kMaxSlots]{};
            if (!match_rule(r, ids, at, caps)) continue;
            const int lit_cnt = r.nf - r.n_slots;
            if (best < 0 || r.nf > rules_[static_cast<size_t>(best)].nf ||
                (r.nf == rules_[static_cast<size_t>(best)].nf &&
                 lit_cnt > best_lit_count) ||
                (r.nf == rules_[static_cast<size_t>(best)].nf &&
                 lit_cnt == best_lit_count &&
                 r.score > rules_[static_cast<size_t>(best)].score)) {
                best = i;
                best_lit_count = lit_cnt;
                best_caps[0] = caps[0];
                best_caps[1] = caps[1];
            }
        }
        return best;
    }

    static bool try_generalize_literal_rule(Rule& r, const int32_t* src_new,
                                            const int32_t* out_new,
                                            int src_pos) noexcept {
        if (r.n_slots > 0) return false;
        int diff_pos[kMaxSlots]{};
        int n_diff = 0;
        for (int k = 0; k < r.nf; ++k) {
            if (r.from[static_cast<size_t>(k)] != src_new[k]) {
                if (n_diff >= kMaxSlots) return false;
                diff_pos[n_diff++] = k;
            }
        }
        if (n_diff == 0 || r.nf - n_diff < 1) return false;

        int32_t old_caps[kMaxSlots]{};
        int32_t new_caps[kMaxSlots]{};
        for (int s = 0; s < n_diff; ++s) {
            old_caps[s] = r.from[static_cast<size_t>(diff_pos[s])];
            new_caps[s] = src_new[diff_pos[s]];
        }

        std::array<OutElem, kGap + 1> cand_to{};
        for (int k = 0; k < r.nt; ++k) {
            const int32_t old_y = r.to[static_cast<size_t>(k)].lit;
            const int32_t new_y = out_new[k];
            if (old_y == new_y) {
                cand_to[static_cast<size_t>(k)] = OutElem{old_y, -1, 0};
                continue;
            }
            bool mapped = false;
            for (int s = 0; s < n_diff; ++s) {
                const int64_t d_old =
                    static_cast<int64_t>(old_y) - static_cast<int64_t>(old_caps[s]);
                const int64_t d_new =
                    static_cast<int64_t>(new_y) - static_cast<int64_t>(new_caps[s]);
                if (d_old == d_new && d_old >= -kMaxDelta && d_old <= kMaxDelta) {
                    cand_to[static_cast<size_t>(k)] =
                        OutElem{0, static_cast<int16_t>(s),
                                static_cast<int16_t>(d_old)};
                    mapped = true;
                    break;
                }
            }
            if (!mapped) return false;
        }

        r.from_slot_id.fill(-1);
        for (int s = 0; s < n_diff; ++s) {
            r.from_slot_id[static_cast<size_t>(diff_pos[s])] =
                static_cast<int16_t>(s);
        }
        r.n_slots = n_diff;
        r.to = cand_to;
        r.score = (std::min)(7, r.score + 1);
        ++r.n_edit;
        r.miss_run = (std::max)(0, r.miss_run - 1);
        r.last = src_pos;
        return true;
    }

    void observe_edit(const std::vector<int32_t>& ids, int ns, int no) {
        if (ns == 0 || no == 0) {
            if (source_ + ns < input_end_ &&
                output_ + no < static_cast<int>(ids.size())) {
                ++ns;
                ++no;
            } else {
                return;
            }
        }
        if (ns > kGap + 1 || no > kGap + 1) return;

        const int32_t* src_ptr = ids.data() + source_;
        const int32_t* out_ptr = ids.data() + output_;

        for (int i = 0; i < used_; ++i) {
            Rule& r = rules_[static_cast<size_t>(i)];
            if (r.nf != ns) continue;
            int32_t caps[kMaxSlots]{};
            if (!match_rule(r, ids, source_, caps)) continue;
            std::array<int32_t, kGap + 1> rendered{};
            eval_rule_to(r, caps, rendered);
            if (r.nt == no &&
                std::equal(rendered.begin(), rendered.begin() + no, out_ptr)) {
                if (r.last != source_) {
                    r.score = (std::min)(7, r.score + 1);
                    ++r.n_edit;
                    r.miss_run = (std::max)(0, r.miss_run - 1);
                }
                r.last = source_;
                return;
            }
            if (r.n_slots == 0 && r.last != source_) {
                r.score = (std::max)(0, r.score - 1);
            }
        }

        for (int i = 0; i < used_; ++i) {
            Rule& r = rules_[static_cast<size_t>(i)];
            if (r.nf == ns && r.nt == no && r.last != source_) {
                if (try_generalize_literal_rule(r, src_ptr, out_ptr, source_)) {
                    return;
                }
            }
        }

        int slot = -1;
        if (used_ < kRuleLimit) {
            slot = used_++;
        } else {
            for (int i = 0; i < used_; ++i) {
                if (!rules_[static_cast<size_t>(i)].usable()) {
                    slot = i;
                    break;
                }
            }
            if (slot < 0) return;
        }
        Rule& nr = rules_[static_cast<size_t>(slot)];
        nr = Rule{};
        nr.nf = ns;
        nr.nt = no;
        nr.n_slots = 0;
        nr.from_slot_id.fill(-1);
        std::copy_n(src_ptr, ns, nr.from.begin());
        for (int k = 0; k < no; ++k) {
            nr.to[static_cast<size_t>(k)] = OutElem{out_ptr[k], -1, 0};
        }
        nr.score = 1;
        nr.last = source_;
        nr.n_edit = 1;
    }

    void observe_kept(const std::vector<int32_t>& ids) {
        for (int i = 0; i < used_; ++i) {
            Rule& r = rules_[static_cast<size_t>(i)];
            if (run_ < kAnchor + r.nf || source_ - r.nf < 0) continue;
            int32_t caps[kMaxSlots]{};
            if (match_rule(r, ids, source_ - r.nf, caps)) ++r.n_kept;
        }
    }

    std::array<Rule, kRuleLimit> rules_{};
    int used_ = 0;
    int input_end_ = 0;
    int source_ = -1;
    int output_ = -1;
    int literal_ = 0;
    int run_ = 0;
    mutable int prop_rule_ = -1;
    mutable int prop_src_ = -1;
};

/// Configuration for `CopyEditDrafter` (strict opt-in default OFF).
struct CopyEditConfig {
    bool enabled = kCopyDraftPackDefaultEnabled;
    bool enable_copy_index = true;
    bool enable_edit_copy = true;
};

/// Shared per-request copy + pattern-edit drafter over CopyIndex and EditCopy.
/// Strictly opt-in: default-constructed instances remain OFF until enabled.
class CopyEditDrafter {
public:
    struct Proposal {
        std::vector<int32_t> tokens;  ///< Linear-Only 1D token continuation
        int match_len = 0;    ///< backward match length (capped at 8; >= 6 for edits)
        int first_edit = -1;  ///< offset of first rule-predicted edit (-1 for copy)
        int source_pos = -1;  ///< source index in history of first copied token
        bool is_edit = false;
        bool linear_only = true;
        int branch_factor = 1;
    };

    struct Stats {
        int64_t cursor_hits = 0;
        int64_t copy_proposals = 0;
        int64_t edit_proposals = 0;
        int64_t edit_hits = 0;
        int64_t edit_accepted = 0;
    };

    explicit CopyEditDrafter(CopyEditConfig cfg = {}) : cfg_(cfg) {}

    void configure(CopyEditConfig cfg) noexcept { cfg_ = cfg; }
    bool enabled() const noexcept { return cfg_.enabled; }
    bool copy_index_active() const noexcept {
        return cfg_.enabled && cfg_.enable_copy_index;
    }
    bool edit_copy_active() const noexcept {
        return cfg_.enabled && cfg_.enable_edit_copy;
    }

    void reset(const int32_t* prompt, size_t n_prompt,
               int max_extra_tokens = 4096) {
        if (prompt != nullptr && n_prompt > 0) {
            ids_.assign(prompt, prompt + n_prompt);
        } else {
            ids_.clear();
            n_prompt = 0;
        }
        input_end_ = static_cast<int>(n_prompt);
        const int64_t cap64 = static_cast<int64_t>(n_prompt) +
                              static_cast<int64_t>((std::max)(64, max_extra_tokens));
        const int cap = static_cast<int>(
            (std::min)(cap64, static_cast<int64_t>((std::numeric_limits<int>::max)())));
        index_.reset(cap);
        edit_.reset(input_end_);
        cur_ = -1;
        last_src_ = -1;
        last_src_at_ = -1;
        edit_pause_ = 0;
        edit_p_ = 0.0;
        edit_last_ = false;
        stats_ = Stats{};
    }

    void append(const int32_t* tokens, size_t n) {
        if (tokens == nullptr || n == 0) return;
        ids_.insert(ids_.end(), tokens, tokens + n);
    }

    void append(int32_t tok) { append(&tok, 1); }

    /// Propose up to `max_k` continuation tokens (or up to `wide_cap`).
    /// Returns an empty proposal when disabled (default OFF).
    Proposal propose(int max_k, int wide_cap = 64) {
        Proposal res;
        if (!cfg_.enabled || ids_.empty() || max_k <= 0) return res;
        const int frontier = static_cast<int>(ids_.size()) - 1;
        const int cap = (std::max)(max_k, wide_cap);

        std::vector<int32_t> copy_toks;
        int copy_src = -1;
        const int copy_match = copy_lookup(frontier, copy_toks, cap, copy_src);

        if (edit_copy_active()) {
            edit_.advance(ids_, frontier + 1, copy_match >= 6 ? copy_src : -1);
            if (edit_pause_ > 0) {
                --edit_pause_;
            } else {
                std::vector<int32_t> edited;
                const int edit_first =
                    edit_.propose(ids_, frontier + 1, cap, edited);
                if (edit_first >= 0 && !edited.empty()) {
                    res.tokens = std::move(edited);
                    res.match_len = (std::max)(copy_match, 6);
                    res.first_edit = edit_first;
                    res.source_pos = copy_src;
                    res.is_edit = true;
                    res.linear_only = true;
                    res.branch_factor = 1;
                    ++stats_.edit_proposals;
                    return res;
                }
            }
        }

        if (copy_match > 0 && !copy_toks.empty()) {
            res.tokens = std::move(copy_toks);
            res.match_len = copy_match;
            res.first_edit = -1;
            res.source_pos = copy_src;
            res.is_edit = false;
            res.linear_only = true;
            res.branch_factor = 1;
            ++stats_.copy_proposals;
        }
        return res;
    }

    /// Observe verification outcome: updates copy cursor, EditCopy hit/miss
    /// counters, and edit acceptance EMA.
    void observe(int accepted, int proposed, const Proposal& prop) {
        (void) proposed;
        if (!cfg_.enabled) return;
        if (prop.is_edit) {
            stats_.edit_accepted += accepted;
            const bool took_edit =
                prop.first_edit >= 0 && accepted > prop.first_edit;
            edit_p_ += ((took_edit ? 1.0 : 0.0) - edit_p_) / 8.0;
            edit_last_ = took_edit;
            if (took_edit) {
                ++stats_.edit_hits;
                edit_.hit();
            } else {
                edit_pause_ = 3;
                if (accepted == prop.first_edit) edit_.missed();
            }
        }
        const int end = static_cast<int>(ids_.size());
        if (accepted < 0 || accepted >= end) {
            cur_ = -1;
            return;
        }
        const int n_emitted = accepted + 1;
        const int start_emitted = end - n_emitted;
        if (prop.source_pos >= 0 && start_emitted >= 0 &&
            prop.source_pos < end) {
            int k = 0;
            while (k < n_emitted && prop.source_pos + k < end &&
                   ids_[static_cast<size_t>(prop.source_pos) +
                        static_cast<size_t>(k)] ==
                       ids_[static_cast<size_t>(start_emitted) +
                            static_cast<size_t>(k)]) {
                ++k;
            }
            if (k == n_emitted) {
                cur_ = prop.source_pos + n_emitted;
            } else {
                cur_ = -1;
                last_src_ = prop.source_pos + k;
                last_src_at_ = start_emitted + k;
            }
        } else {
            cur_ = -1;
        }
    }

    double edit_hit_rate() const noexcept { return edit_p_; }
    bool edit_last_hit() const noexcept { return edit_last_; }
    int usable_rules() const { return edit_.usable_rule_count(); }
    const Stats& stats() const noexcept { return stats_; }
    const std::vector<int32_t>& history() const noexcept { return ids_; }

private:
    int copy_lookup(int frontier, std::vector<int32_t>& chain, int max_k,
                    int& out_src) {
        chain.clear();
        out_src = -1;
        if (!copy_index_active() || max_k <= 0 ||
            frontier < CopyIndex::kGram - 1) {
            return 0;
        }
        int p = -1;
        int len = 0;
        if (cur_ > 0 && cur_ <= frontier &&
            ids_[static_cast<size_t>(cur_ - 1)] ==
                ids_[static_cast<size_t>(frontier)]) {
            const int q = cur_ - 1;
            int l = 0;
            while (l < 64 && q - l >= 0 &&
                   ids_[static_cast<size_t>(q - l)] ==
                       ids_[static_cast<size_t>(frontier - l)]) {
                ++l;
            }
            if (l >= CopyIndex::kGram) {
                p = q;
                len = l;
                ++stats_.cursor_hits;
            }
        }
        if (p < 0) {
            index_.index_upto(ids_.data(), frontier);
            const int after =
                (last_src_ >= 0 && frontier - last_src_at_ <= 256) ? last_src_
                                                                   : -1;
            p = index_.find(ids_.data(), frontier, after, 256, 64, &len);
        }
        if (p < 0 || len < CopyIndex::kGram) return 0;
        if (max_k > 0) chain.reserve(static_cast<size_t>(max_k));
        for (int q = p + 1;
             q <= frontier && static_cast<int>(chain.size()) < max_k; ++q) {
            chain.push_back(ids_[static_cast<size_t>(q)]);
        }
        if (chain.empty()) return 0;
        out_src = p + 1;
        return (std::min)(len, 8);
    }

    CopyEditConfig cfg_{};
    std::vector<int32_t> ids_;
    CopyIndex index_;
    EditCopy edit_;
    int input_end_ = 0;
    int cur_ = -1;
    int last_src_ = -1;
    int last_src_at_ = -1;
    int edit_pause_ = 0;
    double edit_p_ = 0.0;
    bool edit_last_ = false;
    Stats stats_{};
};

// ============================================================================
// 4. WideCopy (32/48/64 Linear Wide Copy Pass & Auto-Calibration)
// ============================================================================

inline constexpr uint32_t kWideMask32 = 1u << 0;
inline constexpr uint32_t kWideMask48 = 1u << 1;
inline constexpr uint32_t kWideMask64 = 1u << 2;
inline constexpr int kWideCopyMaxTokens = 64;

/// Result of startup bitwise width-invariance and latency calibration.
struct WideCalibResult {
    bool calibrated = false;
    uint32_t width_mask = 0;       ///< bit 0 = 32, bit 1 = 48, bit 2 = 64
    int max_exact_width = 1;       ///< largest exact sub-window width
    std::array<double, 4> t_ms{};  ///< calibrated pass time (ms): base, 32, 48, 64
    int mismatches = 0;
};

/// Host-side callback-driven bitwise width-invariance calibration.
/// Strictly opt-in: returns uncalibrated empty result when `opt_in_enabled` is
/// false (zero GPU/SYCL dependency).
inline WideCalibResult calibrate_wide_copy(
    bool opt_in_enabled, bool run_calib, int max_t, int64_t max_cells,
    int32_t vocab_size,
    const std::function<bool(const int32_t* toks, int n, int64_t pos0,
                             int32_t* out, std::string& err)>& run_chunk,
    const std::function<bool(std::string& err)>& reset_fn, std::string& err) {
    WideCalibResult res;
    if (!opt_in_enabled || max_t < 2 || max_cells < kWideCopyMaxTokens + 8 ||
        vocab_size < 4) {
        return res;
    }
    if (!run_calib) {
        res.calibrated = true;
        res.max_exact_width = max_t;
        res.width_mask = kWideMask32 | kWideMask48 | kWideMask64;
        res.t_ms = {1.0, 1.85, 2.75, 3.65};
        return res;
    }
    if (!run_chunk || !reset_fn) {
        err = "wide_copy calibration callbacks missing";
        return res;
    }

    using Clock = std::chrono::steady_clock;
    constexpr int kProbeLen = kWideCopyMaxTokens;
    std::array<int32_t, kProbeLen> probe{};
    const int32_t span =
        (std::max<int32_t>)(1, (std::min<int32_t>)(vocab_size - 2, 1024));
    uint32_t rng = 0x13579BDFu;
    for (int i = 0; i < kProbeLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        probe[static_cast<size_t>(i)] =
            1 + static_cast<int32_t>((rng >> 8) % static_cast<uint32_t>(span));
    }

    // 1. Reference pass at width 1 (ground-truth greedy argmax).
    std::array<int32_t, kProbeLen> ref_out{};
    ref_out.fill(-1);
    if (!reset_fn(err)) return res;
    for (int i = 0; i < kProbeLen; ++i) {
        if (!run_chunk(&probe[static_cast<size_t>(i)], 1, i,
                       &ref_out[static_cast<size_t>(i)], err)) {
            std::string ign;
            (void) reset_fn(ign);
            return res;
        }
        if (i + 1 < kProbeLen && ref_out[static_cast<size_t>(i)] >= 0 &&
            ref_out[static_cast<size_t>(i)] < vocab_size) {
            probe[static_cast<size_t>(i) + 1] = ref_out[static_cast<size_t>(i)];
        }
    }

    // 2. Check candidate sub-window widths for 100% bitwise argmax identity.
    std::array<int, 3> cand_widths{};
    size_t n_cand_widths = 0;
    if (max_t >= 4) cand_widths[n_cand_widths++] = 4;
    if (max_t >= 8) cand_widths[n_cand_widths++] = 8;
    if (max_t > 8) cand_widths[n_cand_widths++] = max_t;

    int best_exact = 1;
    double base_chunk_ms = 0.0;
    std::array<int32_t, kProbeLen> got{};
    got.fill(-1);

    for (size_t wi = 0; wi < n_cand_widths; ++wi) {
        const int w = cand_widths[wi];
        if (!reset_fn(err)) return res;
        const auto t0 = Clock::now();
        for (int p = 0; p < kProbeLen; p += w) {
            const int n = (std::min)(w, kProbeLen - p);
            if (!run_chunk(probe.data() + p, n, p, got.data() + p, err)) {
                std::string ign;
                (void) reset_fn(ign);
                return res;
            }
        }
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        int diff = 0;
        for (int i = 0; i < kProbeLen; ++i) {
            diff += (got[static_cast<size_t>(i)] !=
                     ref_out[static_cast<size_t>(i)])
                        ? 1
                        : 0;
        }
        if (diff == 0) {
            best_exact = w;
            const int chunks = (kProbeLen + w - 1) / w;
            base_chunk_ms = ms / static_cast<double>(chunks);
        } else {
            res.mismatches += diff;
        }
    }

    res.calibrated = true;
    res.max_exact_width = best_exact;

    // 3. Time wide copy passes (32 / 48 / 64) using verified exact sub-window.
    if (best_exact >= 4) {
        const int base_w = best_exact;
        auto time_wide = [&](int W, double& out_ms, int& out_diff) -> bool {
            if (!reset_fn(err)) return false;
            const auto t0 = Clock::now();
            for (int p = 0; p < W; p += base_w) {
                const int n = (std::min)(base_w, W - p);
                if (!run_chunk(probe.data() + p, n, p, got.data() + p, err)) {
                    return false;
                }
            }
            out_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0)
                    .count();
            out_diff = 0;
            for (int i = 0; i < W; ++i) {
                out_diff += (got[static_cast<size_t>(i)] !=
                             ref_out[static_cast<size_t>(i)])
                                ? 1
                                : 0;
            }
            return true;
        };

        const double t_base = (std::max)(0.05, base_chunk_ms);
        double t32 = 0.0;
        double t48 = 0.0;
        double t64 = 0.0;
        int d32 = 0;
        int d48 = 0;
        int d64 = 0;
        if (time_wide(32, t32, d32) && time_wide(48, t48, d48) &&
            time_wide(64, t64, d64)) {
            res.t_ms[0] = t_base;
            res.t_ms[1] = (std::max)(0.05, t32);
            res.t_ms[2] = (std::max)(0.05, t48);
            res.t_ms[3] = (std::max)(0.05, t64);
            res.mismatches += d32 + d48 + d64;
            if (d32 == 0) res.width_mask |= kWideMask32;
            if (d48 == 0) res.width_mask |= kWideMask48;
            if (d64 == 0) res.width_mask |= kWideMask64;
        }
    }

    if (!reset_fn(err)) return res;
    return res;
}

/// Per-request adaptive controller for 32/48/64-token Linear Wide Copy Passes.
/// Strictly opt-in: default-constructed instances remain OFF.
class WideCopyController {
public:
    struct Stats {
        int64_t wide_passes = 0;
        int64_t wide_tokens = 0;
        int64_t wide_full = 0;
        int64_t backoffs = 0;
    };

    explicit WideCopyController(const WideCalibResult& calib = {},
                                int base_width = 16,
                                bool opt_in_enabled = kCopyDraftPackDefaultEnabled) {
        configure(calib, base_width, opt_in_enabled);
    }

    void configure(const WideCalibResult& calib, int base_width,
                   bool opt_in_enabled) {
        enabled_ = opt_in_enabled && calib.calibrated &&
                   calib.width_mask != 0 && base_width >= 4;
        width_mask_ = enabled_ ? calib.width_mask : 0u;
        base_width_ = (std::max)(2, base_width);
        if (std::isfinite(calib.t_ms[0]) && calib.t_ms[0] > 0.0 &&
            std::isfinite(calib.t_ms[1]) && calib.t_ms[1] > 0.0 &&
            std::isfinite(calib.t_ms[2]) && calib.t_ms[2] > 0.0 &&
            std::isfinite(calib.t_ms[3]) && calib.t_ms[3] > 0.0) {
            t_ms_ = calib.t_ms;
        }
        reset_request();
    }

    void reset_request() {
        wide_need_ = 1;
        wide_run_ = 0;
        wst_tok_ = 0.0;
        wst_ms_ = 0.0;
        wide_k_ = 0;
        wpv_tok_ = 0.0;
        wpv_ms_ = 0.0;
        wpv_k_ = 0;
        stats_ = Stats{};
    }

    bool active() const noexcept { return enabled_ && width_mask_ != 0; }
    uint32_t width_mask() const noexcept { return enabled_ ? width_mask_ : 0u; }
    int base_width() const noexcept { return base_width_; }
    int wide_need() const noexcept { return wide_need_; }
    int wide_run() const noexcept { return wide_run_; }

    /// Choose total linear window rows (1 + drafts) for a pure copy proposal.
    /// Returns 32, 48, or 64 when escalating, or 0 to stay at base width.
    int choose_copy_width(int avail_drafts, int room) const noexcept {
        if (!active() || wide_run_ < wide_need_) return 0;
        const int lim = (std::min)(avail_drafts, room - 1);
        if ((width_mask_ & kWideMask64) && lim >= 63) return 64;
        if ((width_mask_ & kWideMask48) && lim >= 47) return 48;
        if ((width_mask_ & kWideMask32) && lim >= 31) return 32;
        return 0;
    }

    /// Choose total linear window rows (1 + drafts) for a pattern-edit proposal.
    int choose_edit_width(int avail_drafts, int first_edit, double edit_hit_rate,
                          bool edit_last_hit, int room) const noexcept {
        if (!active() || first_edit < 0) return 0;
        const int lim = (std::min)(avail_drafts, room - 1);
        if ((width_mask_ & kWideMask64) && lim >= 63 && first_edit < 63 &&
            edit_width_pays(64, first_edit, edit_hit_rate, edit_last_hit)) {
            return 64;
        }
        if ((width_mask_ & kWideMask48) && lim >= 47 && first_edit < 47 &&
            edit_width_pays(48, first_edit, edit_hit_rate, edit_last_hit)) {
            return 48;
        }
        if ((width_mask_ & kWideMask32) && lim >= 31 && first_edit < 31 &&
            edit_width_pays(32, first_edit, edit_hit_rate, edit_last_hit)) {
            return 32;
        }
        return 0;
    }

    /// Observe outcome of a copy or edit pass (`rows_used` includes frontier).
    void observe(int rows_used, int accepted, int drafted, bool is_edit,
                 double pass_ms) {
        if (!enabled_ || accepted < 0 || !std::isfinite(pass_ms) || pass_ms < 0.0) return;
        const bool full = drafted > 0 && accepted == drafted;
        if (rows_used > base_width_) {
            const int slot = width_slot(rows_used);
            double& tw = t_ms_[static_cast<size_t>(slot)];
            const double tp = (std::min)(pass_ms, 2.0 * (std::max)(0.1, tw));
            tw += (tp - tw) / 8.0;
            ++stats_.wide_passes;
            stats_.wide_tokens += accepted + 1;
            if (full) ++stats_.wide_full;
            if (!is_edit) {
                wst_tok_ += static_cast<double>(accepted + 1);
                wst_ms_ += tp;
                ++wide_k_;
                if (!full || wide_k_ >= 4) {
                    const bool merge = !full && wide_k_ < 4 && wpv_k_ > 0;
                    const double tok = wst_tok_ + (merge ? wpv_tok_ : 0.0);
                    const double ms = wst_ms_ + (merge ? wpv_ms_ : 0.0);
                    const bool won =
                        tok * (std::max)(0.1, t_ms_[0]) >=
                        static_cast<double>(base_width_) * ms;
                    if (won) {
                        wide_need_ = 1;
                    } else {
                        wide_need_ = (std::min)(16, (std::max)(1, wide_need_ * 2));
                        ++stats_.backoffs;
                    }
                    if (full && won) {
                        wpv_tok_ = wst_tok_;
                        wpv_ms_ = wst_ms_;
                        wpv_k_ = wide_k_;
                    } else {
                        wpv_tok_ = 0.0;
                        wpv_ms_ = 0.0;
                        wpv_k_ = 0;
                    }
                    wst_tok_ = 0.0;
                    wst_ms_ = 0.0;
                    wide_k_ = 0;
                    if (!full || !won) wide_run_ = 0;
                }
            }
        } else {
            if (rows_used == base_width_ && pass_ms > 0.0) {
                t_ms_[0] +=
                    ((std::min)(pass_ms, 2.0 * (std::max)(0.1, t_ms_[0])) -
                     t_ms_[0]) /
                    8.0;
            }
            if (!is_edit) {
                if (full && drafted >= (std::min)(7, base_width_ - 1)) {
                    ++wide_run_;
                } else {
                    wide_run_ = 0;
                }
            }
        }
    }

    void note_non_copy() noexcept { wide_run_ = 0; }
    const Stats& stats() const noexcept { return stats_; }

private:
    static int width_slot(int W) noexcept {
        if (W >= 64) return 3;
        if (W >= 48) return 2;
        if (W >= 32) return 1;
        return 0;
    }

    bool edit_width_pays(int W, int first_edit, double edit_hit_rate,
                         bool edit_last_hit) const noexcept {
        if (!edit_last_hit || !std::isfinite(edit_hit_rate)) return false;
        const double hr = std::clamp(edit_hit_rate, 0.0, 1.0);
        const double e1 = static_cast<double>(first_edit + 1);
        const double base = static_cast<double>(base_width_);
        const double tw = t_ms_[static_cast<size_t>(width_slot(W))];
        const double tb = t_ms_[0];
        if (!(tw > 0.0) || !(tb > 0.0) || !std::isfinite(tw) || !std::isfinite(tb)) {
            return false;
        }
        const double exp_w = hr * static_cast<double>(W) + (1.0 - hr) * e1;
        const double exp_b = hr * base + (1.0 - hr) * (std::min)(base, e1);
        return exp_w * tb >= exp_b * tw;
    }

    bool enabled_ = false;
    uint32_t width_mask_ = 0;
    int base_width_ = 16;
    std::array<double, 4> t_ms_{1.0, 1.8, 2.6, 3.4};
    int wide_need_ = 1;
    int wide_run_ = 0;
    double wst_tok_ = 0.0;
    double wst_ms_ = 0.0;
    int wide_k_ = 0;
    double wpv_tok_ = 0.0;
    double wpv_ms_ = 0.0;
    int wpv_k_ = 0;
    Stats stats_{};
};

// ============================================================================
// 5. GuessGate (Adaptive Pipeline-Window Admission Control)
// ============================================================================

/// Adaptive admission gate for guessed next windows (`--pipeline-windows 2`).
/// Strictly opt-in: default-constructed instances remain OFF until enabled.
/// Once enabled and costs are measured, admits guesses when `s * p * F > C`
/// (and extensions when `s * p * F > C + E`), with backoff on misses or
/// contention and periodic exploration (`kExplore = 16`) for recovery.
class GuessGate {
public:
    static constexpr int kExplore = 16;
    static constexpr int kMin = 3;

    explicit GuessGate(double theta = 0.5,
                       bool enabled = kCopyDraftPackDefaultEnabled) noexcept
        : enabled_(enabled), theta_(std::isfinite(theta) ? theta : 0.5) {}

    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool enabled() const noexcept { return enabled_; }
    void set_theta(double theta) noexcept {
        theta_ = std::isfinite(theta) ? theta : 0.5;
    }
    double theta() const noexcept { return theta_; }

    void reset() noexcept {
        front_ = 0.0;
        ext_ = 0.0;
        back_[0] = 0.0;
        back_[1] = 0.0;
        n_front_ = 0;
        n_ext_ = 0;
        n_back_[0] = 0;
        n_back_[1] = 0;
        held_ = 0.0;
        est_ = 0.0;
        refused_ = 0;
        started_ = 0;
        held_n_ = 0;
    }

    /// Whether to draft on past this window to a guess estimated at `p`.
    bool extend(float p) const noexcept {
        if (!enabled_ || !std::isfinite(p)) return false;
        return static_cast<double>(p) >= threshold(true) ||
               (static_cast<double>(p) >= theta_ && refused_ >= kExplore - 1);
    }

    /// Whether to start that guess (counts refusals for periodic exploration).
    bool start(float p) noexcept {
        if (!enabled_ || !std::isfinite(p)) return false;
        if (static_cast<double>(p) >= threshold(false)) return true;
        if (static_cast<double>(p) < theta_) return false;
        if (++refused_ < kExplore) return false;
        refused_ = 0;
        return true;
    }

    void observe_front(double ms) noexcept { ema(front_, n_front_, ms); }
    void observe_extend(double ms) noexcept { ema(ext_, n_ext_, ms); }
    void observe_back(double ms, bool beside_guess) noexcept {
        const int b = beside_guess ? 1 : 0;
        ema(back_[b], n_back_[b], ms);
    }

    void observe_guess(float p, bool held) noexcept {
        if (!std::isfinite(p)) return;
        ++started_;
        held_n_ += held ? 1 : 0;
        held_ = held_ * kDecay + (held ? 1.0 : 0.0);
        const double p_nonneg = p > 0.0f ? static_cast<double>(p) : 0.0;
        est_ = est_ * kDecay + p_nonneg;
    }

    /// `s * p * F > C (+ E)` expressed as a threshold on `p`, or `theta_`
    /// before costs are measured.
    double threshold(bool with_extend) const noexcept {
        if (!measured(with_extend)) return theta_;
        const double est_den = est_ + kPriorN;
        if (!(est_den > 0.0) || !std::isfinite(est_den)) return 1e30;
        const double s = (held_ + kPriorN) / est_den;
        const double cost = (std::max)(0.0, back_[1] - back_[0]) +
                            (with_extend ? ext_ : 0.0);
        const double denom = s * front_;
        return (denom > 0.0 && std::isfinite(denom)) ? (cost / denom) : 1e30;
    }

    bool is_measured(bool with_extend) const noexcept {
        return measured(with_extend);
    }
    int64_t started() const noexcept { return started_; }
    int64_t held() const noexcept { return held_n_; }
    int refused() const noexcept { return refused_; }

private:
    static constexpr double kAlpha = 0.1;
    static constexpr double kDecay = 0.97;
    static constexpr double kPriorN = 4.0;

    static void ema(double& v, int& n, double x) noexcept {
        if (!std::isfinite(x) || x < 0.0) return;
        v = (n == 0) ? x : v + kAlpha * (x - v);
        n = (std::min)(n + 1, 1 << 20);
    }

    bool measured(bool with_extend) const noexcept {
        return n_front_ >= kMin && n_back_[0] >= kMin && n_back_[1] >= kMin &&
               (!with_extend || n_ext_ >= kMin);
    }

    bool enabled_ = false;
    double theta_ = 0.5;
    double front_ = 0.0;
    double ext_ = 0.0;
    double back_[2] = {0.0, 0.0};
    int n_front_ = 0;
    int n_ext_ = 0;
    int n_back_[2] = {0, 0};
    double held_ = 0.0;
    double est_ = 0.0;
    int refused_ = 0;
    int64_t started_ = 0;
    int64_t held_n_ = 0;
};

// ============================================================================
// 6. Unified RX 7800 XT CopyDraftPack Coordinator
// ============================================================================

enum class ProposalSource : uint8_t {
    None = 0,
    EditCopy = 1,
    CopyIndex = 2,
    NgramChain = 3,
};

struct CopyDraftPackConfig {
    bool enabled = kCopyDraftPackDefaultEnabled;  ///< Strict opt-in (default OFF)
    bool enable_copy_index = true;
    bool enable_edit_copy = true;
    bool enable_wide_copy = true;
    bool enable_ngram_chain = true;
    bool enable_guess_gate = true;
    bool linear_only = kCopyDraftPackLinearOnly;            ///< Must remain true
    bool allow_tree_verify = kCopyDraftPackAllowTreeVerify; ///< Must remain false
    int ngram_min_order = NgramChain::kDefaultMinOrder;
    size_t ngram_table_size = NgramChain::kDefaultTableSize;
    size_t ngram_ring_capacity = NgramChain::kDefaultRingCapacity;
    int base_verify_width = 16;
    double guess_gate_theta = 0.5;
};

/// Validates RX 7800 XT pack invariants (Linear-Only for 30-layer GDN, valid
/// parameter ranges). Returns false and writes a diagnostic message if violated.
inline bool validate_rx7800xt_pack_config(const CopyDraftPackConfig& cfg,
                                          std::string* reason = nullptr) {
    if (!cfg.linear_only || cfg.allow_tree_verify) {
        if (reason != nullptr) {
            *reason =
                "RX 7800 XT 30-layer GDN forbids Tree-Verify; Linear-Only required";
        }
        return false;
    }
    if (cfg.ngram_min_order < 2 || cfg.ngram_min_order > NgramChain::kMaxOrder) {
        if (reason != nullptr) {
            *reason = "ngram_min_order out of range [2, 6]";
        }
        return false;
    }
    if (cfg.base_verify_width < 2 || cfg.base_verify_width > kWideCopyMaxTokens) {
        if (reason != nullptr) {
            *reason = "base_verify_width out of range [2, 64]";
        }
        return false;
    }
    return true;
}

/// Strictly Linear-Only proposal produced by `CopyDraftPack`.
struct LinearDraftProposal {
    std::vector<int32_t> tokens;
    ProposalSource source = ProposalSource::None;
    int match_len = 0;
    int first_edit = -1;
    int source_pos = -1;
    int recommended_width = 0;  ///< 1 + drafts (or 32/48/64 when wide-escalated)
    bool is_edit = false;
    bool linear_only = true;
    int branch_factor = 1;  ///< Always 1 (Linear-Only; no Tree-Verify branching)
};

/// Unified Zero-GPU Copy/Edit + Wide-Copy + N-gram Chain + Guess-Gate Pack.
/// Default-constructed instances are strictly OFF (`enabled() == false`).
class CopyDraftPack {
public:
    explicit CopyDraftPack(CopyDraftPackConfig cfg = {},
                           const WideCalibResult& wide_calib = {})
        : CopyDraftPack(cfg, wide_calib,
                        cfg.enabled && validate_rx7800xt_pack_config(cfg)) {}

    bool enabled() const noexcept { return cfg_.enabled; }
    bool linear_only() const noexcept {
        return cfg_.linear_only && !cfg_.allow_tree_verify;
    }
    const CopyDraftPackConfig& config() const noexcept { return cfg_; }

    void reset(const int32_t* prompt, size_t n_prompt,
               int max_extra_tokens = 4096) {
        copy_edit_.reset(prompt, n_prompt, max_extra_tokens);
        wide_.reset_request();
        ngram_.reset();
        if (cfg_.enabled && cfg_.enable_ngram_chain && prompt != nullptr &&
            n_prompt > 0) {
            ngram_.ingest(prompt, static_cast<int64_t>(n_prompt));
        }
    }

    void append(const int32_t* tokens, size_t n) {
        if (tokens == nullptr || n == 0) return;
        copy_edit_.append(tokens, n);
        if (cfg_.enabled && cfg_.enable_ngram_chain) {
            ngram_.ingest(tokens, static_cast<int64_t>(n));
        }
    }

    void append(int32_t tok) { append(&tok, 1); }

    /// Produces a strictly Linear-Only draft proposal (empty when OFF).
    LinearDraftProposal propose(int max_k, int room = kWideCopyMaxTokens + 1,
                                const int32_t* pending_base = nullptr,
                                int n_pending = 0) {
        LinearDraftProposal out;
        if (!cfg_.enabled || !linear_only() || max_k <= 0) return out;

        auto ce = copy_edit_.propose(max_k, kWideCopyMaxTokens);
        if (!ce.tokens.empty()) {
            const int avail = static_cast<int>(ce.tokens.size());
            int chosen_w = 0;
            if (cfg_.enable_wide_copy && wide_.active()) {
                chosen_w = ce.is_edit
                               ? wide_.choose_edit_width(
                                     avail, ce.first_edit,
                                     copy_edit_.edit_hit_rate(),
                                     copy_edit_.edit_last_hit(), room)
                               : wide_.choose_copy_width(avail, room);
            }
            const int keep =
                chosen_w > 0 ? (std::min)(avail, chosen_w - 1)
                             : (std::min)(avail, max_k);
            ce.tokens.resize(static_cast<size_t>(keep));
            out.tokens = std::move(ce.tokens);
            out.source = ce.is_edit ? ProposalSource::EditCopy
                                    : ProposalSource::CopyIndex;
            out.match_len = ce.match_len;
            out.first_edit = ce.first_edit;
            out.source_pos = ce.source_pos;
            out.recommended_width =
                chosen_w > 0 ? chosen_w : (1 + static_cast<int>(out.tokens.size()));
            out.is_edit = ce.is_edit;
            out.linear_only = true;
            out.branch_factor = 1;
            return out;
        }

        if (cfg_.enable_ngram_chain) {
            out.tokens.resize(static_cast<size_t>(max_k));
            int mlen = 0;
            const int got = ngram_.propose_after(pending_base, n_pending, max_k,
                                                 out.tokens.data(), &mlen);
            if (got > 0) {
                out.tokens.resize(static_cast<size_t>(got));
                out.source = ProposalSource::NgramChain;
                out.match_len = mlen;
                out.first_edit = -1;
                out.source_pos = -1;
                out.recommended_width = 1 + got;
                out.is_edit = false;
                out.linear_only = true;
                out.branch_factor = 1;
            } else {
                out.tokens.clear();
            }
        }
        return out;
    }

    void observe(int rows_used, int accepted, int drafted,
                 const LinearDraftProposal& prop, double pass_ms) {
        if (!cfg_.enabled) return;
        if (prop.source == ProposalSource::CopyIndex ||
            prop.source == ProposalSource::EditCopy) {
            CopyEditDrafter::Proposal ce_prop;
            ce_prop.match_len = prop.match_len;
            ce_prop.first_edit = prop.first_edit;
            ce_prop.source_pos = prop.source_pos;
            ce_prop.is_edit = prop.is_edit;
            copy_edit_.observe(accepted, drafted, ce_prop);
            wide_.observe(rows_used, accepted, drafted, prop.is_edit, pass_ms);
        } else {
            wide_.note_non_copy();
        }
    }

    uint64_t window_fingerprint(const void* data, size_t n) const noexcept {
        return window_hash_fnv1a(data, n);
    }

    CopyEditDrafter& copy_edit() noexcept { return copy_edit_; }
    const CopyEditDrafter& copy_edit() const noexcept { return copy_edit_; }
    WideCopyController& wide_copy() noexcept { return wide_; }
    const WideCopyController& wide_copy() const noexcept { return wide_; }
    NgramChain& ngram_chain() noexcept { return ngram_; }
    const NgramChain& ngram_chain() const noexcept { return ngram_; }
    GuessGate& guess_gate() noexcept { return guess_gate_; }
    const GuessGate& guess_gate() const noexcept { return guess_gate_; }

private:
    CopyDraftPack(CopyDraftPackConfig cfg, const WideCalibResult& wide_calib,
                  bool active_cfg)
        : cfg_(cfg),
          copy_edit_(CopyEditConfig{
              active_cfg, cfg.enable_copy_index, cfg.enable_edit_copy}),
          wide_(wide_calib, cfg.base_verify_width,
                active_cfg && cfg.enable_wide_copy),
          ngram_(cfg.ngram_min_order, cfg.ngram_table_size,
                 cfg.ngram_ring_capacity),
          guess_gate_(cfg.guess_gate_theta,
                      active_cfg && cfg.enable_guess_gate) {
        cfg_.enabled = active_cfg;
    }

    CopyDraftPackConfig cfg_{};
    CopyEditDrafter copy_edit_;
    WideCopyController wide_;
    NgramChain ngram_;
    GuessGate guess_gate_;
};

}  // namespace strata::spec

#endif  // STRATA_SPEC_COPY_DRAFT_PACK_RX7800XT_HPP
