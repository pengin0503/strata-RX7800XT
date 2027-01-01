// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 4: Port of Strata 0.2.36 Dual-Order SuffixDrafter (n=3 + LONG_ORDER=8)
// and MTP tail extension (propose_after).
// Upstream reference: Niko1221/Strata commit 3f5560e1cfdced571d88902453067c1e22a56c13
//   (engine/src/nemochonk/ncx/ncx_spec2.inc).
//
// Header-only C++20. Zero edits to engine/include/strata/.
#pragma once

#include "position_index.hpp"
#include "../common/env_util.hpp"
#include <bit>
#include <variant>
#include <type_traits>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace strata::spec {

/// Dual-order suffix drafter ported from Strata 0.2.36.
///
/// Maintains separate immutable prompt indices and incrementally updated
/// generated-token indices for both kShortOrder (3) and kLongOrder (8)
/// token n-grams, using bounded ring-buffer candidate lists (kMaxSlots = 4)
/// and a stateful cursor for O(1) continuation tracking across verify cycles.
///
/// Match precedence: an exact kLongOrder (8-gram) match always takes priority
/// over a kShortOrder (3-gram) fallback. Within the same order, the longest
/// verified suffix match (up to kMaxMatchLen = 64) wins, breaking ties by
/// the most recent end position in history.
class DualOrderSuffixDrafter {
public:
    static constexpr size_t kShortOrder = 3;
    static constexpr size_t kLongOrder = 8;
    static constexpr size_t kMaxSlots = 4;     // Must be a power of 2.
    static constexpr size_t kMaxMatchLen = 64;

    static_assert(kShortOrder < kLongOrder, "kLongOrder must strictly exceed kShortOrder");
    static_assert((kMaxSlots & (kMaxSlots - 1)) == 0, "kMaxSlots must be a power of 2");

    /// Bounded circular buffer storing the most recent candidate end positions.
    struct PosList {
        std::array<int32_t, kMaxSlots> pos{};
        uint8_t count = 0;
        uint8_t head = 0;

        void push(int32_t p) noexcept {
            pos[head] = p;
            head = static_cast<uint8_t>((head + 1u) & (kMaxSlots - 1u));
            if (count < kMaxSlots) {
                ++count;
            }
        }
    };

    /// Result metadata for propose() and propose_after().
    struct MatchMeta {
        size_t match_len = 0;
        int64_t end_pos = -1;
        bool used_long_order = false;
        bool from_cursor = false;
        bool in_prompt = false;
    };

    DualOrderSuffixDrafter() : DualOrderSuffixDrafter(
        src_common::env_eq1("STRATA_SPEC_COMPACT_PROMPT")) {}
    explicit DualOrderSuffixDrafter(bool compact) : compact_(compact) {}

    size_t compact_prompt_bytes() const {
        auto bytes = [](const auto& index) -> size_t {
            if constexpr (std::is_same_v<std::decay_t<decltype(index)>, Legacy>) return 0;
            else return (index.heads.capacity() + index.previous.capacity()) * sizeof(index.heads[0]);
        };
        return std::visit(bytes, prompt_short_idx_) + std::visit(bytes, prompt_long_idx_);
    }

    /// Splitmix64-style finalizer matching upstream Strata 0.2.36 SuffixDrafter::mix.
    static uint64_t mix(uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    /// Hash an n-gram of length `order` starting at `p`.
    static uint64_t key_n(const int32_t* p, size_t order) noexcept {
        return extend_key(0x9E3779B97F4A7C15ULL, p, 0, order);
    }

private:
    static uint64_t extend_key(uint64_t h, const int32_t* p, size_t start, size_t order) noexcept {
        for (size_t i = start; i < order; ++i) {
            h = mix(h ^ static_cast<uint32_t>(p[i])) + static_cast<uint64_t>(i);
        }
        return h;
    }

    // Immutable prompt positions need only a head and a backwards link.
    // No pointer into history survives an append, copy, or reset.
    template<class Position>
    struct Compact {
        std::vector<Position> heads, previous;

        size_t distinct = 0;

        explicit Compact(size_t n)
            : heads(std::bit_ceil(n < 256 ? n + n / 2 : n / 8)), previous(n) {}

        template<class Self>
        static auto find(Self& index, const int32_t* history, const int32_t* tokens,
                         size_t order, uint64_t key) {
            return probe_position(index.heads.data(), index.heads.size() - 1, key, [&](size_t end) {
                const auto* p = history + (end + 1 - order);
                return std::equal(p, p + order, tokens) || key_n(p, order) == key;
            });
        }

        void insert(const int32_t* history, size_t end, size_t order, uint64_t key) {
            auto* head = find(*this, history, history + (end + 1 - order), order, key);
            // Grow once on diverse prompts. Only the newest positions move,
            // so all existing occurrence chains remain valid.
            if (!*head && ++distinct * 2 > heads.size() && heads.size() < previous.size()) {
                std::vector<Position> old(std::bit_ceil(previous.size() + previous.size() / 2));
                heads.swap(old);
                for (size_t pos : old) {
                    if (!pos) continue;
                    const auto* p = history + (pos + 1 - order);
                    *find(*this, history, p, order, key_n(p, order)) = static_cast<Position>(pos);
                }
                head = find(*this, history, history + (end + 1 - order), order, key);
            }
            previous[end] = *head;
            *head = static_cast<Position>(end);
        }
    };

    using Legacy = std::unordered_map<uint64_t, PosList>;
    using PromptTable = std::variant<Legacy, Compact<uint16_t>, Compact<uint32_t>>;

    template<class Table>
    void build_prompt(size_t n) {
        auto& short_idx = prompt_short_idx_.emplace<Table>(n);
        auto& long_idx = prompt_long_idx_.emplace<Table>(n);
        const auto* h = history_.data();
        for (size_t i = 0; i + kShortOrder <= n; ++i) {
            const auto sk = key_n(h + i, kShortOrder);
            short_idx.insert(h, i + kShortOrder - 1, kShortOrder, sk);
            if (i + kLongOrder <= n) {
                const auto lk = extend_key(sk, h + i, kShortOrder, kLongOrder);
                long_idx.insert(h, i + kLongOrder - 1, kLongOrder, lk);
            }
        }
    }

    PosList candidates(const PromptTable& table, const int32_t* tokens, size_t order, uint64_t key) const {
        return std::visit([&](const auto& index) -> PosList {
            using T = std::decay_t<decltype(index)>;
            if constexpr (std::is_same_v<T, Legacy>) {
                const auto it = index.find(key);
                return it == index.end() ? PosList{} : it->second;
            } else {
                const auto* slot = T::find(index, history_.data(), tokens, order, key);
                PosList positions;
                if (!slot) return positions;
                for (auto end = *slot; end && positions.count < kMaxSlots; end = index.previous[end])
                    positions.push(end);
                return positions;
            }
        }, table);
    }

public:
    /// Clear all history, indices, and cursor state.
    void reset() {
        history_.clear();
        for (auto* table : {&prompt_short_idx_, &prompt_long_idx_}) {
            if (auto* old = std::get_if<Legacy>(table)) old->clear();
            else table->emplace<Legacy>();
        }
        gen_short_idx_.clear();
        gen_long_idx_.clear();
        prompt_len_ = 0;
        cur_pos_ = -1;
        cur_len_ = 0;
        cur_in_prompt_ = false;
    }

    /// Reset state and index an immutable prompt buffer once.
    void reset(const int32_t* prompt, size_t prompt_len) {
        reset();
        if (prompt == nullptr || prompt_len == 0) {
            return;
        }
        history_.assign(prompt, prompt + prompt_len);
        prompt_len_ = prompt_len;
        if (prompt_len >= kShortOrder) {
            if (compact_) {
                if (prompt_len <= 65536) build_prompt<Compact<uint16_t>>(prompt_len);
                else build_prompt<Compact<uint32_t>>(prompt_len);
                return;
            }
            auto& short_idx = std::get<Legacy>(prompt_short_idx_);
            auto& long_idx = std::get<Legacy>(prompt_long_idx_);
            short_idx.reserve(prompt_len);
            if (prompt_len >= kLongOrder) {
                long_idx.reserve(prompt_len);
            }
            const auto* h = history_.data();
            for (size_t i = 0; i + kShortOrder <= prompt_len; ++i) {
                const auto sk = key_n(h+i, kShortOrder);
                short_idx[sk].push(static_cast<int32_t>(i+kShortOrder-1));
                if (i+kLongOrder <= prompt_len)
                    long_idx[extend_key(sk, h+i, kShortOrder, kLongOrder)]
                        .push(static_cast<int32_t>(i+kLongOrder-1));
            }
        }
    }

    /// Convenience overload taking a std::vector<int32_t>.
    void reset(const std::vector<int32_t>& prompt) {
        reset(prompt.data(), prompt.size());
    }

    /// Append one committed token to history, advancing the live cursor in O(1)
    /// when it continues to match, and incrementally indexing the new n-grams.
    void append_token(int32_t tok) {
        // Advance stateful cursor before mutating history_ if prediction held.
        if (cur_pos_ >= 0 && static_cast<size_t>(cur_pos_) < history_.size() &&
            history_[static_cast<size_t>(cur_pos_)] == tok) {
            ++cur_pos_;
            cur_len_ = std::min(kMaxMatchLen, cur_len_ + 1);
        } else {
            cur_pos_ = -1;
            cur_len_ = 0;
            cur_in_prompt_ = false;
        }

        const size_t idx = history_.size();
        history_.push_back(tok);

        if (idx + 1 >= kShortOrder) {
            gen_short_idx_[key_n(history_.data() + idx + 1 - kShortOrder, kShortOrder)]
                .push(static_cast<int32_t>(idx));
        }
        if (idx + 1 >= kLongOrder) {
            gen_long_idx_[key_n(history_.data() + idx + 1 - kLongOrder, kLongOrder)]
                .push(static_cast<int32_t>(idx));
        }
    }

    /// Propose up to `max_draft` continuation tokens for the current history.
    /// Returns a vector whose size is always <= max_draft.
    std::vector<int32_t> propose(size_t max_draft, MatchMeta* out_meta = nullptr) {
        if (out_meta != nullptr) {
            *out_meta = MatchMeta{};
        }
        if (max_draft == 0 || history_.size() < kShortOrder) {
            return {};
        }
        const Span result = proposal_span(max_draft, out_meta);
        if (!result.count) return {};
        return {history_.data() + result.begin, history_.data() + result.begin + result.count};
    }

    /// Zero-allocation overload writing up to `max_draft` continuation tokens into `out_draft`.
    size_t propose(int32_t* out_draft, size_t max_draft, MatchMeta* out_meta = nullptr) {
        if (out_meta != nullptr) {
            *out_meta = MatchMeta{};
        }
        if (out_draft == nullptr || max_draft == 0 || history_.size() < kShortOrder) {
            return 0;
        }
        const Span result = proposal_span(max_draft, out_meta);
        if (result.count) std::copy_n(history_.data() + result.begin, result.count, out_draft);
        return result.count;
    }

    /// Non-mutating MTP / DFlash-2 tail extension (Strata 0.2.36 `propose_after`).
    ///
    /// Matches the combined `[history_..., mtp_tail...]` suffix against prior
    /// prompt/output history without mutating `history_`, indices, or the live cursor.
    /// Writes up to `max_ext` continuation tokens taken from `history_[best_end + 1 + j]`
    /// into `out_ext` and returns the number of tokens written (always <= max_ext).
    ///
    /// Precedence: an exact kLongOrder (8-gram) match always beats a kShortOrder (3-gram) match.
    size_t propose_after(const int32_t* mtp_tail, size_t mtp_len,
                         int32_t* out_ext, size_t max_ext,
                         MatchMeta* out_meta = nullptr) const {
        if (out_meta != nullptr) {
            *out_meta = MatchMeta{};
        }
        if (out_ext == nullptr || max_ext == 0) {
            return 0;
        }
        if (mtp_len > 0 && mtp_tail == nullptr) {
            return 0;
        }

        const size_t base_n = history_.size();
        if (mtp_len > std::numeric_limits<size_t>::max() - base_n) return 0;
        const size_t tot = base_n + mtp_len;
        if (tot < kShortOrder || base_n < kShortOrder) {
            return 0;
        }

        const size_t cur = tot - 1;
        auto at = [&](size_t idx) noexcept -> int32_t {
            return idx < base_n ? history_[idx] : mtp_tail[idx - base_n];
        };

        int64_t best_end = -1;
        size_t best_len = 0;

        auto check_pos = [&](int32_t end_i32) noexcept {
            if (end_i32 < 0) return;
            const size_t end = static_cast<size_t>(end_i32);
            // Must have at least one continuation token inside history_
            // and must not match the combined suffix against itself.
            if (end >= base_n || end + 1 >= base_n || end >= cur) {
                return;
            }
            const size_t limit = std::min(kMaxMatchLen, end + 1);
            if (best_len) {
                const size_t need = best_len + (end_i32 <= best_end);
                if (need > limit || history_[end-(need-1)] != at(cur-(need-1))) return;
            }
            size_t len = 0;
            while (len < limit) {
                if (history_[end - len] != at(cur - len)) {
                    break;
                }
                ++len;
            }
            if (len < kShortOrder) {
                return;
            }
            if (len > best_len || (len == best_len && static_cast<int64_t>(end) > best_end)) {
                best_len = len;
                best_end = static_cast<int64_t>(end);
            }
        };

        auto scan_table = [&](const PosList& pl) {
            for (uint8_t c = 0; c < pl.count; ++c) {
                check_pos(pl.pos[c]);
            }
        };

        bool used_long = false;
        const size_t width = std::min(tot, kLongOrder);
        std::array<int32_t, kLongOrder> seam;
        const int32_t* tail;
        if (mtp_len >= width) {
            tail = mtp_tail + (mtp_len - width);
        } else if (mtp_len == 0) {
            tail = history_.data() + (base_n - width);
        } else {
            const size_t committed = width - mtp_len;
            std::copy_n(history_.data() + (base_n - committed), committed, seam.data());
            std::copy_n(mtp_tail, mtp_len, seam.data() + committed);
            tail = seam.data();
        }

        // 1. Long-order (8-gram) exact match takes strict precedence.
        if (tot >= kLongOrder) {
            const uint64_t lk = key_n(tail, kLongOrder);
            if (const auto it = gen_long_idx_.find(lk); it != gen_long_idx_.end()) scan_table(it->second);
            scan_table(candidates(prompt_long_idx_, tail, kLongOrder, lk));
            if (best_end >= 0 && best_len >= kLongOrder) {
                used_long = true;
            }
        }

        // 2. Fall back to short-order (3-gram) only if no long-order match was found.
        if (!used_long) {
            const int32_t* short_tail = tail + (width - kShortOrder);
            const uint64_t sk = key_n(short_tail, kShortOrder);
            if (const auto it = gen_short_idx_.find(sk); it != gen_short_idx_.end()) scan_table(it->second);
            scan_table(candidates(prompt_short_idx_, short_tail, kShortOrder, sk));
        }

        if (best_end < 0 || best_len < kShortOrder) {
            return 0;
        }

        const size_t start = static_cast<size_t>(best_end) + 1;
        const size_t avail = base_n - start;
        const size_t out_n = std::min(max_ext, avail);
        std::memmove(out_ext, history_.data() + start, out_n * sizeof(*out_ext));

        if (out_meta != nullptr) {
            out_meta->match_len = best_len;
            out_meta->end_pos = best_end;
            out_meta->used_long_order = used_long;
            out_meta->from_cursor = false;
            out_meta->in_prompt = (static_cast<size_t>(best_end) < prompt_len_);
        }
        return out_n;
    }

    size_t size() const noexcept { return history_.size(); }
    size_t prompt_len() const noexcept { return prompt_len_; }
    int64_t cursor_pos() const noexcept { return cur_pos_; }
    size_t cursor_len() const noexcept { return cur_len_; }
    bool cursor_in_prompt() const noexcept { return cur_in_prompt_; }
    const std::vector<int32_t>& history() const noexcept { return history_; }

private:
    struct Span { size_t begin, count; };
    Span proposal_span(size_t max_draft, MatchMeta* out_meta) {
        const size_t n = history_.size();
        const size_t cur = n - 1;

        // Fast path: live stateful cursor still valid with remaining continuation tokens.
        if (cur_pos_ >= 1 && static_cast<size_t>(cur_pos_) < n - 1 && cur_len_ >= kShortOrder) {
            const size_t end = static_cast<size_t>(cur_pos_ - 1);
            if (history_[end] == history_[cur]) {
                const size_t start = static_cast<size_t>(cur_pos_);
                const size_t avail = n - start;
                const size_t out_n = std::min(max_draft, avail);
                if (out_meta != nullptr) {
                    out_meta->match_len = cur_len_;
                    out_meta->end_pos = static_cast<int64_t>(end);
                    out_meta->used_long_order = (cur_len_ >= kLongOrder);
                    out_meta->from_cursor = true;
                    out_meta->in_prompt = cur_in_prompt_;
                }
                return {start, out_n};
            }
            cur_pos_ = -1;
            cur_len_ = 0;
            cur_in_prompt_ = false;
        }

        int64_t best_end = -1;
        size_t best_len = 0;

        auto scan_table = [&](const PosList& pl) {
            for (uint8_t c = 0; c < pl.count; ++c) {
                const int32_t end_i32 = pl.pos[c];
                if (end_i32 < 0) continue;
                const size_t end = static_cast<size_t>(end_i32);
                if (end + 1 >= n) continue;
                const size_t limit = std::min(kMaxMatchLen, end + 1);
                if (best_len) {
                    const size_t need = best_len + (end_i32 <= best_end);
                    if (need > limit || history_[end-(need-1)] != history_[cur-(need-1)]) continue;
                }
                size_t len = 0;
                while (len < limit) {
                    if (history_[end - len] != history_[cur - len]) {
                        break;
                    }
                    ++len;
                }
                if (len < kShortOrder) continue;
                if (len > best_len || (len == best_len && static_cast<int64_t>(end) > best_end)) {
                    best_len = len;
                    best_end = static_cast<int64_t>(end);
                }
            }
        };

        bool used_long = false;
        if (n >= kLongOrder) {
            const uint64_t lk = key_n(history_.data() + n - kLongOrder, kLongOrder);
            if (const auto it = gen_long_idx_.find(lk); it != gen_long_idx_.end()) scan_table(it->second);
            scan_table(candidates(prompt_long_idx_, history_.data() + n - kLongOrder, kLongOrder, lk));
            if (best_end >= 0 && best_len >= kLongOrder) {
                used_long = true;
            }
        }

        if (!used_long) {
            const uint64_t sk = key_n(history_.data() + n - kShortOrder, kShortOrder);
            if (const auto it = gen_short_idx_.find(sk); it != gen_short_idx_.end()) scan_table(it->second);
            scan_table(candidates(prompt_short_idx_, history_.data() + n - kShortOrder, kShortOrder, sk));
        }

        if (best_end < 0 || best_len < kShortOrder) {
            return {};
        }

        cur_pos_ = best_end + 1;
        cur_len_ = best_len;
        cur_in_prompt_ = (static_cast<size_t>(best_end) < prompt_len_);

        const size_t start = static_cast<size_t>(cur_pos_);
        const size_t avail = n - start;
        const size_t out_n = std::min(max_draft, avail);

        if (out_meta != nullptr) {
            out_meta->match_len = best_len;
            out_meta->end_pos = best_end;
            out_meta->used_long_order = used_long;
            out_meta->from_cursor = false;
            out_meta->in_prompt = cur_in_prompt_;
        }
        return {start, out_n};
    }

    std::vector<int32_t> history_;
    PromptTable prompt_short_idx_;
    std::unordered_map<uint64_t, PosList> gen_short_idx_;
    PromptTable prompt_long_idx_;
    std::unordered_map<uint64_t, PosList> gen_long_idx_;
    bool compact_;
    size_t prompt_len_ = 0;
    int64_t cur_pos_ = -1;
    size_t cur_len_ = 0;
    bool cur_in_prompt_ = false;
};

}  // namespace strata::spec
