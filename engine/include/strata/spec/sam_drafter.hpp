// include/strata/spec/sam_drafter.hpp
// Lossless (Delta KLD = 0.0000) O(1) Suffix Automaton Drafter (SamDrafter), SamLookupSource,
// CascadeRouter, SAM/Suffix Hybrid Router (STRATA_SWIFT_SAM_HYBRID), AdaptiveSpecController,
// and Wave 25 UnbiasedAdaptiveSpecController.
#pragma once

#include "strata/spec/draft_source.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace strata::spec {

/// Dynamic parser for `STRATA_SWIFT_SAM_HYBRID` (never static-const cached, never presence-only).
/// Returns true only for explicit "1", "on", or "true" (case-insensitive).
inline bool swift_sam_hybrid_enabled() noexcept {
    const char* raw = std::getenv("STRATA_SWIFT_SAM_HYBRID");
    if (raw == nullptr || raw[0] == '\0') return false;
    if (raw[0] == '1' && raw[1] == '\0') return true;
    char buf[8];
    size_t n = 0;
    while (raw[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[n])));
        ++n;
    }
    buf[n] = '\0';
    return std::strcmp(buf, "on") == 0 || std::strcmp(buf, "true") == 0;
}

/// Dynamic skip threshold parser when the caller already verified `swift_sam_hybrid_enabled()` is true.
/// Avoids a redundant second `std::getenv("STRATA_SWIFT_SAM_HYBRID")` scan on every verify round.
inline int swift_sam_hybrid_skip_min_active(bool is_dflash2) noexcept {
    const int dflt = is_dflash2 ? 6 : 4;
    const char* s = std::getenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN");
    if (s == nullptr || s[0] == '\0') return dflt;
    int v = 0;
    const char* end = s + std::strlen(s);
    const auto res = std::from_chars(s, end, v);
    return (res.ec == std::errc{} && res.ptr == end && v >= 2 && v <= 32) ? v : dflt;
}

/// Dynamic skip threshold for SAM/Suffix bypass of neural drafting (`STRATA_SWIFT_SAM_HYBRID_SKIP_MIN`, 2..32).
/// Defaults to 4 for MTP and 6 for DFlash2.
inline int swift_sam_hybrid_skip_min(bool is_dflash2) noexcept {
    if (!swift_sam_hybrid_enabled()) return is_dflash2 ? 6 : 4;
    return swift_sam_hybrid_skip_min_active(is_dflash2);
}

/// Online O(1)-amortized Suffix Automaton over token IDs (no hash eviction; bounded sliding rebuild for 32GB RAM safety).
/// Cache-optimized with a 4-entry inline edge table per state (>95% of states allocate zero heap memory for transitions).
class SamDrafter {
public:
    struct State {
        static constexpr int kInlineCap = 4;
        static constexpr uint8_t kInitOverflowLog2 = 4;  // 16-slot flat open-addressed table (128B)

        struct EdgeEntry {
            int32_t k;
            int v;  // -1 = empty slot (valid SAM state indices are always >= 0)
        };

        int link = -1;
        int len = 0;
        int last_pos = -1;
        int prev_pos = -1;
        int32_t inline_k[kInlineCap] = {};
        int inline_v[kInlineCap] = {};
        std::unique_ptr<EdgeEntry[]> overflow;
        uint8_t n_inline = 0;
        uint8_t overflow_log2 = 0;
        uint32_t overflow_count = 0;

        State() = default;
        State(int lnk, int l, int lp, int pp) noexcept
            : link(lnk), len(l), last_pos(lp), prev_pos(pp) {}

        State(const State& o)
            : link(o.link),
              len(o.len),
              last_pos(o.last_pos),
              prev_pos(o.prev_pos),
              n_inline(o.n_inline),
              overflow_log2(o.overflow_log2),
              overflow_count(o.overflow_count) {
            for (int i = 0; i < kInlineCap; ++i) {
                inline_k[i] = o.inline_k[i];
                inline_v[i] = o.inline_v[i];
            }
            if (o.overflow && o.overflow_log2 > 0) {
                const size_t cap = size_t{1} << o.overflow_log2;
                overflow = std::unique_ptr<EdgeEntry[]>(new EdgeEntry[cap]);
                std::memcpy(overflow.get(), o.overflow.get(), cap * sizeof(EdgeEntry));
            }
        }

        State& operator=(const State& o) {
            if (this == &o) return *this;
            link = o.link;
            len = o.len;
            last_pos = o.last_pos;
            prev_pos = o.prev_pos;
            n_inline = o.n_inline;
            for (int i = 0; i < kInlineCap; ++i) {
                inline_k[i] = o.inline_k[i];
                inline_v[i] = o.inline_v[i];
            }
            if (o.overflow && o.overflow_log2 > 0) {
                const size_t cap = size_t{1} << o.overflow_log2;
                overflow = std::unique_ptr<EdgeEntry[]>(new EdgeEntry[cap]);
                std::memcpy(overflow.get(), o.overflow.get(), cap * sizeof(EdgeEntry));
                overflow_log2 = o.overflow_log2;
                overflow_count = o.overflow_count;
            } else {
                overflow.reset();
                overflow_log2 = 0;
                overflow_count = 0;
            }
            return *this;
        }

        State(State&& o) noexcept
            : link(o.link),
              len(o.len),
              last_pos(o.last_pos),
              prev_pos(o.prev_pos),
              overflow(std::move(o.overflow)),
              n_inline(o.n_inline),
              overflow_log2(o.overflow_log2),
              overflow_count(o.overflow_count) {
            for (int i = 0; i < kInlineCap; ++i) {
                inline_k[i] = o.inline_k[i];
                inline_v[i] = o.inline_v[i];
            }
            o.overflow_log2 = 0;
            o.overflow_count = 0;
        }

        State& operator=(State&& o) noexcept {
            if (this == &o) return *this;
            link = o.link;
            len = o.len;
            last_pos = o.last_pos;
            prev_pos = o.prev_pos;
            for (int i = 0; i < kInlineCap; ++i) {
                inline_k[i] = o.inline_k[i];
                inline_v[i] = o.inline_v[i];
            }
            overflow = std::move(o.overflow);
            n_inline = o.n_inline;
            overflow_log2 = o.overflow_log2;
            overflow_count = o.overflow_count;
            o.overflow_log2 = 0;
            o.overflow_count = 0;
            return *this;
        }

        static inline size_t overflow_slot(int32_t tok, uint8_t log2_cap) noexcept {
            const uint32_t h = static_cast<uint32_t>(tok) * 2654435761u;
            return static_cast<size_t>(h >> (32u - log2_cap));
        }

        static std::unique_ptr<EdgeEntry[]> alloc_overflow(uint8_t log2_cap) {
            const size_t cap = size_t{1} << log2_cap;
            std::unique_ptr<EdgeEntry[]> tbl(new EdgeEntry[cap]);
            std::memset(tbl.get(), 0xff, cap * sizeof(EdgeEntry));
            return tbl;
        }

        void grow_overflow() {
            const uint8_t new_log2 = static_cast<uint8_t>(overflow_log2 + 1u);
            auto next = alloc_overflow(new_log2);
            const size_t old_cap = size_t{1} << overflow_log2;
            const size_t new_mask = (size_t{1} << new_log2) - 1u;
            const EdgeEntry* old_tbl = overflow.get();
            EdgeEntry* new_tbl = next.get();
            for (size_t i = 0; i < old_cap; ++i) {
                if (old_tbl[i].v < 0) continue;
                size_t idx = overflow_slot(old_tbl[i].k, new_log2);
                while (new_tbl[idx].v >= 0) idx = (idx + 1u) & new_mask;
                new_tbl[idx] = old_tbl[i];
            }
            overflow = std::move(next);
            overflow_log2 = new_log2;
        }

        inline int find_edge(int32_t tok) const noexcept {
            for (uint8_t i = 0; i < n_inline; ++i) {
                if (inline_k[i] == tok) return inline_v[i];
            }
            if (overflow) [[unlikely]] {
                const size_t mask = (size_t{1} << overflow_log2) - 1u;
                size_t idx = overflow_slot(tok, overflow_log2);
                const EdgeEntry* tbl = overflow.get();
                while (true) {
                    const int v = tbl[idx].v;
                    if (v < 0) return -1;
                    if (tbl[idx].k == tok) return v;
                    idx = (idx + 1u) & mask;
                }
            }
            return -1;
        }

        /// Returns existing target state >= 0 if `tok` was already present, else inserts `target` and returns -1.
        inline int emplace_edge(int32_t tok, int target) {
            for (uint8_t i = 0; i < n_inline; ++i) {
                if (inline_k[i] == tok) return inline_v[i];
            }
            if (overflow) [[unlikely]] {
                size_t cap = size_t{1} << overflow_log2;
                size_t mask = cap - 1u;
                size_t idx = overflow_slot(tok, overflow_log2);
                EdgeEntry* tbl = overflow.get();
                while (true) {
                    const int v = tbl[idx].v;
                    if (v < 0) break;
                    if (tbl[idx].k == tok) return v;
                    idx = (idx + 1u) & mask;
                }
                if (static_cast<size_t>(overflow_count + 1u) * 4u > cap * 3u) [[unlikely]] {
                    grow_overflow();
                    mask = (size_t{1} << overflow_log2) - 1u;
                    idx = overflow_slot(tok, overflow_log2);
                    tbl = overflow.get();
                    while (tbl[idx].v >= 0) idx = (idx + 1u) & mask;
                }
                tbl[idx] = EdgeEntry{tok, target};
                ++overflow_count;
                return -1;
            }
            if (n_inline < kInlineCap) {
                inline_k[n_inline] = tok;
                inline_v[n_inline] = target;
                ++n_inline;
                return -1;
            }
            overflow = alloc_overflow(kInitOverflowLog2);
            overflow_log2 = kInitOverflowLog2;
            overflow_count = 1u;
            overflow[overflow_slot(tok, kInitOverflowLog2)] = EdgeEntry{tok, target};
            return -1;
        }

        /// Replaces edge `tok -> old_target` with `new_target`. Returns true if replaced.
        inline bool redirect_edge(int32_t tok, int old_target, int new_target) noexcept {
            for (uint8_t i = 0; i < n_inline; ++i) {
                if (inline_k[i] == tok) {
                    if (inline_v[i] != old_target) return false;
                    inline_v[i] = new_target;
                    return true;
                }
            }
            if (overflow) [[unlikely]] {
                const size_t mask = (size_t{1} << overflow_log2) - 1u;
                size_t idx = overflow_slot(tok, overflow_log2);
                EdgeEntry* tbl = overflow.get();
                while (true) {
                    const int v = tbl[idx].v;
                    if (v < 0) return false;
                    if (tbl[idx].k == tok) {
                        if (v != old_target) return false;
                        tbl[idx].v = new_target;
                        return true;
                    }
                    idx = (idx + 1u) & mask;
                }
            }
            return false;
        }
    };

    explicit SamDrafter(size_t reserve_tokens = 4096, size_t max_tokens = 65536)
        : max_tokens_(max_tokens >= 1024 ? max_tokens : 65536) {
        const size_t res = (std::min)(reserve_tokens, max_tokens_);
        states_.reserve(res * 2 + 1);
        tokens_.reserve(res);
        states_.push_back(State{});
    }

    static size_t env_max_tokens() noexcept {
        const char* e = std::getenv("STRATA_SAM_MAX_TOKENS");
        if (e != nullptr && e[0] != '\0') {
            char* end = nullptr;
            const long long v = std::strtoll(e, &end, 10);
            if (end != e && *end == '\0' && v >= 1024 && v <= 524288) return static_cast<size_t>(v);
        }
        return 65536;
    }

    void reset() {
        tokens_.clear();
        reset_index();
    }

    /// ExLlamaV3 BC_SAM rewind guard: if speculative rejection or KV rollback shrinks
    /// committed history below `tokens_.size()`, rebuild the suffix automaton cleanly
    /// over the surviving prefix `tokens_[0..total-1]` so `match_state_` never points
    /// past valid history.
    void rewind_to(size_t total) {
        if (total >= tokens_.size()) return;
        if (total == 0) {
            reset();
            return;
        }
        tokens_.resize(total);
        reset_index();
        for (size_t i = 0; i < total; ++i) {
            extend_index(tokens_[i], static_cast<int>(i));
        }
    }

    void append(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        if (n == 1) { extend(*toks); return; } // vector geometric growth on the decode path
        // The input may be a span of our public history. Keep an offset
        // across vector growth; a sliding rebuild pins only the portion
        // surviving that rebuild, rather than duplicating a whole window.
        const size_t first=tokens_.size();
        const auto before=std::less<const int32_t*>{};
        const bool alias=first&&!before(toks,tokens_.data())&&before(toks,tokens_.data()+first);
        const size_t offset=alias?static_cast<size_t>(toks-tokens_.data()):0;
        if(alias&&n>first-offset)throw std::length_error("SAM aliased input extent");
        const size_t room=max_tokens_-first;
        if (n > room) {
            // Scalar extend discards (W-floor(W/2)) tokens at each wrap,
            // rebuilding the SAM from the retained suffix. Intermediate
            // automata from this batch would never be queried. The modulo
            // avoids overflow of size()+n and preserves odd window sizes.
            const size_t half = max_tokens_ / 2;
            const size_t live = half + 1 + (n - room - 1) % (max_tokens_ - half);
            const size_t take = (std::min)(live, n), old = live - take;
            std::vector<int32_t> retained;
            const int32_t* tail=toks+(n-take);
            if(alias) {
                retained.assign(tail,tail+take);tail=retained.data();
            }
            tokens_.reserve(live); // reserve before mutating the live window
            // Rebuild will discard every old state. Allocate a new arena
            // directly at the suffix automaton's two-state-per-token
            // bound instead of growing while replaying the window.
            if(states_.capacity()<live*2+1) {
                std::vector<State> empty;
                empty.reserve(live*2+1);states_.swap(empty);
            }
            if(old)std::memmove(tokens_.data(),tokens_.data()+tokens_.size()-old,old*sizeof(int32_t));
            tokens_.resize(old);
            tokens_.insert(tokens_.end(),tail,tail+take);
            reset_index();
            for (size_t i=0; i<live; ++i) extend_index(tokens_[i], static_cast<int>(i));
            return;
        }
        // Reserve once for bulk ingestion but avoid exact growth on short
        // repeated batches (which copies all states for each accepted round).
        const size_t bound = (first + n) * 2 + 1;
        if (states_.capacity() < bound)
            states_.reserve((std::max)(bound, (std::min)(max_tokens_*2+1, states_.capacity()*2)));
        if(alias) {
            tokens_.resize(first+n);
            std::memmove(tokens_.data()+first,tokens_.data()+offset,n*sizeof(int32_t));
        }else tokens_.insert(tokens_.end(),toks,toks+n);
        for (size_t i=first; i<tokens_.size(); ++i) extend_index(tokens_[i], static_cast<int>(i));
    }

    /// Extend the automaton with one committed token (amortized O(1)).
    /// Per SAM-Decoding (arXiv:2411.10666): advance_match runs BEFORE extending the automaton so
    /// match_state_ strictly references prior history (states_[match_state_].last_pos < pos).
    void extend(int32_t tok) {
        if (tokens_.size() >= max_tokens_) rebuild_sliding_half();
        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(tok);
        extend_index(tok, pos);
    }

    /// Zero-allocation draft into caller buffer `out[0..k-1]`. Returns number of tokens written.
    int draft_into(size_t k, int32_t* out) const noexcept {
        if (k == 0 || !out || match_len_ <= 0 || match_state_ <= 0) return 0;
        const int end_pos = resolve_end_pos(match_state_, /*allow_tail=*/false);
        if (end_pos < 0 || static_cast<size_t>(end_pos + 1) >= tokens_.size()) return 0;
        const size_t start = static_cast<size_t>(end_pos + 1);
        const size_t take = (std::min)(k, tokens_.size() - start);
        std::memcpy(out, tokens_.data() + start, take * sizeof(int32_t));
        return static_cast<int>(take);
    }

    /// Propose up to `k` draft tokens from the longest matching suffix occurrence in O(k).
    std::vector<int32_t> draft(size_t k) const {
        if (k == 0 || match_len_ <= 0 || match_state_ <= 0) return {};
        const int end_pos = resolve_end_pos(match_state_, /*allow_tail=*/false);
        if (end_pos < 0 || static_cast<size_t>(end_pos + 1) >= tokens_.size()) return {};
        const size_t start = static_cast<size_t>(end_pos + 1);
        const size_t take = (std::min)(k, tokens_.size() - start);
        return std::vector<int32_t>(tokens_.begin() + static_cast<std::ptrdiff_t>(start),
                                    tokens_.begin() + static_cast<std::ptrdiff_t>(start + take));
    }

    /// Non-destructive virtual continuation after `extra[0..n_extra-1]` (DraftSource / --lookup-chain compatible).
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out, int* out_match = nullptr) const {
        if (out_match) *out_match = 0;
        if (max_k <= 0 || !out || tokens_.empty()) return 0;
        int s = match_state_;
        int l = match_len_;
        const int safe_extra = (extra && n_extra > 0) ? n_extra : 0;
        for (int i = 0; i < safe_extra; ++i) step_match(extra[i], s, l);
        if (l <= 0 || s <= 0) return 0;

        const int end_pos = resolve_end_pos(s, /*allow_tail=*/safe_extra > 0);
        if (end_pos < 0) return 0;
        const size_t start = static_cast<size_t>(end_pos) + 1;
        const size_t from_history = (std::min)(static_cast<size_t>(max_k), tokens_.size() - start);
        const size_t from_extra = (std::min)(static_cast<size_t>(max_k) - from_history,
                                             static_cast<size_t>(safe_extra));
        // Preserve pending input if the caller is extending in its own
        // scratch buffer. Copy the pending suffix before writing history.
        if (from_extra) std::memmove(out + from_history, extra, from_extra * sizeof(int32_t));
        if (from_history) std::memcpy(out, tokens_.data() + start, from_history * sizeof(int32_t));
        const int produced = static_cast<int>(from_history + from_extra);
        if (produced && out_match) *out_match = l;
        return produced;
    }

    int match_len() const noexcept { return match_len_; }
    size_t size() const noexcept { return tokens_.size(); }
    const std::vector<int32_t>& history() const noexcept { return tokens_; }

private:
    void reset_index() {
        states_.clear();
        states_.push_back(State{});
        last_state_ = match_state_ = match_len_ = 0;
    }

    void extend_index(int32_t tok, int pos) {
        step_match(tok, match_state_, match_len_);
        const int cur = static_cast<int>(states_.size());
        states_.emplace_back(-1, states_[last_state_].len + 1, pos, -1);

        int p = last_state_;
        int q = -1;
        while (p != -1) {
            const int existing = states_[p].emplace_edge(tok, cur);
            if (existing >= 0) {
                q = existing;
                break;
            }
            p = states_[p].link;
        }
        if (p == -1) {
            states_[cur].link = 0;
        } else if (states_[p].len + 1 == states_[q].len) {
            states_[cur].link = q;
        } else {
            const int clone = static_cast<int>(states_.size());
            states_.push_back(states_[q]);
            states_[clone].len = states_[p].len + 1;
            while (p != -1 && states_[p].redirect_edge(tok, q, clone)) {
                p = states_[p].link;
            }
            states_[q].link = clone;
            states_[cur].link = clone;
        }
        int up = states_[cur].link;
        for (int hop = 0; hop < 4 && up > 0; ++hop) {
            if (states_[up].last_pos != pos) {
                states_[up].prev_pos = states_[up].last_pos;
                states_[up].last_pos = pos;
            }
            up = states_[up].link;
        }
        last_state_ = cur;
    }

    void step_match(int32_t tok, int& s, int& l) const noexcept {
        while (s >= 0) {
            const int nxt = states_[s].find_edge(tok);
            if (nxt >= 0) {
                s = nxt;
                ++l;
                return;
            }
            if (s == 0) break;
            s = states_[s].link;
            l = (s >= 0) ? states_[s].len : 0;
        }
        s = 0;
        l = 0;
    }

    int resolve_end_pos(int s, bool allow_tail) const noexcept {
        const int raw_end = states_[s].last_pos;
        if (raw_end >= 0 && !allow_tail && static_cast<size_t>(raw_end + 1) >= tokens_.size()) {
            return states_[s].prev_pos;
        }
        return raw_end;
    }

    void rebuild_sliding_half() {
        const size_t keep = (std::min)(tokens_.size(), max_tokens_ / 2);
        // Keep the storage and rebuild only the automaton. No transient
        // half-window vector and no second write of the retained tokens.
        std::memmove(tokens_.data(), tokens_.data() + (tokens_.size() - keep), keep * sizeof(int32_t));
        tokens_.resize(keep);
        reset_index();
        for (size_t i = 0; i < keep; ++i) extend_index(tokens_[i], static_cast<int>(i));
    }

    size_t max_tokens_ = 65536;
    std::vector<State> states_;
    std::vector<int32_t> tokens_;
    int last_state_ = 0;
    int match_state_ = 0;
    int match_len_ = 0;
};

/// DraftSource adapter for SamDrafter (enables seamless opt-in wiring into propose_from_sources / --lookup-chain).
class SamLookupSource final : public DraftSource {
public:
    explicit SamLookupSource(SamDrafter& sam) : sam_(sam) {}
    const char* name() const override { return "sam-lookup"; }
    void reset() override { sam_.reset(); }
    void append(const int32_t* tokens, size_t n) override { sam_.append(tokens, n); }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        const int safe_tail = (tail && n_tail > 0) ? n_tail : 0;
        const int pending = std::clamp(n_pending, 0, safe_tail);
        const int32_t* extra = (pending > 0) ? (tail + (safe_tail - pending)) : nullptr;
        return sam_.propose_after(extra, pending, max_k, out, match);
    }

private:
    SamDrafter& sam_;
};

/// CascadeRouter: skips neural drafter (DFlash 2 / MTP) forward pass on strong SAM matches (L_skip: MTP=4, DFlash2=6,
/// or dynamic STRATA_SWIFT_SAM_HYBRID_SKIP_MIN when STRATA_SWIFT_SAM_HYBRID=1).
inline bool cascade_should_skip_neural_draft(int sam_match_len, bool is_dflash2) noexcept {
    return sam_match_len >= swift_sam_hybrid_skip_min(is_dflash2);
}

enum class HybridDraftMode : uint8_t {
    MtpOnly = 0,     ///< No sufficient SAM/Suffix match: run MTP normally
    AugmentMtp = 1,  ///< Moderate match: run MTP then append SAM/Suffix continuation (--lookup-chain)
    BypassMtp = 2,   ///< High-confidence code / long-context needle span: bypass MTP forward pass (KLD = 0)
};

struct HybridDraftDecision {
    HybridDraftMode mode = HybridDraftMode::MtpOnly;
    int draft_len = 0;
    int match_len = 0;
    int skip_threshold = 4;
};

/// Evaluate whether a SAM/Suffix match should bypass MTP, augment MTP, or fall back to MTP-only.
/// Strictly lossless: every proposed token is still verified by the exact target verifier (KLD = 0).
inline HybridDraftDecision evaluate_sam_hybrid(int match_len, int draft_len, int min_match,
                                               bool is_dflash2 = false,
                                               int min_bypass_drafts = 2) noexcept {
    HybridDraftDecision d;
    d.draft_len = (std::max)(0, draft_len);
    d.match_len = (std::max)(0, match_len);
    const bool hybrid_on = swift_sam_hybrid_enabled();
    d.skip_threshold = hybrid_on ? swift_sam_hybrid_skip_min_active(is_dflash2) : (is_dflash2 ? 6 : 4);
    const int eff_min = (std::max)(1, min_match);
    if (d.draft_len <= 0 || d.match_len < eff_min) {
        d.mode = HybridDraftMode::MtpOnly;
        return d;
    }
    if (hybrid_on &&
        d.match_len >= d.skip_threshold &&
        d.draft_len >= (std::max)(1, min_bypass_drafts)) {
        d.mode = HybridDraftMode::BypassMtp;
        return d;
    }
    d.mode = HybridDraftMode::AugmentMtp;
    return d;
}

/// Legacy Wave 11B AdaptiveSpecController (kept intact for backwards compatibility with v7_all_optimizations_test).
struct AdaptiveSpecController {
    int current_k = 3;
    int min_k = 1;
    int max_k = 7;
    int min_dwell = 8;
    int steps_since_switch = 0;
    float margin = 0.04f;
    float ema_accept = 0.70f;
    float ema_decay = 0.85f;

    int update(float step_accept_rate, bool sam_strong_match) noexcept {
        const int lo = (std::max)(1, min_k);
        const int hi = (std::max)(lo, max_k);
        current_k = std::clamp(current_k, lo, hi);
        if (!std::isfinite(step_accept_rate)) return current_k;
        const float decay = std::isfinite(ema_decay) ? std::clamp(ema_decay, 0.0f, 1.0f) : 0.85f;
        const float prev_ema = std::isfinite(ema_accept) ? std::clamp(ema_accept, 0.0f, 1.0f) : 0.70f;
        const float rate = std::clamp(step_accept_rate, 0.0f, 1.0f);
        ema_accept = std::clamp(decay * prev_ema + (1.0f - decay) * rate, 0.0f, 1.0f);
        if (steps_since_switch < (std::numeric_limits<int>::max)()) ++steps_since_switch;
        if (steps_since_switch < min_dwell) return current_k;

        int target_k = current_k;
        if (sam_strong_match && ema_accept > 0.75f + margin) {
            target_k = current_k + (current_k < hi);
        } else if (ema_accept > 0.80f + margin) {
            target_k = current_k + (current_k < hi);
        } else if (ema_accept < 0.45f - margin) {
            target_k = (std::max)(lo, current_k - 1);
        }
        if (target_k != current_k) {
            current_k = target_k;
            steps_since_switch = 0;
        }
        return current_k;
    }
};

/// Wave 25 STRATA_ADAPTIVE_SPEC_LEN=1 (opt-in, default OFF):
/// Unbiased per-token acceptance ratio EMA (ema_acc / ema_eval) with staged hysteresis tuned for
/// RX 7800 XT ja (~49.2% -> k=1..2) vs code (~76.4% -> k=4) without HIP Graph thrashing (min_dwell=8).
struct UnbiasedAdaptiveSpecController {
    int current_k = 3;
    int initial_k = 3;
    int min_k = 1;
    int max_k = 6;
    int min_dwell = 8;
    int steps_since_switch = 0;
    float gamma = 0.90f;
    float prior_w = 4.0f;
    float prior_p = 0.65f;
    float ema_acc = 2.60f;
    float ema_eval = 4.00f;

    void configure(int start_k, int lo_k, int hi_k) noexcept {
        min_k = (std::max)(1, lo_k);
        max_k = (std::max)(min_k, hi_k);
        initial_k = std::clamp(start_k, min_k, max_k);
        reset_for_request();
    }

    void reset_for_request() noexcept {
        current_k = initial_k;
        steps_since_switch = 0;
        ema_acc = prior_w * prior_p;
        ema_eval = prior_w;
    }

    float estimated_p() const noexcept {
        const float safe_prior = std::isfinite(prior_p) ? std::clamp(prior_p, 0.0f, 1.0f) : 0.65f;
        if (!std::isfinite(ema_acc) || !std::isfinite(ema_eval) || ema_eval <= 1e-6f) return safe_prior;
        return std::clamp(ema_acc / ema_eval, 0.0f, 1.0f);
    }

    int observe(int drafts_offered, int accepted, bool sam_strong_match = false) noexcept {
        const int lo = (std::max)(1, min_k);
        const int hi = (std::max)(lo, max_k);
        current_k = std::clamp(current_k, lo, hi);
        if (drafts_offered <= 0) return current_k;
        const int a = std::clamp(accepted, 0, drafts_offered);
        const int n_eval = a + (a < drafts_offered);
        const float g = std::isfinite(gamma) ? std::clamp(gamma, 0.0f, 0.9999f) : 0.90f;
        const float sp = std::isfinite(prior_p) ? std::clamp(prior_p, 0.0f, 1.0f) : 0.70f;
        const float sw = (std::isfinite(prior_w) && prior_w > 0.0f) ? prior_w : 4.0f;
        const float prev_acc = (std::isfinite(ema_acc) && ema_acc >= 0.0f) ? ema_acc : (sw * sp);
        const float prev_eval = (std::isfinite(ema_eval) && ema_eval > 0.0f) ? ema_eval : sw;
        ema_acc = g * prev_acc + static_cast<float>(a);
        ema_eval = g * prev_eval + static_cast<float>(n_eval);
        if (steps_since_switch < (std::numeric_limits<int>::max)()) ++steps_since_switch;
        if (steps_since_switch < min_dwell) return current_k;

        const float p = estimated_p();
        const float up = up_threshold(current_k) - (sam_strong_match ? 0.04f : 0.0f);
        const float dn = down_threshold(current_k);

        int target_k = current_k;
        if (current_k < max_k && p > up) {
            target_k = current_k + 1;
        } else if (current_k > min_k && p < dn) {
            target_k = current_k - 1;
        }
        if (target_k != current_k) {
            current_k = target_k;
            steps_since_switch = 0;
        }
        return current_k;
    }

    static float up_threshold(int k) noexcept {
        switch (k) {
            case 1: return 0.59f;
            case 2: return 0.69f;
            case 3: return 0.76f;
            case 4: return 0.84f;
            default: return 0.90f;
        }
    }

    static float down_threshold(int k) noexcept {
        switch (k) {
            case 2: return 0.51f;
            case 3: return 0.61f;
            case 4: return 0.68f;
            default: return (k >= 5) ? 0.76f : 0.0f;
        }
    }
};

}  // namespace strata::spec
