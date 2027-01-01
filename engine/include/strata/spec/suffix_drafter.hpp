// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Default index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in a
// fixed-size open-addressing table of 4-byte heads, plus a 4-byte predecessor per indexed token.
// Proposals use only the last four positions; older links allow exact prompt-tail rollback.
// A proposal checks those candidates, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
//
// Swift T2-3 (strata generate/serve): STRATA_MTP_AUTOSAM=1 selects a two-way four-token index
// instead of the default index. STRATA_MTP_AUTOSAM_MIN_MATCH=4..64 (default/fallback 4) can only
// raise the lookup minimum. The original strata-mix override hurt short Code at min_match=3
// (docs/MIX1_OPT_LOG.md); here only the candidate index changes. No MTP override, extra source,
// second token buffer or unverified output. Hash collisions can cost hits, so use --simulate to
// compare the tradeoff before testing repetitive workloads on the target. Not a default.
//
// Shelf-inspired, independently opt-in: STRATA_SHELF_NGRAM=1 replaces the
// default trigram index with two four-way 2/4-gram tables (512 KiB total);
// explicit Auto-SAM takes precedence. STRATA_SHELF_PERIODIC=1 may extend a
// strong, entirely committed plain match by repeating its observed period.
//
// Two opt-in extensions (lane Q4-C1, 0.2.27; both off unless asked for, so the default proposals are unchanged):
//   set_consensus(N)  structured output: with two or more earlier occurrences of the suffix only the continuation they
//                     AGREE on is proposed (the keys, braces and separators of a repeated record, not its values); a single
//                     occurrence is taken only when its context match is N+ tokens (a real copy).
//   set_numeric(d0)   a numeric progression drafter (counting, ids, table columns that are polynomials of the row) over
//                     the digit tokens d0 .. d0+9; wins over the lookup when it proposes at least as many tokens.
// Environment (read dynamically via configure_from_env()): STRATA_SUFFIX_CONS=N, STRATA_SUFFIX_DIGIT0=id,
// STRATA_SHADOW_SAM=1, STRATA_SWIFT_SAM_HYBRID=1.
#ifndef STRATA_SPEC_SUFFIX_DRAFTER_HPP
#define STRATA_SPEC_SUFFIX_DRAFTER_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::spec {

// the numeric progression drafter on a token history (digit0 .. digit0 + 9 are the digit tokens): up to max_k continuation tokens, how many is returned
int numeric_progression_draft(const std::vector<int32_t>& hist, int digit0, int max_k, int32_t* out);

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    // Swift T2-3: an opt-in alternative to the trigram table, not a second
    // draft source. A positive auto_sam_min selects a bounded 2-way index of
    // 4-token contexts. Both indexes share the exact same verifier-facing API.
    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19,
                           int auto_sam_min = 0, bool shelf_index = false);
    static int auto_sam_min_from_env();
    static bool shelf_index_from_env() noexcept;
    /// Dynamic check for `STRATA_SWIFT_SAM_HYBRID` (never static-const cached, never presence-only).
    static bool swift_sam_hybrid_from_env() noexcept;
    /// Dynamic check for `STRATA_SUFFIX_PREFILL_OVERLAP` (default OFF, shelf 67a74ad5-style chunked prompt ingest).
    static bool prefill_overlap_from_env() noexcept;
    size_t index_bytes() const { return (table_.capacity() + previous_.capacity()) * sizeof(uint32_t) + auto_sam_.capacity() * sizeof(AutoPair) +
            (shelf2_.capacity() + shelf4_.capacity()) * sizeof(ShelfBucket); }

    void reset();
    /// Begin a request from validated IDs. Reuse only an exact common prefix; a
    /// short edited tail can be undone on the default index. Never index pending drafts.
    void set_prompt(const std::vector<int64_t>& ids);
    /// Incrementally ingest up to `budget` prompt tokens from `ids[0..prefix_len)` during
    /// chunked prefill (adapted from kusuriya-labs/shelf 67a74ad5). Calling this across
    /// monotonically growing prefixes and finishing with `set_prompt(ids)` produces the
    /// exact same index state and proposals as a single bulk `set_prompt(ids)`.
    size_t ingest_prompt_prefix(const int64_t* ids, size_t prefix_len,
                                size_t budget = static_cast<size_t>(-1), size_t planned_total = 0);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Opt-in extensions (see the top of the file); 0 / -1 = off.
    void set_consensus(int single_min) { cons_single_ = single_min; }
    void set_numeric(int digit0) { digit0_ = digit0; }
    /// Phase H (#8308-inspired) & Roadmap #11: opt-in lazy Suffix Automaton shadow matcher
    /// (STRATA_SHADOW_SAM=1 or STRATA_SWIFT_SAM_HYBRID=1, default OFF, ΔKLD=0).
    void set_shadow_sam(bool on);
    bool shadow_sam_enabled() const noexcept { return shadow_sam_on_; }
    /// Configure from STRATA_SUFFIX_CONS / STRATA_SUFFIX_DIGIT0 / STRATA_SHADOW_SAM / STRATA_SWIFT_SAM_HYBRID.
    void configure_from_env();

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// True when `STRATA_SWIFT_SAM_HYBRID=1` is enabled and the last proposal has high enough match confidence
    /// to bypass MTP drafting directly (target verifier still runs verbatim, KLD = 0).
    bool should_bypass_mtp(int draft_len, bool is_dflash2 = false) const noexcept;

    /// Length of the match behind the last proposal (0 if none); a numeric proposal reports max_match.
    int last_match() const { return last_match_; }
    /// 0 = none, 1 = suffix lookup (plain or consensus), 2 = numeric progression, 3 = shadow SAM: source of last proposal
    int last_source() const { return last_source_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    template <class T> void append_ids(const T* tokens, size_t n);

    struct AutoPair {
        uint32_t pos[2] = {};   // most recent completed ends, 0 = unused (first possible end is 3)
    };
    struct ShelfBucket {
        uint32_t pos[WAYS] = {};   // positions < 2 are never stored
    };
    static constexpr size_t kShelfBuckets = 1u << 14;
    struct CandidateView { const uint32_t* pos; int count; };
    CandidateView candidates(int32_t a, int32_t b, int32_t c, int32_t d, uint32_t* pos);
    // Rebuild in insertion order on geometric growth, preserving rollback
    // probe-chain order and every pre-existing predecessor.
    size_t desired_table_size(size_t tokens) const noexcept;
    void ensure_trigram_capacity(size_t tokens);
    void replace_prompt_prefix(size_t common,size_t incoming);
    void release_excess_index(size_t incoming);

    CandidateView recent(uint32_t end, int limit, uint32_t* pos) const;
    uint64_t key_at(size_t end) const;
    int propose_lookup(int max_k, int32_t* out, bool& repeated);
    void sync_shadow_sam();

    int min_match_, max_match_;
    int cons_single_ = 0;
    int digit0_ = -1;
    std::vector<int32_t> hist_;
    std::vector<uint32_t> table_, previous_; // trigram ends start at 2, 0 means empty
    std::vector<AutoPair> auto_sam_;
    std::vector<ShelfBucket> shelf2_, shelf4_;
    bool periodic_ = false;
    bool shelf_probe_ = false;
    bool shelf_repeat_noted_ = false;
    bool prompt_prefix_active_ = false;
    uintptr_t prompt_prefix_source_ = 0;
    size_t mask_ = 0;
    size_t table_limit_ = 0;
    int last_match_ = 0;
    int last_source_ = 0;
    bool shadow_sam_on_ = false;
    size_t sam_synced_ = 0;
    struct SamHolder;
    std::shared_ptr<SamHolder> sam_holder_;
};

}  // namespace strata::spec

#endif  // STRATA_SPEC_SUFFIX_DRAFTER_HPP
