// src/q4lite/q4_draft.hpp - host draft sources of the speculative decoder (lane Q4-C1, 0.2.27; Roadmap #11 SAM/Suffix hybrid).  No GPU, no CUDA headers.
//
// The MTP chain drafts 2 tokens a round.  Structured output (JSON, tables, counting) is mostly text the sequence already contains or text that follows a
// rule, and a verify window of 8-16 tokens costs little more than one of 3 on this model (the dense trunk is read once), so the decoder can take its drafts
// from the history instead: a suffix lookup (prompt / output n-gram), a lazy Suffix Automaton (STRATA_SWIFT_SAM_HYBRID=1) for long-context needle/code spans,
// and a numeric progression (1, 2, 3 ...; ids; columns of a table that are polynomials of the row).
// Every draft is only a proposal: the target verifies the whole window and keeps the longest prefix it agrees with, so greedy output stays identical to plain decoding (KLD = 0).
//
// Switch: `--lookup N` (min match, 0 = off, the default: the decoder is then exactly the MTP-only one), `--num-draft DIGIT0` (token id of '0'), `STRATA_SWIFT_SAM_HYBRID=1`.
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::spec { class SuffixDrafter; }

namespace strata::q4lite {

inline bool sam_hybrid_env_enabled() noexcept {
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

struct LookupCfg {
    int min_match = 0;          // 0 = suffix lookup off; else the last min_match+ tokens must have occurred before (3 or more)
    int max_t = 16;             // widest verify window (2..16)
    int min_len = 1;            // a host window needs at least this many draft tokens
    bool warm = true;           // run every window size once at start (graph capture) so that no request pays for it
    int digit0 = -1;            // numeric progression drafter: token id of '0' ('0'..'9' are consecutive ids); -1 = off
    bool prefer_mtp_first = false;   // MTP draft 1 wins over a host window of exactly one token (default: no)
    int cons_single = 0;             // 0 = plain suffix lookup; N > 0 = consensus lookup: with 2+ earlier occurrences only the continuation they agree on is drafted (templates: keys and braces, not values); a single occurrence needs an N-token match
    float mtp_tau = 0.0f;            // --mtp-conf TAU: an MTP window keeps the drafts while the product of the draft head's top-1 probabilities stays >= TAU (0 = all K drafts)
    bool sam_hybrid = false;         // Roadmap #11: enable lazy SAM/Suffix hybrid drafting (also enabled dynamically by STRATA_SWIFT_SAM_HYBRID=1)
    bool enabled() const noexcept { return min_match > 0 || digit0 >= 0 || mtp_tau > 0.0f || sam_hybrid || sam_hybrid_env_enabled(); }
};

enum DraftSrc { kSrcMtp = 0, kSrcLookup = 1, kSrcNumeric = 2, kSrcGrammar = 3, kSrcSam = 4 };

// the numeric progression drafter on a token history: digit0 .. digit0 + 9 are the digit tokens.  Writes up to max_k continuation tokens to out; returns how many.
int numeric_progression_draft(const std::vector<int>& hist, int digit0, int max_k, int* out);

class HostDrafter {
public:
    explicit HostDrafter(const LookupCfg& cfg, size_t capacity_tokens);
    ~HostDrafter();
    HostDrafter(const HostDrafter&) = delete;
    HostDrafter& operator=(const HostDrafter&) = delete;
    // history = seq (the tokens so far, the last one is the pending token).  rebuild: from scratch (a new request); sync: appends seq[history size ..) (the caller only appends to seq)
    void rebuild(const std::vector<int>& seq);
    void sync(const std::vector<int>& seq);
    // up to max_k draft tokens that continue the history; *src = DraftSrc of the winner, *match = its match length / confidence
    int propose(int max_k, int* out, int* src, int* match);
    // Roadmap #11: true when SAM/Suffix hybrid is active (via cfg_.sam_hybrid or dynamic STRATA_SWIFT_SAM_HYBRID=1)
    bool sam_hybrid_active() const noexcept;
    // Roadmap #11: true when a high-confidence SAM/Suffix span can bypass MTP drafting directly (target verifier unchanged, KLD = 0)
    bool should_bypass_mtp(int src, int match_len, int draft_len, bool is_dflash2 = false) const noexcept;
    const LookupCfg& cfg() const { return cfg_; }
private:
    LookupCfg cfg_;
    size_t cap_;
    std::unique_ptr<strata::spec::SuffixDrafter> sfx_;
};

}  // namespace strata::q4lite
