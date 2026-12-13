// engine/tests/pr19_w3_spec_sam_suffix_test.cpp
// Win11 + Linux portable C++17 unit tests for PR #19 Wave 3 Lane W3-04:
//   - SuffixDrafter (zero-mutation propose_after, capacity/min_match/max_match/null edge cases)
//   - propose_from_sources (fast-path no-alloc, stack+heap scratch, tie-break, null/bounds safety)
//   - SamDrafter / SamLookupSource / AdaptiveSpecController / UnbiasedAdaptiveSpecController
//   - ubtree_prune_to_budget (strict weak ordering, multiple roots, NaN log_prob, max_depth, zero cap)
//   - block_verify_accept_len (lossless Delta-KLD=0, null/NaN/zero-prob guards)
//   - mtp_cum_window (default OFF, zero cap, NaN/out-of-range probs, cost-aware cutoff)
#include "strata/spec/draft_source.hpp"
#include "strata/spec/mtp_cum_window.hpp"
#include "strata/spec/sam_drafter.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/ubtree_verify.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                            \
        }                                                                         \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

class FixedDraftSource final : public strata::spec::DraftSource {
public:
    FixedDraftSource(const char* tag, std::vector<int32_t> toks, int match_len)
        : name_(tag), toks_(std::move(toks)), match_len_(match_len) {}
    const char* name() const override { return name_; }
    int propose(const int32_t*, int, int, int max_k, int32_t* out, int* match) override {
        if (match) *match = match_len_;
        const int n = std::min(max_k, static_cast<int>(toks_.size()));
        for (int i = 0; i < n; ++i) out[i] = toks_[static_cast<size_t>(i)];
        return n;
    }

private:
    const char* name_;
    std::vector<int32_t> toks_;
    int match_len_;
};

void test_swift_autosam() {
    using namespace strata::spec;
    unset_env_var("STRATA_MTP_AUTOSAM");
    set_env_var("STRATA_MTP_AUTOSAM_MIN_MATCH", "7");
    CHECK(SuffixDrafter::auto_sam_min_from_env() == 0);
    set_env_var("STRATA_MTP_AUTOSAM", "1");
    CHECK(SuffixDrafter::auto_sam_min_from_env() == 7);
    for (const char* bad : {"", "3", "-1", "7bad", "9999999999999999999999999"}) {
        set_env_var("STRATA_MTP_AUTOSAM_MIN_MATCH", bad);
        CHECK(SuffixDrafter::auto_sam_min_from_env() == 4);
    }
    set_env_var("STRATA_MTP_AUTOSAM", "10");
    CHECK(SuffixDrafter::auto_sam_min_from_env() == 0);
    unset_env_var("STRATA_MTP_AUTOSAM");
    unset_env_var("STRATA_MTP_AUTOSAM_MIN_MATCH");

    SuffixDrafter d(3, 64, 131072, 4), legacy(3, 64, 128);
    CHECK(d.index_bytes() > 0 && d.index_bytes() <= 512 * 1024);
    int32_t out[] = {-1, -1, -1, -1};
    const int32_t trip[] = {9, 1, 2, 3, 81, 8, 1, 2, 3};
    d.append(trip, 9);
    legacy.append(trip, 9);
    CHECK(d.propose(1, out) == 0 && d.last_match() == 0 && d.last_source() == 0);
    CHECK(legacy.propose(1, out) == 1 && out[0] == 81 && legacy.last_match() == 3);

    // Many records share the final trigram. A 4-token key retains the old
    // matching context instead of letting unrelated records evict it.
    const std::vector<int32_t> prefix = {9,1,2,3,81,82, 8,1,2,3,83, 7,1,2,3,84,
                                         6,1,2,3,85, 5,1,2,3,86, 9,1};
    d.reset();
    legacy.reset();
    d.append(prefix.data(), 3);
    d.append(prefix.data() + 3, prefix.size() - 3);
    legacy.append(prefix.data(), prefix.size());
    const int32_t head[] = {2, 3};
    CHECK(d.propose_after(head, 2, 2, out) == 2 && out[0] == 81 && out[1] == 82 && out[2] == -1);
    CHECK(d.last_match() == 4 && d.last_source() == 1 && d.history() == prefix);
    CHECK(legacy.propose_after(head, 2, 2, out) == 2 && out[0] == 86 && legacy.last_match() == 3);
    CHECK(d.propose(2, out) == 0);   // no phantom token after a speculative lookup
    SuffixDrafter continued(3, 64, 8, 4);
    continued.append(d.history().data(), d.size());   // as on slot transfer / replay

    // The target accepted only the first MTP token; the second and the
    // proposed tail must never become part of the next request's index.
    d.append(head[0]);
    d.append(99);
    CHECK(d.propose(2, out) == 0 && d.size() == prefix.size() + 2);
    const int32_t retry[] = {9, 1, 2, 3};
    d.append(retry, 4);
    continued.append(head, 2);
    CHECK(d.propose(2, out) == 2 && out[0] == 81 && out[1] == 82);
    CHECK(continued.propose(2, out) == 2 && out[0] == 81 && out[1] == 82);
    CHECK(d.propose(0, out) == 0 && d.last_match() == 0 && d.last_source() == 0);
    CHECK(d.propose(2, nullptr) == 0);
    d.reset();
    d.append(retry, 4);
    CHECK(d.propose(1, out) == 0);   // neither self nor stale match
    CHECK(d.propose_after(head, 2, 1, out) == 0);
    d.append(41);
    d.append(retry, 4);
    d.append(42);
    d.append(retry, 4);
    CHECK(d.propose(1, out) == 1 && out[0] == 42);   // most recent tie
    d.set_consensus(8);
    CHECK(d.propose(1, out) == 0);   // both earlier continuations disagree
    SuffixDrafter strict(5, 64, 64, 4);
    strict.append(d.history().data(), d.size());
    CHECK(strict.propose(1, out) == 0);   // stricter --suffix-draft wins

    // Repeatedly overflow a small direct-mapped table; collisions must not
    // manufacture a match even for tokens whose low bits are identical.
    SuffixDrafter small(3, 64, 0, 4);
    const size_t bytes = small.index_bytes();
    for (int32_t i = 0; i < 30000; ++i) {
        small.append(i * 65536);
        CHECK(small.propose(1, out) == 0);
    }
    CHECK(small.index_bytes() == bytes);
    small.reset();
    for (int i = 0; i < 10; ++i) small.append(0);
    CHECK(small.propose(3, out) == 1 && out[0] == 0 && small.last_match() == 9);
}

void test_suffix_drafter_hardening() {
    using namespace strata::spec;

    // Empty history, null pointers, zero/negative max_k, zero capacity_tokens
    {
        SuffixDrafter d(1, 2, 0);  // min_match clamps to 3, max_match clamps to >= 3, cap=0 safe
        d.append(nullptr, 10);
        int32_t out[4] = {};
        CHECK(d.propose(4, out) == 0);
        CHECK(d.propose(0, out) == 0);
        CHECK(d.propose(-3, out) == 0);
        CHECK(d.propose(4, nullptr) == 0);
        CHECK(d.propose_after(nullptr, 5, 4, out) == 0);
        CHECK(d.last_match() == 0);

        const int32_t seq[] = {10, 11, 12, 13, 14, 15, 10, 11, 12};
        d.append(seq, 9);
        const int k = d.propose(3, out);
        CHECK(k == 3 && d.last_match() == 3 && out[0] == 13 && out[1] == 14 && out[2] == 15);
    }

    // Non-mutating propose_after: history pointer & capacity must not change even at exact capacity
    {
        SuffixDrafter d(3, 16, 12);
        const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 1, 2};
        d.append(hist.data(), hist.size());
        const int32_t* ptr_before = d.history().data();
        const size_t cap_before = d.history().capacity();
        const size_t sz_before = d.size();

        const int32_t extra[] = {3, 4, 5};
        int32_t out[4] = {};
        const int k = d.propose_after(extra, 3, 3, out);
        CHECK(k == 3 && d.last_match() == 5 && out[0] == 6 && out[1] == 7 && out[2] == 8);
        CHECK(d.history().data() == ptr_before);
        CHECK(d.history().capacity() == cap_before);
        CHECK(d.size() == sz_before);

        d.reset();
        CHECK(d.size() == 0 && d.last_match() == 0);
        CHECK(d.propose(4, out) == 0);
    }
}

void test_draft_source_fast_path_and_edge_cases() {
    using namespace strata::spec;

    extra_draft_sources().clear();

    // Null / zero-cap guards
    {
        FixedDraftSource own("own", {10, 20, 30}, 4);
        int32_t out[4] = {};
        int m = 99, src = 99;
        CHECK(propose_from_sources(own, nullptr, 0, 0, 0, 3, out, &m, &src) == 0 && m == 0 && src == -1);
        CHECK(propose_from_sources(own, nullptr, -5, -2, -1, 3, out, &m, &src) == 0 && m == 0 && src == -1);
        CHECK(propose_from_sources(own, nullptr, 0, 0, 3, 3, nullptr, &m, &src) == 0 && m == 0 && src == -1);
        // Null match/source output pointers are tolerated
        CHECK(propose_from_sources(own, nullptr, 0, 0, 3, 3, out, nullptr, nullptr) == 3);
        CHECK(out[0] == 10 && out[1] == 20 && out[2] == 30);
    }

    // Extra sources: tie keeps earlier source; strictly longer match overrides; large max_k > 64 uses heap fallback
    {
        std::vector<int32_t> own_toks(80, 1);
        std::vector<int32_t> tie_toks(80, 2);
        std::vector<int32_t> win_toks(80, 3);
        FixedDraftSource own("own", own_toks, 4);
        extra_draft_sources().push_back(std::make_unique<FixedDraftSource>("tie", tie_toks, 4));
        extra_draft_sources().push_back(nullptr);  // null entry safely skipped
        extra_draft_sources().push_back(std::make_unique<FixedDraftSource>("win", win_toks, 7));

        std::vector<int32_t> out(80, 0);
        int m = 0, src = -1;
        const int k = propose_from_sources(own, nullptr, 0, 0, 80, 3, out.data(), &m, &src);
        CHECK(k == 80 && m == 7 && src == 2 && out[0] == 3 && out[79] == 3);

        // Remove winner so tie stays with own (index 0)
        extra_draft_sources().pop_back();
        const int k2 = propose_from_sources(own, nullptr, 0, 0, 4, 3, out.data(), &m, &src);
        CHECK(k2 == 4 && m == 4 && src == 0 && out[0] == 1 && out[3] == 1);
        extra_draft_sources().clear();
    }
}

void test_sam_drafter_and_controllers() {
    using namespace strata::spec;

    // Empty history & huge k in draft()
    {
        SamDrafter sam(64, 512);  // max_tokens < 1024 defaults to 65536
        CHECK(sam.draft(10).empty());
        CHECK(sam.draft(0).empty());
        int32_t out[4] = {};
        int m = 77;
        CHECK(sam.propose_after(nullptr, 0, 4, out, &m) == 0 && m == 0);
        CHECK(sam.propose_after(nullptr, 0, 0, out, &m) == 0);
        CHECK(sam.propose_after(nullptr, 0, 4, nullptr, &m) == 0);

        const std::vector<int32_t> seq = {1, 2, 3, 4, 5, 99, 1, 2, 3};
        sam.append(seq.data(), seq.size());
        const auto huge = sam.draft(1000000);
        CHECK(huge.size() == 6 && huge[0] == 4 && huge[1] == 5 && huge[2] == 99);

        // SamLookupSource negative/null bounds
        SamLookupSource src(sam);
        CHECK(src.propose(nullptr, -3, -1, 2, out, &m) == 2 && m == 3 && out[0] == 4 && out[1] == 5);
    }

    // env_max_tokens parsing
    {
        unset_env_var("STRATA_SAM_MAX_TOKENS");
        CHECK(SamDrafter::env_max_tokens() == 65536);
        set_env_var("STRATA_SAM_MAX_TOKENS", "invalid");
        CHECK(SamDrafter::env_max_tokens() == 65536);
        set_env_var("STRATA_SAM_MAX_TOKENS", "512");
        CHECK(SamDrafter::env_max_tokens() == 65536);
        set_env_var("STRATA_SAM_MAX_TOKENS", "16384");
        CHECK(SamDrafter::env_max_tokens() == 16384);
        unset_env_var("STRATA_SAM_MAX_TOKENS");
    }

    // AdaptiveSpecController NaN/Inf/out-of-range immunity
    {
        AdaptiveSpecController ctl;
        const float before = ctl.ema_accept;
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        CHECK(ctl.update(nan_v, true) == ctl.current_k);
        CHECK(ctl.update(inf_v, false) == ctl.current_k);
        CHECK(std::isfinite(ctl.ema_accept) && ctl.ema_accept == before);
        for (int i = 0; i < 16; ++i) ctl.update(5.0f, true);
        CHECK(ctl.ema_accept <= 1.0f + 1e-6f && ctl.current_k <= ctl.max_k);
    }
}

void test_ubtree_and_block_verify() {
    using namespace strata::spec;

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    // Empty & zero-budget pruning
    {
        std::vector<UbTreeNode> empty;
        CHECK(ubtree_prune_to_budget(empty, 8).empty());
        std::vector<UbTreeNode> nodes = {{1, -1, 0, 0.0f}, {2, 0, 1, -0.1f}};
        CHECK(ubtree_prune_to_budget(nodes, 0).empty());
    }

    // Multiple root nodes + NaN log_prob + max_depth bounds (strict weak ordering regression)
    {
        std::vector<UbTreeNode> nodes = {
            {10, -1, 0, 0.0f},
            {11, -1, 0, -0.5f},
            {20, 0, 1, nan_v},
            {21, 0, 1, -0.2f},
            {22, 0, 1, -0.2f},
            {30, 3, 2, -0.1f},
            {40, 5, 3, -0.05f},
            {50, -1, -1, -0.3f},
        };
        const auto p4 = ubtree_prune_to_budget(nodes, 4);
        CHECK(p4.size() == 4);
        CHECK(p4[0].token_id == 10 && p4[1].token_id == 11);  // roots first, stable order
        CHECK(p4[2].token_id == 40 && p4[3].token_id == 30);  // highest finite log_prob next

        // max_depth = 1 excludes depth 2, 3, and negative depth -1
        const auto d1 = ubtree_prune_to_budget(nodes, 10, /*max_depth=*/1);
        CHECK(d1.size() == 5);
        for (const auto& n : d1) CHECK(n.depth >= 0 && n.depth <= 1);

        // max_depth = 0 keeps only roots
        const auto d0 = ubtree_prune_to_budget(nodes, 10, /*max_depth=*/0);
        CHECK(d0.size() == 2 && d0[0].depth == 0 && d0[1].depth == 0);
    }

    // block_verify_accept_len: null/zero/NaN/zero-target-prob strict lossless checks
    {
        const float p_ok[3] = {0.8f, 0.7f, 0.6f};
        const float q_ok[3] = {0.8f, 0.8f, 0.9f};
        const float u_ok[3] = {0.5f, 0.5f, 0.5f};
        CHECK(block_verify_accept_len(nullptr, q_ok, u_ok, 3) == 0);
        CHECK(block_verify_accept_len(p_ok, nullptr, u_ok, 3) == 0);
        CHECK(block_verify_accept_len(p_ok, q_ok, nullptr, 3) == 0);
        CHECK(block_verify_accept_len(p_ok, q_ok, u_ok, 0) == 0);

        // Zero target prob must NEVER accept even if u == 0.0 (Delta-KLD = 0)
        const float p_zero[3] = {0.9f, 0.0f, 0.9f};
        const float u_zero[3] = {0.0f, 0.0f, 0.0f};
        CHECK(block_verify_accept_len(p_zero, q_ok, u_zero, 3) == 1);

        // NaN target prob stops acceptance cleanly
        const float p_nan[3] = {0.9f, nan_v, 0.9f};
        CHECK(block_verify_accept_len(p_nan, q_ok, u_zero, 3) == 1);

        // NaN/zero q_draft clamps safely to 1e-12; NaN/out-of-range u rejects that step
        const float q_bad[2] = {nan_v, 0.0f};
        const float u_bad[2] = {0.5f, nan_v};
        CHECK(block_verify_accept_len(p_ok, q_bad, u_bad, 2) == 1);

        const float u_high[2] = {1.5f, inf_v};
        CHECK(block_verify_accept_len(p_ok, q_ok, u_high, 2) == 0);
    }
}

void test_mtp_cum_window_hardening() {
    using namespace strata::spec;

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    unset_env_var("STRATA_MTP_CUM_P");
    CHECK(mtp_cum_p() == 0.0 && !mtp_cum_enabled());

    CHECK(sanitize_draft_prob(nan_v) == 0.0);
    CHECK(sanitize_draft_prob(inf_v) == 0.0);
    CHECK(sanitize_draft_prob(-inf_v) == 0.0);
    CHECK(sanitize_draft_prob(-0.25f) == 0.0);
    CHECK(sanitize_draft_prob(1.75f) == 1.0);

    // Zero/negative cap returns 1 (single base row)
    const float dp[3] = {0.9f, 0.9f, 0.9f};
    CHECK(choose_cum_mtp_window(dp, 0, 0.25) == 1);
    CHECK(choose_cum_mtp_window(dp, -4, 0.25) == 1);
    CHECK(choose_cum_mtp_window(dp, 1, 0.25) == 1);

    // Empty vector overload returns 1
    const std::vector<float> empty_v;
    CHECK(choose_cum_mtp_window(empty_v, 0, 0.25) == 1);
    CHECK(choose_cum_mtp_window(empty_v, 5, 0.25) == 1);

    // NaN/negative/out-of-range draft probs stop survival immediately
    const float dp_nan[3] = {0.9f, nan_v, 0.95f};
    CHECK(choose_cum_mtp_window(dp_nan, 4, 0.25) == 2);
    CHECK(std::fabs(expected_accepted_tokens(dp_nan, 4) - 1.9) < 1e-6);
    CHECK(expected_accepted_tokens(nullptr, 4) == 1.0);
    CHECK(expected_accepted_tokens(dp, 0) == 1.0);

    // MtpCumChain with NaN threshold (disabled) and NaN draft prob
    {
        MtpCumChain disabled(nan_v);
        CHECK(disabled.min_cum_p == 0.0);
        CHECK(disabled.step(0.01f) && disabled.verify_window() == 2);

        MtpCumChain active(0.5);
        CHECK(active.step(1.5f));   // clamped to 1.0 -> cum_p = 1.0 >= 0.5
        CHECK(!active.step(nan_v)); // sanitized to 0.0 -> stops
        CHECK(active.verify_window() == 2);
    }
}

}  // namespace

int main() {
    test_suffix_drafter_hardening();
    test_swift_autosam();
    test_draft_source_fast_path_and_edge_cases();
    test_sam_drafter_and_controllers();
    test_ubtree_and_block_verify();
    test_mtp_cum_window_hardening();

    if (g_fails != 0) {
        std::fprintf(stderr, "pr19_w3_spec_sam_suffix_test: FAILED (%d)\n", g_fails);
        return 1;
    }
    std::printf("pr19_w3_spec_sam_suffix_test: OK (0 failures)\n");
    return 0;
}
