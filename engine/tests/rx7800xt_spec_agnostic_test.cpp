// engine/tests/rx7800xt_spec_agnostic_test.cpp
// Model-agnostic and quant-agnostic bit-exact parity tests for R52 Stream 7
// speculative drafting optimizations (SuffixDrafter, DraftPolicy, Controller).

#include "strata/spec/controller.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond) expect((cond), #cond, __LINE__)

bool bit_eq(double a, double b) {
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// Simple deterministic PRNG (xorshift64*) for reproducible token streams across vocab sizes.
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    int32_t tok(int32_t vocab) { return static_cast<int32_t>(next() % static_cast<uint64_t>(vocab)); }
};

// Brute-force reference plain suffix matcher over history[0..n-1] (exact semantics of SuffixDrafter default index).
int ref_plain_match(const std::vector<int32_t>& hist, int min_match, int max_match, int max_k,
                    int32_t* out, int& out_last_match) {
    out_last_match = 0;
    const size_t n = hist.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    // Collect up to WAYS-1 = 3 most recent prior occurrences of the ending trigram.
    std::vector<size_t> cands;
    for (size_t p = cur; p >= 3 && cands.size() < 3;) {
        --p;
        if (hist[p] == hist[cur] && hist[p - 1] == hist[cur - 1] && hist[p - 2] == hist[cur - 2]) {
            cands.push_back(p);
        }
    }
    size_t best_end = 0;
    int best_len = 0;
    for (size_t p : cands) {
        int len = 0;
        while (len < max_match && static_cast<size_t>(len) <= p &&
               hist[p - static_cast<size_t>(len)] == hist[cur - static_cast<size_t>(len)]) {
            ++len;
        }
        if (len > best_len) {
            best_len = len;
            best_end = p;
        }
        if (best_len == max_match) break;
    }
    if (best_len < min_match) return 0;
    out_last_match = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist[q];
    return k;
}

void test_suffix_drafter_plain_parity() {
    using strata::spec::SuffixDrafter;
    // Test across multiple vocab sizes (32K Llama-like, 128K Qwen/Llama3-like, 256K Gemma-like)
    // and multiple max_match settings (16, 32, 64) including odd/even match lengths.
    const int vocabs[] = {32000, 128000, 256000};
    const int max_matches[] = {16, 32, 64};
    Rng rng;

    for (int vocab : vocabs) {
        for (int max_m : max_matches) {
            SuffixDrafter d_batch(3, max_m, 4096);
            SuffixDrafter d_single(3, max_m, 4096);
            std::vector<int32_t> hist;

            // Build a prompt with repeated code-like spans of lengths 3, 4, 7, 15, 16, 31, 32, 33, 63, 64, 70.
            std::vector<int32_t> base_block(80);
            for (int i = 0; i < 80; ++i) base_block[static_cast<size_t>(i)] = rng.tok(vocab);

            // Seed with unique prefix + copies + noise + exact suffix repeats.
            for (int i = 0; i < 120; ++i) hist.push_back(rng.tok(vocab));
            hist.insert(hist.end(), base_block.begin(), base_block.end());
            for (int i = 0; i < 40; ++i) hist.push_back(rng.tok(vocab));
            // Insert shorter copy first, then longer copy later, to verify tie-breaking & length selection.
            hist.insert(hist.end(), base_block.begin() + 20, base_block.begin() + 60);
            for (int i = 0; i < 20; ++i) hist.push_back(rng.tok(vocab));

            d_batch.append(hist.data(), hist.size());
            for (int32_t t : hist) d_single.append(t);

            // Now stream tokens that trigger matches of every length from 3 up to 70.
            const int probe_lens[] = {3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 70};
            for (int L : probe_lens) {
                std::vector<int32_t> step;
                step.push_back(rng.tok(vocab));  // break previous match
                for (int i = 0; i < L; ++i) step.push_back(base_block[static_cast<size_t>(i)]);
                for (int32_t t : step) {
                    hist.push_back(t);
                    d_batch.append(&t, 1);
                    d_single.append(t);

                    int32_t out_b[16]{}, out_s[16]{}, out_ref[16]{};
                    int ref_m = 0;
                    const int kb = d_batch.propose(8, out_b);
                    const int ks = d_single.propose(8, out_s);
                    const int kr = ref_plain_match(hist, 3, max_m, 8, out_ref, ref_m);

                    CHECK(kb == ks);
                    CHECK(kb == kr);
                    CHECK(d_batch.last_match() == d_single.last_match());
                    CHECK(d_batch.last_match() == ref_m);
                    for (int j = 0; j < kr; ++j) {
                        CHECK(out_b[j] == out_ref[j]);
                        CHECK(out_s[j] == out_ref[j]);
                    }
                }
            }
        }
    }
}

void test_suffix_drafter_chunked_and_modes() {
    using strata::spec::SuffixDrafter;
    Rng rng;
    std::vector<int64_t> prompt(600);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = rng.tok(64);
    // Repeat a 40-token span near the end.
    for (size_t i = 0; i < 40; ++i) prompt[560 + i] = prompt[100 + i];

    // 1. Chunked ingest_prompt_prefix vs bulk set_prompt parity.
    SuffixDrafter d_bulk(3, 32, 4096);
    SuffixDrafter d_chunk(3, 32, 4096);
    d_bulk.set_prompt(prompt);
    for (size_t pos = 64; pos <= prompt.size(); pos += 64) {
        d_chunk.ingest_prompt_prefix(prompt.data(), std::min(pos, prompt.size()), 64);
    }
    d_chunk.set_prompt(prompt);

    int32_t ob[16]{}, oc[16]{};
    const int kb = d_bulk.propose(8, ob);
    const int kc = d_chunk.propose(8, oc);
    CHECK(kb == kc && kb > 0);
    CHECK(d_bulk.last_match() == d_chunk.last_match());
    for (int i = 0; i < kb; ++i) CHECK(ob[i] == oc[i]);

    // 2. Consensus mode parity (multiple occurrences agreeing on structural tokens).
    SuffixDrafter d_cons(3, 32, 4096);
    d_cons.set_consensus(12);
    // Pattern: { "id": X, "ok": true }
    const std::vector<int32_t> rec1 = {1, 2, 3, 100, 4, 5, 6, 7, 901};
    const std::vector<int32_t> rec2 = {1, 2, 3, 200, 4, 5, 6, 7, 902};
    const std::vector<int32_t> tail = {1, 2, 3};
    d_cons.append(rec1.data(), rec1.size());
    d_cons.append(rec2.data(), rec2.size());
    d_cons.append(tail.data(), tail.size());
    int32_t oc2[8]{};
    // Next token diverges (100 vs 200), and match length 3 < cons_single=12 -> 0 tokens proposed.
    CHECK(d_cons.propose(4, oc2) == 0);
    // Append agreeing prefix after divergence: {4, 5, 6} -> next token 7 agrees!
    const std::vector<int32_t> tail2 = {300, 4, 5, 6};
    d_cons.append(tail2.data(), tail2.size());
    CHECK(d_cons.propose(4, oc2) == 1);
    CHECK(oc2[0] == 7);

    // 3. Numeric progression parity (degree 1 and degree 2 columns).
    std::vector<int32_t> num_hist;
    const int d0 = 1000;
    const int sep = 42;
    // Rows: 0, 1, 4, 9, 16, 25 -> next is 36
    const int vals[] = {0, 1, 4, 9, 16, 25};
    for (int v : vals) {
        std::string s = std::to_string(v);
        for (char c : s) num_hist.push_back(d0 + (c - '0'));
        num_hist.push_back(sep);
    }
    int32_t onum[8]{};
    const int kn = strata::spec::numeric_progression_draft(num_hist, d0, 4, onum);
    CHECK(kn == 4);
    CHECK(onum[0] == d0 + 3 && onum[1] == d0 + 6 && onum[2] == sep && onum[3] == d0 + 4);

    // 4. Auto-SAM and Shelf 2/4-gram modes with propose_after.
    SuffixDrafter d_auto(4, 32, 4096, /*auto_sam_min=*/4, /*shelf_index=*/false);
    SuffixDrafter d_shelf(3, 32, 4096, /*auto_sam_min=*/0, /*shelf_index=*/true);
    std::vector<int32_t> p32(prompt.begin(), prompt.end());
    d_auto.append(p32.data(), p32.size());
    d_shelf.append(p32.data(), p32.size());
    const int32_t extra[4] = {p32[140], p32[141], p32[142], p32[143]};
    int32_t oa[8]{}, os[8]{};
    CHECK(d_auto.propose_after(extra, 4, 4, oa) >= 0);
    CHECK(d_shelf.propose_after(extra, 4, 4, os) >= 0);
}

void test_controller_bit_exact_parity() {
    using strata::spec::Choice;
    using strata::spec::Controller;
    using strata::spec::CostModel;
    using strata::spec::K_MAX;
    using strata::spec::Source;

    auto ref_choose = [](const Controller& ctrl, int lookup_avail, int lookup_match, bool mtp_ready,
                         double min_gain) -> Choice {
        const CostModel& cm = ctrl.cost();
        Choice best;
        const double base_ms = cm.step_ms(0, false);
        const double baseline = (std::isfinite(base_ms) && base_ms > 0.0) ? (1.0 / base_ms) : 0.0;
        best.tokens_per_ms = baseline;
        auto consider = [&](Source s, int k, double e) {
            if (!std::isfinite(e) || e <= 0.0) return;
            const double dt = cm.step_ms(k, s == Source::Mtp);
            if (!std::isfinite(dt) || dt <= 0.0) return;
            const double rate = e / dt;
            if (std::isfinite(rate) && rate > best.tokens_per_ms) best = Choice{s, k, e, rate};
        };
        const int lk = std::clamp(lookup_avail, 0, K_MAX);
        if (lk > 0) {
            const double q = std::clamp(ctrl.lookup_accept(lookup_match), 0.0, 1.0);
            double e = 1.0, run = 1.0;
            for (int k = 1; k <= lk; ++k) {
                run *= q;
                e += run;
                consider(Source::Lookup, k, e);
            }
        }
        if (mtp_ready) {
            double e = 1.0, run = 1.0;
            for (int k = 1; k <= K_MAX; ++k) {
                run *= std::clamp(ctrl.mtp_accept(k - 1), 0.0, 1.0);
                e += run;
                consider(Source::Mtp, k, e);
            }
        }
        if (best.source != Source::None && best.tokens_per_ms < baseline * (1.0 + min_gain)) {
            Choice none;
            none.tokens_per_ms = baseline;
            return none;
        }
        return best;
    };

    // Sweep default, low-hit-rate MoE, dense-only, and degenerate NaN/Inf cost models.
    std::vector<CostModel> models;
    models.push_back(CostModel{});
    {
        CostModel m;
        m.dense_ms = 4.2;
        m.cpu_all_miss_ms = 0.0;
        m.hit_rate = 1.0;
        m.sync_ms = 0.3;
        m.mtp_draft_ms = 0.5;
        models.push_back(m);
    }
    {
        CostModel m;
        m.dense_ms = std::numeric_limits<double>::quiet_NaN();
        m.hit_rate = -0.5;
        m.distinct_ratio[2] = std::numeric_limits<double>::infinity();
        models.push_back(m);
    }

    for (const CostModel& cm : models) {
        Controller ctrl(cm, 0.05, 0.05);
        for (int lk = 0; lk <= K_MAX; ++lk) {
            for (int lm : {3, 6, 10, 20}) {
                for (bool mtp : {false, true}) {
                    const Choice got = ctrl.choose(lk, lm, mtp);
                    const Choice ref = ref_choose(ctrl, lk, lm, mtp, 0.05);
                    CHECK(got.source == ref.source);
                    CHECK(got.k == ref.k);
                    CHECK(bit_eq(got.expected_tokens, ref.expected_tokens));
                    CHECK(bit_eq(got.tokens_per_ms, ref.tokens_per_ms));
                }
            }
        }
    }

    // Dynamic env toggle test for STRATA_SPEC_EWMA_FAST_THROTTLE (verifies no static const caching).
    ::unsetenv("STRATA_SPEC_EWMA_FAST_THROTTLE");
    Controller c_off(CostModel{}, 0.05, 0.10);
    Controller c_dyn(CostModel{}, 0.05, 0.10);
    Choice ch{Source::Mtp, 4, 3.0, 0.1};
    c_off.observe(ch, 1, 0);
    c_dyn.observe(ch, 1, 0);
    CHECK(bit_eq(c_off.mtp_accept(1), c_dyn.mtp_accept(1)));

    ::setenv("STRATA_SPEC_EWMA_FAST_THROTTLE", "1", 1);
    c_dyn.observe(ch, 1, 0);
    ::unsetenv("STRATA_SPEC_EWMA_FAST_THROTTLE");
    c_off.observe(ch, 1, 0);
    // With fast throttle ON, rejection at position 1 decays 2x faster -> strictly lower acceptance.
    CHECK(c_dyn.mtp_accept(1) < c_off.mtp_accept(1));
    // After unsetting, next rejection decays at normal ema_ rate again.
    const double before = c_dyn.mtp_accept(1);
    c_dyn.observe(ch, 1, 0);
    const double expected_after = before + 0.10 * (0.0 - before);
    CHECK(bit_eq(c_dyn.mtp_accept(1), expected_after));
}

void test_draft_policy_and_cost_learner_parity() {
    using strata::spec::CostLearner;
    using strata::spec::DraftPolicy;

    // 1. DraftPolicy::clamp_sample & observe parity with robust=false and robust=true.
    {
        DraftPolicy p_plain(16, 0.03);
        p_plain.set_robust(false);
        p_plain.observe(false, 4, 2, 0, 20.0);
        CHECK(std::fabs(p_plain.cost_ms(4) - 20.0) < 1e-12);
        // Second observation of an unmeasured size with !robust_ must take raw ms directly.
        p_plain.observe(true, 8, 6, 16, 45.0);
        CHECK(std::fabs(p_plain.cost_ms(8) - 45.0) < 1e-12);
        // Empty apply_costs must be a safe no-op.
        p_plain.apply_costs(100);
        CHECK(std::fabs(p_plain.cost_ms(8) - 45.0) < 1e-12);

        DraftPolicy p_rob(16, 0.03);
        p_rob.set_robust(true);
        p_rob.observe(false, 4, 2, 0, 20.0);
        // First use of size 8 with robust_=true uses the scaled guess from size 4, not a cold 200ms spike.
        const double guess8 = p_rob.cost_ms(8);
        p_rob.observe(true, 8, 6, 16, 200.0);
        CHECK(std::fabs(p_rob.cost_ms(8) - guess8) < 1e-12);
        // Subsequent observation of size 8 clamps at 2 * known.
        const double before8 = p_rob.cost_ms(8);
        p_rob.observe(true, 8, 6, 16, 500.0);
        const double expected8 = 0.5 * before8 + 0.5 * (2.0 * before8);  // alpha = max(0.1, 1/(1+1)) = 0.5
        CHECK(std::fabs(p_rob.cost_ms(8) - expected8) < 1e-12);
    }

    // 2. CostLearner early-out, table(), and fused trimmed_mean_with_median_and_spikes() check().
    {
        CostLearner cl;
        // Fresh-only: state_known & state_effect must be false (early-out path).
        for (int i = 0; i < 60; ++i) {
            cl.add(0, 2, 10.0 + (i % 3) * 0.1, 1.0);
            cl.add(0, 4, 16.0 + (i % 3) * 0.1, 1.0);
        }
        CHECK(!cl.state_known(0, 20));
        CHECK(!cl.state_effect(0, 20));
        const auto v_clean = cl.check(100, 20);
        CHECK(v_clean.ready && !v_clean.disturbed && v_clean.why.empty());
        const auto tab = cl.table(0, 20, 6);
        CHECK(tab.size() == 6);
        for (size_t i = 1; i < tab.size(); ++i) CHECK(tab[i] >= tab[i - 1]);

        // Spike detection parity: inject >5% spikes (>2x median) without drift.
        CostLearner cl_spike;
        for (int i = 0; i < 50; ++i) {
            // Interleave spikes evenly across first and second halves so drift stays small while spikes > 5%.
            const double ms = (i % 10 == 0) ? 30.0 : 10.0;
            cl_spike.add(0, 3, ms, 1.0);
        }
        const auto v_spike = cl_spike.check(40, 20);
        CHECK(v_spike.disturbed);
        CHECK(v_spike.why.find("above twice the median") != std::string::npos);

        // Drift takes precedence over spikes in Verdict::why when both occur.
        CostLearner cl_both;
        for (int i = 0; i < 25; ++i) cl_both.add(0, 3, 10.0, 1.0);
        for (int i = 0; i < 25; ++i) cl_both.add(0, 3, (i < 6) ? 40.0 : 15.0, 1.0);
        const auto v_both = cl_both.check(40, 20);
        CHECK(v_both.disturbed);
        CHECK(v_both.why.find("first half") != std::string::npos);
    }

    // 3. DraftPolicy allowed-mask + observe_probs parity.
    {
        DraftPolicy dp(16, 0.03);
        dp.set_sizes((1u << 1) | (1u << 2) | (1u << 4) | (1u << 8));
        const float probs[4] = {0.95f, 0.85f, 0.60f, 0.20f};
        dp.observe_probs(probs, 4, 2);
        CHECK(dp.draft_rate(0.95) > 0.90);
        CHECK(dp.fit(7) == 4);
        CHECK(dp.fit(10) == 8);
    }
}

}  // namespace

int main() {
    test_suffix_drafter_plain_parity();
    test_suffix_drafter_chunked_and_modes();
    test_controller_bit_exact_parity();
    test_draft_policy_and_cost_learner_parity();
    if (g_failures != 0) {
        std::fprintf(stderr, "rx7800xt_spec_agnostic_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("rx7800xt_spec_agnostic_test: PASS\n");
    return 0;
}
