// src/spec/sam_drafter_test.cpp - Unit tests for SamDrafter (inline edges + overflow), SamLookupSource,
// CascadeRouter, Roadmap #11 SAM/Suffix Hybrid Router, and RX 7800 XT OnlineDraftPolicy SAM arbitration.
#include "strata/spec/sam_drafter.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/drafter_policy_rx7800xt.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)
}  // namespace

int main() {
    using namespace strata::spec;

    {   // Token-by-token acceptance and chunked prompt ingestion must agree even
        // if a single append crosses many slide boundaries (odd/even windows).
        for (const size_t window : {1024u, 1025u}) {
            SamDrafter batched(0, window), single(0, window);
            std::mt19937 gen(91);
            for (size_t n : {4u, 513u, 512u, 1024u, 1u, 2049u, 16389u}) {
                std::vector<int32_t> input(n);
                for (auto& t : input) t = int32_t(gen() % 23);
                for (auto t : input) single.extend(t);
                batched.append(input.data(), input.size());
                CHECK(batched.history() == single.history());
                CHECK(batched.match_len() == single.match_len());
                CHECK(batched.draft(19) == single.draft(19));
                for (int j = 0; j < 7; ++j) {
                    int32_t a[17]{}, b[17]{}; int x=0, y=0;
                    const int k=batched.propose_after(input.data(), std::min<int>(j,n), 17, a, &x);
                    CHECK(k == single.propose_after(input.data(), std::min<int>(j,n), 17, b, &y));
                    CHECK(x == y && std::equal(a, a+k, b));
                }
            }
            const auto own = single.history(); // public history can be used as input
            single.append(own.data(), own.size());
            batched.append(batched.history().data(), batched.size());
            CHECK(batched.history() == single.history());
            CHECK(batched.match_len() == single.match_len());
        }
        // Self-range append without sliding can grow both vectors but
        // must preserve the exact token/index state.
        SamDrafter own_small(0,1024),reference_small(0,1024);
        const int32_t sample[]={1,2,3,4,1,2,3,5,6,7,1,2,3};
        own_small.append(sample,std::size(sample));reference_small.append(sample,std::size(sample));
        own_small.append(own_small.history().data()+2,std::size(sample)-2);
        reference_small.append(sample+2,std::size(sample)-2);
        CHECK(own_small.history()==reference_small.history());
        CHECK(own_small.match_len()==reference_small.match_len());
        CHECK(own_small.draft(19)==reference_small.draft(19));
        SamDrafter stream(0, 4096);
        size_t growths = 0, cap = 0;
        for (int i=0; i<1024; ++i) {
            const int32_t t = i%37;
            stream.append(&t,1);
            if (stream.history().capacity() != cap) { ++growths; cap=stream.history().capacity(); }
        }
        CHECK(growths < 32); // geometric, not one relocation per accepted token
    }
    {   // Fresh replay of each retained half must restore the exact cursor
        // and the same prior occurrence through many sliding wraps.
        SamDrafter sliding(1024, 1024), fresh(4096, 65536);
        uint32_t x = 19;
        for (int i=0; i<8192; ++i) {
            if (fresh.size() == 1024) {
                const auto& h = fresh.history();
                std::vector<int32_t> last(h.end()-512, h.end());
                fresh.reset();
                fresh.append(last.data(),last.size());
            }
            x = x * 1664525u + 1013904223u;
            const int32_t t = i%23 < 19 ? i%23 : int32_t(x >> 20);
            sliding.extend(t);
            fresh.extend(t);
            CHECK(sliding.history() == fresh.history());
            CHECK(sliding.match_len() == fresh.match_len());
            CHECK(sliding.draft(16) == fresh.draft(16));
            int m1=0,m2=0;
            int32_t a[16]{}, b[16]{}, extra[]={i%23, (i+1)%23};
            const int n1=sliding.propose_after(extra,2,16,a,&m1);
            const int n2=fresh.propose_after(extra,2,16,b,&m2);
            CHECK(n1==n2 && m1==m2 && std::equal(a,a+n1,b));
        }
    }

    {
        const int32_t history[] = {10, 20, 30, 40, 50, 99, 10, 20, 30};
        SuffixDrafter suffix(3,64,128);
        suffix.append(history, sizeof(history) / sizeof(history[0]));
        PromptLookupSource own(suffix);
        int32_t out[4]{};
        int match = 0;
        CHECK(own.propose(nullptr,0,0,2,out,&match) == 2 && match == 3 && out[0] == 40 && out[1] == 50);
        CHECK(own.propose(nullptr,4,2,2,out,&match) == 2 && match == 3 && out[0] == 40 && out[1] == 50);
        const int32_t pending[] = {40};
        CHECK(own.propose(pending,1,1,2,out,&match) == 2 && match == 4 && out[0] == 50 && out[1] == 99);
    }

    unsetenv("STRATA_SWIFT_SAM_HYBRID");
    unsetenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN");

    {
        SamDrafter sam;
        const std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40};
        sam.append(seq.data(), seq.size());
        CHECK(sam.match_len() == 4);
        const auto d = sam.draft(3);
        CHECK(d.size() == 3 && d[0] == 50 && d[1] == 60 && d[2] == 70);
        int32_t buf[3] = {};
        CHECK(sam.draft_into(3, buf) == 3 && buf[0] == 50 && buf[1] == 60 && buf[2] == 70);
    }

    {
        SamDrafter sam;
        SuffixDrafter sfx;
        std::vector<int32_t> code;
        code.insert(code.end(), {1, 2, 3});
        for (int i = 0; i < 20; ++i) code.push_back(100 + i);
        for (int r = 0; r < 8; ++r) {
            code.insert(code.end(), {1, 2, 3, 500 + r, 600 + r});
        }
        code.insert(code.end(), {1, 2, 3, 100, 101, 102, 103});
        sam.append(code.data(), code.size());
        sfx.append(code.data(), code.size());
        CHECK(sam.match_len() == 7);
        const auto d = sam.draft(4);
        CHECK(d.size() == 4 && d[0] == 104 && d[1] == 105 && d[2] == 106 && d[3] == 107);
    }

    {
        SamDrafter sam;
        const std::vector<int32_t> hist = {5, 6, 7, 8, 9, 10, 11, 42, 5, 6};
        sam.append(hist.data(), hist.size());
        const size_t sz_before = sam.size();
        const int ml_before = sam.match_len();
        const int32_t extra[] = {7, 8};
        int32_t out[4] = {};
        int m = 0;
        const int k = sam.propose_after(extra, 2, 3, out, &m);
        CHECK(k == 3 && m == 4 && out[0] == 9 && out[1] == 10 && out[2] == 11);
        CHECK(sam.size() == sz_before && sam.match_len() == ml_before);

        SamLookupSource src(sam);
        const int32_t tail[] = {5, 6, 7, 8};
        int32_t out2[4] = {};
        int m2 = 0, src_idx = -1;
        const int k2 = propose_from_sources(src, tail, 4, 2, 3, 3, out2, &m2, &src_idx);
        CHECK(k2 == 3 && m2 == 4 && src_idx == 0 && out2[0] == 9 && out2[1] == 10 && out2[2] == 11);

        // Roadmap #11: propose_hybrid_from_sources dynamic env guard
        bool bypass = true;
        const int k3 = propose_hybrid_from_sources(src, tail, 4, 2, 3, 3, out2, &m2, &src_idx, &bypass, false);
        CHECK(k3 == 3 && m2 == 4 && !bypass);  // OFF by default

        setenv("STRATA_SWIFT_SAM_HYBRID", "1", 1);
        const int k4 = propose_hybrid_from_sources(src, tail, 4, 2, 3, 3, out2, &m2, &src_idx, &bypass, false);
        CHECK(k4 == 3 && m2 == 4 && bypass);   // ON with match=4 >= skip_min(4)
        setenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN", "6", 1);
        const int k5 = propose_hybrid_from_sources(src, tail, 4, 2, 3, 3, out2, &m2, &src_idx, &bypass, false);
        CHECK(k5 == 3 && m2 == 4 && !bypass);  // Raised skip_min=6 -> augment instead of bypass
        unsetenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN");
        setenv("STRATA_SWIFT_SAM_HYBRID", "0", 1);
        CHECK(!swift_sam_hybrid_enabled());
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
    }

    // High fan-out state test (spills past kInlineCap=4 into overflow map, tests cloning + redirect)
    {
        SamDrafter sam;
        std::vector<int32_t> seq;
        for (int b = 0; b < 12; ++b) {
            seq.push_back(77);
            seq.push_back(88);
            seq.push_back(1000 + b);
            seq.push_back(2000 + b);
            seq.push_back(3000 + b);
        }
        seq.push_back(77);
        seq.push_back(88);
        seq.push_back(1005);
        sam.append(seq.data(), seq.size());
        CHECK(sam.match_len() == 3);
        int32_t out[2] = {};
        CHECK(sam.draft_into(2, out) == 2 && out[0] == 2005 && out[1] == 3005);
    }

    {
        SamDrafter sam(1024, 1024);
        for (int i = 0; i < 2500; ++i) sam.extend(i % 64);
        CHECK(sam.size() <= 1024);
        CHECK(sam.match_len() > 0);
        const auto d = sam.draft(4);
        CHECK(!d.empty());
        sam.reset();
        CHECK(sam.size() == 0 && sam.match_len() == 0);
    }

    CHECK(!cascade_should_skip_neural_draft(3, false));
    CHECK(cascade_should_skip_neural_draft(4, false));
    CHECK(!cascade_should_skip_neural_draft(5, true));
    CHECK(cascade_should_skip_neural_draft(6, true));

    // RX 7800 XT OnlineDraftPolicy SAM hybrid arbitration + Linear-Only GDN guard
    {
        using namespace strata::spec::rx7800xt;
        OnlinePolicyConfig cfg;
        cfg.enabled = true;
        cfg.max_t = 8;
        OnlineDraftPolicy pol(cfg);
        // Feed realistic RX 7800 XT timings: MTP 3-row (2 draft steps) = 18 ms, Copy 6-row (0 draft steps) = 17 ms
        for (int i = 0; i < 12; ++i) {
            CHECK(pol.observe(false, 3, 2, 0, 18.0, 2) == PolicyStatus::Ok);
            CHECK(pol.observe(true, 6, 5, 10, 17.0, 0) == PolicyStatus::Ok);
        }
        const auto pick = pol.select_sam_hybrid_window(/*neural_t=*/3, /*sam_k=*/5, /*sam_match=*/10, false);
        CHECK(pick.status == PolicyStatus::Ok && pick.bypass_neural && pick.window >= 4);

        // TreeVerify must still be unconditionally rejected on 30-layer GDN
        const auto bad = pol.select_sam_hybrid_window(3, 5, 10, false, VerifyTopology::TreeVerify);
        CHECK(bad.status == PolicyStatus::RejectedTreeVerifyOnGdn && !bad.bypass_neural && bad.window == 1);
    }

    {
        std::mt19937 rng(20261205);
        SamDrafter sam;
        std::vector<int32_t> hist;
        for (int step = 0; step < 500; ++step) {
            const int32_t t = (step % 25 < 10 && hist.size() > 20) ? hist[hist.size() - 20] : static_cast<int32_t>(rng() % 8);
            sam.extend(t);
            hist.push_back(t);
            const auto d = sam.draft(4);
            if (!d.empty()) {
                const int ml = sam.match_len();
                CHECK(ml > 0 && static_cast<size_t>(ml) < hist.size());
                bool found = false;
                const size_t pat_len = static_cast<size_t>(ml) + d.size();
                for (size_t i = 0; i + pat_len <= hist.size(); ++i) {
                    bool ok = true;
                    for (int j = 0; j < ml; ++j) {
                        if (hist[i + j] != hist[hist.size() - ml + j]) { ok = false; break; }
                    }
                    if (!ok) continue;
                    for (size_t j = 0; j < d.size(); ++j) {
                        if (hist[i + ml + j] != d[j]) { ok = false; break; }
                    }
                    if (ok) { found = true; break; }
                }
                CHECK(found);
            }
        }
    }

    // Red-team R7: env_max_tokens must reject trailing junk
    {
        setenv("STRATA_SAM_MAX_TOKENS", "4096abc", 1);
        CHECK(SamDrafter::env_max_tokens() == 65536);
        setenv("STRATA_SAM_MAX_TOKENS", "8192", 1);
        CHECK(SamDrafter::env_max_tokens() == 8192);
        unsetenv("STRATA_SAM_MAX_TOKENS");
    }

    // R46 Stream 6: flat open-addressed overflow table, 64B cache-line State layout,
    // extreme int32_t token IDs, multi-resize growth, and overflow state cloning/redirection.
    {
        if constexpr (sizeof(void*) == 8) {
            static_assert(sizeof(SamDrafter::State) == 64, "SamDrafter::State must fit in one 64B cache line");
        }
        SamDrafter sam(1024, 4096);
        std::vector<int32_t> seq;
        // Force root state (0) and repeated hub states to overflow past kInlineCap=4 and trigger multiple resizes (>80 edges),
        // including boundary int32_t keys (INT32_MIN, -1, 0, INT32_MAX) that must never collide with empty sentinel v=-1.
        const int32_t hub = INT32_MIN;
        const int32_t specials[] = {INT32_MIN, -1, 0, 1, INT32_MAX, -42, 42};
        for (int i = 0; i < 96; ++i) {
            const int32_t tok = (i < 7) ? specials[i] : (10000 + i * 17);
            seq.push_back(hub);
            seq.push_back(tok);
            seq.push_back(20000 + i);
        }
        // Repeat a pattern through an overflowed hub state to trigger clone + redirect_edge on overflow tables.
        seq.push_back(hub);
        seq.push_back(INT32_MAX);
        sam.append(seq.data(), seq.size());
        CHECK(sam.match_len() >= 2);
        const auto d = sam.draft(3);
        CHECK(!d.empty() && d[0] == 20004);

        // Verify direct State copy & move semantics on an overflowed table.
        SamDrafter::State st;
        for (int i = 0; i < 40; ++i) {
            const int32_t k = (i == 0) ? INT32_MIN : (i == 1 ? -1 : (i == 2 ? INT32_MAX : i * 31));
            CHECK(st.emplace_edge(k, i) == -1);
        }
        CHECK(st.find_edge(INT32_MIN) == 0);
        CHECK(st.find_edge(-1) == 1);
        CHECK(st.find_edge(INT32_MAX) == 2);
        CHECK(st.redirect_edge(INT32_MAX, 2, 777));
        CHECK(!st.redirect_edge(INT32_MAX, 2, 888));
        SamDrafter::State copied(st);
        CHECK(copied.find_edge(INT32_MIN) == 0 && copied.find_edge(-1) == 1 && copied.find_edge(INT32_MAX) == 777);
        SamDrafter::State moved(std::move(copied));
        CHECK(moved.find_edge(INT32_MAX) == 777 && moved.find_edge(39 * 31) == 39 && copied.find_edge(39 * 31) == -1);

        // Verify swift_sam_hybrid_skip_min_active matches swift_sam_hybrid_skip_min when enabled.
        setenv("STRATA_SWIFT_SAM_HYBRID", "1", 1);
        setenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN", "7", 1);
        CHECK(swift_sam_hybrid_skip_min(false) == 7 && swift_sam_hybrid_skip_min_active(false) == 7);
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
        unsetenv("STRATA_SWIFT_SAM_HYBRID_SKIP_MIN");
    }

    if (g_fails == 0) std::printf("sam_drafter_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
