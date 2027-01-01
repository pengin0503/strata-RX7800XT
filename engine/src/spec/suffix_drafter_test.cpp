// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//   STRATA_SPEC_COMPACT_PROMPT=0|1 suffix_drafter_test --bench-prompt FILE.ids
//   suffix_drafter_test --bench-reset        isolated host reset timings (no inference)
//   STRATA_MTP_AUTOSAM=1 suffix_drafter_test --simulate [--k K] FILE.ids ...   (Swift T2-3 arm)
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "strata/spec/suffix_drafter.hpp"
#include "strata_0236_dual_suffix_drafter.hpp"

#include <cstdio>
#include <chrono>
#include <climits>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

// Process one arm at a time so peak RSS includes only one index.
int bench_prompt(const char* path) {
    using Clock = std::chrono::steady_clock;
    using Index = strata::spec::DualOrderSuffixDrafter;
    const auto ids = read_ids(path);
    if (ids.size() <= Index::kLongOrder) return 2;
    double build[7], query[7];
    size_t bytes = 0, checksum = 0;
    for (int run = 0; run < 7; ++run) {
        Index index;
        const auto start = Clock::now();
        index.reset(ids);
        const auto ready = Clock::now();
        for (size_t i = 0; i < 4096; ++i) {
            const auto offset = i * 99991 % (ids.size() - Index::kLongOrder);
            int32_t out[16];
            const auto n = index.propose_after(ids.data() + offset, Index::kLongOrder, out, 16);
            checksum += n + (n ? static_cast<uint32_t>(out[0]) : 0);
        }
        const auto end = Clock::now();
        bytes = index.compact_prompt_bytes();
        build[run] = std::chrono::duration<double, std::micro>(ready - start).count();
        query[run] = std::chrono::duration<double, std::micro>(end - ready).count();
    }
    std::sort(build, build + 7);
    std::sort(query, query + 7);
    std::printf("tokens=%zu compact_bytes=%zu build_us=%.1f [%.1f,%.1f] query4096_us=%.1f checksum=%zu\n",
                ids.size(), bytes, build[3], build[0], build[6], query[3], checksum);
    return 0;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16, SuffixDrafter::auto_sam_min_from_env(),
                    SuffixDrafter::shelf_index_from_env());
    d.configure_from_env();
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

// Compare the same driver linked against the baseline and the candidate.
// Neither append time nor initialization is included. No timing assertion.
void bench_reset() {
    using Clock = std::chrono::steady_clock;
    for (int ctx : {40960, 1048576}) {
        SuffixDrafter d(3, 64, ctx + 4096);
        std::vector<int32_t> ids(ctx);
        uint32_t x = 173;
        for (auto& id : ids) {
            x = x * 1664525u + 1013904223u;
            id = int32_t(x >> 14);
        }
        for (int rows : {128, ctx}) {
            double samples[9];
            for (double& us : samples) {
                d.append(ids.data(), rows);
                const auto start = Clock::now();
                d.reset();
                us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            }
            std::sort(samples, samples + 9);
            std::printf("context=%d rows=%d index_bytes=%zu reset_median_us=%.3f\n",
                        ctx, rows, d.index_bytes(), samples[4]);
        }
    }
}

// High-density windows with >49 number segments. Every separator period
// and partial final number must keep its phase after trimming old segments.
void numeric_dense_tail() {
    constexpr int d0 = 100;
    auto add_number = [&](std::vector<int32_t>& h, int n) {
        for (char c : std::to_string(n)) h.push_back(d0 + c - '0');
    };
    for (int p=1; p<=8; ++p) {
        std::vector<int32_t> h, ref;
        for (int i=0; i<104; ++i) {
            const int col = i % p, row = i / p;
            const int value = 200 + 3 * col + row * (col + 1);
            auto& out = i < 99 ? h : ref;
            add_number(out, value);
            out.push_back(900 + col);
        }
        for (int partial=0; partial<=2; ++partial) {
            auto prefix = h;
            prefix.insert(prefix.end(),ref.begin(),ref.begin()+partial);
            int32_t out[8]{};
            const int n = strata::spec::numeric_progression_draft(prefix, d0, 8, out);
            check(n == 8 && std::equal(out,out+n,ref.begin()+partial), "dense numeric suffix preserves separator phase and pending digits");
        }
    }
}

void live_index_growth_and_alias() {
    constexpr size_t ctx=1048576;
    SuffixDrafter lazy(3,64,ctx+4096);
    check(lazy.index_bytes()<=4096,"idle 1M-capacity slot allocates only the small live index");
    // Same logical history in one bulk allocation and across geometric
    // growth, including hash collisions and snapshots after edits.
    std::vector<int64_t> ids;
    for(int j=0;j<1300;++j)ids.insert(ids.end(),{j%29,7,8,9,j%37+300});
    SuffixDrafter bulk(3,64,ctx+4096);
    bulk.set_prompt(ids);
    for(size_t i=0;i<ids.size();++i) {
        lazy.append(static_cast<int32_t>(ids[i]));
        if(i%137==0) {
            SuffixDrafter ref(3,64,ctx+4096);
            ref.set_prompt(std::vector<int64_t>(ids.begin(),ids.begin()+i+1));
            int32_t a[16]{},b[16]{};
            const int n=lazy.propose(16,a);
            check(n==ref.propose(16,b)&&lazy.last_match()==ref.last_match()&&std::equal(a,a+n,b),
                  "live growth preserves exact historical chain ordering");
        }
    }
    int32_t a[16]{},b[16]{};
    int32_t pending[]{7,8,9};
    const int ka=lazy.propose_after(pending,3,16,a),kb=bulk.propose_after(pending,3,16,b);
    check(ka==kb&&lazy.last_match()==bulk.last_match()&&std::equal(a,a+ka,b),"bulk and incremental exact after growth");
    auto short_prompt=ids;short_prompt.resize(59);
    lazy.set_prompt(short_prompt);
    check(lazy.index_bytes()<=4096,"unrelated short prompt releases former long index");
    // A cancelled chunk can have equal endpoints but different interior.
    // Switching the immutable source forces immediate full-prefix repair.
    std::vector<int64_t> first(128,7),second(160,7);
    first[9]=12345;second[9]=54321;
    SuffixDrafter switched(3,64,ctx);
    switched.ingest_prompt_prefix(first.data(),first.size(),first.size(),first.size());
    switched.ingest_prompt_prefix(second.data(),second.size(),second.size(),second.size());
    check(switched.history().size()==second.size()&&std::equal(switched.history().begin(),switched.history().end(),second.begin()),
          "source switch repairs interior despite equal endpoints before final set_prompt");
    // Self append can reallocate the token vector. An API exposing history
    // must not invalidate its own input before consuming it.
    for(int mode:{0,1,2}) {
        SuffixDrafter self(3,64,16,mode==1?4:0,mode==2);
        std::vector<int32_t> orig{1,2,3,9,1,2,3,7,8,9,1,2};
        self.append(orig.data(),orig.size());
        auto expected=orig;
        expected.insert(expected.end(),orig.begin()+2,orig.end());
        self.append(self.history().data()+2,orig.size()-2);
        check(self.history()==expected,"self-referential append across vector growth");
        SuffixDrafter ref(3,64,16,mode==1?4:0,mode==2);
        ref.append(expected.data(),expected.size());
        const int m=self.propose(16,a);
        check(m==ref.propose(16,b)&&self.last_match()==ref.last_match()&&std::equal(a,a+m,b),"self append index parity");
    }
    // Pending scratch is also a destination in lookup-chain. Earlier
    // continuations that cross the seam may still need the original input.
    for(int mode:{0,1,2})for(bool sam:{false,true})for(int cons:{0,3}) {
        SuffixDrafter d(3,64,64,mode==1?4:0,mode==2);
        d.set_shadow_sam(sam);d.set_consensus(cons);
        d.set_prompt({1,2,3,4,5,1,2,3,4,5,1,2});
        int32_t extra[32]{3,4,5,1,2},ref[16]{};
        const int m=d.propose_after(extra,5,16,ref);
        const int match=d.last_match(),source=d.last_source();
        const int n=d.propose_after(extra,5,16,extra);
        check(m==n&&match==d.last_match()&&source==d.last_source()&&std::equal(ref,ref+m,extra),
              "pending/output alias preserves proposal and source");
    }
}
void unit_tests() {
    live_index_growth_and_alias();
    numeric_dense_tail();
    {   // True hash collision, not just a shared home. The first and last
        // terms of trigram_key cancel for the second trigram below.
        static_assert(1134903170ull * 0x9E3779B97F4A7C15ull == (0xb87296d5ull << 1));
        SuffixDrafter d(3, 64, 32);
        std::vector<int64_t> h{0, 7, 0, 123};
        for (int i = 0; i < 3; ++i) h.insert(h.end(), {1134903170, 7, -1200449835, 300+i});
        h.insert(h.end(), {0, 7, 0});
        d.set_prompt(h);
        int32_t out[2]{};
        check(!d.propose(1, out), "legacy hash collision consumes a way but cannot manufacture a match");
        h.erase(h.begin() + 12, h.begin() + 16);
        d.set_prompt(h);
        check(d.propose(1, out) == 1 && out[0] == 123, "rollback restores evicted colliding key");
    }
    {   // Prompt edits can expose older (previously evicted) occurrences. Compare
        // the live and pending four-way views after deleting and replacing tails.
        SuffixDrafter d(3, 64, 40960 + 4096);
        check(d.index_bytes() <= 768 * 1024, "position index and occurrence links fit 768 KiB at 40K");
        std::vector<int64_t> h;
        for (int i = 0; i < 100; ++i) h.insert(h.end(), {i, 7, 8, 9, i + 200});
        d.set_prompt(h);
        int32_t out[8]{};
        for (int n = 99; n >= 2; --n) {
            h.resize(5 * n - 1);
            d.set_prompt(h);
            check(d.propose(1, out) == 1 && out[0] == 200 + n - 2, "shrink exposes latest committed continuation");
            h.push_back(n + 700);
            d.set_prompt(h);
            const int32_t pending[] = {7,8,9};
            check(d.propose_after(pending, 3, 1, out) == 1 && out[0] == n + 700,
                  "edited continuation supersedes previous turn");
        }
    }
    {   // Wraparound clusters, duplicate keys and nearly full tables. A
        // reverse removal must leave a fresh table's exact candidate order.
        uint32_t seed = 731;
        auto next = [&]() { seed = 1664525u * seed + 1013904223u; return seed >> 12; };
        for (int consensus : {0, 5}) {
            SuffixDrafter warm(3, 64, 32);
            warm.set_consensus(consensus);
            std::vector<int64_t> ids(60);
            for (auto& id : ids) id = next() % 5;
            for (int j = 0; j < 1024; ++j) {
                const size_t edit = next() % 26 + 1;
                ids.resize(60 - edit);
                if (j % 3 == 0) warm.set_prompt(ids);
                for (size_t i = 0; i < edit; ++i) ids.push_back(next() % 5);
                warm.set_prompt(ids);
                SuffixDrafter fresh(3, 64, 32);
                fresh.set_consensus(consensus);
                fresh.set_prompt(ids);
                for (int k = 0; k <= 4; ++k) {
                    int32_t a[8]{}, b[8]{}, pending[] = {1,2,3,4};
                    const int n = warm.propose_after(pending, k, 8, a);
                    check(n == fresh.propose_after(pending, k, 8, b) &&
                          warm.last_match() == fresh.last_match() && warm.last_source() == fresh.last_source() &&
                          std::equal(a, a + n, b), "edited index matches fresh lookup and consensus");
                }
            }
        }
    }
    {   // Decimal parsing and formatting must stay integer-exact even
        // when a float round-trip would collapse all these samples.
        std::vector<int32_t> h{25};
        for (long long x = 100000000001LL; x < 100000000017LL; x += 2) {
            for (char c : std::to_string(x)) h.push_back(c - '0');
            h.push_back(25);
        }
        int32_t out[13]{};
        const int32_t expected[] = {1,0,0,0,0,0,0,0,0,0,1,7,25};
        check(strata::spec::numeric_progression_draft(h, 0, 13, out) == 13 &&
              std::equal(expected, expected + 13, out), "12-digit continuation preserves integer precision");
    }
    {   // Switch between sparse and dense resets; no stale collision,
        // committed row, or pending lookup may survive the preceding turn.
        for (int mode : {0, 1, 2}) {
            SuffixDrafter d(3, 64, 4096, mode == 1 ? 4 : 0, mode == 2);
            // Establish the largest live allocation before exercising
            // sparse resets, so this still detects allocation churn.
            for(int j=0;j<257;++j)d.append(j%19);
            d.reset();
            const size_t bytes = d.index_bytes();
            for (int n : {127, 128, 129, 255, 256, 257, 18, 9, 52, 0, 126}) {
                d.reset();
                SuffixDrafter fresh(3, 64, 4096, mode == 1 ? 4 : 0, mode == 2);
                int32_t a[8]{}, b[8]{};
                for (int j = 0; j < n; ++j) {
                    const int32_t token = (j * 31 + n + j / 13) % 19;
                    d.append(token);
                    fresh.append(token);
                    const int32_t tail[] = {3, 7, token};
                    const int k = d.propose_after(tail, j % 4, 8, a);
                    check(k == fresh.propose_after(tail, j % 4, 8, b) &&
                          d.last_match() == fresh.last_match() && d.last_source() == fresh.last_source() &&
                          std::equal(a, a + k, b), "reset index agrees with a fresh drafter");
                }
                check(d.index_bytes() == bytes, "sparse reset does not allocate a second index");
            }
        }
    }
    {   // Eight columns, 48 retained fit samples. Exercise both the
        // truncated leading segment and incomplete final number/separator.
        std::vector<int32_t> history{17};
        for (int i = 0; i < 160; ++i) {
            for (char c : std::to_string(i)) history.push_back(c - '0');
            history.push_back(20 + i % 8);
        }
        int32_t out[80]{};
        const int32_t expected[] = {1,6,0,20,1,6,1,21};
        check(strata::spec::numeric_progression_draft(history, 0, 80, out) == 80 &&
              std::equal(expected, expected+8, out), "eight-column numeric draft survives a sliding cut");
        auto alias = history;
        auto* dest = alias.data()+alias.size()-80;
        check(strata::spec::numeric_progression_draft(alias, 0, 80, dest) == 80 &&
              std::equal(dest, dest+80, out), "numeric output can overlap the predictor input window");
        SuffixDrafter d(3,64,1024);
        d.set_numeric(0);
        d.append(history.data(), history.size());
        int32_t pending[] = {1,6};
        check(d.propose_after(pending, 2, 2, out) == 2 && d.last_match() == 64 &&
              d.last_source() == 2 && out[0] == 0 && out[1] == 20, "full numeric budget wins the pending lookup tie");
    }
    {
        // At --max-context 40960 the engine budgets another 4096 history IDs.
        SuffixDrafter d(3, 64, 40960 + 4096);
        check(d.index_bytes() <= 3 * 1024 * 1024, "default index <= 3 MiB per 40K slot");
        // The live end consumes one of four ways. Do not resurrect a longer
        // but evicted match; on a tie the latest earlier occurrence wins.
        d.set_prompt({7,1,2,3,99, 8,1,2,3,10, 9,1,2,3,11, 6,1,2,3,12, 7,1,2,3});
        int32_t out[4]{};
        check(d.propose(1, out) == 1 && out[0] == 12 && d.last_match() == 3, "keep four default ways");
        SuffixDrafter copy = d;
        d.reset();
        const int32_t pending[] = {1,2,3};
        check(copy.propose_after(pending, 3, 1, out) == 1 && out[0] == 1,
              "pending suffix can follow the live end without publishing it");
        check(copy.propose(1, out) == 1 && out[0] == 12 && copy.last_match() == 3,
              "pending queries and independent copies preserve the live suffix");
    }
    {
        SuffixDrafter full(3, 64, 0); // floor: 32 slots
        std::vector<int64_t> ids;
        for (int i = 0; i < 36; ++i) ids.push_back(i);
        full.set_prompt(ids);
        int32_t out[4]{};
        check(!full.propose(4, out), "full table does not reuse the last successful insertion");
        for (int i : {0,1,2}) full.append(i);
        check(full.propose(4, out) == 4 && std::equal(out, out + 4, ids.begin() + 3),
              "previously indexed key still searchable after saturation");
        for (int i : {33,34,35}) full.append(i);
        check(!full.propose(4, out), "unindexed key cannot propose after saturation");
    }
    {
        // Compare exactly the full native cap; a mismatch at the oldest
        // token must fall back to the scalar path and report 63, not 64.
        std::vector<int64_t> prompt;
        for (int i = 0; i < 64; ++i) prompt.push_back(100 + i);
        prompt.push_back(999);
        for (int i = 0; i < 64; ++i) prompt.push_back(100 + i);
        for (int mode : {0, 1, 2}) {
            SuffixDrafter d(3, 64, 256, mode == 1 ? 4 : 0, mode == 2);
            int32_t out[4]{};
            for (int len : {64, 63}) {
                prompt[65] = len == 64 ? 100 : 900;
                d.set_prompt(prompt);
                check(d.propose(4, out) == 4 && out[0] == 999 && d.last_match() == len && d.last_source() == 1,
                      "exact 64-token comparison and partial fallback");
                check(!d.propose(0, out) && !d.last_match() && !d.last_source(), "empty budget clears metadata");
            }
        }
    }
    {
        setenv("STRATA_SHELF_NGRAM", "1", 1);
        setenv("STRATA_SHELF_PERIODIC", "1", 1);
        SuffixDrafter d(3, 32, 1u << 17, 0, SuffixDrafter::shelf_index_from_env());
        d.configure_from_env();
        const int32_t h[] = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(h, std::size(h));
        int32_t out[9] = {};
        const int32_t expect[] = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        check(d.index_bytes() == 512 * 1024, "Shelf 2/4-gram fixed index totals exactly 512 KiB");
        int n = d.propose(9, out);
        check(n == 9 && d.last_match() == 9 && std::equal(out, out + n, expect),
              "strong historical match can repeat the observed period");
        const int32_t extra[] = {1};
        check(d.propose_after(extra, 1, 9, out) <= 3, "never repeat pending neural IDs");
        unsetenv("STRATA_SHELF_PERIODIC");
        unsetenv("STRATA_SHELF_NGRAM");
    }
    {
        SuffixDrafter d(3, 32, 1024, 0, true);
        std::vector<int64_t> h{6, 7, 8, 9, 777};
        for (int i = 0; i < 6; ++i) h.insert(h.end(), {100 + i, 7, 8, 9, 200 + i});
        h.insert(h.end(), {6, 7, 8, 9});
        d.set_prompt(h);
        int32_t out[4] = {};
        check(d.propose(1, out) == 1 && out[0] == 777 && d.last_match() == 4,
              "4-gram table recovers a match evicted from the 2-gram bucket");
        d.set_prompt({6, 7, 8, 9, 123, 1, 7, 8, 9});
        check(d.propose(1, out) == 1 && out[0] == 123 && d.last_match() == 3,
              "2-gram fallthrough tests real tokens and drops previous request");
        d.set_prompt({6, 7, 8, 9, 123, 3, 4, 8, 9});
        check(d.propose(4, out) == 0, "2-gram collision/match below minimum cannot propose");
        d.set_prompt({6, 7, 8, 9, 123, 1, 7, 8, 9, 345, 2, 7, 8, 9});
        check(d.propose(1, out) == 1 && out[0] == 345 && d.last_match() == 3,
              "two equal suffixes prefer the newest committed end");
        d.set_consensus(8);
        check(d.propose(4, out) == 0, "consensus must not treat the same occurrence as multiple votes");
        SuffixDrafter aut(3, 32, 1024, 4, true);
        check(aut.index_bytes() == 32 * 1024, "explicit Auto-SAM takes precedence over Shelf");
    }
    {   // The last valid block of ten digit IDs ends exactly at INT32_MAX.
        const int d0 = INT32_MAX - 9;
        const std::vector<int32_t> h{0,d0+1,0,d0+2,0,d0+3,0,d0+4,0};
        int32_t out[4]{};
        check(strata::spec::numeric_progression_draft(h, d0, 4, out) == 4 && out[0] == d0 + 5 &&
              out[1] == 0 && out[2] == d0 + 6, "numeric digit range includes INT32_MAX");
        check(strata::spec::numeric_progression_draft(h, d0 + 1, 4, out) == 0, "invalid digit range disabled");
        SuffixDrafter d(INT_MAX, 32, 256);
        d.set_shadow_sam(true);
        d.append(h.data(), h.size());
        check(!d.propose(4, out), "oversized minimum match remains unreachable");
    }
    for (int auto_min : {0, 4}) for (bool sam : {false, true}) {
        // Continuing turns, an early edit invisible to a tail-only check, rollback and empty prompt.
        SuffixDrafter warm(3, 64, 2048, auto_min);
        warm.set_shadow_sam(sam);
        std::vector<int64_t> ids;
        for (int i = 0; i < 1100; ++i) ids.push_back(i % 11);
        for (int turn = 0; turn < 6; ++turn) {
            if (turn == 1) ids.insert(ids.end(), {0, 1, 2, 3, 4});
            if (turn == 2) ids[1] = 99;
            if (turn == 3) ids.resize(200);
            if (turn == 4) ids.clear();
            if (turn == 5) ids.insert(ids.end(), {9, 8, 7, 6, 5, 4, 9, 8, 7, 6});
            warm.set_prompt(ids);
            check(!warm.last_match() && !warm.last_source(), "request-local proposal metadata reset");
            SuffixDrafter cold(3, 64, 2048, auto_min);
            cold.set_shadow_sam(sam);
            for (auto id : ids) cold.append((int32_t) id);
            check(warm.history() == cold.history(), "every committed prefix ID must match");
            for (int extra = 0; extra <= 4; ++extra) {
                int32_t x[8]{}, y[8]{}, pending[]{5, 4, 3, 2};
                const int k = warm.propose_after(pending, extra, 8, x);
                check(k == cold.propose_after(pending, extra, 8, y) && warm.last_match() == cold.last_match() &&
                      warm.last_source() == cold.last_source() && std::equal(x, x + k, y),
                      "prompt reuse must equal a fresh index, including pending drafts");
            }
        }
    }
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // Long verified copies with a partial tail and an overlapping
        // suffix: both match modes must respect the requested output bound.
        std::vector<int32_t> prefix, following;
        for (int i = 0; i < 64; ++i) prefix.push_back(50 + i);
        for (int i = 0; i < 80; ++i) following.push_back(700 + i);
        const int32_t split_mark = 1700;
        for (int consensus : {0, 5}) {
            for (int pending : {0, 1, 4, 32}) {
                SuffixDrafter d(3, 64, 1024);
                d.set_consensus(consensus);
                // Two previous full matches with the same continuation.
                for (int variant = 0; variant < 2; ++variant) {
                    d.append(prefix.data(), prefix.size());
                    d.append(following.data(), following.size());
                    d.append(split_mark + variant);
                }
                d.append(prefix.data(), prefix.size() - pending);
                for (int cap : {1, 3, 32, 64, 79}) {
                    int32_t out[81];
                    std::fill(std::begin(out), std::end(out), -19);
                    const int n = d.propose_after(prefix.data() + prefix.size() - pending, pending, cap, out);
                    check(n == cap && d.last_match() == 64 && d.last_source() == 1 &&
                          std::equal(following.begin(), following.begin() + cap, out) && out[cap] == -19,
                          "bounded long copy preserves both committed and pending suffix matches");
                }
            }
        }
        SuffixDrafter periodic(3, 64, 1024);
        std::vector<int32_t> cycle(96);
        for (size_t i = 0; i < cycle.size(); ++i) cycle[i] = 500 + i % 16;
        periodic.append(cycle.data(), cycle.size());
        int32_t out[64]{};
        const int n = periodic.propose(64, out);
        check(n == 16 && periodic.last_match() == 64 && std::equal(out, out + n, cycle.begin()),
              "overlapping continuation stops at committed history end");
    }
    for (const int index : {0, 4, 8}) {   // randomized soundness (run under ASan/UBSan in CI-like builds): small vocabularies repeat a lot, tiny tables fill up,
        // propose_after is interleaved; every proposal must be a real earlier continuation of the matched suffix
        const bool shelf = index == 8;
        const int auto_min = shelf ? 0 : index;
        uint64_t rng = 0x243F6A8885A308D3ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        long proposals = 0, bad = 0;
        for (int round = 0; round < 300; ++round) {
            const int vocab = 2 + (int) (next() % 6), min_m = 3 + (int) (next() % 3);
            const size_t cap = 8 + (size_t) (next() % 200);   // often far below the history: the table fills
            SuffixDrafter d(min_m, 4 + (int) (next() % 40), cap, auto_min, shelf);
            std::vector<int32_t> hist;
            for (int step = 0; step < 400; ++step) {
                const int burst = 1 + (int) (next() % 3);
                for (int b = 0; b < burst; ++b) {
                    const int32_t t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                                           : (int32_t) (next() % (uint64_t) vocab);
                    hist.push_back(t);
                    d.append(t);
                }
                const int max_k = 1 + (int) (next() % 8);
                int32_t out[16] = {};
                int32_t extra[3] = {};
                const int n_extra = (int) (next() % 4);
                for (int e = 0; e < n_extra; ++e) extra[e] = (int32_t) (next() % (uint64_t) vocab);
                const int used = n_extra > 0 && (next() % 2) ? n_extra : 0;
                const int k = used ? d.propose_after(extra, used, max_k, out) : d.propose(max_k, out);
                if (k < 0 || k > max_k) { ++bad; continue; }
                if (d.size() != hist.size()) { ++bad; continue; }
                if (k == 0) continue;
                ++proposals;
                const int m = d.last_match();
                if (m < min_m || m < auto_min) { ++bad; continue; }
                // Require BOTH the reported suffix and the proposed tokens at
                // the same earlier position. Pending MTP tokens are visible only
                // when propose_after was actually called, not ordinary propose.
                const size_t total = hist.size() + (size_t) used;
                auto tok = [&](size_t i) { return i < hist.size() ? hist[i] : extra[i - hist.size()]; };
                bool found = false;
                for (size_t q = (size_t) m; q + (size_t) k <= total && !found; ++q) {
                    if ((auto_min || shelf) && q >= hist.size()) break;  // first successor was already committed
                    bool match = true;
                    for (int t = 0; t < m && match; ++t) {
                        match = tok(q - 1 - (size_t) t) == tok(total - 1 - (size_t) t);
                    }
                    for (int t = 0; t < k && match; ++t) match = tok(q + (size_t) t) == out[t];
                    found = match;
                }
                if (!found) ++bad;
            }
        }
        check(bad == 0, "randomized proposals are real continuations within bounds");
        check(proposals > 1000, "randomized test exercised proposals");
    }
    {   // Roadmap #11: dynamic STRATA_SWIFT_SAM_HYBRID via configure_from_env() + should_bypass_mtp()
        unsetenv("STRATA_SHADOW_SAM");
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
        SuffixDrafter d(3, 32, 256);
        d.configure_from_env();
        check(!d.shadow_sam_enabled(), "STRATA_SWIFT_SAM_HYBRID unset keeps shadow SAM off");

        setenv("STRATA_SWIFT_SAM_HYBRID", "1", 1);
        d.configure_from_env();
        check(d.shadow_sam_enabled(), "STRATA_SWIFT_SAM_HYBRID=1 enables shadow SAM");
        std::vector<int32_t> seq = {11, 12, 13, 100, 101, 102, 103, 104, 105, 106};
        for (int r = 0; r < 6; ++r) seq.insert(seq.end(), {500 + r, 100, 101, 102, 600 + r});
        seq.insert(seq.end(), {11, 12, 13, 100, 101, 102});
        d.append(seq.data(), seq.size());
        int32_t out[8] = {};
        const int k = d.propose(4, out);
        check(k == 4 && d.last_source() == 3 && d.last_match() == 6 && out[0] == 103 && out[3] == 106,
              "shadow SAM recovers evicted long-context needle span");
        check(d.should_bypass_mtp(k, false), "high-confidence SAM match enables MTP bypass");
        // Copies may reuse the synced automaton on read, but moving a copy
        // forward or resetting it must leave the other proposal untouched.
        SuffixDrafter snapshot = d;
        snapshot.append(999);
        snapshot.propose(4, out);
        check(d.propose(4, out) == 4 && d.last_source() == 3 && out[0] == 103 && out[3] == 106,
              "advancing a shadow SAM copy preserves the original needle");
        d.reset();
        d.append(seq.data(), seq.size());
        d.propose(4, out);
        snapshot = d;
        snapshot.reset();
        check(d.propose(4, out) == 4 && d.last_source() == 3 && out[0] == 103 && out[3] == 106,
              "resetting a shadow SAM copy preserves the original needle");
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
        check(!d.should_bypass_mtp(k, false), "unsetting STRATA_SWIFT_SAM_HYBRID disables bypass dynamically");
    }
    {   // R44 (shelf 67a74ad5 port): chunked prompt prefix ingestion + batched prefetch parity across all 3 index modes
        unsetenv("STRATA_SUFFIX_PREFILL_OVERLAP");
        check(!SuffixDrafter::prefill_overlap_from_env(), "STRATA_SUFFIX_PREFILL_OVERLAP defaults OFF");
        setenv("STRATA_SUFFIX_PREFILL_OVERLAP", "1", 1);
        check(SuffixDrafter::prefill_overlap_from_env(), "STRATA_SUFFIX_PREFILL_OVERLAP=1 toggles dynamically");
        unsetenv("STRATA_SUFFIX_PREFILL_OVERLAP");

        struct Mode { int auto_min; bool shelf; };
        const Mode modes[] = {{0, false}, {4, false}, {0, true}};
        for (const Mode& mode : modes) {
            for (size_t n : {size_t{0}, size_t{1}, size_t{3}, size_t{4}, size_t{65}, size_t{2048}, size_t{16384}}) {
                std::vector<int64_t> prompt(n);
                for (size_t i = 0; i < n; ++i) prompt[i] = static_cast<int64_t>((i * 131u + 7u) % 4093u);
                if (n >= 64) {
                    const size_t src = n - 48;
                    std::copy_n(prompt.begin() + static_cast<std::ptrdiff_t>(src), 12,
                                prompt.end() - 12);
                }
                SuffixDrafter bulk(3, 64, 32768, mode.auto_min, mode.shelf);
                bulk.set_prompt(prompt);
                const int32_t first_gen = n >= 64 ? static_cast<int32_t>(prompt[n - 36]) : 42;
                bulk.append(first_gen);

                for (size_t width : {size_t{1}, size_t{7}, size_t{64}, size_t{2048}}) {
                    if (n >= 16384 && width < 64) continue;
                    SuffixDrafter inc(3, 64, 32768, mode.auto_min, mode.shelf);
                    for (size_t i = 0; i < n; i += width) {
                        const size_t end = std::min(n, i + width);
                        const size_t budget = std::max<size_t>(64u, 4u * (end - i));
                        inc.ingest_prompt_prefix(prompt.data(), end, budget, width>=64?prompt.size():0);
                    }
                    inc.set_prompt(prompt);
                    inc.append(first_gen);
                    check(inc.history() == bulk.history(), "chunked prompt ingest history matches bulk set_prompt");
                    int32_t a[16]{}, b[16]{};
                    const int ka = inc.propose(16, a);
                    const int kb = bulk.propose(16, b);
                    check(ka == kb && inc.last_match() == bulk.last_match() &&
                          inc.last_source() == bulk.last_source() && std::equal(a, a + ka, b),
                          "chunked prompt ingest proposal matches bulk set_prompt");
                }
            }
            // Cancelled in-flight prompt followed by a different prompt must recover cleanly.
            SuffixDrafter rec(3, 64, 4096, mode.auto_min, mode.shelf);
            std::vector<int64_t> p1(1024), p2(512);
            for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int64_t>(i % 97);
            for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<int64_t>((i + 31) % 89);
            std::copy_n(p2.begin() + 100, 12, p2.end() - 12);
            rec.ingest_prompt_prefix(p1.data(), 512, 256);
            rec.ingest_prompt_prefix(p2.data(), 256, 256);
            rec.set_prompt(p2);
            SuffixDrafter ref(3, 64, 4096, mode.auto_min, mode.shelf);
            ref.set_prompt(p2);
            int32_t a[16]{}, b[16]{};
            const int ka = rec.propose(16, a), kb = ref.propose(16, b);
            check(rec.history() == ref.history() && ka == kb && std::equal(a, a + ka, b),
                  "cancelled chunked prompt recovers identically on new prompt");
        }
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--bench-prompt") == 0) return bench_prompt(argv[2]);
    if (argc == 2 && std::strcmp(argv[1], "--bench-reset") == 0) {
        bench_reset();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
