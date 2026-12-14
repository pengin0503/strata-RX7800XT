// q4_draft_test.cpp - unit test of the numeric progression drafter (no GPU).
//   g++ -std=c++17 -O1 -I engine/include -I engine/src/q4lite engine/src/q4lite/q4_draft_test.cpp engine/src/q4lite/q4_draft.cpp engine/src/spec/suffix_drafter.cpp -o q4_draft_test && ./q4_draft_test
#include "q4_draft.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::q4lite::numeric_progression_draft;
using strata::q4lite::HostDrafter;
using strata::q4lite::LookupCfg;

static const int D0 = 15, COMMA = 11, SP = 220, NL = 198, X = 5000;   // X: a letter token

static void put_num(std::vector<int>& h, long long v) {
    for (char c : std::to_string(v)) h.push_back(D0 + (c - '0'));
}

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}

static std::vector<int> expect_counting(long long from, int n) {   // ", " + number ... starting with the separator
    std::vector<int> e;
    for (long long v = from; (int) e.size() < n; ++v) {
        e.push_back(COMMA);
        e.push_back(SP);
        put_num(e, v);
    }
    e.resize(n);
    return e;
}

int main() {
    // counting "1, 2, ..., 39" (ends on a complete number)
    {
        std::vector<int> h;
        for (int v = 1; v <= 39; ++v) {
            if (v > 1) { h.push_back(COMMA); h.push_back(SP); }
            put_num(h, v);
        }
        int out[16];
        const int k = numeric_progression_draft(h, D0, 12, out);
        std::vector<int> e = expect_counting(40, 12);
        bool ok = k == 12;
        for (int i = 0; i < k && ok; ++i) ok = out[i] == e[i];
        check(ok, "counting, history ends after 39");
    }
    // counting, history ends inside a number: "... 38, 39, 4" -> the next token is 0
    {
        std::vector<int> h;
        for (int v = 1; v <= 39; ++v) {
            if (v > 1) { h.push_back(COMMA); h.push_back(SP); }
            put_num(h, v);
        }
        h.push_back(COMMA); h.push_back(SP); h.push_back(D0 + 4);
        int out[16];
        const int k = numeric_progression_draft(h, D0, 8, out);
        bool ok = k == 8 && out[0] == D0 + 0 && out[1] == COMMA && out[2] == SP && out[3] == D0 + 4 && out[4] == D0 + 1;
        check(ok, "counting, history ends in the middle of 40");
    }
    // a wrong partial number: no draft
    {
        std::vector<int> h;
        for (int v = 1; v <= 39; ++v) {
            if (v > 1) { h.push_back(COMMA); h.push_back(SP); }
            put_num(h, v);
        }
        h.push_back(COMMA); h.push_back(SP); h.push_back(D0 + 7);
        int out[16];
        check(numeric_progression_draft(h, D0, 8, out) == 0, "counting, partial number that does not match");
    }
    // csv rows n, n^2, n^3, X (a letter column that is never predicted): stop at the unknown column
    {
        std::vector<int> h;
        for (int n = 1; n <= 9; ++n) {
            put_num(h, n); h.push_back(COMMA);
            put_num(h, n * n); h.push_back(COMMA);
            put_num(h, (long long) n * n * n); h.push_back(COMMA);
            put_num(h, (n * 37) % 97); h.push_back(NL);
        }
        // now row 10 begins: "10,100,1000," then the unknown column
        int out[16];
        const int k = numeric_progression_draft(h, D0, 15, out);
        std::vector<int> e;
        put_num(e, 10); e.push_back(COMMA); put_num(e, 100); e.push_back(COMMA); put_num(e, 1000); e.push_back(COMMA);
        bool ok = k >= (int) e.size();
        for (size_t i = 0; i < e.size() && ok; ++i) ok = out[i] == e[i];
        std::printf("   csv draft length %d (row prefix %zu)\n", k, e.size());
        check(ok, "csv n, n^2, n^3, noise: first three columns of the next row");
    }
    // csv pending in the third column
    {
        std::vector<int> h;
        for (int n = 1; n <= 9; ++n) {
            put_num(h, n); h.push_back(COMMA);
            put_num(h, n * n); h.push_back(COMMA);
            put_num(h, (long long) n * n * n); h.push_back(COMMA);
            put_num(h, (n * 37) % 97); h.push_back(NL);
        }
        put_num(h, 10); h.push_back(COMMA); put_num(h, 100); h.push_back(COMMA); h.push_back(D0 + 1);
        int out[16];
        const int k = numeric_progression_draft(h, D0, 15, out);
        check(k >= 3 && out[0] == D0 + 0 && out[1] == D0 + 0 && out[2] == D0 + 0 && out[3] == COMMA, "csv, history ends after the first digit of 1000");
    }
    // nothing numeric: no draft
    {
        std::vector<int> h(40, X);
        int out[16];
        check(numeric_progression_draft(h, D0, 8, out) == 0, "no digits");
    }
    // the host drafter picks the lookup for repeated text
    {
        LookupCfg c;
        c.min_match = 3;
        c.digit0 = D0;
        HostDrafter hd(c, 4096);
        std::vector<int> h;
        for (int r = 0; r < 4; ++r) for (int i = 0; i < 12; ++i) h.push_back(6000 + i);
        h.push_back(6000); h.push_back(6001); h.push_back(6002);
        hd.rebuild(h);
        int out[16], src = -1, match = 0;
        const int k = hd.propose(8, out, &src, &match);
        check(k >= 4 && src == strata::q4lite::kSrcLookup && out[0] == 6003, "suffix lookup on a repeated text");
    }
    // Roadmap #11: dynamic STRATA_SWIFT_SAM_HYBRID long-context needle span (evicted from 4-way trigram table)
    {
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
        LookupCfg c;
        c.min_match = 3;
        HostDrafter hd(c, 4096);
        std::vector<int> h;
        // Needle span starting with trigram {7001, 7002, 7003}
        h.insert(h.end(), {7001, 7002, 7003, 8001, 8002, 8003, 8004, 8005, 8006, 8007});
        // Evict the needle's trigram from the 4-way trigram table with 6 newer occurrences
        for (int r = 0; r < 6; ++r) {
            h.insert(h.end(), {9100 + r, 8001, 8002, 8003, 9200 + r});
        }
        // Now match a 6-token prefix of the needle
        h.insert(h.end(), {7001, 7002, 7003, 8001, 8002, 8003});
        hd.rebuild(h);
        int out[16] = {}, src = -1, match = 0;
        const int k_off = hd.propose(4, out, &src, &match);
        check(!hd.sam_hybrid_active() && !hd.should_bypass_mtp(src, match, k_off), "SAM hybrid disabled when env unset");

        setenv("STRATA_SWIFT_SAM_HYBRID", "1", 1);
        const int k_on = hd.propose(4, out, &src, &match);
        check(hd.sam_hybrid_active() && k_on == 4 && src == strata::q4lite::kSrcSam &&
              match == 6 && out[0] == 8004 && out[3] == 8007 &&
              hd.should_bypass_mtp(src, match, k_on), "SAM hybrid recovers evicted needle span and enables MTP bypass");
        // Red-team R7: LookupCfg::enabled() must honor dynamic STRATA_SWIFT_SAM_HYBRID=1
        // and HostDrafter::propose must tolerate null src/match pointers.
        strata::q4lite::LookupCfg empty_cfg;
        check(empty_cfg.enabled(), "LookupCfg::enabled() honors STRATA_SWIFT_SAM_HYBRID=1");
        const int k_null = hd.propose(4, out, nullptr, nullptr);
        check(k_null == 4 && out[0] == 8004, "HostDrafter::propose handles null src/match safely");
        unsetenv("STRATA_SWIFT_SAM_HYBRID");
        check(!empty_cfg.enabled(), "LookupCfg::enabled() returns false once STRATA_SWIFT_SAM_HYBRID unset");
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
