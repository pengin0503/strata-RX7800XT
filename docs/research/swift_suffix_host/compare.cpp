// CPU-only same-process A/B. See README.md for the git-show baseline build.
#include "strata/spec/suffix_drafter.hpp"
#undef STRATA_SPEC_SUFFIX_DRAFTER_HPP
#define strata baseline
#include "old/strata/spec/suffix_drafter.hpp"
#undef strata

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
using A = baseline::spec::SuffixDrafter;
using B = strata::spec::SuffixDrafter;
using Clock = std::chrono::steady_clock;
using IDs = std::vector<int32_t>;
using Prompt = std::vector<int64_t>;

void parity() {
    std::mt19937 rng(114355);
    int checks = 0;
    for (int mode : {0, 1, 2}) for (int seed = 0; seed < 64; ++seed) {
        const int cap = seed % 4 == 0 ? 0 : seed % 4 == 1 ? 64 : 1024;
        const int min_m = 3 + rng() % 6, max_m = 8 + rng() % 57;
        A a(min_m, max_m, cap, mode == 1 ? 4 : 0, mode == 2);
        B b(min_m, max_m, cap, mode == 1 ? 4 : 0, mode == 2);
        setenv("STRATA_SHELF_PERIODIC", seed & 2 ? "1" : "0", 1);
        a.configure_from_env();
        b.configure_from_env();
        if (seed & 8) { a.set_shadow_sam(true); b.set_shadow_sam(true); }
        auto check = [&](const IDs& pending, int k) {
            int32_t x[16]{}, y[16]{};
            const int n = pending.empty() ? a.propose(k, x) : a.propose_after(pending.data(), (int)pending.size(), k, x);
            const int m = pending.empty() ? b.propose(k, y) : b.propose_after(pending.data(), (int)pending.size(), k, y);
            if (n != m || n < 0 || n > k || !std::equal(x, x+n, y) || a.last_match() != b.last_match() ||
                a.last_source() != b.last_source() || a.history() != b.history()) {
                std::fprintf(stderr, "diverged at mode=%d seed=%d check=%d\n", mode, seed, checks);
                std::exit(1);
            }
            ++checks;
        };
        for (int r = 0; r < 1500; ++r) {
            if (r % 321 == 50) {
                Prompt h(a.history().begin(), a.history().end());
                a.set_prompt(h); b.set_prompt(h); check({}, 6);
                if (r % 3 == 0) h.resize(h.size()/2);
                else if (r % 3 == 1 && !h.empty()) h[0] = rng();
                else h.insert(h.end(), {1,2,3,4});
                a.set_prompt(h); b.set_prompt(h); check({}, 6);
            }
            if (r % 329 == 0) { int d = r % 2 ? 10 : -1; a.set_numeric(d); b.set_numeric(d); }
            if (r % 147 == 0) { int c = r % 2 ? 8 : 0; a.set_consensus(c); b.set_consensus(c); }
            if (r % 526 == 0) { a.reset(); b.reset(); }
            IDs z(1 + rng()%5);
            for (auto& v : z) v = rng()%8 ? rng()%(seed & 1 ? 5 : 27) : rng();
            if (a.size() > 25 && rng()%5 < 3)
                std::copy_n(a.history().data()+a.size()-(10+rng()%10), z.size(), z.data());
            a.append(z.data(), z.size()); b.append(z.data(), z.size()); check({}, rng()%17);
            IDs pending(1+rng()%5);
            for (auto& v : pending) v = rng()%9;
            if (r % 11 == 2) pending.assign(a.history().end()-std::min(a.size(),pending.size()), a.history().end());
            if (r % 113 == 0) pending.resize(403,17);
            check(pending, rng()%17);
            check({}, 4);
        }
    }
    std::printf("old/new proposal checks: %d\n", checks);
}

struct Work {
    const char* name;
    Prompt input;
    IDs target;
    int mode = 0;
    int digit = -1;
    bool pending = false;
};
struct Sample { double load = 0, gen = 0; uint64_t digest = 0; };

template<class Drafter>
Sample sample(const Work& w, int reps) {
    Sample s;
    Drafter d(3, 64, 40960 + 4096, w.mode == 1 ? 4 : 0, w.mode == 2);
    d.set_numeric(w.digit);
    for (int j = 0; j <= reps; ++j) {
        d.reset();
        auto t0 = Clock::now();
        d.set_prompt(w.input);
        auto t1 = Clock::now();
        for (size_t i = 0; i < w.target.size();) {
            int32_t out[4];
            // Optional lookup-chain test assumes two correct pending IDs.
            const int p = w.pending ? (int)std::min<size_t>(2, w.target.size()-i) : 0;
            const int n = p ? d.propose_after(w.target.data()+i, p, 4, out) : d.propose(4, out);
            int accept = 0;
            while (accept < n && i+p+accept < w.target.size() && w.target[i+p+accept] == out[accept]) ++accept;
            const size_t commit = std::min<size_t>(w.target.size()-i, p+accept+1);
            for (size_t z = 0; z < commit; ++z) d.append(w.target[i+z]);
            i += commit;
            s.digest = s.digest * 31 + n + d.last_match()*31 + d.last_source() + accept*357;
        }
        auto t2 = Clock::now();
        if (j) {  // omit warm-up
            s.load += std::chrono::duration<double,std::nano>(t1-t0).count()/w.input.size()/reps;
            s.gen += std::chrono::duration<double,std::nano>(t2-t1).count()/w.target.size()/reps;
        }
    }
    return s;
}

double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }

void compare(const Work& w) {
    const int reps = w.target.size() == 256 ? 80 : 10;
    std::vector<double> al, bl, ag, bg, ratios;
    for (int pair = 0; pair < 15; ++pair) {
        Sample a, b;
        if (pair % 2) { b = sample<B>(w,reps); a = sample<A>(w,reps); }
        else          { a = sample<A>(w,reps); b = sample<B>(w,reps); }
        if (a.digest != b.digest) { std::fprintf(stderr, "inconsistent replay: %s\n", w.name); std::exit(1); }
        al.push_back(a.load); bl.push_back(b.load);
        ag.push_back(a.gen); bg.push_back(b.gen); ratios.push_back(b.gen/a.gen);
    }
    std::printf("%d %14s %5zu+%4zu digit=%d pending=%d prompt %.2f->%.2f gen %.2f->%.2f B/A %.3f [%.3f,%.3f]\n",
        w.mode, w.name, w.input.size(), w.target.size(), w.digit, w.pending,
        median(al), median(bl), median(ag), median(bg), median(ratios),
        *std::min_element(ratios.begin(),ratios.end()), *std::max_element(ratios.begin(),ratios.end()));
    std::fflush(stdout);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "parity") { parity(); return 0; }
    std::ifstream f("docs/bench-results/2026-10-07-community-arc-b65-v01402/benchy-long.ids");
    IDs ids;
    for (int v; f >> v;) { ids.push_back(v); if (f.peek() == ',') f.get(); }
    if (ids.size() != 2185) { std::fprintf(stderr, "missing/changed benchy-long.ids\n"); return 1; }
    std::vector<Work> work;
    auto add = [&](const char* label, const IDs& seq, int n, int m) {
        work.push_back({label, Prompt(seq.begin(),seq.begin()+n), IDs(seq.begin()+n,seq.begin()+n+m)});
    };
    IDs drawn, copy, unique, periodic, numbers;
    std::mt19937 rng(718030);
    for (int i = 0; i < 40960; ++i) {
        drawn.push_back(ids[rng()%ids.size()]);
        copy.push_back(ids[i%ids.size()]);
        unique.push_back(rng()%248320);
        periodic.push_back(i%7);
        numbers.push_back(i%2 == 0 ? 15+i%10 : 51);
    }
    add("first", ids, 256, 256);
    add("last", ids, 1929, 256);
    add("copy-short", copy, 2048, 256);
    add("random", unique, 32768, 8192);
    add("resampled", drawn, 32768, 8192);
    add("copy", copy, 32768, 8192);
    add("periodic", periodic, 32768, 8192);
    add("resampled-tail", drawn, 39936, 1024);
    add("copy-tail", copy, 39936, 1024);
    std::printf("40K + 4096 index bytes: %zu -> %zu\n", A(3,64,45056).index_bytes(), B(3,64,45056).index_bytes());
    for (const auto& w : work) compare(w);
    for (int mode : {1,2}) for (int k : {0,3,5,6,7,8}) {
        Work w = work[k]; w.mode = mode; compare(w);
    }
    if (argc == 2 && std::string(argv[1]) == "numeric") {
        add("dense-digits", numbers, 32768, 8192);
        for (bool pending : {false,true}) for (int k : {0,4,5,9}) {
            Work w = work[k]; w.pending = pending; w.digit = k == 9 ? 15 : 180000; compare(w);
        }
    }
}
