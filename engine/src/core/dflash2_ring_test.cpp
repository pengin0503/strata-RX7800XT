// src/core/dflash2_ring_test.cpp - the drafter's ring log and rebuild (Dflash2Drafter::begin_request), against the ring an uninterrupted update sequence left.
//
//     dflash2_ring_test PACK [device]
//
// Context rows are fed with deterministic pseudo-random taps (a function of the position, so any lineage can be refed), for lineage A up to a point P, the ring is
// copied out, then the update goes on far enough to wrap the ring (and, in the other scenarios, another lineage takes over).  begin_request must then rebuild the
// window the first draft reads, [n - 2047, resume), and the K/V bytes of every rebuilt slot must equal, bit for bit, those of the copy taken at P:
//   1 rewind     : A fed to P + 600, rewound to P (a repeated or rewound prefix)             -> rebuild from the live log
//   2 parked     : A fed to P, B fed (different tokens and taps), A resumed at P             -> swap from the stash, rebuild
//   3 branch     : A fed to P + 700, a request branches at P - 300 with other tokens, then A's old branch resumes at P -> stash copy (shared chunks, copy on write)
//   4 off        : STRATA_DF2_RING_LOG=0 (env set before the run): the same rewind finds the window blank (the old behaviour), reported not asserted
//   5 evicted    : a stash too small to keep A: the resume is cold (missing rows reported, *cold set)
// Exit 0 when every assertion holds.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-100s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TapBuffer {
    float* dev = nullptr;
    ~TapBuffer() { if (dev) (void) cudaFree(dev); }
};

float tap_value(uint32_t lineage, int64_t pos, int i) {
    uint32_t x = (uint32_t) pos * 2654435761u ^ (uint32_t) i * 40503u ^ lineage * 97531u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return ((float) (x & 0xFFFF) / 32768.0f - 1.0f) * (1.0f + 0.25f * (float) (i % 7));
}

// feeds the rows [from, to) of `lineage` (tokens: token_of(lineage, pos)) as context updates, 256 rows a call, and notes the tokens
int32_t token_of(uint32_t lineage, int64_t pos) { return (int32_t) (1000 + ((uint32_t) pos * 7919u + lineage * 104729u) % 50000u); }

bool feed(Dflash2Drafter& d, float* dev, uint32_t lineage, int64_t from, int64_t to, std::string& err) {
    const int kTap = int(d.tap_layers().size()) * d.n_embd();
    std::vector<float> h((size_t) 256 * kTap);
    std::vector<int32_t> tk(256);
    for (int64_t p0 = from; p0 < to; p0 += 256) {
        const int64_t n = std::min<int64_t>(256, to - p0);
        for (int64_t r = 0; r < n; ++r)
            for (int i = 0; i < kTap; ++i) h[(size_t) r * kTap + (size_t) i] = tap_value(lineage, p0 + r, i);
        if (cudaMemcpy(dev, h.data(), (size_t) n * kTap * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "upload"; return false; }
        if (!d.context(dev, n, p0, err)) return false;
        for (int64_t r = 0; r < n; ++r) tk[(size_t) r] = token_of(lineage, p0 + r);
        d.note_rows(tk.data(), n, p0);
    }
    return true;
}

std::vector<int32_t> ids_of(uint32_t lineage, int64_t n) {
    std::vector<int32_t> v((size_t) n);
    for (int64_t p = 0; p < n; ++p) v[(size_t) p] = token_of(lineage, p);
    return v;
}

// K and V are head-major. Qwen4 Swift has two heads, not Flash-Next's eight.
bool slot_equal(const Dflash2Drafter& d, const std::vector<float>& a, const std::vector<float>& b, int slot) {
    const size_t per = (size_t) Dflash2Drafter::kRing * d.kv_heads() * 128;
    if (a.size() != b.size() || a.size() != per*2*d.ring_layers()) return false;
    for (int l = 0; l < d.ring_layers(); ++l)
        for (int kv = 0; kv < 2; ++kv)
            for (int h = 0; h < d.kv_heads(); ++h) {
                const size_t off = ((size_t) l * 2 + (size_t) kv) * per + ((size_t) h * Dflash2Drafter::kRing + (size_t) slot) * 128;
                if (std::memcmp(&a[off], &b[off], 128 * 4) != 0) return false;
            }
    return true;
}

// every slot of the positions [lo, hi) holds the row `ref` has (same bytes), tagged with the drafter's current epoch and that position
int count_bad(Dflash2Drafter& d, const std::vector<float>& ref, int64_t lo, int64_t hi, int* wrong_tag) {
    std::vector<float> now;
    std::vector<int64_t> tags;
    std::string err;
    *wrong_tag = 0;
    if (!d.debug_ring(now, tags, err) || tags.size() != Dflash2Drafter::kRing) { std::printf("debug_ring: %s\n", err.c_str()); return 1 << 20; }
    int bad = 0;
    for (int64_t p = lo; p < hi; ++p) {
        const int slot = (int) (p % Dflash2Drafter::kRing);
        if (tags[(size_t) slot] != ((int64_t(d.ring_epoch()) << 32) | p)) { ++*wrong_tag; ++bad; continue; }
        if (!slot_equal(d, now, ref, slot)) ++bad;
    }
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: dflash2_ring_test PACK [device]\n"); return 2; }
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    const bool log_off_run = std::getenv("STRATA_DF2_RING_LOG") != nullptr && std::getenv("STRATA_DF2_RING_LOG")[0] == '0';
    if (cudaSetDevice(device) != cudaSuccess) { std::puts("GPU unavailable"); return 77; }
    std::string err;
    const int64_t P = 4227, N = 4232;   // the resumed prefix and the prompt (the agent prompt's numbers)
    TapBuffer taps;
    auto& dev = taps.dev;
    std::printf("dflash2_ring_test%s\n", log_off_run ? " (STRATA_DF2_RING_LOG=0)" : "");

    auto fresh = [&](Dflash2Drafter& d) -> bool {
        if (!d.load(argv[1], device, err)) { std::printf("load: %s\n", err.c_str()); return false; }
        if (d.context_window()!=2048 || d.tap_layers().empty()) {
            std::puts("the rewind bounds require a 2048-window drafter with taps");
            return false;
        }
        const size_t bytes = size_t(256) * d.tap_layers().size() * d.n_embd() * sizeof(float);
        if (!dev && cudaMalloc((void**) &dev, bytes) != cudaSuccess) { std::puts("tap allocation failed"); return false; }
        return true;
    };
    if (const char* replay = std::getenv("STRATA_DF2_CATCHUP_64"); replay && std::strcmp(replay,"1") == 0) {
        constexpr int low = 2031, cut = low + 141, hi = cut + 7;
        int stride = 0;
        std::vector<float> row, expected;
        std::vector<int64_t> tags;
        auto fill = [&](float* out, int pos, int n) {
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < stride; ++i)
                    out[(size_t) j * stride + i] = tap_value(17, pos + j, i);
        };
        {
            // Destroy the oracle before allocating the candidate. A metadata
            // reset on the same object could leave old correct K/V bytes in
            // place and hide a missing per-layer write in the candidate.
            Dflash2Drafter stock;
            if (!fresh(stock)) return 2;
            stride = stock.n_taps() * stock.n_embd();
            row.resize((size_t)8 * stride);
            for (int p = low; p < cut; p += 8) {
                const int n = std::min(8, cut - p);
                fill(row.data(), p, n);
                if (cudaMemcpy(dev, row.data(), (size_t)n * stride * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    !stock.context(dev, n, p, err)) return 2;
            }
            if (!stock.debug_ring(expected, tags, err)) return 2;
        }
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!d.supports_deferred_batch()) {
            std::puts("  64-row replay route unsupported by this drafter or device");
            cudaFree(dev);
            return 77;
        }

        check(d.defer_rows(2047,2,err) == nullptr, "defer_rows refuses a contiguous store across the host ring wrap");
        err.clear();
        for (int p=low; p<hi; ++p) {
            auto* dst = d.defer_rows(p,1,err);
            if (!dst) return 2;
            fill(dst,p,1);
        }
        if (!d.catch_up(cut,err)) { std::fprintf(stderr,"catch-up: %s\n",err.c_str()); return 2; }
        int wrong_tag = 0;
        check(d.last_catchup_tile() == 64, "supported drafter completed the 64-row replay route (not a stock fallback)");
        check(count_bad(d,expected,low,cut,&wrong_tag) == 0, "batched deferred replay matches stock K/V bytes and position tags across wrap and partial tails");
        check(d.n_catchup_rows == cut-low && d.has_deferred() && d.deferred_hi() == hi &&
              d.deferred_row(cut)[0] == tap_value(17,cut,0), "replay stops at the specified position, retaining the deferred suffix");
        {
            // Observe the suffix through ordinary context, then transfer
            // a real deferred source into a receiver holding foreign taps.
            Dflash2Drafter receiver;
            if (!fresh(receiver)) return 2;
            fill(row.data(),cut,hi-cut);
            if (cudaMemcpy(dev,row.data(),(size_t)(hi-cut)*stride*sizeof(float),cudaMemcpyHostToDevice) != cudaSuccess ||
                !receiver.context(dev,hi-cut,cut,err)) return 2;
            std::vector<float> suffix_expected;
            if (!receiver.debug_ring(suffix_expected,tags,err)) return 2;
            auto* old = receiver.defer_rows(hi-1,1,err);
            if (!old) return 2;
            std::fill_n(old,stride,-0.125f);
            if (!receiver.copy_state_from(d,err,true)) { std::fprintf(stderr,"handoff: %s\n",err.c_str()); return 2; }
            check(!receiver.has_deferred(), "receiver cannot replay deferred taps from its old lineage");
            check(d.has_deferred() && d.deferred_hi() == hi &&
                  d.deferred_row(hi-1)[0] == tap_value(17,hi-1,0), "active checkpoint lender keeps its own deferred final tap");
            check(count_bad(receiver,expected,low,cut,&wrong_tag) == 0 &&
                  count_bad(receiver,suffix_expected,cut,hi,&wrong_tag) == 0, "handed-off ring holds the original context and the deferred source suffix");
        }
    }
    std::vector<float> ref;
    std::vector<int64_t> reftags;
    {   // ---- 1 rewind
        std::printf("1 rewind (fed to %lld + 600, rewound to %lld, prompt %lld)\n", (long long) P, (long long) P, (long long) N);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) { std::printf("feed: %s\n", err.c_str()); return 2; }
        if (!d.debug_ring(ref, reftags, err)) return 2;
        if (!feed(d, dev, 1, P, P + 600, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = false;
        if (!d.begin_request(ids.data(), N, P, &cold, err)) return 2;
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    rebuilt %lld rows in %.1f ms, missing %lld, slots wrong %d (wrong tag %d), cold %d\n", (long long) d.last_rebuilt, d.last_ms, (long long) d.last_missing, bad, wt, (int) cold);
        if (log_off_run) {
            check(d.last_rebuilt == 0, "log off: nothing is rebuilt (the pre-log behaviour)");
            check(bad > 0, "log off: the overwritten part of the window is blank (the defect this fixes)");
        } else {
            check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
            check(d.last_rebuilt == (P + 600 - Dflash2Drafter::kRing) - (N - 2047), "only the overwritten slots were rebuilt (the others were already right)");
            check(!cold, "not cold");
        }
        // the ring must go on working: feed the prompt's remaining rows and a decode row, no stray tags
        if (!feed(d, dev, 1, P, N, err)) return 2;
    }
    if (log_off_run) {
        std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
        return g_fail == 0 ? 0 : 1;
    }
    {   // ---- 2 parked
        std::printf("2 parked (A to %lld, B to 3000, A resumed at %lld)\n", (long long) P, (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        {   // B takes over properly: a request for B from scratch
            const std::vector<int32_t> idsB = ids_of(2, 3000);
            bool cold = false;
            if (!d.begin_request(idsB.data(), 3000, 0, &cold, err)) return 2;
            if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        if (!d.begin_request(ids.data(), N, P, &cold, err)) return 2;
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows in %.1f ms (swap %d), slots wrong %d (wrong tag %d), stash %.1f MiB\n", (long long) d.ring_stats.stash_hits,
                    (long long) d.last_rebuilt, d.last_ms, (int) d.last_swapped, bad, wt, (double) d.ring_stash_bytes() / 1048576.0);
        check(d.ring_stats.stash_hits == 1 && d.last_swapped, "the parked lineage came back from the stash");
        check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
        check(d.last_rebuilt == P - (N - 2047), "the whole window below resume was rebuilt (a new epoch)");
        check(!cold, "not cold");
    }
    {   // ---- 3 branch
        std::printf("3 branch (A to %lld, a request at %lld with other tokens, the old branch resumed at %lld)\n", (long long) (P + 700), (long long) (P - 300), (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P + 700, err)) return 2;
        // reference at P: the ring of an uninterrupted feed to P is `ref` (same lineage, same taps)
        {   // a request that shares A up to P - 300 and then goes its own way (lineage 3 after that point)
            std::vector<int32_t> ids = ids_of(1, P - 300);
            for (int64_t p = P - 300; p < P - 300 + 400; ++p) ids.push_back(token_of(3, p));
            bool cold = false;
            if (!d.begin_request(ids.data(), (int64_t) ids.size(), P - 300, &cold, err)) return 2;
            if (!feed(d, dev, 3, P - 300, P - 300 + 400, err)) return 2;   // (rows after the branch point: lineage 3's taps)
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        if (!d.begin_request(ids.data(), N, P, &cold, err)) return 2;
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows, missing %lld, slots wrong %d (wrong tag %d)\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt,
                    (long long) d.last_missing, bad, wt);
        check(d.ring_stats.stash_hits >= 1, "the old branch was kept (copy on write) and came back");
        check(bad == 0, "the old branch's rows are bitwise the original update's, not the new branch's");
        check(!cold, "not cold");
    }
    {   // ---- 5 evicted
        std::printf("5 evicted (stash budget 0)\n");
        setenv("STRATA_DF2_LOG_MIB", "0", 1);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        unsetenv("STRATA_DF2_LOG_MIB");
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        const std::vector<int32_t> idsB = ids_of(2, 3000);
        bool cold = false;
        if (!d.begin_request(idsB.data(), 3000, 0, &cold, err)) return 2;
        if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        cold = false;
        if (!d.begin_request(ids.data(), N, P, &cold, err)) return 2;
        std::printf("    stash hits %lld, rebuilt %lld, missing %lld, cold %d\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt, (long long) d.last_missing, (int) cold);
        check(cold && d.last_missing > 0 && d.last_rebuilt == 0, "no log of the lineage: cold, the missing rows are reported");
    }
    std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
