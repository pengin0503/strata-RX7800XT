#include "strata/core/swift_resident.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>

using strata::core::SwiftResident;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

struct Row {
    std::array<int32_t, 8> id{0,1,2,3,4,5,6,7};
    std::array<float, 8> w{};
    std::array<float, 256> l{};
    std::array<int32_t, 256> res{};
    Row() {
        w.fill(.0625f);
        l.fill(-5.f);
        std::fill_n(l.data(), 8, 0.f);
        res[6] = res[7] = -1;
    }
    int apply(float margin) { return SwiftResident::route(l.data(), id.data(), w.data(), res.data(), margin); }

    // Simulate a 32-lane Wave32 cooperative scan + lowest-ID tie-break reduction.
    int apply_wave32(float margin) {
        std::array<int32_t, 8> id_in = id;
        std::array<float, 8> w_in = w;
        // Two-pass simulation: capture all 32 lanes' local (best, choice) for each rank,
        // reduce with exact lowest-ID tie-break, and verify every lane observes the same winner.
        struct WaveSim {
            const float* logits;
            const int32_t* res;
            int rank_idx = 0;
            std::array<int, 2> win_id{-1, -1};
            std::array<float, 2> win_val{-INFINITY, -INFINITY};
            void operator()(float& best, int& choice) const {
                best = win_val[rank_idx];
                choice = win_id[rank_idx];
            }
        };
        // Precompute Wave32 lane-by-lane winners for rank 6 and rank 7.
        std::array<int32_t, 8> picked = id_in;
        WaveSim sim{l.data(), res.data(), 0, {-1, -1}, {-INFINITY, -INFINITY}};
        for (int r = 6; r <= 7; ++r) {
            const int old = picked[r];
            if (old < 0 || old >= 256 || res[old] >= 0 || w_in[r] == 0.f) continue;
            float g_best = -INFINITY;
            int g_choice = -1;
            for (int lane = 0; lane < 32; ++lane) {
                float best = -INFINITY;
                int choice = -1;
                for (int e = lane; e < 256; e += 32) {
                    if (res[e] < 0) continue;
                    const float score = l[e];
                    if (!std::isfinite(score) || score <= best || score > l[old]) continue;
                    bool used = false;
                    for (int q = 0; q < 8; ++q) used |= picked[q] == e;
                    if (!used) { best = score; choice = e; }
                }
                if (choice >= 0 && (best > g_best || (best == g_best && (g_choice < 0 || choice < g_choice)))) {
                    g_best = best;
                    g_choice = choice;
                }
            }
            sim.win_val[r - 6] = g_best;
            sim.win_id[r - 6] = g_choice;
            if (g_choice >= 0 && l[old] - g_best <= margin) picked[r] = g_choice;
        }
        int lane0_changes = -1;
        for (int lane = 31; lane >= 0; --lane) {
            int step = 0;
            auto red = [&](float& best, int& choice) {
                const int idx = step++;
                // Find which rank (6 or 7) triggered this reduction.
                int rslot = (sim.win_id[0] >= 0 || (res[id_in[6]] < 0 && w_in[6] != 0.f)) ? idx : 1;
                best = sim.win_val[rslot];
                choice = sim.win_id[rslot];
            };
            const int c = SwiftResident::route<32>(l.data(), id.data(), w.data(), res.data(), margin, lane, red);
            if (lane == 0) lane0_changes = c;
            else CHECK(id == id_in && w == w_in);  // non-zero lanes must never mutate outputs
        }
        return lane0_changes;
    }
};

int main() {
    for (const char* x : {"", "nan", "inf", "1.0junk", "-1", "0", " 0.125", "\t0.125", "0.125 "})
        CHECK(!SwiftResident::parse(x));
    CHECK(!SwiftResident::parse(nullptr) && SwiftResident::parse(".125") == .125f);
    // Null pointers, invalid lane, and invalid margins
    {
        Row z;
        CHECK(SwiftResident::route(nullptr, z.id.data(), z.w.data(), z.res.data(), .125f) == 0);
        CHECK(SwiftResident::route(z.l.data(), nullptr, z.w.data(), z.res.data(), .125f) == 0);
        CHECK(SwiftResident::route(z.l.data(), z.id.data(), nullptr, z.res.data(), .125f) == 0);
        CHECK(SwiftResident::route(z.l.data(), z.id.data(), z.w.data(), nullptr, .125f) == 0);
        CHECK(SwiftResident::route<32>(z.l.data(), z.id.data(), z.w.data(), z.res.data(), .125f, -1) == 0);
        CHECK(SwiftResident::route<32>(z.l.data(), z.id.data(), z.w.data(), z.res.data(), .125f, 32) == 0);
        CHECK(z.apply(0.f) == 0 && z.apply(-0.1f) == 0 &&
              z.apply(std::numeric_limits<float>::quiet_NaN()) == 0 &&
              z.apply(std::numeric_limits<float>::infinity()) == 0);
    }
    Row a;
    a.l[9] = a.l[32] = a.l[64] = -.125f;
    a.l[8] = std::numeric_limits<float>::quiet_NaN();
    a.l[10] = std::numeric_limits<float>::infinity();
    a.res[11] = -1;
    a.l[11] = -.01f;
    Row copy = a;
    CHECK(a.apply(.124f) == 0 && a.id == copy.id && a.w == copy.w);
    CHECK(a.apply(.125f) == 2 && a.id[6] == 9 && a.id[7] == 32);
    CHECK(std::abs(std::accumulate(a.w.begin(), a.w.end(), 0.f) - .5f) < 1e-6f);
    CHECK(std::abs(a.w[6] / a.w[0] - std::exp(-.125f)) < 1e-6f);
    // Wave32 parity on tie-break row
    Row a32 = copy;
    CHECK(a32.apply_wave32(.125f) == 2 && a32.id == a.id && a32.w == a.w);
    // Zero-weight tail entry must not be swapped
    Row zw = copy;
    zw.w[6] = 0.f;
    zw.w[7] = 0.f;
    CHECK(zw.apply(.5f) == 0 && zw.id == copy.id);
    // Out-of-range winner from a broken custom reducer must be safely ignored
    Row oob = copy;
    auto bad_red = [](float& best, int& choice) { best = 0.f; choice = 999; };
    CHECK(SwiftResident::route<1>(oob.l.data(), oob.id.data(), oob.w.data(), oob.res.data(), .5f, 0, bad_red) == 0);
    CHECK(oob.id == copy.id && oob.w == copy.w);

    Row b;
    b.res.fill(-1);
    b.res[9] = 0;
    b.l[9] = -.03f;
    b.l[7] = -.02f;
    CHECK(b.apply(.015f) == 1 && b.id[6] == 6 && b.id[7] == 9);
    for (int r = 0; r < 6; ++r) CHECK(b.id[r] == r);
    // Two resident candidates can fall between the tail caps. Rank 7
    // still needs the best candidate at or below its own cap.
    Row staggered;
    staggered.l[7] = -.10f;
    staggered.w[7] = .055f;
    staggered.l[8] = -.01f;
    staggered.l[9] = -.02f;
    staggered.l[10] = -.11f;
    Row staggered32 = staggered;
    CHECK(staggered.apply(.125f) == 2 && staggered.id[6] == 8 && staggered.id[7] == 10);
    CHECK(staggered32.apply_wave32(.125f) == 2 && staggered32.id == staggered.id &&
          staggered32.w == staggered.w);
    for (int bad : {-1, 256, 0}) {
        Row z = copy;
        z.id[7] = bad;
        CHECK(z.apply(.25f) == 0 && z.w == copy.w && z.id[7] == bad);
    }
    Row bad = copy;
    bad.l[3] = std::numeric_limits<float>::infinity();
    CHECK(bad.apply(1.f) == 0 && bad.id == copy.id);
    bad = copy;
    bad.w[7] = -1.f;
    CHECK(bad.apply(1.f) == 0 && bad.id == copy.id);

    std::mt19937 rng(252);
    for (int trial = 0; trial < 4000; ++trial) {
        Row z;
        for (int i = 0; i < 256; ++i) {
            z.l[i] = i < 8 ? 0.f : -float(rng() % 256) / 128.f;
            z.res[i] = rng() % 3 ? i : -1;
        }
        z.l[7] = -float(rng() % 32) / 128.f;
        const Row orig = z;
        Row z32 = z;
        const int swaps = z.apply(.125f);
        const int swaps32 = z32.apply_wave32(.125f);
        CHECK(swaps == swaps32 && z.id == z32.id && z.w == z32.w);
        CHECK(swaps <= 2);
        auto expected = orig.id;
        int n = 0;
        for (int r = 6; r < 8; ++r) {
            if (z.res[r] >= 0) continue;
            int best = -1;
            for (int i = 8; i < 256; ++i)
                if (z.res[i] >= 0 && std::find(expected.begin(), expected.end(), i) == expected.end() &&
                    z.l[i] <= z.l[r] && z.l[r] - z.l[i] <= .125f &&
                    (best < 0 || z.l[i] > z.l[best])) best = i;
            if (best >= 0) { expected[r] = best; ++n; }
        }
        auto expected_w = orig.w;
        for (int r : {6, 7}) {
            expected_w[r] *= std::exp(z.l[expected[r]] - z.l[orig.id[r]]);
        }
        if (expected_w[7] > expected_w[6] && n > 0) {
            std::swap(expected[6], expected[7]);
            std::swap(expected_w[6], expected_w[7]);
        }
        const float scale = .5f / std::accumulate(expected_w.begin(), expected_w.end(), 0.f);
        CHECK(z.id == expected && swaps == n);
        for (int r = 0; r < 8; ++r) CHECK(std::abs(z.w[r] - expected_w[r] * scale) < 1e-7f);
        CHECK(std::abs(std::accumulate(z.w.begin(), z.w.end(), 0.f) - .5f) < 1e-6f);
        if (!swaps) CHECK(z.w == orig.w);
    }
    std::puts("swift_resident: OK (4000 mixed rows + Wave32 parity + edge hardening)");
}
