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
};

int main() {
    for (const char* x : {"", "nan", "inf", "1.0junk", "-1", "0"}) CHECK(!SwiftResident::parse(x));
    CHECK(!SwiftResident::parse(nullptr) && SwiftResident::parse(".125") == .125f);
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
    Row b;
    b.res.fill(-1);
    b.res[9] = 0;
    b.l[9] = -.03f;
    b.l[7] = -.02f;
    CHECK(b.apply(.015f) == 1 && b.id[6] == 6 && b.id[7] == 9);
    for (int r = 0; r < 6; ++r) CHECK(b.id[r] == r);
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
        const Row orig = z;
        const int swaps = z.apply(.125f);
        CHECK(swaps <= 2);
        auto expected = orig.id;
        int n = 0;
        for (int r = 6; r < 8; ++r) {
            if (z.res[r] >= 0) continue;
            int best = -1;
            for (int i = 8; i < 256; ++i)
                if (z.res[i] >= 0 && std::find(expected.begin(), expected.end(), i) == expected.end() &&
                    z.l[i] >= -.125f && (best < 0 || z.l[i] > z.l[best])) best = i;
            if (best >= 0) { expected[r] = best; ++n; }
        }
        CHECK(z.id == expected && swaps == n);
        CHECK(std::abs(std::accumulate(z.w.begin(), z.w.end(), 0.f) - .5f) < 1e-6f);
        if (!swaps) CHECK(z.w == orig.w);
    }
    std::puts("swift_resident: OK (4000 mixed rows)");
}
